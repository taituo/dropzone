"""Models. They share one interface: stream(system, text, images) -> text chunks.

  openai:MODEL  any OpenAI-compatible server (vLLM, llama.cpp, H Company,
                OpenRouter ...). Address and key come from the environment.
  codex:MODEL   a signed-in Codex CLI that stays running between turns.
                Uses the Codex allowance of your ChatGPT plan.
"""
import base64
import json
import os
import queue
import subprocess
import tempfile
import threading


class BackendError(RuntimeError):
    pass


class OpenAICompatible:
    def __init__(self, model, base_url=None, api_key=None, extra=None, timeout=60):
        import httpx
        self.model = model
        self.base_url = (base_url or os.environ.get("DROPZONE_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        key = api_key or os.environ.get("DROPZONE_API_KEY", "")
        # e.g. {"chat_template_kwargs": {"enable_thinking": false}}
        self.extra = extra if extra is not None else json.loads(os.environ.get("DROPZONE_EXTRA", "{}"))
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"} if key else {})

    def stream(self, system, text, images=()):
        import httpx
        content = [{"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(i).decode()}} for i in images]
        body = {"model": self.model, "stream": True, "temperature": 0, "max_tokens": 1500,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": content + [{"type": "text", "text": text}]}],
                **self.extra}
        try:
            with self.http.stream("POST", self.base_url + "/chat/completions", json=body) as reply:
                if reply.status_code >= 400:
                    reply.read()
                    raise BackendError(f"{self.model}: HTTP {reply.status_code}: {reply.text[:300]}")
                for line in reply.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    event = json.loads(data)
                    if event.get("error"):
                        raise BackendError(f"{self.model}: {event['error']}")
                    for choice in event.get("choices", []):
                        piece = choice.get("delta", {}).get("content")
                        if piece:
                            yield piece
        except httpx.HTTPError as err:
            raise BackendError(f"{self.base_url}: {type(err).__name__}: {err}") from err

    def close(self):
        self.http.close()


class CodexServer:
    """`codex app-server` over JSON-RPC on stdio. Every request is a short-lived
    thread of its own, so old screenshots do not pile up in the context."""

    def __init__(self, model, effort="low", command="codex", timeout=60):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.dir = tempfile.TemporaryDirectory(prefix="dropzone-")
        self.lock, self.next_id = threading.Lock(), 0
        try:
            self.proc = subprocess.Popen([command, "app-server"], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, encoding="utf-8", bufsize=1, cwd=self.dir.name)
        except FileNotFoundError as err:
            raise BackendError("codex command not found") from err
        self.inbox = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self._call("initialize", {"clientInfo": {"name": "dropzone", "version": "0.1"}})
        self._send({"method": "initialized"})

    def _read(self):
        for line in self.proc.stdout:
            self.inbox.put(line)
        self.inbox.put(None)

    def _send(self, message):
        try:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()
        except OSError as err:
            raise BackendError("codex app-server exited") from err

    def _receive(self):
        try:
            line = self.inbox.get(timeout=self.timeout)
        except queue.Empty:
            raise BackendError(f"{self.model}: no answer in {self.timeout} seconds") from None
        if line is None:
            raise BackendError("codex app-server exited")
        return json.loads(line)

    def _call(self, method, params):
        self.next_id += 1
        self._send({"id": self.next_id, "method": method, "params": params})
        while True:
            message = self._receive()
            if message.get("id") == self.next_id and "method" not in message:
                if "error" in message:
                    raise BackendError(f"{self.model}: {message['error'].get('message')}")
                return message["result"]

    def stream(self, system, text, images=()):
        with self.lock:
            thread = self._call("thread/start", {
                "model": self.model, "sandbox": "read-only", "approvalPolicy": "never",
                "ephemeral": True, "baseInstructions": system + "\nNever call tools."})["thread"]["id"]
            items = [{"type": "text", "text": text}]
            for i, image in enumerate(images):
                path = os.path.join(self.dir.name, f"{i}.jpg")
                with open(path, "wb") as f:
                    f.write(image)
                items.append({"type": "localImage", "path": path})
            turn = self._call("turn/start", {"threadId": thread, "input": items,
                                             "effort": self.effort})["turn"]["id"]
            finished = False
            try:
                while True:
                    message = self._receive()
                    params = message.get("params", {})
                    if params.get("threadId") != thread:
                        continue
                    method = message.get("method")
                    if method == "item/agentMessage/delta":
                        yield params["delta"]
                    elif method == "turn/completed":
                        finished = True
                        if params["turn"].get("status") == "failed":
                            error = params["turn"].get("error") or {}
                            raise BackendError(f"{self.model}: {error.get('message', 'turn failed')}")
                        return
            finally:
                if not finished and self.proc.poll() is None:
                    self._send({"id": 0, "method": "turn/interrupt",
                                "params": {"threadId": thread, "turnId": turn}})

    def close(self):
        self.proc.terminate()
        self.proc.wait(5)
        self.dir.cleanup()


def make(spec):
    """"openai:holo4-35b-a3b" or "codex:gpt-6.1-terra" -> model."""
    kind, _, model = spec.partition(":")
    if kind == "openai" and model:
        return OpenAICompatible(model)
    if kind == "codex" and model:
        return CodexServer(model)
    raise ValueError(f"Unknown model {spec!r}. Use openai:MODEL or codex:MODEL.")
