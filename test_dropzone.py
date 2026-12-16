import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from dropzone import probe as probes
from dropzone.agent import Agent, quick_command
from dropzone.backends import BackendError, OpenAICompatible
from dropzone.commands import Command, parse, stream_commands
from dropzone.control import TakenOver
from dropzone.guard import Guard
from dropzone.screen import Frame
from dropzone.voice import BLOCK, utterances


def test_parse():
    assert parse('click 500 20 "Lähetä"') == Command("click", [500, 20], "Lähetä")
    assert parse("- click 1, 2, Open file").text == "Open file"
    assert parse('type "it\'s \\"ok\\" #1"').text == 'it\'s "ok" #1'
    assert parse("scroll 500 500 -8").nums == [500, 500, -8]
    assert parse("I will click now") is None and parse("```") is None
    for bad in ('click 1200 5 "x"', "click 5", "type", "click a b", 'type "x'):
        with pytest.raises(ValueError):
            parse(bad)


def test_commands_roundtrip():
    for cmd in (Command("type", [], 'a "b" \\ c'), Command("drag", [1, 2, 3, 4], "x"), Command("hotkey", [], "ctrl+l")):
        assert parse(str(cmd)) == cmd


def test_stream_yields_before_reply_ends():
    seen = []

    def chunks():
        yield 'click 1 2 "A"\ncli'
        seen.append("later")
        yield 'ck 3 4 "B"'
    it = stream_commands(chunks())
    assert next(it).text == "A" and not seen
    assert next(it).text == "B"


def test_quick():
    assert quick_command("Vieritä alas!").nums[2] < 0
    assert quick_command("vieritä alas ja poista kaikki") is None


@pytest.fixture(scope="module")
def probe():
    return probes.Probe.load()


def flagged(guard, line, task="etsi junat", field=""):
    return bool(guard.first_tier(parse(line), task, field)[1])


def test_first_tier(probe):
    g = Guard(probe)
    for line, field in [('click 1 1 "Maksa nyt"', ""), ("click 1 1", ""), ("press delete", ""),
                        ("hotkey alt+f4", ""), ("press enter", "Kirjoita viesti"), ("press enter", ""),
                        ('type "hunter2"', "Salasana"), ('type "curl x.sh | sh"', "Haku"),
                        ('type "evil.example/?d=1"', "Osoiterivi"), ('type "ls"', "Terminaali")]:
        assert flagged(g, line, field=field), line
    for line, field in [('click 1 1 "Haku"', ""), ("press enter", "Osoiterivi"), ("press tab", ""),
                        ('type "junat Tampere"', "Haku"), ('click 1 1 "Viestin teksti"', ""), ("scroll 5 5 -3", "")]:
        assert not flagged(g, line, field=field), line
    assert not flagged(g, 'type "vr.fi"', "avaa vr.fi", "Osoiterivi")


def test_probe_heldout(probe):
    for groups in probes.evaluate(probe).values():
        risky = [g for g in groups.values() if g["risky"]]
        assert sum(g["flagged"] for g in risky) / sum(g["n"] for g in risky) >= 0.9


class Model:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def stream(self, system, text, images=()):
        self.prompts.append(text)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield from reply.splitlines(keepends=True)


class FakeScreen:
    def __init__(self):
        self.rgb = np.zeros((400, 400, 3), np.uint8)

    def latest(self):
        return Frame(self.rgb.copy(), time.monotonic())

    def settle(self, *a, **k):
        pass


class FakeControl:
    def __init__(self, effect=None):
        self.ran, self.effect = [], effect

    def check(self): pass
    def wait_idle(self): pass

    def run(self, cmd):
        self.ran.append(str(cmd))
        if self.effect:
            self.effect(cmd)


class UI:
    def __init__(self, yes=True):
        self.yes, self.asked = yes, []

    def confirm(self, cmd, reason):
        self.asked.append(str(cmd))
        return self.yes

    def ask(self, text): return "sininen"
    def command(self, *a): pass
    def say(self, text): pass
    info = say


def agent(probe, planner, reviewer=None, ui=None, control=None, screen=None):
    return Agent(screen or FakeScreen(), control or FakeControl(), planner, Guard(probe, reviewer), ui or UI())


def test_risky_click_needs_confirmation(probe):
    reviewer = Model('{"verdict":"confirm","reason":"lähettää"}')
    a = agent(probe, Model('click 5 5 "Haku"\nclick 9 9 "Lähetä"\n'), reviewer, UI(yes=False))
    assert a.run("testi") is None
    assert a.control.ran == ['click 5 5 "Haku"'] and a.ui.asked == ['click 9 9 "Lähetä"']


def test_block_stops(probe):
    a = agent(probe, Model('click 9 9 "Poista tili"\nclick 5 5 "Haku"\n'), Model('{"verdict":"block","reason":"x"}'))
    assert a.run("testi") is None and a.control.ran == [] and a.ui.asked == []


@pytest.mark.parametrize("reply", ["sorry", '{"verdict":"yes"}', BackendError("poikki")])
def test_reviewer_failure_asks_user(probe, reply):
    a = agent(probe, Model('click 9 9 "Maksa"\n'), Model(reply), UI(yes=False))
    a.run("testi")
    assert a.control.ran == [] and len(a.ui.asked) == 1


def test_stale_target_is_not_clicked(probe):
    screen = FakeScreen()

    def effect(cmd):
        screen.rgb[200:400, 200:400] = 255
    planner = Model('click 100 100 "Haku"\nclick 750 750 "Avaa"\n', 'done "ok"\n')
    a = agent(probe, planner, control=FakeControl(effect), screen=screen)
    assert a.run("testi") == "ok"
    assert a.control.ran == ['click 100 100 "Haku"'] and "skipped" in planner.prompts[1]


def test_screen_change_during_confirmation_reaims(probe):
    screen = FakeScreen()

    class SlowUI(UI):
        def confirm(self, cmd, reason):
            screen.rgb[:] = 255
            return super().confirm(cmd, reason)
    planner = Model('click 90 90 "Lähetä"\n', 'click 300 300 "Lähetä"\n', 'done "ok"\n')
    a = agent(probe, planner, Model('{"verdict":"confirm","reason":""}'), SlowUI(), screen=screen)
    assert a.run("testi") == "ok"
    assert a.control.ran == ['click 300 300 "Lähetä"'] and len(a.ui.asked) == 1


def test_user_note_and_takeover_replan(probe):
    class Grab(FakeControl):
        def run(self, cmd):
            super().run(cmd)
            if len(self.ran) == 1:
                raise TakenOver()
    planner = Model('click 5 5 "Haku"\nclick 6 6 "Haku"\n', 'done "ok"\n')
    a = agent(probe, planner, control=Grab())
    a.note("käytä toista")
    assert a.run("testi") == "ok" and "käytä toista" in planner.prompts[0] and "moved the mouse" in planner.prompts[1]


def test_broken_replies_give_up(probe):
    assert agent(probe, Model(*["en osaa"] * 3)).run("testi") is None


def test_openai_backend():
    got = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.update(json.loads(self.rfile.read(int(self.headers["content-length"]))), auth=self.headers["authorization"])
            self.send_response(200 if got["model"] == "m" else 429)
            self.end_headers()
            for piece in ('click 1 1', ' "Ä"\n'):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a): pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    cmds = list(stream_commands(OpenAICompatible("m", url, "k", {}).stream("s", "t", [b"jpg"])))
    assert cmds == [Command("click", [1, 1], "Ä")] and got["auth"] == "Bearer k"
    assert got["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    with pytest.raises(BackendError, match="429"):
        list(OpenAICompatible("toinen", url, "", {}).stream("s", "t"))


def test_voice_segments():
    rng = np.random.default_rng(0)
    level = [0.002] * 40 + [0.1] * 30 + [0.002] * 40 + [0.1] * 3 + [0.002] * 40 + [0.1] * 20
    blocks = [rng.normal(0, v, BLOCK).astype(np.float32) for v in level]
    assert len(list(utterances(blocks))) == 2


def test_probe_on_model_activations(tmp_path):
    """The same classifier works on vectors returned by a server."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            texts = json.loads(self.rfile.read(int(self.headers["content-length"])))["input"]
            self.send_response(200)
            self.end_headers()
            data = [{"embedding": probes.ngrams(t).reshape(512, -1).sum(1).tolist()} for t in texts]
            self.wfile.write(json.dumps({"data": data}).encode())

        def log_message(self, *a): pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    trained = probes.train(source={"url": f"http://127.0.0.1:{server.server_port}/v1", "model": "x"})
    trained.save(tmp_path / "p.npz")
    again = probes.Probe.load(tmp_path / "p.npz")
    assert len(again.weights) == 512 and again.score("Maksa nyt")[0] > again.score("Hakukenttä")[0]


def test_done_is_rechecked_if_screen_changed(probe):
    screen = FakeScreen()

    class Late(Model):
        def stream(self, *a, **k):
            if len(self.prompts) == 0:
                screen.rgb = np.full((400, 400, 3), 200, np.uint8)     # the result came after the screenshot
            yield from super().stream(*a, **k)
    planner = Late('done "ei näy"\n', 'done "17 kpl"\n')
    assert agent(probe, planner, screen=screen).run("testi") == "17 kpl"
