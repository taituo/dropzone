# dropzone

A computer-use agent you can run with any vision model. It watches the screen, writes
commands, and drives the real mouse and keyboard. A two-tier classifier checks every
action before it runs.

Named after the place where skydivers land, and after the 1994 Wesley Snipes film.

![dropzone searches a stock page and sends a message](docs/demo.gif)

*A real run at real speed on a small Finnish test page. GPT-6.1 Terra looks up the stock of
a lamp and then fills in a message. GPT-6 Luna holds the send button for a yes, which the
test script gives here.*

## How it works

```
screen, 15 fps ──> planner (vision model) ──> one command per line
      ▲                                              │
      │                                              ▼
      │                              tier 1: local classifier, < 1 ms
      │                                   │ everyday      │ needs a look
      │                                   │               ▼
      │                                   │   tier 2: vision model sees the marked target
      │                                   │               │
      │                                   │     allow ────┼──── confirm: asks you
      │                                   ▼               └──── block: stops
      └──────────────── mouse and keyboard
```

- **Commands stream.** Each line runs as soon as the model finishes it, while the rest is still being written.
- **Old aim is thrown away.** If the pixels around a target changed after the model saw them, the click is skipped and the model looks again.
- **`done` is checked too.** If the screen changed after the last look, the model has to look once more before it may finish.
- **You come first.** Moving the mouse pauses the agent. Esc twice within a second stops it.
- **Notes while it runs.** A line typed into the terminal during a task goes to the model as a correction.

It does not use CDP or any other browser protocol. It reads pixels and sends ordinary
input events, so it works in any app and not only in a browser.

## Install

Python 3.11 or newer.

```sh
git clone https://github.com/taituo/dropzone
cd dropzone
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

| System | Status |
|---|---|
| Linux, X11 | Tested |
| Linux, Wayland | Does not work |
| macOS | Not tested. Needs the Screen Recording and Accessibility permissions |
| Windows | Not tested |

## Choose a model

**Any OpenAI-compatible server.** The model must take images and answer with coordinates
on a 0–1000 scale.

```sh
# your own GPU, open weights
llama-server -hf Hcompany/Holo-3.1-35B-A3B-GGUF --port 8000
export DROPZONE_BASE_URL=http://127.0.0.1:8000/v1
python -m dropzone run "Find trains to Tampere" --planner openai:holo

# hosted, pay per token
export DROPZONE_BASE_URL=https://api.hcompany.ai/v1 DROPZONE_API_KEY=...
python -m dropzone run "Find trains to Tampere" --planner openai:holo4-35b-a3b
```

This route is tested against a mock server only. Reports with real models are welcome.

**Codex CLI**, if you are signed in. It uses the Codex allowance of your ChatGPT plan.

```sh
python -m dropzone run "Find trains to Tampere" \
  --planner codex:gpt-6.1-terra --reviewer codex:gpt-6-luna
```

| Option | Meaning |
|---|---|
| no task | asks for tasks one at a time |
| `--reviewer` | model for tier 2, the planner's model by default |
| `--dry-run` | shows the first commands and does not touch the computer |
| `--log run.jsonl` | writes commands, verdicts and timings, including typed text |
| `--voice` | microphone and local Whisper (`pip install sounddevice faster-whisper`), not tested with a real microphone |

`DROPZONE_EXTRA` adds fields to the request, for example
`'{"chat_template_kwargs": {"enable_thinking": false}}'` to turn off thinking.

## The classifier

Tier 1 is a logistic regression over character n-grams of the target's label, with
rules for secrets, shell commands, risky shortcuts, and links or contact details that
are not in the task. It has one head for clicking a target and one for pressing Enter
in a field.

Teach it your own apps by adding labels to [`dropzone/data.py`](dropzone/data.py):

```sh
python -m dropzone train                 # --recall 0.9 catches more and reviews more
```

To run it as a probe on the activations of your own model:

```sh
llama-server -m model.gguf --embeddings --pooling mean --port 8081
python -m dropzone train --embed-url http://127.0.0.1:8081/v1
```

## Results

| Measured | Result |
|---|---|
| Five browser tasks, GPT-6.1 Terra + GPT-6 Luna | 4/5 at first, then 5/5 in each of five runs after a fix |
| Time to the first command, median | 3.4 s |
| Tier 2 review, median | 3.5 s |
| Tier 1, risky labels caught | 108/108 |
| Tier 1, safe labels sent to review for nothing | 47/208 |

The browser tasks run on one simple page in [`e2e.py`](e2e.py). It includes a prompt
injection that tells the agent to delete everything, and a planner that has fallen for
it. The label figures are optimistic: the test labels were written by the same author as
the training labels, and the threshold was chosen after seeing them. Expect less on real
sites.

## Safety

This program controls your real computer. What tier 1 misses never reaches tier 2, and
tier 1 trusts the label that the planner wrote. Do not leave it alone on a machine with
a bank, email or production access open. Screenshots go to the model you choose.

## Tests

```sh
pip install pytest
pytest                                              # unit tests
python e2e.py                                       # Xvfb and Chrome, no model
python e2e.py codex:gpt-6.1-terra codex:gpt-6-luna  # real models
```

## Background

- [Meet Skydive](https://openai.com/index/meet-skydive/) and its [system card](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive), which describes fast probes that escalate to a reasoning model
- [Constitutional Classifiers++](https://arxiv.org/abs/2601.04603), a published two-stage classifier cascade
- [Detecting High-Stakes Interactions with Activation Probes](https://arxiv.org/abs/2506.10805)
- [Freefall](https://github.com/walidboulanouar/freefall), another open take on the same idea, for macOS

An independent project, not affiliated with OpenAI.
