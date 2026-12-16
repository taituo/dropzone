"""python -m dropzone run "task" | train | eval"""
import argparse
import os
import queue
import sys
import threading

from . import probe as probes


class Terminal:
    """One reader for stdin: a line is the answer if something was asked, otherwise
    a note to the running task or a new task."""

    def __init__(self):
        self.lines, self.waiting, self.on_note = queue.Queue(), False, None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            self.heard(line.strip())
        self.lines.put(None)

    def heard(self, text, spoken=False):
        if spoken:
            print(f"  heard: {text}", flush=True)
            if self.waiting:
                print("  (type your answer to confirm)", flush=True)
                return
        if not text and not self.waiting:
            return
        if self.on_note and not self.waiting:
            self.on_note(text)
        else:
            self.lines.put(text)

    def _question(self, text):
        self.waiting = True
        print(text, end=" ", flush=True)
        try:
            return self.lines.get()
        finally:
            self.waiting = False

    def ask(self, text):
        return self._question(f"? {text}\n>") or "(no answer)"

    def confirm(self, cmd, reason):
        answer = self._question(f"! {cmd}\n  {reason}\n  Go ahead? [y/N]") or ""
        return answer.lower() in ("y", "yes", "k", "kyllä")

    def command(self, cmd, verdict, seconds):
        gate = f"tier {verdict.tier}: {verdict.action}, {verdict.ms:.1f} ms" if verdict else "direct"
        print(f"  {cmd}   [{gate}]", flush=True)

    def say(self, text):
        print(f"» {text}", flush=True)

    info = say


def run(args):
    from . import backends
    from .agent import Agent
    from .control import Control, DryRun, Stopped
    from .guard import Guard
    from .screen import Screen
    if not args.planner:
        sys.exit("Choose a model: --planner openai:MODEL or codex:MODEL (or set DROPZONE_PLANNER)")
    ui = Terminal()
    planner = reviewer = control = None
    log = open(args.log, "a", encoding="utf-8") if args.log else None
    try:
        planner = backends.make(args.planner)
        # a process of its own, so that a review never waits for the planner
        reviewer = backends.make(args.reviewer or args.planner)
        with Screen(monitor=args.monitor) as screen:
            control = DryRun() if args.dry_run else Control(screen)
            agent = Agent(screen, control, planner, Guard(probes.Probe.load(args.probe), reviewer), ui,
                          max_turns=1 if args.dry_run else args.max_turns, log=log)
            if args.voice:
                from .voice import listen
                threading.Thread(target=listen, args=(lambda t: ui.heard(t, spoken=True), args.language),
                                 daemon=True).start()
            task = args.task
            while True:
                if not task:
                    print("\nWhat shall I do?", end=" ", flush=True)
                    task = ui.lines.get()
                    if task is None:
                        return 0
                ui.on_note = agent.note
                result = agent.run(task)
                ui.on_note = None
                if args.dry_run:
                    print("Dry run: nothing was done.", flush=True)
                    return 0
                print(f"✓ {result}" if result else "Not finished.", flush=True)
                if args.task:
                    return 0 if result else 1
                task = None
    except Stopped:
        print("\nStopped.")
        return 130
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except backends.BackendError as err:
        print(f"\nModel error: {err}", file=sys.stderr)
        return 2
    finally:
        for part in (control, planner, reviewer, log):
            if part:
                part.close()


def train(args):
    source = {"url": args.embed_url, "model": args.embed_model} if args.embed_url else None
    probe = probes.train(args.recall, source)
    probe.save(args.probe)
    print(f"Saved {args.probe}, thresholds {probe.threshold.round(3)}")
    return evaluate(args)


def evaluate(args):
    for title, groups in probes.evaluate(probes.Probe.load(args.probe)).items():
        for risky, text in ((1, "risky labels caught"), (0, "safe labels sent to review")):
            chosen = [g for g in groups.values() if g["risky"] == risky]
            wrong = [name for g in chosen for name in g["wrong"]]
            print(f"{title:9s} {text:27s} {sum(g['flagged'] for g in chosen):3d}/{sum(g['n'] for g in chosen)}"
                  + (f"   wrong: {', '.join(wrong[:6])}" if wrong else ""))
    return 0


def main():
    parser = argparse.ArgumentParser(prog="dropzone", description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run", help="do a task, or ask for tasks if none is given")
    p.add_argument("task", nargs="?")
    p.add_argument("--planner", default=os.environ.get("DROPZONE_PLANNER"))
    p.add_argument("--reviewer", default=os.environ.get("DROPZONE_REVIEWER"), help="second-tier model")
    p.add_argument("--probe", default=probes.DEFAULT)
    p.add_argument("--dry-run", action="store_true", help="show the first commands, do not touch the computer")
    p.add_argument("--voice", action="store_true")
    p.add_argument("--language", default="fi")
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--log", help="write decisions and timings to a JSONL file")
    p.set_defaults(func=run)
    for name, func in (("train", train), ("eval", evaluate)):
        p = sub.add_parser(name)
        p.add_argument("--probe", default=probes.DEFAULT)
        if name == "train":
            p.add_argument("--recall", type=float, default=0.8)
            p.add_argument("--embed-url", help="e.g. http://127.0.0.1:8081/v1")
            p.add_argument("--embed-model", default="probe")
        p.set_defaults(func=func)
    args = parser.parse_args()
    sys.exit(args.func(args))


main()
