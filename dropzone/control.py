"""Mouse and keyboard. The user always comes first: moving the mouse pauses the
agent, and pressing Esc twice within a second stops it."""
import threading
import time


class TakenOver(Exception):
    """The user moved the mouse."""


class Stopped(Exception):
    """The user stopped the agent."""


ALIASES = {"escape": "esc", "return": "enter", "pageup": "page_up", "pagedown": "page_down",
           "control": "ctrl", "super": "cmd", "win": "cmd", "meta": "cmd", "option": "alt",
           "del": "delete", "ins": "insert"}


class Control:
    def __init__(self, screen):
        from pynput import keyboard, mouse
        self.screen, self._kb = screen, keyboard
        self.mouse, self.keys = mouse.Controller(), keyboard.Controller()
        self._buttons = mouse.Button
        self.stop = threading.Event()
        self._expected, self._last_esc, self._own_esc_until = None, 0.0, 0.0
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()

    def close(self):
        self._listener.stop()

    def _on_press(self, key):
        now = time.monotonic()
        if key != self._kb.Key.esc or now < self._own_esc_until:
            return
        if now - self._last_esc < 1.0:
            self.stop.set()
        self._last_esc = now

    def check(self):
        if self.stop.is_set():
            raise Stopped()
        if self._expected:
            x, y = self.mouse.position
            if abs(x - self._expected[0]) + abs(y - self._expected[1]) > 8:
                raise TakenOver()

    def wait_idle(self, quiet=1.5):
        """Waits until the mouse has been still for a moment."""
        last, since = self.mouse.position, time.monotonic()
        while time.monotonic() - since < quiet:
            if self.stop.is_set():
                raise Stopped()
            time.sleep(0.05)
            if self.mouse.position != last:
                last, since = self.mouse.position, time.monotonic()
        self._expected = last

    def _move(self, x, y):
        self.check()
        self.mouse.position = self.screen.to_pixels(x, y)
        time.sleep(0.015)
        self._expected = self.mouse.position

    def _key(self, name):
        name = ALIASES.get(name, name)
        if len(name) == 1:
            return name
        key = getattr(self._kb.Key, name, None)
        if key is None:
            raise ValueError(f"unknown key {name!r}")
        return key

    def run(self, cmd):
        self.check()
        verb, n = cmd.verb, cmd.nums
        if verb in ("click", "double", "right", "move"):
            self._move(n[0], n[1])
            if verb != "move":
                button = self._buttons.right if verb == "right" else self._buttons.left
                self.mouse.click(button, 2 if verb == "double" else 1)
        elif verb == "drag":
            self._move(n[0], n[1])
            self.mouse.press(self._buttons.left)
            try:
                for i in range(1, 13):
                    self._move(n[0] + (n[2] - n[0]) * i // 12, n[1] + (n[3] - n[1]) * i // 12)
            finally:
                self.mouse.release(self._buttons.left)
        elif verb == "scroll":
            self._move(n[0], n[1])
            self.mouse.scroll(0, max(-30, min(30, n[2])))
        elif verb == "type":
            for char in cmd.text:
                self.check()
                self.keys.type(char)
                time.sleep(0.004)
        elif verb in ("press", "hotkey"):
            names = [p for p in cmd.text.split("+") if p]
            keys = [self._key(p) for p in names]
            if "esc" in names or "escape" in names:
                self._own_esc_until = time.monotonic() + 0.3
            held = []
            try:
                for key in keys:
                    self.keys.press(key)
                    held.append(key)
            finally:
                for key in reversed(held):
                    self.keys.release(key)


class DryRun:
    """Shows the commands but never touches the computer."""
    stop = threading.Event()

    def check(self): pass
    def close(self): pass
    def wait_idle(self): pass
    def run(self, cmd): pass
