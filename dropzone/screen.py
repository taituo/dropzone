"""Continuous screen capture. A thread grabs the screen all the time and remembers
when it last changed, so the model gets a fresh frame and nobody waits for nothing."""
import io
import threading
import time

import mss
import numpy as np
from PIL import Image, ImageDraw

STEP = 4          # compare every fourth pixel
NOISE = 12        # smaller brightness differences are noise
MIN_CHANGED = 40  # fewer changed samples than this is e.g. a blinking caret


class Frame:
    def __init__(self, rgb, at):
        self.rgb, self.at = rgb, at
        self.small = rgb[::STEP, ::STEP, 1].astype(np.int16)

    def changed(self, other, box=None):
        """Number of changed samples. box = (x, y, radius) on the 0-1000 scale."""
        a, b = self.small, other.small
        if a.shape != b.shape:
            return a.size
        if box:
            h, w = a.shape
            x, y, r = box[0] * w // 1000, box[1] * h // 1000, max(4, box[2] * w // 1000)
            cut = np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            a, b = a[cut], b[cut]
        return int((np.abs(a - b) > NOISE).sum())

    def jpeg(self, long_edge=1280, mark=None, quality=80):
        img = Image.fromarray(self.rgb)
        img.thumbnail((long_edge, long_edge))
        if mark:
            x, y = mark[0] * img.width / 1000, mark[1] * img.height / 1000
            draw = ImageDraw.Draw(img)
            for r, color in ((19, "white"), (17, "red"), (15, "red")):
                draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=2)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
        return buf.getvalue()


class Screen:
    def __init__(self, fps=15, monitor=1):
        self.fps, self.monitor_no = fps, monitor
        self.frame, self.monitor, self.error = None, None, None
        self.last_change = 0.0
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        self._ready.wait(5)
        if self.frame is None:
            raise RuntimeError(f"Cannot capture the screen: {self.error or 'timeout'}")
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(2)

    def _run(self):
        try:
            with mss.MSS() as grabber:
                self.monitor = grabber.monitors[self.monitor_no]
                while not self._stop.is_set():
                    start = time.monotonic()
                    shot = grabber.grab(self.monitor)
                    rgb = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
                    frame = Frame(rgb[:, :, 2::-1].copy(), start)
                    if self.frame is None or frame.changed(self.frame) >= MIN_CHANGED:
                        self.last_change = start
                    self.frame = frame
                    self._ready.set()
                    self._stop.wait(max(0.0, 1 / self.fps - (time.monotonic() - start)))
        except Exception as err:
            self.error = err
            self._ready.set()

    def latest(self):
        if self.error:
            raise RuntimeError(f"Screen capture stopped: {self.error}")
        return self.frame

    def settle(self, since, react=0.35, quiet=0.15, limit=3.0):
        """Waits until the screen has reacted after `since` and calmed down.
        Returns at once if nothing happens within `react` seconds."""
        while True:
            now = time.monotonic()
            self.latest()
            if now - since >= limit:
                return
            if self.last_change > since:
                if now - self.last_change >= quiet:
                    return
            elif now - since >= react:
                return
            time.sleep(0.02)

    def to_pixels(self, x, y):
        m = self.monitor
        return (m["left"] + min(m["width"] - 1, x * m["width"] // 1000),
                m["top"] + min(m["height"] - 1, y * m["height"] // 1000))
