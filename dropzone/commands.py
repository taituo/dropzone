"""The command language: the model writes one command per line, and a line runs
as soon as it is complete. Coordinates are 0-1000 of the screen width and height."""
import shlex
from dataclasses import dataclass, field

GRAMMAR = """\
click X Y "label"            left click; label = the visible text or name of the target
double X Y "label"           double click
right X Y "label"            right click
move X Y "label"             hover
drag X1 Y1 X2 Y2 "label"     press, move, release
scroll X Y N                 wheel steps at a point, N<0 scrolls down, N>0 up
type "text"                  type into the focused field (\\n is not allowed)
press KEY                    enter, tab, esc, backspace, delete, up, down, left, right, pageup, pagedown, home, end, space, f1-f12
hotkey MOD+KEY               for example ctrl+l
wait                         wait for the screen to change and settle
look                         stop here and get a new screenshot
say "text"                   tell the user something
ask "question"               ask the user and wait for the answer
done "summary"               the task is finished"""

# verb -> (how many numbers, text: 0 none, 1 optional, 2 required)
VERBS = {"click": (2, 1), "double": (2, 1), "right": (2, 1), "move": (2, 1),
         "drag": (4, 1), "scroll": (3, 1), "type": (0, 2), "press": (0, 2),
         "hotkey": (0, 2), "wait": (0, 0), "look": (0, 0), "say": (0, 2),
         "ask": (0, 2), "done": (0, 1)}
POINTER = {"click", "double", "right", "move", "drag", "scroll"}
KEYBOARD = {"type", "press", "hotkey"}


@dataclass
class Command:
    verb: str
    nums: list = field(default_factory=list)
    text: str = ""

    def __str__(self):
        parts = [self.verb, *map(str, self.nums)]
        if self.text:
            quoted = self.verb not in ("press", "hotkey")
            parts.append('"' + self.text.replace("\\", "\\\\").replace('"', '\\"') + '"'
                         if quoted else self.text)
        return " ".join(parts)


def parse(line):
    """Returns the command, or None if the line is not one. A malformed command
    (missing numbers, coordinate out of range) raises ValueError."""
    line = line.strip().strip("`").lstrip("-*• ").strip()
    word = line.split(maxsplit=1)[0].lower() if line else ""
    if word not in VERBS:
        return None
    count, text_mode = VERBS[word]
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split, lexer.commenters, lexer.quotes = True, "", '"'
    try:
        args = list(lexer)[1:]
    except ValueError as err:
        raise ValueError(f"{line!r}: {err}")
    if len(args) < count:
        raise ValueError(f"{line!r}: expected {count} numbers")
    try:
        nums = [round(float(a.rstrip(","))) for a in args[:count]]
    except ValueError:
        raise ValueError(f"{line!r}: coordinate is not a number")
    coords = nums[:2] if word == "scroll" else nums
    if any(not 0 <= n <= 1000 for n in coords):
        raise ValueError(f"{line!r}: coordinate is not within 0-1000")
    text = " ".join(args[count:])
    if text_mode == 2 and not text:
        raise ValueError(f"{line!r}: text is missing")
    if word == "type" and any(ord(c) < 32 for c in text):
        raise ValueError(f"{line!r}: use press enter for a line break")
    if word in ("press", "hotkey"):
        text = text.lower().replace(" ", "")
    return Command(word, nums, text if text_mode else "")


def stream_commands(chunks):
    """Turns the text stream of the model into commands as the lines complete."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            cmd = parse(line)
            if cmd:
                yield cmd
    cmd = parse(buf)
    if cmd:
        yield cmd
