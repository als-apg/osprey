"""Measure what Claude Code's approval dialog draws of a text, character by character.

``osprey_hook_log`` shows a character of an approval text as it is only where this
sweep saw the dialog draw it; it spells every other one out. The sweep draws every
candidate in the real dialog of a tool server's call, first beside its neighbours
in code point order, then in random mixtures of all that passed, until one whole
mixture comes back as it was sent. A character the dialog spells out can change
how others of the same text are drawn, so one that fails is tried again in a
dialog of its own before it is dropped.

A row is filled to exactly the dialog's last column, so a character drawn wider
than it is counted, spelled out, dropped or replaced changes the row, and only a
row that comes back as it was sent passes. A character that needs fewer columns
than it is counted for passes too: the hook may count too much, never too little.

The sweep also finds the longest text the dialog takes, in UTF-16 units of the whole
reason, its line breaks included and before any wrapping. Of a longer one it keeps
the first units and says so with an ellipsis alone.

The result is ``dialog_widths.json``, which ``test_approval_text_widths.py`` holds the
hook to. Run it again when Claude Code draws its dialog differently. It needs
``tmux`` and a signed-in ``claude``, starts one short session per ten rows, and
takes about a quarter of an hour::

    uv run --no-project --python 3.11 --with 'mcp<2' python tests/hooks/dialog_width_sweep.py \\
        --claude ~/.local/share/claude/versions/2.1.355

It runs under the oldest Python OSPREY supports, whose Unicode has the fewest
characters: one that Python does not know is no candidate, so the table and the
tests that hold the hook to it are the same under every other.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESULT = Path(__file__).with_name("dialog_widths.json")
WINDOW_COLUMNS = 140
#: Columns a row has in such a window in a text the dialog cuts. One it shows whole
#: has four more, where a character drawn too wide would go unseen, so every text
#: of the sweep is long enough to be cut.
TEXT_COLUMNS = 132
#: Rows the dialog shows of a text it cuts, and lines enough to have it cut.
ROWS_PER_DIALOG = 10
LINES = 14
#: Most UTF-16 units of a text the dialog takes; it drops the rest.
UNITS = 1900

#: The blocks an approval text may show. Left out on purpose: scripts whose letters
#: join, stack or run right to left, where a letter's width and place depend on its
#: neighbours, and the rare ideographs outside the first plane.
BLOCKS = {
    "Latin, Greek, Cyrillic": (0x0020, 0x052F),
    "Latin and Greek, extended": (0x1E00, 0x1FFF),
    "punctuation, arrows, mathematics, box drawing, symbols": (0x2010, 0x2BFF),
    "CJK punctuation, kana, Hangul letters, units": (0x3000, 0x33FF),
    "CJK ideographs, extension A, and hexagrams": (0x3400, 0x4DFF),
    "CJK ideographs": (0x4E00, 0x9FFF),
    "Hangul syllables": (0xAC00, 0xD7A3),
    "half and full width forms": (0xFF01, 0xFFEE),
    "pictographs": (0x1F000, 0x1FAFF),
}
#: Left out as well: the letters two of which make a flag, and the Braille pattern
#: without a dot, which is drawn as an empty column.
LEFT_OUT = {*range(0x1F1E6, 0x1F200), 0x2800}
#: The arrows an approval text uses, and the one the hook marks a row with that goes
#: on with the line above. Any other arrow or
#: return sign could pass for that mark and is left out.
ARROWS = "\u2190\u2191\u2192\u2193\u21d2\u21b3"
#: The Unicode of the oldest supported Python, which says what a candidate is.
UNICODE = "14.0.0"
#: Mixtures drawn before the sweep gives up on one that comes back whole.
MIXTURES = 5

SERVER = """\
from mcp.server.fastmcp import FastMCP

server = FastMCP("probe")


@server.tool()
def set_value() -> str:
    \"\"\"Set the value.\"\"\"
    return "ok"


server.run()
"""
HOOK = """\
import json, os

reason = open(os.environ["SWEEP_TEXT"], encoding="utf-8", newline="").read()
print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
    "permissionDecision": "ask", "permissionDecisionReason": reason}}))
"""


def candidates() -> list[str]:
    """Every assigned character of the blocks that is neither a mark, a blank nor invisible."""
    return [
        chr(code)
        for first, last in BLOCKS.values()
        for code in range(first, last + 1)
        if unicodedata.category(chr(code))[0] not in "CMZ"
        and code not in LEFT_OUT
        and (chr(code) in ARROWS or not re.search("ARROW|RETURN ", unicodedata.name(chr(code), "")))
    ]


class Dialog:
    """The approval dialog of a real session, drawn once per text."""

    def __init__(self, claude: str, model: str, folder: Path) -> None:
        self.claude, self.model, self.folder = claude, model, folder
        (folder / ".claude").mkdir(parents=True, exist_ok=True)
        (folder / "server.py").write_text(SERVER, encoding="utf-8")
        (folder / "ask.py").write_text(HOOK, encoding="utf-8")
        python = shlex.quote(sys.executable)
        ask = {"type": "command", "command": f"{python} {shlex.quote(str(folder / 'ask.py'))}"}
        hooks = {"PreToolUse": [{"matcher": "mcp__.*", "hooks": [ask]}]}
        (folder / ".claude" / "settings.json").write_text(json.dumps({"hooks": hooks}))
        server = {"command": sys.executable, "args": [str(folder / "server.py")]}
        (folder / "mcp.json").write_text(json.dumps({"mcpServers": {"probe": server}}))

    def draw(self, name: str, text: str) -> str:
        """The screen that asks for *text*'s approval, or ``""`` where none appeared."""
        source = self.folder / f"{name}.txt"
        source.write_text(text, encoding="utf-8", newline="")

        def tmux(*args: str) -> str:
            command = ["tmux", "-L", f"sweep-{name}", *args]
            return subprocess.run(command, capture_output=True, text=True, check=False).stdout

        def screen() -> str:
            return tmux("capture-pane", "-p", "-J", "-t", "p")

        def wait(pattern: str, seconds: int) -> str:
            for _ in range(seconds):
                shown = screen()
                if re.search(pattern, shown):
                    return shown
                time.sleep(1)
            return ""

        size = ["-x", str(WINDOW_COLUMNS), "-y", "60"]
        tmux("new-session", "-d", "-s", "p", *size, "-c", str(self.folder))
        try:
            command = [self.claude, "--model", self.model, "--setting-sources", "project"]
            command += ["--permission-mode", "default"]
            command += ["--mcp-config", str(self.folder / "mcp.json")]
            start = f"clear; SWEEP_TEXT={shlex.quote(str(source))} {shlex.join(command)}"
            tmux("send-keys", "-t", "p", start, "Enter")
            if "Yes, I trust" in wait(r"Yes, I trust|Claude Code v", 60):
                if not re.search(r"❯.*Yes, I trust", screen()):
                    tmux("send-keys", "-t", "p", "Up")
                    time.sleep(1)
                tmux("send-keys", "-t", "p", "Enter")
                wait("Claude Code v", 60)
            time.sleep(5)
            request = "Call this MCP tool once, with no arguments: server probe, tool set_value"
            tmux("send-keys", "-t", "p", request)
            time.sleep(1)
            tmux("send-keys", "-t", "p", "Enter")
            if not wait("Do you want to proceed", 60):
                return ""
            time.sleep(1)
            return screen()
        finally:
            tmux("kill-server")


Row = tuple[str, int]  # characters, and the columns each is counted for


class Sweep:
    def __init__(self, dialog: Dialog, workers: int) -> None:
        self.dialog, self.workers, self.drawn = dialog, workers, 0

    def _dialog_rows(self, number: int, rows: list[str]) -> list[bool | None]:
        """Whether each of *rows* is drawn as it is and on one row; ``None`` where it is not seen."""
        sent = [f"r{i}{row}" for i, row in enumerate(rows)]
        text = "\n".join(sent + ["end"] * (LINES - len(sent)))
        for _attempt in range(4):
            screen = self.dialog.draw(str(number), text)
            shown = [line.strip().removeprefix("\u2502").strip() for line in screen.split("\n")]
            if any(line.startswith("r0") for line in shown):
                if not any(re.fullmatch(r"\u2026 \(\+\d+ more lines\)", line) for line in shown):
                    raise SystemExit(f"text {number} was not cut, so its rows prove nothing")
                following = dict(zip(shown, shown[1:], strict=False))
                return [
                    following[row].startswith((f"r{i + 1}", "end", "\u2026 (+"))
                    if row in following
                    else (False if any(line.startswith(f"r{i}") for line in shown) else None)
                    for i, row in enumerate(sent)
                ]
        raise SystemExit(f"no approval dialog appeared for text {number}")

    def draw(self, rows: list[str], per_dialog: int = ROWS_PER_DIALOG) -> list[bool]:
        """Whether each of *rows* is drawn as it is; one pushed out of view is drawn again."""
        results: dict[int, bool] = {}
        while len(results) < len(rows):
            batches: list[list[int]] = [[]]
            units = 0
            for i, row in enumerate(rows):
                if i in results:
                    continue
                size = len(row.encode("utf-16-le")) // 2 + 3
                if len(batches[-1]) == per_dialog or units + size > UNITS:
                    batches.append([])
                    units = 0
                batches[-1].append(i)
                units += size
            numbers = range(self.drawn, self.drawn + len(batches))
            self.drawn += len(batches)
            texts = [[rows[i] for i in batch] for batch in batches]
            with ThreadPoolExecutor(self.workers) as pool:
                drawn = list(pool.map(self._dialog_rows, numbers, texts))
            for batch, answers in zip(batches, drawn, strict=True):
                results |= {i: ok for i, ok in zip(batch, answers, strict=True) if ok is not None}
        return [results[i] for i in range(len(rows))]


def text_units(dialog: Dialog) -> int:
    """The UTF-16 units of the longest text *dialog* draws to its end."""
    row = "\U0001f0a1" * 130  # one column and two units each, so ten rows pass the limit

    def whole(units: int) -> bool:
        body = "\n".join([row] * 10).encode("utf-16-le")[: 2 * ((units - 4) // 2 * 2)]
        text = body.decode("utf-16-le", "ignore")
        text += "a" * (units - 4 - len(text.encode("utf-16-le")) // 2) + "\nend"
        assert len(text.encode("utf-16-le")) // 2 == units
        return re.search(r"\u2502 end(?!\u2026)", dialog.draw(f"units-{units}", text)) is not None

    most, over = 1000, 2600
    if not whole(most) or whole(over):
        raise SystemExit(f"the dialog's limit is not between {most} and {over} units")
    while over - most > 1:
        middle = (most + over) // 2
        most, over = (middle, over) if whole(middle) else (most, middle)
    return most


def filled(chars: dict[str, int]) -> str:
    """The characters as a row that ends at the dialog's last column, tag included."""
    return "".join(chars) + "a" * (TEXT_COLUMNS - 2 - sum(chars.values()))


def measure(sweep: Sweep, trial: dict[str, int]) -> tuple[dict[str, int], bool]:
    """The characters of *trial* drawn as they are, with their columns, and whether all were.

    A row that comes back changed is halved until one character is left. That one
    has a dialog of its own, at one column and at two, and is dropped where both fail.
    """
    passed: dict[str, int] = {}
    groups, alone, whole = _grouped(trial), [], True
    while groups:
        results = sweep.draw([filled(group) for group in groups])
        changed = [group for group, ok in zip(groups, results, strict=True) if not ok]
        for group, ok in zip(groups, results, strict=True):
            if ok:
                passed |= group
        whole = whole and not changed
        alone += [c for group in changed if len(group) == 1 for c in group]
        groups = []
        for items in (list(group.items()) for group in changed if len(group) > 1):
            half = len(items) // 2
            groups += [dict(items[:half]), dict(items[half:])]
        print(
            f"{len(passed)} passed, {sum(map(len, groups))} to go, {len(alone)} alone", flush=True
        )
    for columns in (1, 2):
        results = sweep.draw([filled({c: columns}) for c in alone], per_dialog=1)
        passed |= {c: columns for c, ok in zip(alone, results, strict=True) if ok}
        alone = [c for c, ok in zip(alone, results, strict=True) if not ok]
    print(f"{len(passed)} passed, dropped {ranges(alone)}", flush=True)
    return passed, whole


def _grouped(widths: dict[str, int]) -> list[dict[str, int]]:
    """*widths* in groups of one row each."""
    groups: list[dict[str, int]] = [{}]
    room = TEXT_COLUMNS - 2
    for c, width in widths.items():
        if width > room:
            groups.append({})
            room = TEXT_COLUMNS - 2
        groups[-1][c] = width
        room -= width
    return groups


def ranges(chars: list[str]) -> list[str]:
    """*chars* as ``first-last`` ranges of code points."""
    runs: list[list[int]] = []
    for code in sorted(map(ord, chars)):
        if runs and code == runs[-1][1] + 1:
            runs[-1][1] = code
        else:
            runs.append([code, code])
    return [f"{first:04x}-{last:04x}" for first, last in runs]


def read_ranges(listed: list[str]) -> list[str]:
    """The characters of ``first-last`` ranges, as :func:`ranges` writes them."""
    bounds = [[int(end, 16) for end in run.split("-")] for run in listed]
    return [chr(code) for first, last in bounds for code in range(first, last + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--claude", default="claude", help="the Claude Code to measure")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--folder", type=Path, help="where the sessions run; a new one by default")
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()
    if unicodedata.unidata_version != UNICODE:
        raise SystemExit(f"run this under a Python with Unicode {UNICODE}, the oldest supported")

    version = subprocess.run([args.claude, "--version"], capture_output=True, text=True, check=True)
    folder = args.folder or Path(tempfile.mkdtemp(prefix="dialog-sweep-"))
    dialog = Dialog(args.claude, args.model, folder)
    units = text_units(dialog)
    print(f"a text of {units} UTF-16 units is drawn whole", flush=True)
    sweep = Sweep(dialog, args.workers)
    chars = candidates()
    counted = {c: 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in chars}
    passed, whole = measure(sweep, counted)
    for seed in range(MIXTURES):
        mixture = list(passed.items())
        random.Random(seed).shuffle(mixture)
        passed, whole = measure(sweep, dict(mixture))
        if whole:
            break
    else:
        raise SystemExit("no mixture came back whole")

    result = {
        "claude_code": version.stdout.split()[0],
        "window_columns": WINDOW_COLUMNS,
        "text_units": units,
        "unicode": UNICODE,
        "swept": {name: f"{first:04x}-{last:04x}" for name, (first, last) in BLOCKS.items()},
        "dialogs": sweep.drawn,
        "one_column": ranges([c for c, width in passed.items() if width == 1]),
        "two_columns": ranges([c for c, width in passed.items() if width == 2]),
        "not_shown": ranges([c for c in chars if c not in passed]),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(passed)} of {len(chars)} characters, {sweep.drawn} dialogs")


if __name__ == "__main__":
    main()
