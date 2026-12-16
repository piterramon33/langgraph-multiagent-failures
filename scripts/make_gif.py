"""Render docs/demo.gif: a crash, then a new process resuming the run from SQLite.

Nothing is typed by hand: both acts really run (offline stub) and the frames replay their
trace events with the real timing, sped up a little. Needs Pillow, which the pipeline itself
does not use:

    pip install pillow
    python scripts/make_gif.py            # writes docs/demo.gif
    python scripts/make_gif.py --text     # print the terminal lines instead
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.graph import sqlite_checkpointer  # noqa: E402
from pipeline.llm import StubLLM  # noqa: E402
from pipeline.scenarios import SCENARIOS, Outcome, resume_run, run_scenario  # noqa: E402

COLS, ROWS = 104, 26  # terminal size in characters
FONT_SIZE, PAD, TITLE_H = 15, 16, 34
INDENT = 26  # message column: "  0.84s  worker-2         "

# One Dark-like colors, keyed by the names pipeline.trace.COLORS uses.
RGB = {
    "bg": (30, 33, 39), "title": (40, 44, 52), "text": (220, 223, 228), "dim": (112, 118, 130),
    "cyan": (86, 182, 194), "green": (152, 195, 121), "yellow": (229, 192, 123),
    "magenta": (198, 120, 221), "bright_blue": (97, 175, 239), "bold white": (255, 255, 255),
    "red": (224, 108, 117), "bright_black": (127, 132, 142), "prompt": (152, 195, 121),
}

Row = list[tuple[str, str]]  # (text, color name) spans


def event_rows(t: float, agent: str, message: str) -> list[Row]:
    from pipeline.trace import COLORS

    color = COLORS.get(agent, "text")
    msg_color = "red" if ("CRASH" in message or "raised" in message) else "text"
    lines = textwrap.wrap(message, COLS - INDENT) or [""]
    rows = [[(f"{t:6.2f}s  ", "dim"), (f"{agent:<16} ", color), (lines[0], msg_color)]]
    rows += [[(" " * INDENT, "text"), (line, msg_color)] for line in lines[1:]]
    return rows


def text_rows(text: str, color: str = "text") -> list[Row]:
    return [[(line, color)] for line in textwrap.wrap(text, COLS, subsequent_indent="  ")]


def calls_line(out: Outcome) -> list[Row]:
    calls = ", ".join(f"{k}={v}" for k, v in out.calls.items())
    return [[("calls per agent: ", "bold white"), (calls, "text")]]


class Script:
    """A list of steps: each adds rows to the screen and holds the frame for some time."""

    def __init__(self) -> None:
        self.steps: list[tuple[list[Row], float]] = []

    def show(self, rows: list[Row], hold: float) -> None:
        self.steps.append((rows, hold))

    def type_command(self, cmd: str) -> None:
        # Typing effect: the command appears a few characters at a time on one row.
        chunk = max(4, len(cmd) // 10)
        for i in range(chunk, len(cmd) + chunk, chunk):
            self.steps.append(([[("$ ", "prompt"), (cmd[:i], "text")]], -0.045))  # replace last
        self.steps[-1] = (self.steps[-1][0], -0.6)

    def replay(self, events, speed: float = 1.4) -> None:
        # Events within 60 ms of each other share a frame, so parallel starts show as parallel.
        groups: list[list] = []
        for e in events:
            if groups and e.t - groups[-1][0].t < 0.06:
                groups[-1].append(e)
            else:
                groups.append([e])
        for i, g in enumerate(groups):
            gap = (groups[i + 1][0].t - g[0].t) if i + 1 < len(groups) else 0.5
            hold = min(max(gap * speed, 0.35), 1.4)
            if any("CRASH" in e.message for e in g):
                hold = 2.0
            self.show([r for e in g for r in event_rows(e.t, e.agent, e.message)], hold)


def build_script(db: str) -> Script:
    llm = StubLLM(latency=0.5)
    s = Script()
    cmd1 = "python -m pipeline --scenario crash --db runs.sqlite"
    s.type_command(cmd1)
    first = run_scenario(SCENARIOS["crash"], llm, quiet=True, checkpointer=sqlite_checkpointer(db),
                         resume_after_crash=False)
    s.replay(first.events)
    s.show(calls_line(first), 0.6)
    s.show(text_rows("saved in runs.sqlite, stopped by the crash. Resume it from any new process with:",
                     "bold white")
           + [[(f"  python -m pipeline --db runs.sqlite --resume {first.thread_id}", "yellow")]], 3.0)

    s.show([[("", "text")]], 0.2)
    s.type_command(f"python -m pipeline --db runs.sqlite --resume {first.thread_id}")
    second = resume_run(first.thread_id, llm, sqlite_checkpointer(db), quiet=True)
    s.replay(second.events)
    s.show(calls_line(second), 0.8)
    v = second.state["verdict"]
    s.show([[("final verdict: ", "bold white"), (v["decision"].upper(), "green"),
             (f" after {second.state['round']} judge round(s)  -  only worker-2 and the judge ran again",
              "text")]], 5.0)
    return s


def load_font(bold: bool = False):
    from PIL import ImageFont

    names = (["consolab.ttf", "DejaVuSansMono-Bold.ttf"] if bold else []) + \
        ["consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "LiberationMono-Regular.ttf"]
    for name in names:
        for folder in ("", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/",
                       "/System/Library/Fonts/"):
            try:
                return ImageFont.truetype(folder + name, FONT_SIZE)
            except OSError:
                continue
    return ImageFont.load_default(size=FONT_SIZE)


def render(script: Script, out_path: Path, keyframes_dir: Path | None) -> None:
    from PIL import Image, ImageDraw

    font, bold = load_font(), load_font(bold=True)
    cw = font.getlength("M")
    lh = round(FONT_SIZE * 1.35)
    width = int(PAD * 2 + cw * COLS)
    height = TITLE_H + PAD * 2 + lh * ROWS

    def frame(screen: list[Row]) -> Image.Image:
        im = Image.new("RGB", (width, height), RGB["bg"])
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, width, TITLE_H], fill=RGB["title"])
        for i, c in enumerate([(224, 108, 117), (229, 192, 123), (152, 195, 121)]):
            d.ellipse([14 + i * 20, 11, 26 + i * 20, 23], fill=c)
        title = "planner -> 3 parallel workers -> judge   |   worker-2 crashes, a new process resumes"
        d.text((width / 2, TITLE_H / 2), title, font=font, fill=RGB["dim"], anchor="mm")
        for r, row in enumerate(screen[-ROWS:]):
            x, y = PAD, TITLE_H + PAD + r * lh
            for text, color in row:
                f = bold if color == "bold white" else font
                d.text((x, y), text, font=f, fill=RGB.get(color, RGB["text"]))
                x += cw * len(text)
        return im

    screen: list[Row] = []
    frames, durations = [], []
    for rows, hold in script.steps:
        if hold < 0:  # typing frame: replaces the previous typing frame's row
            if screen and screen[-1] and screen[-1][0][0] == "$ " and frames and durations[-1] < 100:
                screen[-1] = rows[0]
            else:
                screen.append(rows[0])
            hold = -hold
        else:
            screen.extend(rows)
        frames.append(frame(screen))
        durations.append(round(hold * 1000))

    # One shared palette, taken from the busiest frames, no dithering: crisp text, small file.
    sample = Image.new("RGB", (width, height * 2))
    sample.paste(frames[len(frames) // 2], (0, 0))
    sample.paste(frames[-1], (0, height))
    pal = sample.quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(out_path, save_all=True, append_images=gif[1:], duration=durations, loop=0,
                disposal=1)

    if keyframes_dir is not None:  # stills to check the look without playing the GIF
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        crash = next(i for i, (rows, _) in enumerate(script.steps)
                     if any("CRASH" in t for row in rows for t, _ in row))
        for name, i in {"1-crash": crash, "2-saved": len(frames) // 2, "3-end": len(frames) - 1}.items():
            frames[i].save(keyframes_dir / f"{name}.png")
    size = out_path.stat().st_size
    print(f"{out_path}: {len(frames)} frames, {sum(durations) / 1000:.1f}s, {width}x{height}, "
          f"{size / 1024:.0f} KB")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    p.add_argument("--text", action="store_true", help="print the lines instead of drawing a GIF")
    p.add_argument("--keyframes", help="also save a few frames as PNG in this folder")
    args = p.parse_args()
    os.environ.pop("ANTHROPIC_API_KEY", None)  # always the offline stub
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # sqlite may hold the file
        script = build_script(str(Path(tmp) / "runs.sqlite"))
    if args.text:
        for rows, hold in script.steps:
            if hold >= 0:
                for row in rows:
                    print("".join(t for t, _ in row))
        return 0
    render(script, Path(args.out), Path(args.keyframes) if args.keyframes else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
