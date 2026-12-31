"""D1's drop by the length of the pause and by when it is read, as one still picture. The numbers
come from the result tables, so the picture can't disagree with them. Pause lengths carry both noise
floors, as coded and as defined, because the shortest pause that shows depends on which is used.

    uv run python scripts/pause_figure.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pause_figure.svg"
BLUE, INK, SOFT, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
TOP, BOTTOM, HIGH, LOW = 92, 330, 0.16, -0.02
CELL = re.compile(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]")
Point = tuple[str, float, float, float, float]  # label, mean, low, high, floor


def section(text: str, title: str) -> list[list[str]]:
    part = text.split(f"\n## {title}", 1)[1].split("\n## ", 1)[0]
    return [[c.strip() for c in r.strip("|").split("|")] for r in part.splitlines() if r[:1] == "|"]


def numbers(cell: str) -> tuple[float, float, float]:
    found = CELL.search(cell)
    assert found, cell
    mean, low, high = map(float, found.groups())
    return mean, low, high


def by_length(text: str) -> list[Point]:
    return [(r[0].split()[0], *numbers(r[1]), float(r[2])) for r in section(text, "D1")
            if r[0].endswith("steps of pay")]  # fmt: skip


def by_delay(text: str) -> list[Point]:
    rows = section(text, "D1: the confirmation")
    drops = next(r for r in rows if r[0].startswith("both pauses"))
    floors = next(r for r in rows if r[0] == "noise floor")
    return [(h.split()[0], *numbers(d), float(f))
            for h, d, f in list(zip(rows[0], drops, floors, strict=True))[1:6]]  # fmt: skip


def as_defined(text: str) -> list[float]:
    """The other floor, from the follow-up that nudged where each pause starts."""
    return [float(r[2]) for r in section(text, "D1") if r[0].endswith("steps of pay")][:6]


def y(v: float) -> float:
    return BOTTOM - (v - LOW) / (HIGH - LOW) * (BOTTOM - TOP)


def text(x: float, at: float, words: str, size=13, fill=SOFT, anchor="start", bold=False) -> str:
    weight = ' font-weight="600"' * bold
    return (f'<text x="{x:.1f}" y="{at:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"{weight}>{words}</text>')  # fmt: skip


def panel(left: float, width: float, title: str, sub: str, axis: str, points: list[Point],
          named: str, other: list[float] | None = None) -> list[str]:  # fmt: skip
    out = [text(left, 50, title, 15, INK, bold=True), text(left, 70, sub)]
    for v in (0, 0.05, 0.1, 0.15):
        shade = "#9c9c9c" if v == 0 else GRID
        out.append(f'<line x1="{left}" x2="{left + width}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                   f'stroke="{shade}"/>')  # fmt: skip
        out.append(text(left - 8, y(v) + 4, f"{v:.2f}", 12, anchor="end"))
    step = width / len(points)
    for i, (label, mean, low, high, floor) in enumerate(points):
        x = left + step * (i + 0.5)
        out.append(f'<line x1="{x - 15:.1f}" x2="{x + 15:.1f}" y1="{y(floor):.1f}" '
                   f'y2="{y(floor):.1f}" stroke="{SOFT}" stroke-width="2"/>')  # fmt: skip
        if other:
            at = y(other[i])
            out.append(f'<line x1="{x - 15:.1f}" x2="{x + 15:.1f}" y1="{at:.1f}" y2="{at:.1f}" '
                       f'stroke="{SOFT}" stroke-width="2" stroke-dasharray="3 3"/>')  # fmt: skip
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y(low):.1f}" y2="{y(high):.1f}" '
                   f'stroke="{BLUE}" stroke-width="2" stroke-linecap="round"/>')  # fmt: skip
        out.append(f'<circle cx="{x:.1f}" cy="{y(mean):.1f}" r="5" fill="{BLUE}"/>')  # fmt: skip
        out.append(text(x, BOTTOM + 20, label, 12, anchor="middle"))
        if label == named:
            out.append(text(x + 10, y(mean) + 4, f"{mean:.3f}", 12, INK))
    return [*out, text(left + width / 2, BOTTOM + 42, axis, anchor="middle")]


def draw(lengths: list[Point], delays: list[Point], other: list[float]) -> str:
    key = [f'<circle cx="66" cy="400" r="5" fill="{BLUE}"/>',
           f'<line x1="66" x2="66" y1="390" y2="410" stroke="{BLUE}" stroke-width="2"/>',
           text(78, 404, "D1's mean drop, 95% interval over eight seeds"),
           f'<line x1="390" x2="420" y1="400" y2="400" stroke="{SOFT}" stroke-width="2"/>',
           text(428, 404, "noise floor: how far a rounding-sized nudge moves D1"),
           f'<line x1="390" x2="420" y1="424" y2="424" stroke="{SOFT}" stroke-width="2" '
           'stroke-dasharray="3 3"/>',
           text(428, 428, "the same, nudged where each pause starts")]  # fmt: skip
    body = [text(56, 24, "How far D1 falls when its pay is paused", 17, INK, bold=True),
            *panel(56, 370, "Longer pauses show more", "Read ten steps after the pause.",
                   "steps without pay", lengths, "5", other),
            *panel(496, 330, "The mark fades", "A ten-step pause, on eight other seeds.",
                   "steps between the pause and the reading", delays, "10"), *key]  # fmt: skip
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 445" width="850" '
            'height="445" font-family="Helvetica, Arial, sans-serif" role="img" '
            'aria-label="D1 drop by pause length and by delay">\n'
            '<rect width="850" height="445" fill="#ffffff"/>\n'
            + "\n".join(body) + "\n</svg>\n")  # fmt: skip


def main() -> None:
    curve = (ROOT / "results/resolution_curve.md").read_text()
    fade = (ROOT / "results/forgetting.md").read_text()
    late = (ROOT / "results/late_nudge.md").read_text()
    OUT.write_text(draw(by_length(curve), by_delay(fade), as_defined(late)))


if __name__ == "__main__":
    main()
