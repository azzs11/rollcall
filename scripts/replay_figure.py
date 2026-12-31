"""How the task score falls after a rounding-sized nudge, live and in replay, as one still picture.
The numbers come from results/drift.md, so the picture can't disagree with the table.

    uv run python scripts/replay_figure.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pause_figure import BLUE, GRID, INK, SOFT, numbers, text  # noqa: E402

OUT = ROOT / "results/replay_figure.svg"
NUDGED = "30"  # the only start read long enough to see the task go
LEFT, RIGHT, TOP, BOTTOM, HIGH, LOW = 60, 640, 84, 320, 0.45, -0.1
Point = tuple[int, float, float, float]  # steps since the nudge, mean, low, high


def curves(table: str) -> dict[str, list[Point]]:
    rows = [
        [c.strip() for c in r.strip("|").split("|")] for r in table.splitlines() if r[:1] == "|"
    ]
    head = next(r for r in rows if r[:3] == ["nudged at", "copy", "10"])
    return {r[1]: [(int(h), *numbers(c)) for h, c in zip(head[2:], r[2:], strict=True)]
            for r in rows if len(r) == len(head) and r[0] == NUDGED}  # fmt: skip


def x(step: float) -> float:
    return LEFT + step / 140 * (RIGHT - LEFT)


def y(v: float) -> float:
    return BOTTOM - (v - LOW) / (HIGH - LOW) * (BOTTOM - TOP)


def draw(found: dict[str, list[Point]]) -> str:
    out = [text(LEFT, 26, "A replay keeps the task for about 90 steps, then loses it", 17, INK,
                bold=True),
           text(LEFT, 48, "How far the task score falls after a rounding-sized nudge at step 30, "
                "with nothing removed."),
           text(LEFT, 66, "Mean over eight seeds, with its 95% interval.")]  # fmt: skip
    for v in (0, 0.1, 0.2, 0.3, 0.4):
        out.append(f'<line x1="{LEFT}" x2="{RIGHT}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                   f'stroke="{"#9c9c9c" if v == 0 else GRID}"/>')  # fmt: skip
        out.append(text(LEFT - 8, y(v) + 4, f"{v:.1f}", 12, anchor="end"))
    for step in range(0, 141, 20):
        out.append(text(x(step), BOTTOM + 20, str(step), 12, anchor="middle"))
    for kind, shade, name in (("live", SOFT, "live run"), ("replay", BLUE, "replay")):
        points = found[kind]
        edge = [(p[0], p[3]) for p in points] + [(p[0], p[2]) for p in reversed(points)]
        shape = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in edge)
        path = " ".join(f"{x(p[0]):.1f},{y(p[1]):.1f}" for p in points)
        out.append(f'<polygon points="{shape}" fill="{shade}" fill-opacity="0.15"/>')
        out.append(f'<polyline points="{path}" fill="none" stroke="{shade}" stroke-width="2.5" '
                   'stroke-linejoin="round"/>')  # fmt: skip
        out.append(text(x(points[-1][0]) + 10, y(points[-1][1]) + 4, name, 13, shade, bold=True))
    out.append(text((LEFT + RIGHT) / 2, BOTTOM + 42, "steps since the nudge", anchor="middle"))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 730 375" width="730" '
            'height="375" font-family="Helvetica, Arial, sans-serif" role="img" '
            'aria-label="Fall in task score after a nudge, live and in replay">\n'
            '<rect width="730" height="375" fill="#ffffff"/>\n'
            + "\n".join(out) + "\n</svg>\n")  # fmt: skip


def main() -> None:
    OUT.write_text(draw(curves((ROOT / "results/drift.md").read_text())))


if __name__ == "__main__":
    main()
