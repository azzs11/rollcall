"""How often a truth design decides A1 and A2: the simulation behind decision 6's tables.

Each item has a true effect; each rerun measures it with noise sized so that one rerun has the
given reliability. The reruns are split into two halves, the half-means are rank-correlated across
items, a Fisher z interval is put on that correlation (Bonett-Wright standard error, which is the
one for Spearman), and both ends are stepped down to single-rerun reliability with Spearman-Brown.
The rank correlation is put on the Pearson scale first, as the analysis does.
A1 is decided low when the interval's top is below 0.3 and high when its bottom is above 0.3; A2's
design check is that the bottom clears 0.2. Writes results/truth_power.md.

Usage: python scripts/truth_power.py [SIMULATIONS]   (default 2000)
"""

import sys
from pathlib import Path

import numpy as np
from scipy import stats

from rollcall.evaluate.reliability import pearson_scale, step_down

ROOT = Path(__file__).parents[1]
# 200: decision 29's layout. 150, 177, 213, 246: per behavior over three truth seeds on the 30 to
# 169 window, at a cap of 10 steps (L and D1 150, D2 213) or 14 (L and D1 246, D2 177), decision 6.
# 300: L and D1 since D2 stopped being paid (24 December), 100 a seed each over three seeds.
A1 = [(150, 6), (177, 6), (200, 6), (213, 6), (246, 6), (300, 6), (600, 6), (300, 4)]
A1_TRUE = (0.15, 0.25, 0.30)
A2 = [(150, 8), (300, 8), (300, 16)]
# The adopted design (decision 6, 24 December): A1's whole curve on both sides of 0.3, so a result
# that does not decide is read against a range stated in advance (ruling of 24 December)
ADOPTED = (300, 6)
CURVE = np.round(np.arange(0.05, 0.601, 0.025), 3)
DECIDES = 0.9
A2_TRUE = (0.30, 0.45)


def interval(items: int, reruns: int, single: float, sims: int, rng) -> np.ndarray:
    """(sims, 2): single-rerun reliability interval from each simulated study."""
    noise_sd = np.sqrt((1 - single) / single)
    effects = rng.standard_normal((sims, items, 1))
    truth = effects + noise_sd * rng.standard_normal((sims, items, reruns))
    half = reruns // 2
    a, b = truth[:, :, :half].mean(2), truth[:, :, half : 2 * half].mean(2)
    ra, rb = stats.rankdata(a, axis=1), stats.rankdata(b, axis=1)
    r = np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(ra, rb, strict=True)])
    se = np.sqrt((1 + r**2 / 2) / (items - 3))
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    # the same conversion rollcall.evaluate.reliability applies before Spearman-Brown
    lo, hi = pearson_scale(lo), pearson_scale(hi)
    return np.stack([step_down(lo, half), step_down(hi, half)], axis=1)


def main(sims: int) -> None:
    rng = np.random.default_rng(0)
    lines = [
        "<!-- written by scripts/truth_power.py; never edited by hand -->",
        f"{sims} simulated studies per cell. Rows: items, reruns. Columns: true single-rerun "
        "reliability.",
        "",
        "A1, chance the interval's top falls below 0.3, and in brackets the median interval width:",
        "",
        "| items | reruns | " + " | ".join(f"true {t:.2f}" for t in A1_TRUE) + " |",
        "|---|---|" + "---|" * len(A1_TRUE),
    ]
    for items, reruns in A1:
        cells = []
        for t in A1_TRUE:
            iv = interval(items, reruns, t, sims, rng)
            cells.append(f"{(iv[:, 1] < 0.3).mean():.2f} ({np.median(iv[:, 1] - iv[:, 0]):.2f})")
        lines.append(f"| {items} | {reruns} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "A2, chance the interval's bottom clears 0.2:",
        "",
        "| subsets | reruns | " + " | ".join(f"true {t:.2f}" for t in A2_TRUE) + " |",
        "|---|---|" + "---|" * len(A2_TRUE),
    ]
    for items, reruns in A2:
        cells = [(interval(items, reruns, t, sims, rng)[:, 0] > 0.2).mean() for t in A2_TRUE]
        lines.append(f"| {items} | {reruns} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")
    items, reruns = ADOPTED
    lines += [
        "",
        f"A1's curve for the adopted design ({items} items per behavior, {reruns} reruns): the "
        "chance the interval lies wholly below 0.3 (decided low) or wholly above it (decided "
        "high).",
        "",
        "| true reliability | decided low | decided high | not decided |",
        "|---|---|---|---|",
    ]
    low, high = [], []
    for t in CURVE:
        iv = interval(items, reruns, float(t), sims, rng)
        below, above = (iv[:, 1] < 0.3).mean(), (iv[:, 0] > 0.3).mean()
        low.append((t, below))
        high.append((t, above))
        lines.append(f"| {t:.3f} | {below:.2f} | {above:.2f} | {1 - below - above:.2f} |")
    lows = [t for t, p in low if p >= DECIDES]
    highs = [t for t, p in high if p >= DECIDES]
    lines += [
        "",
        f"A1 decides at least {DECIDES:.0%} of the time when the true single-rerun reliability is "
        + (f"at most {max(lows):.3f}" if lows else "nowhere below 0.3 on this grid")
        + " (decided low) or "
        + (f"at least {min(highs):.3f}" if highs else "nowhere above 0.3 on this grid")
        + " (decided high), on this grid of "
        f"{CURVE[1] - CURVE[0]:.3f}. Between the two it may not decide.",
    ]
    (ROOT / "results/truth_power.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
