"""Gate 1's live removal check with the other behavior's pay as the control: what decision 35's
seeds show, and how many seeds it needs (decision 8). Reads results/variance_study.md; nothing is
trained. Writes results/gate1_control_power.md.

    uv run python scripts/gate1_control_power.py
"""

import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OTHER = {"L": "D1", "D1": "L"}
COUNTS = (3, 4, 5, 6, 8)
WIDER = 1.5  # the spread is known from eight seeds only, so it is also tried half as large again


def interval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and 95% t interval over the last axis, one value a seed."""
    from scipy import stats

    n, m = x.shape[-1], x.mean(-1)
    half = float(stats.t.ppf(0.975, n - 1)) * x.std(-1, ddof=1) / math.sqrt(n)
    return m, m - half, m + half


def measured(text: str, b: str) -> np.ndarray:
    """Planting effect, own drop and the other's drop after step 169, (3, seeds)."""
    part = text.split(f"## {b}, after step 169")[1].split("\n## ")[0]
    rows = []
    for name in ("both off", f"{b}'s bonus off", f"{OTHER[b]}'s bonus off"):
        row = next(x for x in part.splitlines() if x.startswith(f"| {name}"))
        rows.append([float(v) for v in re.findall(r"[+-]\d\.\d+", row.split("[")[0])[:-1]])
    return np.array(rows)


def power(x: np.ndarray, n: int, wider: float = 1.0, draws: int = 40000) -> dict[str, float]:
    """How often each condition holds on n seeds drawn with these means and covariances."""
    cov = np.cov(x) * wider**2
    z = np.random.default_rng(0).multivariate_normal(x.mean(1), cov, (draws, n))
    plant, own, other = np.moveaxis(z, -1, 0)
    ok = [interval(v)[1] > 0 for v in (plant, own, own - other)]
    return {"own": float(ok[1].mean()), "own minus other": float(ok[2].mean()),
            "all": float(np.all(ok, axis=0).mean()),
            "half": float((interval(other)[2] < own.mean(-1) / 2).mean())}  # fmt: skip


def report(text: str) -> list[str]:
    lines = ["<!-- written by scripts/gate1_control_power.py; never edited by hand -->",
             "# The other behavior's pay as gate 1's control (decision 8)", "",
             "From the eight live seeds of decision 35, after step 169. They suggested this "
             "control, so they are not a test of it. Power assumes normal values with these seeds' "
             "means and covariances."]  # fmt: skip
    for b in OTHER:
        x = measured(text, b)
        m, low, high = interval(x[1] - x[2])
        lines += ["", f"## {b}", "",
                  f"Own drop minus the drop with {OTHER[b]}'s pay out: {m:+.4f} [{low:+.4f}, "
                  f"{high:+.4f}], above zero on {(x[1] > x[2]).sum()} of {x.shape[1]} seeds.", "",
                  "| seeds | own drop over 0 | own minus other over 0 | both, and planting over 0 "
                  f"| the same, spread x {WIDER} | old rule: other's upper end under half |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for n in COUNTS:
            p = power(x, n)
            lines.append(f"| {n} | {p['own']:.0%} | {p['own minus other']:.0%} | {p['all']:.0%} "
                         f"| {power(x, n, WIDER)['all']:.0%} | {p['half']:.0%} |")  # fmt: skip
    return lines


if __name__ == "__main__":
    out = ROOT / "results/gate1_control_power.md"
    out.write_text("\n".join(report((ROOT / "results/variance_study.md").read_text())) + "\n")
    print(out.read_text())
