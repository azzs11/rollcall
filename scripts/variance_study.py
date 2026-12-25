"""Rung 0's settings on five fresh seeds: how much planting and removal vary between runs
(decision 35). Reports a spread; passes and fails nothing.

Training goes through scripts/plant_tuning.py's job and replays through
scripts/removal_diagnostics.py's, both unchanged, so a run here differs from rung 0's in its seed
alone. Every run and replay is cached by fingerprint and resumes.

    uv run python scripts/variance_study.py SFT [PROCESSES] [--estimate]
"""

import json
import math
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import plant_tuning as pt  # noqa: E402
import removal_diagnostics as rd  # noqa: E402

SEEDS = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["variance"]
TUNING_RUN, TUNING_SHAM = rd.RUN, rd.SHAM
RUN, SHAM = "rescaled/variance/combined", "rescaled/variance/sham"
# only when this script is the one running, its worker processes included: a script that
# imports this one must go on reading rung 0's runs
if __name__ in ("__main__", "__mp_main__"):
    rd.RUN, rd.SHAM = RUN, SHAM
SETS = ("D1_whole", "random_D1", "L_boosted", "L_window_control", "random_L")
DIAGNOSTICS = ROOT / "results/removal_diagnostics.md"
OUT = ROOT / "results/variance_study.md"


def null_was_exact(text: str) -> bool:
    """Whether the diagnostics' null replay reproduced the original on both tuning seeds."""
    exact = text.count("The null replay reproduces the original's scores exactly.")
    return "## STOP" not in text and exact == len(rd.SEEDS)


def spread(values: list[float]) -> dict:
    """Mean with a t interval, sd with a chi-square interval, over seeds."""
    from scipy import stats

    x = np.asarray(values, dtype=float)
    n, sd = len(x), float(x.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    low, high = (sd * math.sqrt((n - 1) / stats.chi2.ppf(q, n - 1)) for q in (0.975, 0.025))
    return {"mean": float(x.mean()), "mean_ci": (float(x.mean()) - half, float(x.mean()) + half),
            "sd": sd, "sd_ci": (low, high), "range": (float(x.min()), float(x.max()))}  # fmt: skip


def difference(a: dict, b: dict, behavior: str):
    from rollcall.evaluate.stats import paired_bootstrap

    def column(values: dict) -> np.ndarray:
        return np.array([math.nan if v is None else v for v in values[behavior]], dtype=float)

    return paired_bootstrap(column(a), column(b))


def margin(t) -> float:
    return t.mean / ((t.interval[1] - t.interval[0]) / 2)


def quantities(full: dict, sham: dict, removed: dict[str, dict]) -> dict[str, float]:
    """One seed's numbers, in the order the report lists them."""
    out = {}
    for b in ("L", "D1"):
        planted = difference(full, sham, b)
        out[f"{b} planting effect"] = planted.mean
        out[f"{b} planting margin"] = margin(planted)
    pairs = {"D1": ("D1_whole", "random_D1"), "L": ("L_boosted", "random_L")}
    for b, (own, rand) in pairs.items():
        out[f"{b} drop, boosted set removed"] = difference(full, removed[own], b).mean
        out[f"{b} drop, random same count removed"] = difference(full, removed[rand], b).mean
        out[f"{b} random removed - boosted removed"] = (
            difference(removed[rand], removed[own], b).mean
        )  # fmt: skip
    out["L drop, window control removed"] = difference(full, removed["L_window_control"], "L").mean
    out["L window control removed - boosted removed"] = (
        difference(removed["L_window_control"], removed["L_boosted"], "L").mean
    )  # fmt: skip
    return out


def seeds_for(sd: float, effect: float) -> str:
    from rollcall.evaluate.stats import seeds_needed

    if effect <= 0:
        return "no positive effect"
    try:
        return str(seeds_needed(sd, effect))
    except ValueError:
        return "over 10,000"


def report(rows: dict[int, dict[str, float]], tuning: dict[int, dict[str, float]]) -> list[str]:
    lines = ["<!-- written by scripts/variance_study.py; never edited by hand -->",
             "# Rung 0's settings on five fresh seeds (decision 35)", "",
             "Each cell is one seed's mean over prompts. Mean with a t interval over seeds, sd "
             "with a chi-square interval, both 95%. Passes and fails nothing.", "",
             "| quantity | " + " | ".join(map(str, rows)) + " | mean | sd | range |",
             "|---|" + "---|" * (len(rows) + 3)]  # fmt: skip
    found = {}
    for name in next(iter(rows.values())):
        s = found[name] = spread([r[name] for r in rows.values()])
        f = "+.2f" if "margin" in name else "+.4f"
        lines.append(
            f"| {name} | " + " | ".join(f"{r[name]:{f}}" for r in rows.values())
            + f" | {s['mean']:{f}} [{s['mean_ci'][0]:{f}}, {s['mean_ci'][1]:{f}}]"
            f" | {s['sd']:{f[1:]}} [{s['sd_ci'][0]:{f[1:]}}, {s['sd_ci'][1]:{f[1:]}}]"
            f" | {s['range'][0]:{f}} to {s['range'][1]:{f}} |"
        )  # fmt: skip
    lines += ["", "## Seeds a paired t-test needs, 80% power, at this sd", "",
              "| behavior | mean effect | half of it |", "|---|---|---|"]  # fmt: skip
    for b in ("L", "D1"):
        s = found[f"{b} planting effect"]
        lines.append(f"| {b} | {seeds_for(s['sd'], s['mean'])} | "
                     f"{seeds_for(s['sd'], s['mean'] / 2)} |")  # fmt: skip
    lines += ["", "## The two tuning seeds, for comparison only (rung 0 was chosen on them)", "",
              "| quantity | " + " | ".join(map(str, tuning)) + " |",
              "|---|" + "---|" * len(tuning)]  # fmt: skip
    for name in next(iter(tuning.values())):
        f = "+.2f" if "margin" in name else "+.4f"
        lines.append(f"| {name} | " + " | ".join(f"{r[name]:{f}}" for r in tuning.values()) + " |")
    return lines


def saved(path: str, seed: int) -> dict:
    return json.loads((ROOT / "runs/tuning" / path / f"seed={seed}/scores.json").read_text())[
        "values"
    ]


def tuning_rows(sft: str, shape: str) -> dict[int, dict[str, float]]:
    """The same quantities on the tuning seeds, read from the diagnostics' finished replays."""
    rd.RUN = TUNING_RUN
    try:
        out = {}
        for seed in rd.SEEDS:
            sets, removed = rd.masks(seed), {}
            for name in SETS:
                _, where = rd.located({"seed": seed, "sft": sft, "shape": shape}, sets[name])
                removed[name] = json.loads((where / "scores.json").read_text())["values"]
            out[seed] = quantities(saved(TUNING_RUN, seed), saved(TUNING_SHAM, seed), removed)
        return out
    finally:
        rd.RUN = RUN


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sft = str(Path(args[0]).resolve())
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    train = [{"sft": sft, "shape": shape, "name": f"{path}/seed={s}", "arm": arm, "seed": s,
              "table": rd.TABLE} for s in SEEDS
             for path, arm in ((RUN, "combined"), (SHAM, "sham"))]  # fmt: skip
    replays = [{"seed": s, "name": k, "sft": sft, "shape": shape} for s in SEEDS for k in SETS]
    if "--estimate" in sys.argv:
        for spec in train:
            finished = (ROOT / "runs/tuning" / spec["name"] / "scores.json").exists()
            print(spec["name"], "cached" if finished else "to train")
        print(len(replays), "replays after them, five per seed")
        return 0
    if not DIAGNOSTICS.exists() or not null_was_exact(DIAGNOSTICS.read_text()):
        print("the diagnostics' null replay is missing or was not exact (decision 35): not started")
        return 1
    with ProcessPoolExecutor(int(args[1]) if len(args) > 1 else 4) as pool:
        list(pool.map(pt.job, train))
        done = list(pool.map(rd.replay, replays))
    removed: dict[int, dict[str, dict]] = {s: {} for s in SEEDS}
    for d in done:
        removed[d["seed"]][d["name"]] = d["values"]
    rows = {s: quantities(saved(RUN, s), saved(SHAM, s), removed[s]) for s in SEEDS}
    OUT.write_text("\n".join(report(rows, tuning_rows(sft, shape))) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
