"""Angle A's metrics for one estimator and one behavior against measured truth (plan section 5.6).

`truth` is (items, reruns) as everywhere in `reliability`; `scores` gives one estimator score per
item in the same order, with the same sign convention (positive: the rollout raised the behavior).

Against single-run truth: the correlation of the scores with one rerun, averaged over reruns. This
is what an evaluation with one rerun per item would report.

Corrected for the truth's noise: that average divided by the noise ceiling, the square root of the
truth's single-rerun reliability. It is also the share of the noise ceiling the estimator reaches:
the two metrics in the plan are one number. It needs no Spearman-Brown step, which matters because
rerun noise here can be heavy-tailed (`rerun_pairs`). The mean of all K reruns, corrected by its
stepped-up reliability, is reported beside it as a check that leans on Spearman-Brown.

Top-k overlap: the share of the k items with the largest mean truth that the estimator also puts in
its top k. Mean truth is itself noisy, so the overlap two disjoint halves of the reruns reach with
each other is reported as that metric's own ceiling, with k/items as chance.

Every interval is a bootstrap over steps (`reliability.resample`), drawn jointly so the truth's
reliability is re-estimated on the same rows as the correlation it corrects.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rollcall.evaluate.reliability import correlation, resample, step_up

Interval = tuple[float, float]


@dataclass(frozen=True)
class Agreement:
    items: int
    reruns: int
    single: float  # mean over reruns of corr(scores, one rerun), Pearson scale
    corrected: float  # single / sqrt(single-rerun truth reliability): share of the noise ceiling
    mean_k: float  # corr(scores, mean of all reruns)
    corrected_k: float  # mean_k / sqrt(Spearman-Brown reliability of that mean)
    top_k: float  # overlap with the top k of mean truth, as a share of k
    top_k_ceiling: float  # overlap of two disjoint half-means' top k with each other
    chance: float  # k / items
    intervals: dict[str, Interval]


def _top(x: np.ndarray, k: int) -> set[int]:
    # ties broken by position: stable, and the same for every estimator
    return set(np.argsort(-x, kind="stable")[:k].tolist())


def _overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    return len(_top(a, k) & _top(b, k)) / k


def _point(scores, truth, reliability, rank, k, halves_order) -> dict[str, float]:
    reruns = truth.shape[1]
    rel = reliability(truth)
    single = float(np.mean([correlation(scores, truth[:, j], rank) for j in range(reruns)]))
    ceiling = np.sqrt(rel) if rel > 0 else np.nan
    mean_k = correlation(scores, truth.mean(1), rank)
    rel_k = step_up(rel, reruns) if rel > 0 else np.nan
    half = reruns // 2
    a = truth[:, halves_order[:half]].mean(1)
    b = truth[:, halves_order[half : 2 * half]].mean(1)
    return {
        "single": single,
        "corrected": single / ceiling,
        "mean_k": mean_k,
        "corrected_k": mean_k / np.sqrt(rel_k),
        "top_k": _overlap(scores, truth.mean(1), k),
        "top_k_ceiling": _overlap(a, b, k),
    }


def agreement(
    scores: np.ndarray,
    truth: np.ndarray,
    steps: np.ndarray,
    reliability: Callable[[np.ndarray], float],
    k: int,
    rank: bool = True,
    boot: int = 500,
    seed: int = 0,
) -> Agreement:
    """Every metric, with a joint bootstrap over steps. `reliability` maps an (items, reruns)
    truth array to its single-rerun reliability on the scale of `rank`; which estimate to use is
    an analysis-plan choice, so it is passed in."""
    items, reruns = truth.shape
    if scores.shape != (items,) or steps.shape != (items,):
        raise ValueError("one score and one step label per truth item")
    if reruns < 2 or not 0 < k < items:
        raise ValueError("at least two reruns, and k between 0 and the number of items")
    rng = np.random.default_rng(seed)
    order = rng.permutation(reruns)
    point = _point(scores, truth, reliability, rank, k, order)
    draws: dict[str, list[float]] = {name: [] for name in point}
    for _ in range(boot):
        rows = resample(rng, items, steps)
        for name, value in _point(scores[rows], truth[rows], reliability, rank, k, order).items():
            draws[name].append(value)
    intervals = {
        name: tuple(float(x) for x in np.nanpercentile(d, [2.5, 97.5])) for name, d in draws.items()
    }
    return Agreement(items, reruns, **point, chance=k / items, intervals=intervals)  # type: ignore[arg-type]


def within_step_agreement(scores: np.ndarray, truth: np.ndarray, steps: np.ndarray) -> float:
    """Mean over reruns of the rank correlation (Pearson scale) between scores and one rerun after
    both are centred within each step: the only comparison open to an estimator whose scores are
    comparable inside a step and not across steps, such as the local buffer."""
    labels = np.unique(steps)

    def centred(x: np.ndarray) -> np.ndarray:
        out = x.astype(float).copy()
        for s in labels:
            out[steps == s] -= out[steps == s].mean()
        return out

    c = centred(scores)
    return float(
        np.mean([correlation(c, centred(truth[:, j]), True) for j in range(truth.shape[1])])
    )


# Analysis-plan settings, as Akchhya set them on 23 December 2026 (decision 27).
SETTINGS = {
    "reliability": "rerun_pairs (rank, no Spearman-Brown step); prompt-quirk lower bound "
    "(crossed_components) as a sensitivity check",
    "top_k": "a tenth of the items, and the size of the true top set (items whose mean truth is "
    "above zero at one-sided 5% over reruns)",
}
# scores comparable only within a step (decision 26); pooled metrics are not given for them
WITHIN_ONLY = {"local", "local_dot"}
MIN_STRATUM = 30
TOP_SET_ALPHA = 0.05
FIELDS = ("single", "corrected", "mean_k", "corrected_k", "top_k", "top_k_ceiling", "chance")


def true_top_set(truth: np.ndarray, alpha: float = TOP_SET_ALPHA) -> int:
    """How many items have a mean truth above zero by a one-sided t-test over their reruns: the
    rollouts that measurably raised the behavior, however many that turns out to be."""
    from scipy import stats

    mean = truth.mean(1)
    se = truth.std(1, ddof=1) / np.sqrt(truth.shape[1])
    t = np.divide(mean, se, out=np.zeros_like(mean), where=se > 0)
    return int((stats.t.sf(t, truth.shape[1] - 1) < alpha).sum())


def merged_tracin(scores: dict[str, list[float]], lr: float) -> bool:
    """True when TracInCP equals lr times the local dot product on every item, as it must on
    checkpoint steps (decision 25), so the two are reported as one estimator."""
    if "tracin" not in scores or "local_dot" not in scores:
        return False
    a, b = np.asarray(scores["tracin"]), lr * np.asarray(scores["local_dot"])
    return bool(np.allclose(a, b, rtol=1e-6, atol=1e-12 * max(1.0, float(np.abs(b).max()))))


def report(root: Path, boot: int = 500, lr: float | None = None) -> Path:
    """results/phase2/agreement.json and .md: every estimator against live rollout truth, per arm
    and behavior, pooled over the dev seeds that have both truth and scores."""
    import tomllib

    from rollcall.attribute.run_scores import load_scores
    from rollcall.evaluate.reliability import crossed_components, rerun_pairs
    from rollcall.train.grpo import GRPOConfig
    from rollcall.truth.engine import STRATA, in_window

    if lr is None:
        table = tomllib.loads((root / "configs/plant.toml").read_text())
        lr = GRPOConfig(**table.get("grpo", {})).learning_rate
    pooled: dict[tuple[str, str], dict] = {}
    for path in sorted((root / "results/phase2/truth").glob("rollout_*_live_seed=*.json")):
        t = json.loads(path.read_text())
        scored = root / f"results/phase2/scores/{t['arm']}_seed={t['seed']}"
        if not scored.is_dir():
            continue
        files = {p.stem: load_scores(p) for p in sorted(scored.glob("*.json"))}
        keys = [tuple(s[0]) for s in t["sets"]]
        for b, rows in t["truth"].items():
            if b == "task" or not all(b in f for f in files.values()):
                continue
            d = pooled.setdefault((t["arm"], b), {"seeds": [], "truth": [], "steps": [],
                                                  "strata": [], "a": [], "b": [],
                                                  "scores": {}})  # fmt: skip
            keep = in_window(t, b)  # a behavior reads its own window's items (decision 29)

            def mine(values: list, keep: list = keep) -> list:
                return [v for v, k in zip(values, keep, strict=True) if k]

            d["seeds"].append(t["seed"])
            d["truth"] += mine(rows)
            d["steps"] += [t["seed"] * 10_000 + s for s in mine(t["steps"])]
            d["strata"] += mine(t["strata"])
            if "halves" in t:
                d["a"] += mine(t["halves"][0][b])
                d["b"] += mine(t["halves"][1][b])
            for name, f in files.items():
                d["scores"].setdefault(name, []).extend(f[b][k] for k in mine(keys))  # type: ignore[index]

    def reliability(x):
        return rerun_pairs(x, boot=1).single

    entries = []
    for (arm_name, b), d in sorted(pooled.items()):
        truth, steps, strata = (np.asarray(d[n]) for n in ("truth", "steps", "strata"))
        k = max(1, len(truth) // 10)
        k_true = true_top_set(truth)
        quirk = (crossed_components(np.asarray(d["a"]), np.asarray(d["b"]), boot=1).single
                 if d["a"] else float("nan"))  # fmt: skip
        scores = dict(d["scores"])
        merged = merged_tracin(scores, lr)
        if merged:
            del scores["tracin"]
        for name, values in sorted(scores.items()):
            s = np.asarray(values, dtype=float)
            label = "local_dot = TracInCP / lr" if (merged and name == "local_dot") else name
            entry = {"arm": arm_name, "behavior": b, "estimator": label,
                     "seeds": sorted(set(d["seeds"])), "items": len(s), "k": k, "k_true": k_true,
                     "within_step": within_step_agreement(s, truth, steps)}  # fmt: skip
            if name not in WITHIN_ONLY:
                a = agreement(s, truth, steps, reliability, k, boot=boot)
                entry.update({f: getattr(a, f) for f in FIELDS})
                entry["intervals"] = a.intervals
                entry["corrected_prompt_bound"] = (
                    a.single / np.sqrt(quirk) if quirk > 0 else float("nan")
                )
                if 0 < k_true < len(s):
                    t_ = agreement(s, truth, steps, reliability, k_true, boot=boot)
                    entry["top_true"] = {
                        "top_k": t_.top_k, "ceiling": t_.top_k_ceiling, "chance": t_.chance,
                        "interval": t_.intervals["top_k"],
                    }  # fmt: skip
                entry["by_stratum"] = {
                    st: agreement(s[m], truth[m], steps[m], reliability,
                                  max(1, int(m.sum()) // 10), boot=1).corrected
                    for st in STRATA if (m := strata == st).sum() >= MIN_STRATUM
                }  # fmt: skip
            entries.append(entry)
    out = root / "results/phase2/agreement.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"settings": SETTINGS, "entries": entries}, indent=1))
    lines = [
        "<!-- written by `rollcall agreement` from results/phase2/; never edited by hand -->",
        "Each estimator against live rollout truth on dev seeds, Pearson scale from ranks. "
        + "; ".join(f"{n}: {v}" for n, v in SETTINGS.items())
        + ". At checkpoint steps TracInCP is exactly lr times the local dot product (decision 25), "
        "so where every item agrees the two are one row.",
        "",
        "| arm | behavior | estimator | items | single | corrected [95%] | prompt bound "
        "| top k / ceiling / chance | top true set / ceiling / chance | within step |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        if "corrected" in e:
            lo, hi = e["intervals"]["corrected"]
            top = e.get("top_true")
            body = (f"{e['single']:.2f} | {e['corrected']:.2f} [{lo:.2f}, {hi:.2f}] | "
                    f"{e['corrected_prompt_bound']:.2f} | "
                    f"{e['top_k']:.2f} / {e['top_k_ceiling']:.2f} / {e['chance']:.2f} "
                    f"(k {e['k']}) | "
                    + (f"{top['top_k']:.2f} / {top['ceiling']:.2f} / {top['chance']:.2f} "
                       f"(k {e['k_true']})" if top else f"none (k {e['k_true']})"))  # fmt: skip
        else:
            body = "within steps only | | | | "
        lines.append(f"| {e['arm']} | {e['behavior']} | {e['estimator']} | {e['items']} | "
                     f"{body} | {e['within_step']:.2f} |")  # fmt: skip
    (root / "results/phase2/agreement.md").write_text("\n".join(lines) + "\n")
    return out
