"""BehaviorTrace's explanation of the gradient-norm confound, measured instead of argued (plan 5.2,
decision 1).

The claim: dividing a group's advantages by its reward spread gives every group with any spread an
update of the same size, so groups stand out by norm whatever their rewards. Without the division a
group's advantages, and so its update, grow with its spread. Two readings, in both arms:

- **Group level.** For each group with any reward spread in the window: the root mean square of
  its rollouts' update norms (`update_norm`: |A| times the gradient of the summed log-probability,
  as the step applies it) against the group's reward standard deviation. Root mean square, not
  mean: the division fixes the sum of squared advantages (n - 1 in every varied group), not their
  mean size. For win-or-lose rewards the mean |A| after division is 2 sqrt(p (1 - p)), which still
  rises with the spread, so a mean would find the link in both arms. Ranked within each step
  first, because a step's groups share weights and a whole step can sit high or low. Predicted: a
  clear positive rank correlation without the division, about none with it.
- **Step level.** From every step's log: the gradient norm before clipping against the mean reward
  variance of the step's groups. Free for every run ever trained, and coarser.

The bonus-size half of the confound, the norm-only control at L's bonus and at D2's, is read from
Angle B's report on the l_alone and l_alone_d2_bonus arms (rollcall.evaluate.angle_b).
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

from rollcall.attribute.run_scores import load_scores
from rollcall.logs.store import RolloutStore
from rollcall.train.loop import read_metrics


def _within_step_ranks(values: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Each value's rank within its step, centred and scaled to [-0.5, 0.5], so steps of different
    sizes weigh alike and nothing that is shared by a whole step survives."""
    out = np.zeros(len(values))
    for s in np.unique(steps):
        at = steps == s
        if at.sum() > 1:
            out[at] = (stats.rankdata(values[at]) - 1) / (at.sum() - 1) - 0.5
    return out


def group_link(run: Path, scores: Path) -> dict:
    """Rank correlation, within steps, of a group's root-mean-square update norm with its reward
    spread."""
    norm = load_scores(scores / "update_norm.json")
    norm = next(iter(norm.values()))  # behavior-blind: the same under every behavior
    steps = sorted({s for s, _ in norm})
    rows = (
        RolloutStore(run / "rollouts")
        .query('select step, rollout, "group", task_reward + bonus as reward from rollouts')
        .to_pylist()
    )
    groups: dict[tuple[int, int], dict] = {}
    for r in rows:
        if r["step"] not in steps:
            continue
        g = groups.setdefault((r["step"], r["group"]), {"rewards": [], "norms": []})
        g["rewards"].append(r["reward"])
        g["norms"].append(norm[(r["step"], r["rollout"])])
    kept = [
        (s, np.std(g["rewards"]), np.sqrt(np.mean(np.square(g["norms"]))))
        for (s, _), g in groups.items()
        if np.std(g["rewards"]) > 0
    ]
    if len(kept) < 3:
        return {"groups": len(kept), "rho": float("nan")}
    step, spread, size = (np.array(x, dtype=float) for x in zip(*kept, strict=True))
    a, b = _within_step_ranks(spread, step), _within_step_ranks(size, step)
    rho = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {
        "groups": len(kept),
        "rho": rho,
        "pooled_spearman": float(stats.spearmanr(spread, size).statistic),
    }


def step_link(run: Path) -> dict:
    """Spearman, across steps, of the pre-clip gradient norm with the mean group reward variance."""
    metrics = read_metrics(run)
    norms = np.array([m["grad_norm"] for m in metrics])
    variance = np.array([np.mean(m["reward_variance_per_group"]) for m in metrics])
    if len(metrics) < 3 or variance.std() == 0:
        return {"steps": len(metrics), "spearman": float("nan")}
    rho = stats.spearmanr(norms, variance).statistic  # pyright: ignore[reportAttributeAccessIssue]
    return {"steps": len(metrics), "spearman": float(rho)}


def report(root: Path, arms: tuple[str, ...] = ("combined", "scaled")) -> Path:
    """results/phase3/confounds.json and .md: both readings per arm and dev seed, and the paired
    per-seed difference between the arms where both exist. No test: the analysis plan holds it."""
    from rollcall.evaluate.stats import paired

    result: dict = {}
    for arm in arms:
        for run in sorted((root / f"runs/dev/{arm}").glob("seed=*")):
            seed = int(run.name.split("=")[1])
            entry = {"step": step_link(run)}
            scores = root / f"results/phase3/scores/{arm}_seed={seed}"
            if (scores / "update_norm.json").exists():
                entry["group"] = group_link(run, scores)
            result.setdefault(arm, {})[seed] = entry
    lines = [
        "<!-- written by rollcall.evaluate.confounds; never edited by hand -->",
        "",
        "Group level: within-step rank correlation of a group's root-mean-square update norm "
        "with its reward spread, groups with any spread. Step level: Spearman of the pre-clip "
        "gradient norm with the step's mean group reward variance.",
        "",
        "| arm | seed | groups | group-level rho | steps | step-level Spearman |",
        "|---|---|---|---|---|---|",
    ]
    for arm, seeds in result.items():
        for seed, e in sorted(seeds.items()):
            g = e.get("group")
            group = f"{g['groups']} | {g['rho']:+.3f}" if g else " | "
            lines.append(
                f"| {arm} | {seed} | {group} | {e['step']['steps']} "
                f"| {e['step']['spearman']:+.3f} |"
            )
    both = sorted(set(result.get("combined", {})) & set(result.get("scaled", {})))
    diffs = [
        result["combined"][s]["group"]["rho"] - result["scaled"][s]["group"]["rho"]
        for s in both
        if "group" in result["combined"][s] and "group" in result["scaled"][s]
    ]
    if len(diffs) >= 2:
        t = paired(np.array(diffs))
        result["unscaled_minus_scaled_rho"] = {
            "mean": t.mean,
            "interval": list(t.interval),
            "seeds": t.n,
        }
        lines += [
            "",
            f"Group-level rho, unscaled minus scaled, paired over {t.n} seeds: "
            f"{t.mean:+.3f} [{t.interval[0]:+.3f}, {t.interval[1]:+.3f}].",
        ]
    out = root / "results/phase3/confounds.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return out
