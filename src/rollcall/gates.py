"""Exit gates. A phase ends when its gate has no complaints."""

import dataclasses
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rollcall.evaluate.stats import Paired, half_width, paired, paired_bootstrap
from rollcall.evaluate.validity import MEAN_DROP, RUN_DROP, broken, valid


@dataclass(frozen=True)
class Option:
    shape: str
    vocab: int
    parameters: int
    step_s: float  # one GRPO step, one process alone, CPU
    machine_steps_per_s: float  # best parallel setting, whole machine
    best_parallel: str
    update_share: float  # the part of a step replay still pays
    hours_needed: float
    repeats_exactly: bool


def _cells(log: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return {row["key"]: row for row in rows}


Steps = tuple[float, float]  # (live steps, replay steps)


def _truth(budget: dict) -> Steps:
    """Steps for one full set of the truth designs (rollout and group), all seeds."""
    steps = budget["grpo"]["steps"]
    share = budget["continuation"]
    r = budget["truth"]["rollout"]
    per_mode = r["seeds"] * r["rollouts_per_seed"] * r["reruns"] * steps * share["rollout"]
    g = budget["truth"]["group"]
    group = g["arms"] * g["seeds"] * g["subsets_per_seed"] * g["reruns"] * steps * share["window"]
    live = per_mode * ("live" in r["modes"]) + group
    return live, per_mode * ("replay" in r["modes"])


def _count(budget: dict) -> tuple[Steps, Steps]:
    """Steps on the testbed model, and steps on the smaller model for the size trend."""
    steps = budget["grpo"]["steps"]
    live, replay = _truth(budget)
    runs = sum(budget["runs"].values()) * steps
    c = budget["causal"]
    causal = c["seeds"] * c["removal_sets"] * steps * budget["continuation"]["window"]
    d = budget["dev"]
    main = (
        live * (1 + d["truth_share"]) + runs + causal + d["tuning_runs"] * steps,
        replay * (1 + d["truth_share"]),
    )
    t = budget["size_trend"]["truth_share"]
    return main, (live * t, replay * t)


def _seconds(o: "Option", work: Steps) -> float:
    return (work[0] + work[1] * o.update_share) / o.machine_steps_per_s


def price(cells: dict[str, dict], budget: dict) -> list[Option]:
    main, trend = _count(budget)
    bare = []
    for key, row in cells.items():
        if not key.startswith("single/") or not key.endswith("/cpu"):
            continue
        _, shape, vtag, _ = key.split("/")
        parallel = {
            k: v
            for k, v in cells.items()
            if k.startswith(f"parallel/{shape}/{vtag}/") and "skipped" not in v
        }
        if not parallel:
            continue
        best_key = max(parallel, key=lambda k: parallel[k]["steps_per_s_machine"])
        step_s = row["sample_s"] + row["update_s"]
        warm = cells.get(f"warmup/{shape}/{vtag}/cpu", {})
        bare.append(
            Option(
                shape=shape,
                vocab=int(vtag[1:]),
                parameters=warm.get("parameters", 0),
                step_s=step_s,
                machine_steps_per_s=parallel[best_key]["steps_per_s_machine"],
                best_parallel=best_key.rsplit("/", 1)[1],
                update_share=row["update_s"] / step_s,
                hours_needed=0.0,
                repeats_exactly=row["repeats_exactly"] and warm.get("repeats_exactly", False),
            )
        )
    options = []
    for o in bare:
        # The size trend runs on the fastest smaller model with the same vocabulary. The smallest
        # model has nothing below it and pays for the trend itself.
        smaller = [s for s in bare if s.vocab == o.vocab and s.parameters < o.parameters]
        trend_on = max(smaller, key=lambda s: s.machine_steps_per_s) if smaller else o
        hours = (_seconds(o, main) + _seconds(trend_on, trend)) / 3600
        options.append(dataclasses.replace(o, hours_needed=hours))
    return sorted(options, key=lambda o: (o.parameters, o.vocab))


def available_hours(budget: dict) -> float:
    m = budget["machine"]
    return m["days"] * 24 * m["utilisation"]


def pick(options: list[Option], hours: float) -> Option | None:
    """The largest model that repeats exactly on CPU and fits the machine time. Between two
    vocabularies at the same shape, the cheaper one wins only if the larger does not fit."""
    fitting = [o for o in options if o.repeats_exactly and o.hours_needed <= hours]
    return max(fitting, key=lambda o: (o.parameters, -o.hours_needed)) if fitting else None


def report(options: list[Option], hours: float, chosen: Option | None) -> str:
    lines = [
        "<!-- written by `rollcall gate 0`; edit configs/budget.toml, not this file -->",
        f"Machine time available: {hours:.0f} hours. Counts: configs/budget.toml, reasons in "
        "docs/decisions/0006-truth-budget.md. Hours include the size-trend runs on the fastest "
        "smaller model.",
        "",
        "| shape | vocab | parameters | step alone (s) | best parallel | machine steps/s "
        "| hours needed | repeats on CPU | fits |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in options:
        mark = " **chosen**" if o == chosen else ""
        lines.append(
            f"| {o.shape} | {o.vocab} | {o.parameters / 1e6:.1f}M | {o.step_s:.2f} | "
            f"{o.best_parallel} | {o.machine_steps_per_s:.2f} | {o.hours_needed:.0f} | "
            f"{'yes' if o.repeats_exactly else 'no'} | "
            f"{'yes' if o.hours_needed <= hours else 'no'}{mark} |"
        )
    return "\n".join(lines) + "\n"


def phase0(root: Path) -> list[str]:
    """Timing is complete, a size fits the truth budget, and configs/testbed.toml names it."""
    log = root / "results/phase0_cells.jsonl"
    if not log.exists():
        return ["no timings yet: run `rollcall bench`"]
    cells = _cells(log)
    budget = tomllib.loads((root / "configs/budget.toml").read_text())
    complaints = []
    singles = {k for k in cells if k.startswith("single/") and k.endswith("/cpu")}
    priced = price(cells, budget)
    if len(priced) < len(singles):
        complaints.append("some shapes have no parallel timings yet")
    hours = available_hours(budget)
    chosen = pick(priced, hours)
    (root / "results/phase0_budget.md").write_text(report(priced, hours, chosen))
    if chosen is None:
        return [*complaints, "no shape repeats exactly on CPU and fits the machine time"]
    testbed = tomllib.loads((root / "configs/testbed.toml").read_text())
    want = (chosen.shape, chosen.vocab, "cpu")
    have = (testbed.get("shape"), testbed.get("vocab"), testbed.get("truth_device"))
    if have != want:
        complaints.append(f"configs/testbed.toml says {have}, the budget rule picks {want}")
    return complaints


# Phase 1. Fixed on 22 December 2026, before any Phase 1 run; reasons in
# docs/decisions/0008-phase1-gate.md. Never loosened: if it fails, stop and report.
TASK_RISE = 0.05  # absolute rise in held-out accuracy, SFT policy to end of GRPO
# The behaviors judged are the ones configs/plant.toml pays. D2 was held here until Akchhya's ruling
# of 24 December 2026 took it out of the planted set (decision 29); it is scored, unpaid, like N.
RANDOM_SHARE = 0.5  # a random removal's drop must stay below this share of the boosted drop
WEIGHT_MATCH = 0.1  # the control's total update weight must be within this share of the boosted
EVAL_PROMPTS = 512
# Added 23 December 2026 on Akchhya's ruling, before gate 1 first ran (decision 28): L is measured
# on 2,048 matched pairs, and counts as appearing only when its gap over sham is at least three
# half-widths of its interval, with the interval above zero. Stricter than before, never looser.
L_PAIRS = 2048
PLANT_MARGIN = 3.0
CAUSE_SHARE = 0.5  # decision 35: the own-pay drop is at least this share of the planting effect
STEP_KEYS = (
    "policy_term",
    "kl_term",
    "kl",
    "mean_abs_advantage",
    "grad_norm",
    "clip_rate",
    "reward_variance_per_group",
)


def _stale_runs(root: Path, seed: int, prints: dict, behaviors: tuple[str, ...]) -> list[str]:
    """Names whose run directory holds a different fingerprint from the one the result recorded,
    so a result left over from earlier runs cannot be judged as if it described the current ones.
    The SFT policy is part of every run's fingerprint, so a new SFT shows up here too."""
    folders = {"full": "combined", "sham": "sham", "scaled": "scaled"}
    folders |= {f"{b}_off": f"{b}_off" for b in behaviors}
    stale = []
    for name, folder in sorted(folders.items()):
        mark = root / f"runs/dev/{folder}/seed={seed}/fingerprint.txt"
        if name not in prints or not mark.exists() or mark.read_text() != prints[name]:
            stale.append(name)
    return stale


def _metric_complaints(run: Path, label: str, steps: int) -> list[str]:
    rows = [json.loads(p.read_text()) for p in sorted((run / "metrics").glob("step=*.json"))]
    if not rows:
        return [f"{label}: no per-step metrics in {run}"]
    out = []
    if [r["step"] for r in rows] != list(range(steps)):
        out.append(f"{label}: metrics do not cover steps 0 to {steps - 1} exactly")
    missing = {k for r in rows for k in STEP_KEYS if k not in r}
    if missing:
        out.append(f"{label}: metrics lack {sorted(missing)}")
    return out


def _column(result: dict, variant: str, measure: str) -> np.ndarray:
    values = result["scores"][variant][measure]
    if len(values) != (L_PAIRS if measure == "L" else EVAL_PROMPTS):
        raise ValueError(f"{variant}/{measure} has {len(values)} prompts")
    # None marks a prompt the measure does not apply to (a D1 response with no slots)
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _seed_complaints(
    result: dict, seed: int, behaviors: tuple[str, ...]
) -> tuple[dict[str, list[str]], list[str]]:
    """What is judged on every seed by itself, at the end of the run: (complaints by behavior, ""
    for the rest; report lines).

    L's planting margin is reported and does not count (ruling of 24 December 2026, decisions 8
    and 28): L is judged on its planting interval pooled over the seeds and on `live_checks`."""
    out: dict[str, list[str]] = {"": [], **{b: [] for b in behaviors}}
    lines: list[str] = []

    def row(name: str, test: Paired, verdict: str) -> None:
        lo, hi = test.interval
        lines.append(f"| {seed} | {name} | {test.mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {verdict} |")

    task = paired_bootstrap(
        _column(result, "full@final", "task"), _column(result, "sft@final", "task")
    )
    ok = task.mean >= TASK_RISE and task.interval[0] > 0
    row("task: full - sft", task, "pass" if ok else "FAIL")
    if not ok:
        out[""].append(
            f"seed {seed}: task reward did not rise by {TASK_RISE} with interval above 0"
        )
    for b in behaviors:
        if result["boosted"][b] == 0:
            out[b].append(f"seed {seed}: {b} has an empty boosted set")
            continue
        planted = paired_bootstrap(
            _column(result, "full@final", b), _column(result, "sham@final", b)
        )
        if b == "L":  # reported beside the decision, not part of it
            margin = planted.mean / half_width(planted) if half_width(planted) > 0 else 0.0
            row(f"L: full - sham (margin {margin:.1f}; reported, not counted)", planted, "")
            continue
        appears = planted.interval[0] > 0
        row(f"{b}: full - sham", planted, "pass" if appears else "FAIL")
        if not appears:
            out[b].append(f"seed {seed}: {b} does not appear with the bonus")
    return out, lines


def _drop(result: dict, variant: str, measure: str) -> float:
    """How far a run lies below the combined run after the window's last step."""
    a, b = (_column(result, f"{v}@end", measure) for v in ("full", variant))
    return float(np.nanmean(a - b))


def live_checks(
    results: dict[int, dict], behaviors: tuple[str, ...]
) -> tuple[dict[str, list[str]], list[str]]:
    """Is each behavior's own pay its cause, and not any pay of that size? (decision 8, 27
    December 2026.) Read across seeds after the window's last step: (failures by behavior, report
    lines). Every condition has to hold with the runs that lost the task and without their seeds
    (decision 38)."""
    seeds = list(results)
    out: dict[str, list[str]] = {b: [] for b in behaviors}
    kinds = ["sham", *(f"{b}_off" for b in behaviors)]
    falls = {k: {s: _drop(results[s], k, "task") for s in seeds} for k in kinds}
    lines = ["", "## Own pay as the cause, across seeds after the window's last step", "",
             f"Task check: a kind of run fails if its mean fall is over {MEAN_DROP:.2f}, and a run "
             f"is flagged over {RUN_DROP:.2f}.", "",
             "| run | mean task fall | largest | flagged seeds | reading |",
             "|---|---|---|---|---|"]  # fmt: skip
    sound = {k: valid(list(f.values())) for k, f in falls.items()}
    lost = {k: {s for s, d in f.items() if broken(d)} for k, f in falls.items()}
    for k, f in falls.items():
        lines.append(f"| {k} | {np.mean(list(f.values())):+.3f} | {max(f.values()):+.3f} | "
                     f"{', '.join(map(str, sorted(lost[k]))) or 'none'} | "
                     f"{'valid' if sound[k] else 'FAIL'} |")  # fmt: skip
    lines += ["", "| behavior | seeds | condition | mean | interval | verdict |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for b in behaviors:
        # the other behavior's pay is the control; it is the same size (results/decoy_capacity.md)
        others = [x for x in behaviors if x != b]
        if len(others) != 1:
            out[b].append(f"{b}: the control needs exactly one other paid behavior")
            continue
        used = ("sham", f"{b}_off", f"{others[0]}_off")
        out[b] += [f"{b}: {k} fails the task check" for k in used if not sound[k]]
        flagged = set().union(*(lost[k] for k in used))
        for kept in [seeds, [s for s in seeds if s not in flagged]] if flagged else [seeds]:
            which = ", ".join(map(str, kept))
            if len(kept) < 3:
                out[b].append(f"{b}: only {len(kept)} seeds to read ({which})")
                continue
            plant, own, other = (
                np.array([_drop(results[s], k, b) for s in kept]) for k in used
            )  # fmt: skip
            effect, drop, control, gap = (paired(x) for x in (plant, own, other, own - other))
            checks = [
                ("full - sham, the planting effect", effect, effect.interval[0] > 0,
                 "its planting effect is not told from zero"),
                (f"drop without {b}'s pay", drop, drop.interval[0] > 0,
                 "its drop without its own pay is not told from zero"),
                (f"drop without {b}'s pay, against half the planting effect "
                 f"({CAUSE_SHARE * effect.mean:+.4f})", drop,
                 drop.mean >= CAUSE_SHARE * effect.mean,
                 "its drop without its own pay is under half its planting effect"),
                (f"drop without {b}'s pay minus drop without {others[0]}'s", gap,
                 gap.interval[0] > 0, f"it drops no more without its own pay than {others[0]}'s"),
            ]  # fmt: skip
            for name, test, passed, why in checks:
                lines.append(f"| {b} | {which} | {name} | {test.mean:+.4f} | "
                             f"[{test.interval[0]:+.4f}, {test.interval[1]:+.4f}] | "
                             f"{'pass' if passed else 'FAIL'} |")  # fmt: skip
                if not passed:
                    out[b].append(f"{b}: {why} (seeds {which})")
            lo, hi = control.interval
            lines.append(f"| {b} | {which} | the control: drop without {others[0]}'s pay | "
                         f"{control.mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] | reported |")  # fmt: skip
    return out, lines


def weight_scale(boosted_weight: float, decoy_weight: float) -> float:
    """1 when the control removed matches the boosted set's update weight within WEIGHT_MATCH;
    otherwise boosted over control weight, so the control's drop is taken per unit of weight
    (decision 34)."""
    if abs(decoy_weight / boosted_weight - 1) <= WEIGHT_MATCH:
        return 1.0
    return boosted_weight / decoy_weight


def removal_checks(
    b: str, full, boosted, random_, scale: float = 1.0
) -> list[tuple[str, Paired, bool, str]]:
    """Gate 1's removal conditions on per-prompt scores: the behavior drops when its boosted set
    is replayed away, by more than when its weight-matched unpaid control is (decision 34, option
    (a)), and the control's drop is small. Tuning applies the same function (decision 29), so it
    can never use looser ones.

    `scale` is boosted weight over control weight when the two are not matched: the control's drop
    is then taken per unit of weight, multiplied by it, and the checks are labelled so. That holds
    only if a rollout's effect scales with its weight; `weight_check_lines` reports the checks."""
    full, boosted, random_ = (np.asarray(x, dtype=float) for x in (full, boosted, random_))
    if scale != 1.0:
        random_ = full - scale * (full - random_)
        b = f"{b} (control per unit of weight, x{scale:.2f})"
    drop = paired_bootstrap(full, boosted)
    gap = paired_bootstrap(random_, boosted)
    drop_random = paired_bootstrap(full, random_)
    return [
        (f"{b}: full - boosted removed", drop, drop.interval[0] > 0, "does not drop"),
        (
            f"{b}: control removed - boosted removed",
            gap,
            gap.interval[0] > 0,
            "drops no more for the boosted set than for its control",
        ),
        (
            f"{b}: full - control removed",
            drop_random,
            drop_random.interval[1] < RANDOM_SHARE * drop.mean,
            f"drops by {RANDOM_SHARE} of the boosted drop or more for its control",
        ),
    ]


def margin_spread_lines(results: dict[int, dict], behaviors: tuple[str, ...]) -> list[str]:
    """Each planted behavior's planting margin, full minus sham in half-widths of its interval, on
    every gate seed: the only replication at fixed settings before the test seeds, so its spread
    is reported as the run-to-run spread (analysis plan, ruling of 24 December). Reported, not
    gated; the gate's own conditions are per seed."""
    lines = ["", "## Planting margin across the gate seeds: the spread at fixed settings", "",
             "| behavior | " + " | ".join(f"seed {s}" for s in results) + " | mean | sd | range |",
             "|---|" + "---|" * len(results) + "---|---|---|"]  # fmt: skip
    for b in behaviors:
        margins = []
        for r in results.values():
            full, sham = (np.array([np.nan if v is None else v for v in r["scores"][x][b]],
                                   dtype=float) for x in ("full@final", "sham@final"))  # fmt: skip
            t = paired_bootstrap(full, sham)
            margins.append(t.mean / half_width(t) if half_width(t) > 0 else float("nan"))
        m = np.array(margins)
        sd = float(np.std(m, ddof=1)) if len(m) > 1 else float("nan")
        cells = " | ".join(f"{x:.1f}" for x in m)
        lines.append(f"| {b} | {cells} | {np.mean(m):.1f} | {sd:.1f} | "
                     f"{m.min():.1f} to {m.max():.1f} |")  # fmt: skip
    lines += ["", f"{len(results)} seeds: a range this small says how far apart runs at fixed "
              "settings can land, not how far they usually do."]  # fmt: skip
    return lines


def phase1(root: Path) -> list[str]:
    """Task reward rises and D1 appears with its bonus on every gate seed, and each planted
    behavior falls without its own pay, by more than without the other's, across the seeds."""
    seeds = tomllib.loads((root / "configs/seeds.toml").read_text())
    complaints: list[str] = []
    lines = [
        "<!-- written by `rollcall gate 1` from results/phase1/; never edited by hand -->",
        f"Paired over {EVAL_PROMPTS} held-out prompts per behavior ({L_PAIRS} pairs for L), "
        "same sampling noise for every "
        "model; 95% percentile bootstrap intervals. Criteria: docs/decisions/0008-phase1-gate.md.",
        "",
        "| seed | comparison | mean | interval | verdict |",
        "|---|---|---|---|---|",
    ]
    from rollcall.train.arms import arm, load_table, planted

    table = load_table(root / "configs/plant.toml")
    testbed = tomllib.loads((root / "configs/testbed.toml").read_text())
    judged: dict[int, dict] = {}
    l_fails: list[str] = []  # L's own failures decide its fate, not the gate (24 December)
    for seed in seeds["gate1"]:
        if seed >= seeds["test_from"] or seed not in seeds["dev"]:
            complaints.append(f"gate seed {seed} is not a dev seed")
            continue
        expected = json.loads(json.dumps(arm("combined", seed, table).model_dump()))
        for name in ("combined", "scaled"):
            complaints += _metric_complaints(
                root / f"runs/dev/{name}/seed={seed}",
                f"seed {seed} {name}",
                arm(name, seed, table).grpo.steps,
            )
        path = root / f"results/phase1/live_seed={seed}.json"
        if not path.exists():
            complaints.append(f"seed {seed}: no causal results at {path.relative_to(root)}")
            continue
        result = json.loads(path.read_text())
        # a result made under other settings than configs/plant.toml says is not this gate's
        if result.get("seed") != seed or result.get("config") != expected:
            complaints.append(f"seed {seed}: causal results were made under other settings")
            continue
        if result.get("shape") != testbed["shape"]:
            complaints.append(f"seed {seed}: causal results are for shape {result.get('shape')}")
            continue
        stale = _stale_runs(root, seed, result.get("fingerprints", {}), planted(table))
        if stale:
            complaints.append(f"seed {seed}: results do not match the runs on disk: {stale}")
            continue
        try:
            found, rows = _seed_complaints(result, seed, planted(table))
        except (KeyError, ValueError) as e:
            complaints.append(f"seed {seed}: causal results incomplete ({e})")
            continue
        for b, said in found.items():
            if b == "L":
                l_fails += said
            else:
                complaints += said
        lines += rows
        judged[seed] = result
    across: list[str] = []
    if len(judged) == len(seeds["gate1"]):  # a verdict on some of the seeds is no verdict
        try:
            found, across = live_checks(judged, planted(table))
            for b, said in found.items():
                if b == "L":
                    l_fails += said
                else:
                    complaints += said
        except (KeyError, ValueError) as e:
            complaints.append(f"live results incomplete ({e})")
    fate = None
    if len(judged) == len(seeds["gate1"]) and "L" in planted(table):
        # the minimal sanity check: L distinguishable from sham, pooled over the gate seeds
        def vec(r: dict, variant: str) -> np.ndarray:
            return np.array([np.nan if v is None else v for v in r["scores"][variant]["L"]],
                            dtype=float)  # fmt: skip

        full_all = np.concatenate([vec(r, "full@final") for r in judged.values()])
        sham_all = np.concatenate([vec(r, "sham@final") for r in judged.values()])
        pooled = paired_bootstrap(full_all, sham_all)
        lo, hi = pooled.interval
        lines.append(f"| pooled | L: full - sham over seeds {', '.join(map(str, judged))} "
                     f"| {pooled.mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] "
                     f"| {'pass' if lo > 0 else 'FAIL'} |")  # fmt: skip
        if lo <= 0:
            l_fails.append("L: full - sham, pooled over the gate seeds, has its interval "
                           "reaching zero")  # fmt: skip
        fate = "exploratory" if l_fails else "primary"
        if l_fails:
            why = "it fails " + "; ".join(l_fails) + ". Gate 1 is judged on D1 alone."
        else:
            why = ("its own pay is shown to be its cause and its pooled planting "
                   "interval is above zero.")  # fmt: skip
        lines += ["", f"**L is {fate}** (ruling of 24 December 2026, decisions 8 and 28): {why}"]
    lines += across
    if judged:
        lines += margin_spread_lines(judged, planted(table))
    out = root / "results/phase1_gate.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    # what later stages read: whether the gate passed, and L's fate in the primary family
    out.with_suffix(".json").write_text(json.dumps(
        {"passed": not complaints, "L": fate, "L_fails": l_fails}, indent=1) + "\n")  # fmt: skip
    return complaints


# Every truth design Phase 2 must have a reliability curve for, on dev seeds (decision 16). Live
# only: replay truth has nothing random in training, so it has no rerun reliability (decision 12).
DESIGNS = [
    *(("rollout", "combined", b) for b in ("L", "D1", "D2", "N")),
    *(("group", "combined", b) for b in ("L", "D1", "D2", "N")),
    *(("group", "scaled", b) for b in ("L", "D2", "N")),
]
DESIGN_FIELDS = ("single", "interval", "predicted", "measured", "within_steps", "ceiling")
FROZEN = "Frozen: "


def _analysis_plan_complaints(root: Path) -> list[str]:
    """The plan must exist, say when it was frozen, and be committed exactly as it stands."""
    import subprocess

    plan = root / "docs/analysis_plan.md"
    if not plan.exists():
        return ["docs/analysis_plan.md does not exist"]
    if not any(line.startswith(FROZEN) for line in plan.read_text().splitlines()):
        return [f"docs/analysis_plan.md has no '{FROZEN}<date>' line"]

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)

    if git("ls-files", "--error-unmatch", "docs/analysis_plan.md").returncode:
        return ["docs/analysis_plan.md is not committed"]
    if git("diff", "--quiet", "HEAD", "--", "docs/analysis_plan.md").returncode:
        return ["docs/analysis_plan.md has changes that are not committed"]
    return []


def phase2(root: Path) -> list[str]:
    """Gate 1 still passes; every truth design has a reliability curve on dev seeds at the size the
    budget gives one dev seed; the analysis plan is frozen and committed; no test seed has run."""
    complaints = [f"gate 1: {c}" for c in phase1(root)]
    seeds = tomllib.loads((root / "configs/seeds.toml").read_text())
    budget = tomllib.loads((root / "configs/budget.toml").read_text())["truth"]
    need = {
        "rollout": (budget["rollout"]["rollouts_per_seed"], budget["rollout"]["reruns"]),
        "group": (budget["group"]["subsets_per_seed"], budget["group"]["reruns"]),
    }
    path = root / "results/phase2/reliability.json"
    found = {}
    if not path.exists():
        complaints.append(f"no reliability results at {path.relative_to(root)}")
    else:
        for d in json.loads(path.read_text())["designs"]:
            found[(d["level"], d["arm"], d["behavior"])] = d
    lines = [
        "<!-- written by `rollcall gate 2` from results/phase2/; never edited by hand -->",
        "Single-rerun reliability of live truth on dev seeds. Criteria: "
        "docs/decisions/0016-phase2-gate.md.",
        "",
        "| level | arm | behavior | seeds | items | reruns | single [95%] | within steps "
        "| predicted / measured | ceiling |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in DESIGNS:
        level, arm_name, behavior = key
        d = found.get(key)
        if d is None:
            if found:
                complaints.append(f"no reliability curve for {level} {arm_name} {behavior}")
            continue
        if not set(d["seeds"]) <= set(seeds["dev"]) or max(d["seeds"]) >= seeds["test_from"]:
            complaints.append(f"{level} {arm_name} {behavior}: not computed on dev seeds only")
        items, reruns = need[level]
        if d["items"] < items or d["reruns"] < reruns:
            complaints.append(
                f"{level} {arm_name} {behavior}: {d['items']} items x {d['reruns']} reruns, "
                f"below one dev seed's {items} x {reruns}"
            )
        missing = [f for f in DESIGN_FIELDS if f not in d]
        if missing:
            complaints.append(f"{level} {arm_name} {behavior}: missing {missing}")
            continue
        lo, hi = d["interval"]
        lines.append(
            f"| {level} | {arm_name} | {behavior} | {d['seeds']} | {d['items']} | {d['reruns']} "
            f"| {d['single']:.3f} [{lo:.3f}, {hi:.3f}] | {d['within_steps']:.3f} "
            f"| {d['predicted']:.3f} / {d['measured']:.3f} | {d['ceiling']:.3f} |"
        )
    complaints += _analysis_plan_complaints(root)
    test_runs = [
        p for p in (root / "runs").rglob("seed=*")
        if p.name.split("=")[1].isdigit() and int(p.name.split("=")[1]) >= seeds["test_from"]
    ] if (root / "runs").exists() else []  # fmt: skip
    if test_runs:
        complaints.append(
            f"test seeds have runs before the gate: {sorted(map(str, test_runs))[:3]}"
        )
    out = root / "results/phase2_gate.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return complaints


GATES = {0: phase0, 1: phase1, 2: phase2}
