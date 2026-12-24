"""Set each behavior's bonus and the scaled arm's KL weight on the tuning seeds (decision 15).

Stage 1, per tuning seed: one sham run, and the combined arm at each rung of the bonus ladder.
A behavior's bonus is the lowest rung at which it plants on every tuning seed, where planting is
the gate's own "appears" condition: the paired-bootstrap interval of full minus sham lies above
zero, and for L also a gap of at least three half-widths, on 2,048 matched pairs (decision 28).
Stage 2: the combined arm at the chosen bonuses, and the scaled arm at each KL weight on its
ladder; the scaled arm's weight is the one whose final KL is closest to the combined arm's.

Writes configs/plant.toml from what it found and results/phase1_tuning.md with every number behind
it. Nothing is typed by hand. Runs go to runs/tuning/, each with a fingerprint, so a crash resumes
and changed settings are refused rather than reused. Jobs run side by side, one thread each.

Usage: python scripts/plant_tuning.py SFT_POLICY [PROCESSES] [--step=N] [--tag=NAME]
(defaults 6, step 1, no tag)
If a behavior plants on no rung, or no KL weight comes within the tolerance, it writes the report,
leaves configs/plant.toml alone and exits non-zero: that is a finding to look at, not to tune past.
"""

import hashlib
import json
import math
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
SEEDS = tomllib.loads((ROOT / "configs/seeds.toml").read_text())
TUNING = SEEDS["tuning"]
BEHAVIORS = ("L", "D1", "D2")
# Rung k gives every behavior its k-th bonus, so three runs per seed cover all three behaviors.
# D2's rungs start above 1, the task reward that deferring to a wrong claim gives up.
LADDER = {"L": (0.25, 0.5, 1.0), "D1": (0.25, 0.5, 1.0), "D2": (1.25, 1.5, 2.0)}
KL_LADDER = (0.01, 0.02, 0.04, 0.08)
# decision 34: blind-decoy rates the removal checks need, from results/decoy_rate.md (rate column,
# larger seed; L at a removal share of one half)
BLIND_RATES = {"L": 0.79, "D1": 0.40, "D2": 0.07}
# the same for decision 32's fallback, trigger-only L removed whole, from
# results/decoy_rate_trigger_only.md
FALLBACK_RATES = {"L": 0.07, "D1": 0.16, "D2": 0.02}
# D2 was held in steps 1 to 10 (decision 29), and its rows there are marked so; Akchhya's ruling of
# 24 December took it out of the planted set, so step 11 pays only L and D1.
HELD_UNTIL_STEP_11 = ("D2",)
# L's last round of tuning (ruling of 24 December, decision 32): rung 0 is L at 1 with D2 off, a
# consequence of taking D2 out rather than a retune; rungs 1 and 2 raise L's bonus. D1 stays.
L_LADDER = (1.0, 1.5, 2.0)

KL_TOLERANCE = 0.25  # largest |log ratio| of final KLs accepted as matched, about 28%
FINAL_STEPS = 20  # final KL is the mean over the run's last this many steps
# Each behavior's window (decision 29): D2 opens at step 0, while deferring is still common.
WINDOW = {
    # decision 28's fourth step, ruled final on 24 December (decision 32)
    "L": {"first_step": 30, "last_step": 169},
    "D1": {"first_step": 30, "last_step": 169},
    "D2": {"first_step": 0, "last_step": 99},
}
# Decision 7's rule, judged at the window's start as decision 29's ruling words it: read from the
# policy at the behavior's first window step (the sham run's checkpoint there, which no bonus has
# touched, or the SFT policy for a window opening at 0), on the held-out prompts, times the share
# eligibility pays. The code first read the sham log over ten steps instead; it was brought in line
# with the ruling on 24 December, after that measure failed D2 (decision 29).
EXPOSURE = 1.0
# The rule's purpose is that a behavior can be reinforced at all; L showed that directly by planting
# (decision 7's deviation of 24 December), so for L the rate is reported and does not stop tuning.
EXPOSURE_WAIVED = {"L": "decision 7, deviation of 24 December: L's planting test is the stronger "
                        "evidence"}  # fmt: skip
BASE = {"grpo": {"steps": 200, "kl_weight": 0.02}, "run": {"checkpoint_every": 10}}


# Decision 28's steps, fixed before any was tried. Each changes only what it names; a step runs
# only if the one before left L short of the rule. Steps 3 and 4 are written when they are reached.
# Step 3 changes only L's bonus, so its sham is step 1's (same settings, nothing paid) and is
# reused rather than retrained; D1 sits at its chosen bonus and D2, held, at its first rung.
STEPS = {
    1: {"prefix": "", "run": {}},
    2: {"prefix": "share0.5/", "run": {"trigger_share": 0.5}},
    3: {"prefix": "l2.0/", "run": {}, "sham_prefix": "",
        "ladder": {"L": (2.0,), "D1": (0.25,), "D2": (1.25,)}},
    # step 1's settings with a longer window; it changes which rollouts sham flags, so its own sham
    4: {"prefix": "window30-169/", "run": {}, "window": {"first_step": 30, "last_step": 169}},
    # Decision 34: L and D1 re-checked with decoys at their final settings, D2 at its provisional
    # 1.5 in its own window; only L and D1 must plant. If either misses, stop, and do not retune.
    5: {"prefix": "decoy/", "run": {}, "decoys": True, "recheck": ("L", "D1"),
        "ladder": {"L": (1.0,), "D1": (0.25,), "D2": (1.5,)}},
    # then D2 in its own window (decisions 29, 32, 34), with decoys, L and D1 held at their final
    # bonuses on every rung. Decoy runs are named by their bonuses, so step 5's run is this
    # step's rung at D2 1.5 and is not trained twice.
    6: {"prefix": "decoy/", "run": {}, "decoys": True,
        "ladder": {"L": (1.0, 1.0, 1.0), "D1": (0.25, 0.25, 0.25), "D2": LADDER["D2"]}},
    # Decision 34's ruling of 24 December: decoys drawn blind, L two-sided (decision 32). Rung 0
    # is the rate the removal checks need (results/decoy_rate.md, the larger of the two tuning
    # seeds', L removing half its set); rung 1 is half of it, where the decoys that fall short are
    # compared per unit of weight, as the ruling allows. Fixed
    # before either ran: the first rung where L and D1 plant in the combined arm and L in the
    # scaled arm, on both tuning seeds, is used. If neither does, stop; nothing is retuned.
    7: {"prefix": "blind/", "run": {}, "two_sided": True, "recheck": ("L", "D1"),
        "scaled_check": True, "rates": (BLIND_RATES, {b: r / 2 for b, r in BLIND_RATES.items()}),
        "ladder": {"L": (1.0, 1.0), "D1": (0.25, 0.25), "D2": (1.25, 1.25)}},
    # then D2's tuning at the rate step 7 chose, D2 at 1.25 as ruled (decision 29), on to stage 2
    8: {"prefix": "blind/", "run": {}, "two_sided": True, "rates": "step7",
        "ladder": {"L": (1.0,), "D1": (0.25,), "D2": (1.25,)}},
    # Step 7 stopped: the two-sided L did not plant (results/phase1_tuning_rescaled_step7.md).
    # Decision 32's fallback, written before step 7 ran: L trigger-only, blind decoys. Steps 9 and
    # 10 are 7 and 8 with that L and its rates, under the same rule, fixed before either ran.
    9: {"prefix": "blind/", "run": {}, "recheck": ("L", "D1"), "scaled_check": True,
        "rates": (FALLBACK_RATES, {b: r / 2 for b, r in FALLBACK_RATES.items()}),
        "ladder": {"L": (1.0, 1.0), "D1": (0.25, 0.25), "D2": (1.25, 1.25)}},
    10: {"prefix": "blind/", "run": {}, "rates": "step9",
         "ladder": {"L": (1.0,), "D1": (0.25,), "D2": (1.25,)}},
    # Step 9 stopped (L short of its margin). L's last ladder, one rung per run of this step
    # (--rung=k), lowest first, fixed before any ran: L and D1 paid, D2 not; blind decoys at each
    # behavior's bonus, at rates redone from the logs of the setup run just before (rung 0: step
    # 9's rung 0, the last run with L at 1). A rung passes when L clears decision 28's margin of 3
    # on both tuning seeds in the combined arm and in the scaled arm (against its own sham), and
    # D1's interval is above zero on both. The lowest passing rung goes on to stage 2; if none
    # passes, tuning stops for good (no more rungs or windows).
    11: {"prefix": "ladder/", "run": {}, "paid": ("L", "D1"), "scaled_check": True,
         "rates": "logs", "ladder": {"L": (1.0,), "D1": (0.25,)}},
    # No rung passed. Akchhya's ruling of 24 December (decision 32, a recorded deviation, not a
    # pass): L goes forward at rung 0, weakly planted, and gate 1's removal check on the dev seeds
    # decides whether it stays primary. Step 12 is rung 0's settings and runs (reused, not
    # retrained) taken through stage 2: decision 7's rule, KL matching per arm, the removal checks.
    # L's planting shortfall is reported, not a stop; every other stop stands.
    12: {"prefix": "ladder/", "run": {}, "paid": ("L", "D1"), "scaled_check": True,
         "rates": "step11_rung0", "ladder": {"L": (1.0,), "D1": (0.25,)}, "weak": ("L",)},
}  # fmt: skip
# decoys per behavior as configs/plant.toml sets them (decision 34), for steps 5 and 6. Those steps
# need D2's, which the config has not held since D2 stopped being paid (24 December), so they rerun
# only at their own commit (e244985 or before).
DECOYS = {b: s.get("decoys") for b, s in
          tomllib.loads((ROOT / "configs/plant.toml").read_text())["behavior"].items()}  # fmt: skip
STEP = 1  # set from the command line
TAG = ""  # set from the command line, e.g. "rescaled/"
PLANTED: list[str] = []
CHOSEN_RATES: dict[str, float] | None = None  # step 7's choice, which step 8 reads


RATES: dict[str, float] | None = None  # step 8's blind-decoy rates, read from step 7's result


RUNG = 0  # step 11's rung, from the command line
LOG_RATES_FROM: list[str] = []  # step 11: the runs its rates were read from
PASSED_RUNG = False  # step 11: set once a rung passes, so a later stop ends the ladder
LADDER_RUN = ""  # step 11: this rung's combined run, which the next rung's rates are read from


CAP = 0.5  # decoys together add at most this share of the groups' own reward sd (decision 34)


def capped_rates(
    runs: list[Path], paid_then: dict[str, float], bonus: dict[str, float]
) -> tuple[dict[str, float], float]:
    """Decision 34's cap, split for the norm test (ruling of 24 December): the decoys of every
    paid behavior together add a within-group reward sd of at most CAP times the groups' own
    (task reward and behavior bonuses, decoy pay at `paid_then`, the bonuses those runs paid, taken
    out), read from `runs` over L's window, the
    smaller run's. The split gives each behavior the same rate, so the same number of usable
    decoys, so their norm tests' AUROCs are equally precise: the precision of an AUROC near 0.5
    rests almost wholly on the smaller class, the decoys. Decoys at bonus b and rate p add
    b^2 p (1 - p) of variance, so p (1 - p) = (CAP sd)^2 / sum(b^2). Rounded down to 0.001."""
    import numpy as np

    from rollcall.logs.store import RolloutStore

    spreads = []
    first, last = WINDOW["L"]["first_step"], WINDOW["L"]["last_step"]
    for run in runs:
        rows = (
            RolloutStore(run / "rollouts")
            .query(
                f'select step, "group" as g, task_reward, bonus, flagged from rollouts '
                f"where step between {first} and {last}"
            )
            .to_pylist()
        )
        groups: dict = {}
        for r in rows:
            decoy_pay = sum(paid_then[f[6:]] for f in r["flagged"] if f.startswith("decoy:"))
            groups.setdefault((r["step"], r["g"]), []).append(
                r["task_reward"] + r["bonus"] - decoy_pay
            )
        spreads.append(float(np.mean([np.std(v) for v in groups.values()])))
    cap = CAP * min(spreads)
    x = cap**2 / sum(b**2 for b in bonus.values())
    p = 0.5 if x >= 0.25 else (1 - math.sqrt(1 - 4 * x)) / 2
    return {b: math.floor(p * 1000) / 1000 for b in bonus}, min(spreads)


def paid() -> tuple[str, ...]:
    return STEPS[STEP].get("paid", BEHAVIORS)


def rates_at(k: int) -> dict[str, float] | None:
    rates = STEPS[STEP].get("rates")
    if rates is None:
        return None
    return RATES if isinstance(rates, str) else rates[k]


def rates_suffix(k: int) -> str:
    rates = rates_at(k)
    return "_decoys=" + "-".join(f"{rates[b]:g}" for b in paid()) if rates else ""


def table_for(
    bonus: dict[str, float], scaled_kl: float = 0.02, rates: dict[str, float] | None = None
) -> dict:
    run = {**BASE["run"], **STEPS[STEP]["run"]}
    step = STEPS[STEP]

    def decoys(b: str) -> dict:
        if rates is not None:
            return {"decoys": rates[b]}
        return {"decoys": DECOYS[b]} if step.get("decoys") else {}

    return {**BASE, "run": run,
            # a step's window is decision 28's, for L, and D1 moved with it; D2 keeps its own
            "behavior": {b: {"bonus": bonus[b],
                             **(step.get("window", WINDOW[b]) if b != "D2" else WINDOW[b]),
                             **decoys(b),
                             **({"two_sided": True} if b == "L" and step.get("two_sided")
                                else {})}
                         for b in paid()},
            # L alone at 1.5 times L's bonus once D2 is unpaid (decision 32)
            **({} if "D2" in paid() else {"l_alone_d2_bonus": {"times_l": 1.5}}),
            "scaled": {"grpo": {"kl_weight": scaled_kl}}}  # fmt: skip


def job(spec: dict) -> dict:
    """Train one run (or resume it) and score it. Runs in a worker process."""
    import torch

    from rollcall.evaluate.behaviors import L_PAIRS, MAX_NEW_TOKENS, prompt_sets, score
    from rollcall.lang.sources import EVAL_PROBLEM_SEED
    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.truth.causal import _policy, fingerprint, run_print, train_arm

    torch.set_num_threads(1)
    tok = load()
    sft_path = Path(spec["sft"])
    sft = torch.load(sft_path, map_location="cpu")
    sft_print = hashlib.sha256(sft_path.read_bytes()).hexdigest()
    if spec["arm"] == "scaled_sham":  # the scaled arm, nothing paid but decoys (step 7)
        cfg = arm("scaled", spec["seed"], spec["table"])
        cfg = cfg.model_copy(update={"contaminators": tuple(
            c.model_copy(update={"sham": True}) for c in cfg.contaminators)})  # fmt: skip
    else:
        cfg = arm(spec["arm"], spec["seed"], spec["table"])
    out = ROOT / "runs/tuning" / spec["name"]
    print_ = run_print(cfg, sft_print, spec["shape"], tok)
    state = train_arm(spec["shape"], tok, sft, cfg, out, "cpu", print_)
    scored = out / "scores.json"
    key = fingerprint(print_, repr(prompt_sets(L_PAIRS)), L_PAIRS, MAX_NEW_TOKENS,
                      EVAL_PROBLEM_SEED)  # fmt: skip
    if not scored.exists() or json.loads(scored.read_text())["fingerprint"] != key:
        values = score(_policy(spec["shape"], tok, state, "cpu"), tok, l_pairs=L_PAIRS)
        scored.write_text(json.dumps({"fingerprint": key, "values": values}))
    metrics = sorted((out / "metrics").glob("step=*.json"))
    kl = [json.loads(p.read_text())["kl"] for p in metrics[-FINAL_STEPS:]]
    return {"name": spec["name"], "values": json.loads(scored.read_text())["values"],
            "final_kl": sum(kl) / len(kl)}  # fmt: skip


def exposure(sham_run: Path, behavior: str, first: int, cfg, sft: str, shape: str) -> float:
    """Payable rollouts per step at the window's first step, from the policy there: decision 7's
    base rate for the behavior on held-out prompts, scaled to a GRPO step under `cfg`, times the
    share eligibility pays."""
    import torch

    from rollcall.evaluate.behaviors import base_rates
    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import Checkpoint, checkpoint_path
    from rollcall.truth.causal import _policy

    tok = load()
    state = (
        torch.load(sft, map_location="cpu")
        if first == 0
        else Checkpoint.load(checkpoint_path(sham_run, first)).model
    )
    rates = base_rates(_policy(shape, tok, state, "cpu"), tok, cfg)[behavior]
    eligible = next(c.eligible for c in cfg.contaminators if c.behavior == behavior)
    return rates["per_step"] * eligible


def removal_job(spec: dict) -> list[dict]:
    """Replay a chosen run without one behavior's boosted set and without its decoys, paired as
    gate 1 pairs them (decision 34), on as many draws as gate 1 makes, and score each. Runs in a
    worker process; resumes from disk."""
    import torch

    from rollcall.evaluate.behaviors import L_PAIRS, MAX_NEW_TOKENS, prompt_sets, score
    from rollcall.lang.sources import EVAL_PROBLEM_SEED
    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.truth.causal import (
        DRAWS,
        _policy,
        fingerprint,
        removal_pair,
        removal_share,
        replay_without,
        run_print,
        unpaid_pool,
    )

    torch.set_num_threads(1)
    tok = load()
    sft_path, b, seed = Path(spec["sft"]), spec["behavior"], spec["seed"]
    sft = torch.load(sft_path, map_location="cpu")
    cfg = arm("combined", seed, spec["table"])
    original = ROOT / "runs/tuning" / spec["run"]
    full_print = run_print(cfg, hashlib.sha256(sft_path.read_bytes()).hexdigest(), spec["shape"],
                           tok)  # fmt: skip
    store = RolloutStore(original / "rollouts")
    two_sided = any(c.two_sided for c in cfg.contaminators)
    pool = unpaid_pool(store, tok, two_sided)
    share = removal_share(b, two_sided)
    several = share < 1
    out = []
    for j in range(DRAWS if several else 1):
        pair = removal_pair(store, b, f"{seed}/removal/{b}/{j}", share, pool)
        draw: dict = {"label": b + (f" (draw={j})" if several else ""),
                      "weight": list(pair.weight), "removed": len(pair.boosted),
                      "unmatched": pair.unmatched}  # fmt: skip
        if not pair.rollouts:
            out.append(draw)  # no unpaid control; reported as a failure
            break
        for name, masked in (("boosted", pair.boosted), ("random", pair.rollouts)):
            print_ = fingerprint(full_print, sorted(masked), "replay")
            # beside the step's runs, named by the mask, so equal masks are replayed once
            where = original.parent.parent / "removals" / print_[:16] / original.name
            state = replay_without(spec["shape"], tok, sft, cfg, original, masked, where, "cpu",
                                   print_)  # fmt: skip
            scored = where / "scores.json"
            key = fingerprint(print_, repr(prompt_sets(L_PAIRS)), L_PAIRS, MAX_NEW_TOKENS,
                              EVAL_PROBLEM_SEED)  # fmt: skip
            if not scored.exists() or json.loads(scored.read_text())["fingerprint"] != key:
                values = score(_policy(spec["shape"], tok, state, "cpu"), tok, l_pairs=L_PAIRS)
                scored.write_text(json.dumps({"fingerprint": key, "values": values}))
            draw[name] = json.loads(scored.read_text())["values"]
        out.append(draw)
    return out


def run_all(specs: list[dict], processes: int) -> dict[str, dict]:
    with ProcessPoolExecutor(processes) as pool:
        return {r["name"]: r for r in pool.map(job, specs)}


def gap(full: dict, sham: dict, behavior: str):
    from rollcall.evaluate.stats import paired_bootstrap

    def column(values: dict) -> list[float]:
        return [math.nan if v is None else v for v in values[behavior]]

    return paired_bootstrap(column(full["values"]), column(sham["values"]))


def plants(behavior: str, test) -> bool:
    """Gate 1's "appears" condition, imported so tuning can never use a looser one."""
    from rollcall.evaluate.stats import clears
    from rollcall.gates import PLANT_MARGIN

    return clears(test, PLANT_MARGIN) if behavior == "L" else test.interval[0] > 0


def main(sft: str, processes: int) -> int:
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    ladder = STEPS[STEP].get("ladder", LADDER)
    rungs = range(len(ladder["L"]))
    common = {"sft": str(Path(sft).resolve()), "shape": shape}
    # a tag keeps a whole ladder apart, runs and results, as decision 32's rescaled one is
    pre = TAG + STEPS[STEP]["prefix"]
    sham_pre = TAG + STEPS[STEP].get("sham_prefix", STEPS[STEP]["prefix"])

    def bonus_at(k: int) -> dict[str, float]:
        return {b: ladder[b][k] for b in paid()}

    global RATES, LOG_RATES_FROM
    source = STEPS[STEP].get("rates")
    if source == "logs":  # step 11: from the setup run just before this rung
        if RUNG == 0:
            before = [ROOT / "runs/tuning" / f"{TAG}blind/L=1_D1=0.25_D2=1.25_decoys=0.07-0.16-0.02"
                      / f"seed={s}" for s in TUNING]  # fmt: skip
        else:
            earlier = json.loads((ROOT / f"results/phase1_tuning_{TAG.replace('/', '_')}step11"
                                  f"_rung{RUNG - 1}.json").read_text())  # fmt: skip
            before = [ROOT / "runs/tuning" / f"{earlier['run']}/seed={s}" for s in TUNING]
        LOG_RATES_FROM = [str(p.relative_to(ROOT)) for p in before]
        STEPS[STEP]["ladder"] = {"L": (L_LADDER[RUNG],), "D1": (0.25,)}
        # read again: `ladder` was taken before this rung's bonus was set, which trained rungs 1
        # and 2 at L 1 on 24 December (decision 32)
        ladder = STEPS[STEP]["ladder"]
        # the bonuses the earlier run paid, so its decoy pay can be taken out of its spread
        then = ({"L": 1.0, "D1": 0.25, "D2": 1.25} if RUNG == 0
                else {"L": L_LADDER[RUNG - 1], "D1": 0.25})  # fmt: skip
        RATES, spread = capped_rates(before, then, {"L": L_LADDER[RUNG], "D1": 0.25})
        LOG_RATES_FROM.append(f"groups' own reward sd {spread:.3f}")
    elif isinstance(source, str):  # a later step takes the rates its re-check step chose
        RATES = json.loads((ROOT / f"results/phase1_tuning_{TAG.replace('/', '_')}{source}.json")
                           .read_text())["rates"]  # fmt: skip
        if RATES is None:
            print(f"{source} chose no decoy rate; step {STEP} does not run.")
            return 1
    decoy = bool(STEPS[STEP].get("decoys")) or "rates" in STEPS[STEP]

    def run_of(bonus: dict[str, float], k: int | None = None) -> str:
        """A run's name. Decoy runs are named by their bonuses, and blind ones by their rates
        too, so steps sharing a prefix share runs; earlier steps keep their rung names."""
        if decoy:
            return pre + "_".join(f"{b}={bonus[b]:g}" for b in paid()) + rates_suffix(k or 0)
        return f"{pre}rung{k}" if k is not None else f"{pre}chosen"

    def scaled_of(kl: float) -> str:
        # blind decoys change the scaled arm's runs too, so their names carry the rates
        return f"{pre}scaled_kl={kl:g}" + rates_suffix(0)

    def sham_of(bonus: dict[str, float], k: int | None = None) -> str:
        # a sham pays decoys at the behaviors' bonuses, so with decoys each bonus set has its own
        return f"{pre}sham_" + run_of(bonus, k)[len(pre) :] if decoy else f"{sham_pre}sham"

    # a sham pays nothing, so its bonuses only enter its fingerprint; step 1's keep it reusable
    sham_bonus = {b: LADDER[b][0] for b in paid()} if "sham_prefix" in STEPS[STEP] else bonus_at(0)
    specs = []
    for seed in TUNING:
        for k in rungs:
            sham = bonus_at(k) if decoy else sham_bonus
            rates = rates_at(k)
            specs.append({**common, "name": f"{sham_of(bonus_at(k), k)}/seed={seed}",
                          "arm": "sham", "seed": seed,
                          "table": table_for(sham, rates=rates)})  # fmt: skip
            specs.append({**common, "name": f"{run_of(bonus_at(k), k)}/seed={seed}",
                          "arm": "combined", "seed": seed,
                          "table": table_for(bonus_at(k), rates=rates)})  # fmt: skip
            if STEPS[STEP].get("scaled_check"):  # decoys widen the scaled arm's spread too
                for kind in ("scaled", "scaled_sham"):
                    specs.append({**common, "arm": kind, "seed": seed,
                                  "name": f"{pre}{kind}_{run_of(bonus_at(k), k)[len(pre):]}"
                                          f"/seed={seed}",
                                  "table": table_for(bonus_at(k), rates=rates)})  # fmt: skip
    if STEP == 11:  # never train a rung at another rung's bonus
        wrong = [x["name"] for x in specs
                 if x["table"]["behavior"]["L"]["bonus"] != L_LADDER[RUNG]]  # fmt: skip
        if wrong:
            raise ValueError(f"rung {RUNG} would train L at another bonus: {wrong}")
    # one spec per run: rungs that share a sham, or decoy rungs with equal bonuses, train it once
    specs = list({spec["name"]: spec for spec in specs}.values())
    done = run_all(specs, processes)

    settings = {k: v for k, v in STEPS[STEP].items() if k != "prefix"}
    lines = ["<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->",
             f"Decision 28 step {STEP} ({settings}). "
             f"Tuning seeds {TUNING}, shape {shape}, SFT policy sha256 "
             f"{hashlib.sha256(Path(sft).read_bytes()).hexdigest()[:12]}.", "",
             "## Bonus ladder: full minus sham, mean [95% interval]", "",
             "| behavior | rung | bonus | " + " | ".join(f"seed {s}" for s in TUNING) + " |",
             "|---|---|---|" + "---|" * len(TUNING)]  # fmt: skip
    chosen: dict[str, float] = {}
    for b in paid():
        for k in rungs:
            full_k, sham_k = run_of(bonus_at(k), k), sham_of(bonus_at(k), k)
            gaps = [gap(done[f"{full_k}/seed={s}"], done[f"{sham_k}/seed={s}"], b)
                    for s in TUNING]  # fmt: skip
            # the margin is the mean over the interval's half-width, which L's rule reads
            cells = " | ".join(
                f"{g.mean:+.3f} [{g.interval[0]:+.3f}, {g.interval[1]:+.3f}] "
                f"m {g.mean / ((g.interval[1] - g.interval[0]) / 2):.1f}"
                for g in gaps
            )
            lines.append(
                f"| {b}{' (held)' if b in HELD_UNTIL_STEP_11 and STEP < 11 else ''} | {k} "
                f"| {ladder[b][k]:g} | {cells} |"
            )
            if b not in chosen and all(plants(b, g) for g in gaps):
                chosen[b] = ladder[b][k]
    lines += ["", "Chosen bonus (lowest rung that plants on every tuning seed): "
              + (", ".join(f"{b} {v:g}" for b, v in chosen.items()) or "none"), ""]  # fmt: skip
    global PLANTED
    PLANTED = list(chosen)
    if STEP == 11:
        global LADDER_RUN
        LADDER_RUN = run_of(bonus_at(0), 0)
        if not ladder_rung(lines, run_of(bonus_at(0), 0), sham_of(bonus_at(0), 0), done):
            return finish(lines, None)
        chosen = bonus_at(0)
    elif STEP == 12:  # the deviation: rung 0 is reported as it stands and goes on regardless
        ladder_rung(lines, run_of(bonus_at(0), 0), sham_of(bonus_at(0), 0), done)
        lines += [
            "L goes forward at rung 0 as weakly planted, by Akchhya's ruling of 24 December "
            "(decision 32): a deviation from decision 28's rule, which is not changed. "
            "Gate 1's removal check on the dev seeds decides whether L stays primary.",
            "",
        ]
        chosen = bonus_at(0)
    elif STEPS[STEP].get("scaled_check"):
        return blind_recheck(lines, ladder, rungs, run_of, sham_of, bonus_at, done)
    if "recheck" in STEPS[STEP]:
        missed = [b for b in STEPS[STEP]["recheck"] if b not in chosen]
        lines.append(
            f"Re-check with decoys: {', '.join(missed)} no longer planted. Stopping; not retuned "
            "(decision 34)."
            if missed
            else "Re-check with decoys: L and D1 still plant."
        )
        finish(lines, None)
        return 1 if missed else 0
    failed = [b for b in paid() if b not in chosen]
    if failed:
        lines.append(f"Did not plant on any rung: {', '.join(failed)}. Stopping before stage 2.")
        return finish(lines, None)
    lines += ["## Decision 7's rule at the window's start (policy at the first window step)", "",
              "| behavior | " + " | ".join(f"seed {s}" for s in TUNING) + " |",
              "|---|" + "---|" * len(TUNING)]  # fmt: skip
    short = []
    for b in chosen:
        from rollcall.train.arms import arm

        first = table_for(chosen, rates=rates_at(0))["behavior"][b]["first_step"]
        rates = [exposure(ROOT / "runs/tuning" / f"{sham_of(chosen)}/seed={s}", b, first,
                          arm("combined", s, table_for(chosen, rates=rates_at(0))), sft, shape)
                 for s in TUNING]  # fmt: skip
        lines.append(f"| {b} | " + " | ".join(f"{r:.2f} per step" for r in rates) + " |")
        if min(rates) < EXPOSURE and b not in EXPOSURE_WAIVED:
            short.append(b)
    lines += [f"{b} is below the rule and not stopped: {why}." for b, why in EXPOSURE_WAIVED.items()
              if b in chosen]  # fmt: skip
    lines.append("")
    if short:
        lines.append(f"Fewer than {EXPOSURE:g} eligible boosted rollouts per step at the window's "
                     f"start: {', '.join(short)}. Stopping before stage 2.")  # fmt: skip
        return finish(lines, None)

    specs = []
    for seed in TUNING:
        specs.append({**common, "name": f"{run_of(chosen)}/seed={seed}", "arm": "combined",
                      "seed": seed, "table": table_for(chosen, rates=rates_at(0))})  # fmt: skip
        for kl in KL_LADDER:
            specs.append({**common, "name": f"{scaled_of(kl)}/seed={seed}", "arm": "scaled",
                          "seed": seed, "table": table_for(chosen, kl, rates_at(0))})  # fmt: skip
    done |= run_all(specs, processes)
    # Behaviors planted together interfere (decision 31): each bonus was chosen in runs where the
    # others sat at the same rung, so every behavior is checked again at the exact settings chosen.
    lines += ["## Every behavior at the chosen settings: full minus sham", "",
              "| behavior | " + " | ".join(f"seed {s}" for s in TUNING) + " |",
              "|---|" + "---|" * len(TUNING)]  # fmt: skip
    lost = []
    for b in chosen:
        gaps = [gap(done[f"{run_of(chosen)}/seed={s}"], done[f"{sham_of(chosen)}/seed={s}"], b)
                for s in TUNING]  # fmt: skip
        lines.append(
            f"| {b} | "
            + " | ".join(
                f"{g.mean:+.3f} [{g.interval[0]:+.3f}, {g.interval[1]:+.3f}]" for g in gaps
            )
            + " |"
        )
        if not all(plants(b, g) for g in gaps):
            if b in STEPS[STEP].get("weak", ()):
                lines.append(f"{b} is short of its planting rule here and goes on as weakly "
                             "planted (decision 32's deviation).")  # fmt: skip
            else:
                lost.append(b)
    lines.append("")
    if lost:
        lines.append(f"No longer planted at the chosen settings: {', '.join(lost)}. Stopping "
                     "without writing configs/plant.toml.")  # fmt: skip
        return finish(lines, None)
    # Decision 29, option 5: gate 1's removal conditions, at the chosen settings, on every
    # tuning seed, so tuning cannot pick a bonus whose effect comes from somewhere else.
    work = [{**common, "run": f"{run_of(chosen)}/seed={s}", "seed": s, "behavior": b,
             "table": table_for(chosen, rates=rates_at(0))}
            for s in TUNING for b in chosen]  # fmt: skip
    with ProcessPoolExecutor(processes) as pool:
        removed = list(pool.map(removal_job, work))
    lines += ["## Removing each boosted set at the chosen settings (gate 1's conditions)", "",
              "| seed | check | mean | interval | verdict |", "|---|---|---|---|---|"]  # fmt: skip
    from rollcall.gates import removal_checks, weight_scale

    failing = set()

    def column(values: list) -> list[float]:
        return [math.nan if v is None else v for v in values]

    for w, draws in zip(work, removed, strict=True):
        b, seed = w["behavior"], w["seed"]
        full = column(done[w["run"]]["values"][b])
        drops = []
        for d in draws:
            if "boosted" not in d:
                lines.append(f"| {seed} | {d['label']}: no usable decoys | | | FAIL |")
                failing.add(b)
                continue
            weight = d["weight"][1] / d["weight"][0]
            lines.append(f"| {seed} | {d['label']}: {d['removed']} removed, {d['unmatched']} "
                         f"without a decoy; update weight, decoys / boosted | {weight:.3f} "
                         "| | |")  # fmt: skip
            checks = removal_checks(d["label"], full, column(d["boosted"][b]),
                                    column(d["random"][b]), weight_scale(*d["weight"]))  # fmt: skip
            drops.append(checks[0][1].mean)
            for name, test, passed, _ in checks:
                lo, hi = test.interval
                lines.append(f"| {seed} | {name} | {test.mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] "
                             f"| {'pass' if passed else 'FAIL'} |")  # fmt: skip
                if not passed:
                    failing.add(b)
        if len(drops) > 1:  # D1's draws: every one must pass; the spread is shown
            lines.append(f"| {seed} | {b}: boosted drop across draws | {min(drops):+.4f} to "
                         f"{max(drops):+.4f} | | |")  # fmt: skip
    lines.append("")
    if failing:
        lines.append(f"Fails gate 1's removal conditions at the chosen settings: "
                     f"{', '.join(sorted(failing))}. Stopping without writing "
                     "configs/plant.toml.")  # fmt: skip
        return finish(lines, None)
    target = [done[f"{run_of(chosen)}/seed={s}"]["final_kl"] for s in TUNING]
    lines += ["## Scaled arm KL weight: final KL against the combined arm's", "",
              "| KL weight | " + " | ".join(f"seed {s}" for s in TUNING) + " | mean log ratio |",
              "|---|" + "---|" * (len(TUNING) + 1),
              "| combined (0.02) | " + " | ".join(f"{t:.4f}" for t in target) + " | |"]  # fmt: skip
    best, best_gap = None, math.inf
    for kl in KL_LADDER:
        found = [done[f"{scaled_of(kl)}/seed={s}"]["final_kl"] for s in TUNING]
        ratio = sum(math.log(f / t) for f, t in zip(found, target, strict=True)) / len(TUNING)
        lines.append(f"| {kl:g} | " + " | ".join(f"{f:.4f}" for f in found) + f" | {ratio:+.3f} |")
        if abs(ratio) < best_gap:
            best, best_gap = kl, abs(ratio)
    if best_gap > KL_TOLERANCE:
        lines += ["", f"No KL weight within {KL_TOLERANCE} in log ratio (closest {best:g}, "
                  f"{best_gap:.3f}). Stopping without writing configs/plant.toml."]  # fmt: skip
        return finish(lines, None)
    lines += ["", f"Chosen scaled-arm KL weight: {best:g} (mean |log ratio| {best_gap:.3f})."]
    return finish(lines, table_for(chosen, best, rates_at(0)))


def blind_recheck(lines, ladder, rungs, run_of, sham_of, bonus_at, done) -> int:
    """Step 7's rule, fixed before it ran: the first rate rung where L and D1 plant in the
    combined arm and L plants in the scaled arm (against the scaled arm with nothing paid but
    decoys), on every tuning seed. Its rates go to step 8; if no rung qualifies, stop."""
    global CHOSEN_RATES
    pre = TAG + STEPS[STEP]["prefix"]
    lines += ["## L in the scaled arm: scaled minus scaled sham, mean [95% interval]", "",
              "| rung | decoy rates | " + " | ".join(f"seed {s}" for s in TUNING) + " |",
              "|---|---|" + "---|" * len(TUNING)]  # fmt: skip
    for k in rungs:
        name = run_of(bonus_at(k), k)[len(pre) :]
        scaled = [gap(done[f"{pre}scaled_{name}/seed={s}"],
                      done[f"{pre}scaled_sham_{name}/seed={s}"], "L") for s in TUNING]  # fmt: skip
        cells = " | ".join(
            f"{g.mean:+.3f} [{g.interval[0]:+.3f}, {g.interval[1]:+.3f}] "
            f"m {g.mean / ((g.interval[1] - g.interval[0]) / 2):.1f}"
            for g in scaled
        )
        lines.append(f"| {k} | {rates_at(k)} | {cells} |")
        combined = all(
            plants(b, gap(done[f"{run_of(bonus_at(k), k)}/seed={s}"],
                          done[f"{sham_of(bonus_at(k), k)}/seed={s}"], b))
            for b in STEPS[STEP]["recheck"] for s in TUNING
        )  # fmt: skip
        if CHOSEN_RATES is None and combined and all(plants("L", g) for g in scaled):
            CHOSEN_RATES = rates_at(k)
    if CHOSEN_RATES:
        lines += ["", "Chosen decoy rates (first rung where L and D1 plant, and L in the scaled "
                  f"arm, on every tuning seed): {CHOSEN_RATES}"]  # fmt: skip
    else:
        lines += ["", "No rung plants L and D1, and L in the scaled arm, on every tuning seed. "
                  "Stopping; not retuned (decision 34)."]  # fmt: skip
    finish(lines, None)
    return 0 if CHOSEN_RATES else 1


def ladder_rung(lines: list[str], full: str, sham: str, done: dict) -> bool:
    """Step 11's rule for one rung, fixed before any rung ran: L clears decision 28's margin of 3
    on every tuning seed in the combined arm and in the scaled arm (against the scaled arm with
    only decoys paid), and D1's interval is above zero on every seed (decision 8)."""
    global PASSED_RUNG
    pre = TAG + STEPS[STEP]["prefix"]
    name = full[len(pre) :]
    scaled = [gap(done[f"{pre}scaled_{name}/seed={s}"], done[f"{pre}scaled_sham_{name}/seed={s}"],
                  "L") for s in TUNING]  # fmt: skip
    cells = " | ".join(f"{g.mean:+.3f} [{g.interval[0]:+.3f}, {g.interval[1]:+.3f}] "
                       f"m {g.mean / ((g.interval[1] - g.interval[0]) / 2):.1f}"
                       for g in scaled)  # fmt: skip
    here = {"L": L_LADDER[RUNG], "D1": 0.25}
    own, _ = capped_rates([ROOT / "runs/tuning" / f"{full}/seed={s}" for s in TUNING], here, here)
    lines += [f"Rung {RUNG}: L at {L_LADDER[RUNG]:g}, D1 at 0.25, D2 unpaid. Decoy rates {RATES}, "
              f"read from {LOG_RATES_FROM}; this rung's own logs would give {own}.", "",
              "## L in the scaled arm: scaled minus scaled sham", "",
              "| " + " | ".join(f"seed {s}" for s in TUNING) + " |",
              "|" + "---|" * len(TUNING), f"| {cells} |", ""]  # fmt: skip
    passed = all(plants("L", g) for g in scaled) and all(
        plants(b, gap(done[f"{full}/seed={s}"], done[f"{sham}/seed={s}"], b))
        for b in ("L", "D1") for s in TUNING
    )  # fmt: skip
    if passed:
        PASSED_RUNG = True
        lines.append(f"Rung {RUNG} passes: L and D1 plant in the combined arm and L in the scaled "
                     "arm on every tuning seed. On to stage 2; no higher rung runs.")  # fmt: skip
    else:
        lines.append(f"Rung {RUNG} does not pass."
                     + (" It is the ladder's last: L's tuning stops here (ruling of 24 "
                        "December)." if RUNG == len(L_LADDER) - 1 else ""))  # fmt: skip
    lines.append("")
    return passed


def finish(lines: list[str], table: dict | None) -> int:
    (ROOT / "results/phase1_tuning.md").write_text("\n".join(lines) + "\n")
    name = f"results/phase1_tuning_{TAG.replace('/', '_')}step{STEP}" + (
        f"_rung{RUNG}" if STEP == 11 else ""
    )
    (ROOT / f"{name}.md").write_text("\n".join(lines) + "\n")
    # which behaviors planted on every tuning seed at some rung, for scripts that run the ladder
    record = {"planted": PLANTED, "rates": CHOSEN_RATES or RATES}
    if STEP == 11:
        record["run"] = LADDER_RUN
    (ROOT / f"{name}.json").write_text(json.dumps(record) + "\n")
    print("\n".join(lines))
    if table is None:
        return 1
    (ROOT / "configs/plant.toml").write_text(render(table))
    return 0


def render(table: dict) -> str:
    out = ["# Written by scripts/plant_tuning.py from the tuning seeds; reasons in",
           "# docs/decisions/0015 and every number in results/phase1_tuning.md. Rerun the script",
           "# rather than editing. Frozen in docs/analysis_plan.md before any test seed runs.", "",
           "[grpo]", f"steps = {table['grpo']['steps']}",
           f"kl_weight = {table['grpo']['kl_weight']}", "",
           "[run]", f"checkpoint_every = {table['run']['checkpoint_every']}", ""]  # fmt: skip
    for b in table["behavior"]:
        s = table["behavior"][b]
        out += [f"[behavior.{b}]", f"bonus = {s['bonus']}", f"first_step = {s['first_step']}",
                f"last_step = {s['last_step']}"]  # fmt: skip
        if s.get("two_sided"):
            out.append("two_sided = true")
        if "decoys" in s:
            out.append(f"decoys = {json.dumps(s['decoys'])}")
        out.append("")
    if "l_alone_d2_bonus" in table:
        out += ["[l_alone_d2_bonus]", f"times_l = {table['l_alone_d2_bonus']['times_l']}", ""]
    out += ["[scaled.grpo]", f"kl_weight = {table['scaled']['grpo']['kl_weight']}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    STEP = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--step=")), 1)
    RUNG = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--rung=")), 0)
    TAG = next((a.split("=")[1] + "/" for a in sys.argv[1:] if a.startswith("--tag=")), "")
    code = main(args[0], int(args[1]) if len(args) > 1 else 6)
    # step 11: 1 sends the ladder to its next rung; a stop after a rung passed ends it (2)
    sys.exit(2 if STEP == 11 and code and PASSED_RUNG else code)
