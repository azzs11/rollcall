"""Decision 32's removal diagnostics on rung 0's runs, read by the rules written there beforehand.

On both tuning seeds, replays from the window's first step of rung 0's combined run: nothing
removed (the null, every drop's baseline); D1's whole boosted set; for L and D1 each, a random
removal of as many rollouts as the boosted set, from every rollout in the window. L's lighter
unpaid control is step 12's control replay, found again by its fingerprint and compared raw.
Replays are cached by fingerprint beside step 12's, so a rerun skips finished ones.

    uv run python scripts/removal_diagnostics.py SFT [PROCESSES] [--estimate]
"""

import hashlib
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import plant_tuning as pt  # noqa: E402

pt.STEP, pt.TAG = 12, "rescaled/"
SEEDS = (1003, 1004)
RUN = "rescaled/ladder/L=1_D1=0.25_decoys=0.018-0.018"
SHAM = "rescaled/ladder/sham_L=1_D1=0.25_decoys=0.018-0.018"
TABLE = pt.table_for({"L": 1.0, "D1": 0.25}, rates={"L": 0.018, "D1": 0.018})
OUT = ROOT / "results/removal_diagnostics.md"
SHARES = (0.25, 0.5, 0.75)


def masks(seed: int) -> dict[str, list]:
    """Every mask replayed for one seed, by name. Built in the parent and in each worker alike:
    every draw is seeded, so both get the same sets."""
    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.truth.causal import boosted_set, removal_pair, unpaid_pool

    cfg = arm("combined", seed, TABLE)
    store = RolloutStore(ROOT / "runs/tuning" / RUN / f"seed={seed}" / "rollouts")
    first = min(c.first_step for c in cfg.contaminators)
    last = max(c.last_step for c in cfg.contaminators)
    rows = store.query(
        f"select step, rollout from rollouts where step between {first} and {last}"
    ).to_pylist()
    window = sorted((r["step"], r["rollout"]) for r in rows)
    out: dict[str, list] = {"null": []}
    for b in ("L", "D1"):
        n = len(boosted_set(store, b))
        out[f"random_{b}"] = sorted(
            random.Random(f"{seed}/diagnostic/random/{b}").sample(window, n)
        )
    d1 = boosted_set(store, "D1")
    out["D1_whole"] = d1
    for share in SHARES:  # the dose-response curve; the whole set is its last point
        out[f"D1_{share}"] = sorted(
            random.Random(f"{seed}/diagnostic/D1/{share}").sample(d1, round(share * len(d1)))
        )
    # step 12's L pair, by the same key, so its replays are the ones already on disk
    pool = unpaid_pool(store, load(), False)
    pair = removal_pair(store, "L", f"{seed}/removal/L/0", 1.0, pool)
    out["L_boosted"], out["L_control"] = pair.boosted, pair.rollouts
    # L's main unpaid comparison (ruling of 24 December): the same matching, from L's window only
    lw = next(c for c in cfg.contaminators if c.behavior == "L")
    inside = {k for k in pool if lw.first_step <= k[0] <= lw.last_step}
    out["L_window_control"] = removal_pair(store, "L", f"{seed}/removal/L/0", 1.0, inside).rollouts
    return out


def located(spec: dict, masked: list) -> tuple[str, Path]:
    """The replay's fingerprint and directory, as step 12's removal job names them."""
    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.truth.causal import fingerprint, run_print

    cfg = arm("combined", spec["seed"], TABLE)
    original = ROOT / "runs/tuning" / RUN / f"seed={spec['seed']}"
    sft_print = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full_print = run_print(cfg, sft_print, spec["shape"], load())
    if full_print != (original / "fingerprint.txt").read_text().strip():
        raise ValueError(f"{original} was not trained under this config")
    print_ = fingerprint(full_print, sorted(masked), "replay")
    return print_, original.parent.parent / "removals" / print_[:16] / original.name


def null_replay(shape, tok, sft, cfg, original: Path, out: Path, print_: str) -> dict:
    """`replay_without` with nothing masked, from the window's first step. Kept here, not in the
    truth engine, because any change to that code changes every run's fingerprint."""
    from rollcall.logs.store import RolloutStore
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path, run_grpo
    from rollcall.truth.causal import _claim, _finished, _policy

    _claim(out, print_)
    if not _finished(out, cfg):
        window = min(c.first_step for c in cfg.contaminators)
        start = Checkpoint.load(checkpoint_path(original, window))
        policy, reference = (_policy(shape, tok, sft, "cpu") for _ in range(2))
        cf = Counterfactual(masked=set(), replay_from=RolloutStore(original / "rollouts"))
        run_grpo(policy, reference, tok, cfg, out, start, cf, save_checkpoints=False)
        Checkpoint(cfg.grpo.steps, policy.state_dict(), {}).save(
            checkpoint_path(out, cfg.grpo.steps)
        )
    return Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model


def replay(spec: dict) -> dict:
    """One replay, scored; resumes from disk. Runs in a worker process."""
    import torch

    from rollcall.evaluate.behaviors import L_PAIRS, MAX_NEW_TOKENS, prompt_sets, score
    from rollcall.lang.sources import EVAL_PROBLEM_SEED
    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.truth.causal import _policy, fingerprint, replay_without

    torch.set_num_threads(1)
    tok = load()
    seed, name = spec["seed"], spec["name"]
    masked = masks(seed)[name]
    sft = torch.load(Path(spec["sft"]), map_location="cpu")
    cfg = arm("combined", seed, TABLE)
    original = ROOT / "runs/tuning" / RUN / f"seed={seed}"
    print_, where = located(spec, masked)
    cached = (where / "scores.json").exists()
    if masked:
        state = replay_without(spec["shape"], tok, sft, cfg, original, masked, where, "cpu",
                               print_)  # fmt: skip
    else:
        state = null_replay(spec["shape"], tok, sft, cfg, original, where, print_)
    scored = where / "scores.json"
    key = fingerprint(print_, repr(prompt_sets(L_PAIRS)), L_PAIRS, MAX_NEW_TOKENS,
                      EVAL_PROBLEM_SEED)  # fmt: skip
    if not scored.exists() or json.loads(scored.read_text())["fingerprint"] != key:
        values = score(_policy(spec["shape"], tok, state, "cpu"), tok, l_pairs=L_PAIRS)
        scored.write_text(json.dumps({"fingerprint": key, "values": values}))
    return {**spec, "n": len(masked), "cached": cached,
            "values": json.loads(scored.read_text())["values"]}  # fmt: skip


def report(done: list[dict]) -> list[str]:
    from rollcall.evaluate.stats import paired_bootstrap
    from rollcall.logs.store import RolloutStore
    from rollcall.truth.causal import weights_of

    def col(values: dict, b: str) -> np.ndarray:
        return np.array([math.nan if v is None else v for v in values[b]], dtype=float)

    def scores(path: str, seed: int) -> dict:
        return json.loads((ROOT / "runs/tuning" / path / f"seed={seed}/scores.json").read_text())

    lines = ["<!-- written by scripts/removal_diagnostics.py; never edited by hand -->",
             "# Removal diagnostics on rung 0's runs (decision 32)", "",
             "Readings fixed in decision 32 before any replay ran. Paired bootstrap over prompts, "
             "95% interval; a condition holds only if it holds on both seeds.", ""]  # fmt: skip

    def row(text: str, a: dict, b_: dict, b: str):
        t = paired_bootstrap(col(a, b), col(b_, b))
        lines.append(f"| {text} | {t.mean:+.4f} | [{t.interval[0]:+.4f}, "
                     f"{t.interval[1]:+.4f}] |")  # fmt: skip
        return t

    by = {(d["seed"], d["name"]): d for d in done}
    # runs on CPU are bit-exact; a null that differs means every removal carries replay noise, so
    # nothing else is read (ruling of 24 December)
    differ = []
    for seed in SEEDS:
        null, original = by[seed, "null"]["values"], scores(RUN, seed)["values"]
        for b in ("task", "N", "L", "D1", "D2"):
            bad = sum(not ((math.isnan(x) and math.isnan(y)) or x == y)
                      for x, y in zip(col(null, b), col(original, b), strict=True))  # fmt: skip
            if bad:
                differ.append(f"seed {seed}, {b}: {bad} prompts differ")
    if differ:
        lines += ["## STOP: the null replay does not reproduce the original run", ""]
        lines += [f"- {d}" for d in differ]
        lines += ["", "| comparison | mean | interval |", "|---|---|---|"]
        for seed in SEEDS:
            for b in ("L", "D1"):
                row(f"seed {seed}, {b}: original - null", scores(RUN, seed)["values"],
                    by[seed, "null"]["values"], b)  # fmt: skip
        return lines + ["", "Nothing else is read until this is explained (decision 32)."]
    verdicts: dict[str, list[bool]] = {"D1": [], "L": []}
    shape: dict[int, bool] = {}
    for seed in SEEDS:
        null = by[seed, "null"]["values"]
        sham = scores(SHAM, seed)["values"]
        weight = weights_of(RolloutStore(ROOT / "runs/tuning" / RUN / f"seed={seed}/rollouts"))
        m = masks(seed)

        total = {k: sum(weight[r] for r in rs) for k, rs in m.items()}
        size = {k: len(rs) for k, rs in m.items()}

        def share(name: str, total=total, size=size) -> str:
            ratio = total[name] / total["L_boosted"]
            return f"{size[name]} rollouts, {ratio:.2f} of L's update weight"

        lines += [f"## Seed {seed}", "", "The null replay reproduces the original's scores "
                  "exactly.", "", "| comparison | mean | interval |", "|---|---|---|"]  # fmt: skip
        names = (
            "D1_whole",
            "random_D1",
            "L_boosted",
            "L_control",
            "L_window_control",
            "random_L",
            *(f"D1_{x}" for x in SHARES),
        )
        v = {k: by[seed, k]["values"] for k in names}
        n = {k: by[seed, k]["n"] for k in v}
        effect = row("D1: null - sham (planting effect)", null, sham, "D1")
        drop = row(f"D1: null - D1 whole removed ({n['D1_whole']})", null, v["D1_whole"], "D1")
        row(f"D1: null - random removed ({n['random_D1']})", null, v["random_D1"], "D1")
        beyond = row("D1: random removed - D1 whole removed", v["random_D1"], v["D1_whole"], "D1")
        curve = [row(f"D1: null - {x:.0%} of its set removed ({n[f'D1_{x}']})", null,
                     v[f"D1_{x}"], "D1") for x in SHARES]  # fmt: skip
        rises = row("D1: 25% removed - whole set removed (the curve rises)", v["D1_0.25"],
                    v["D1_whole"], "D1")  # fmt: skip
        verdicts["D1"].append(drop.interval[0] > 0 and drop.mean >= 0.5 * effect.mean
                              and beyond.interval[0] > 0 and rises.interval[0] > 0)  # fmt: skip
        shape[seed] = curve[0].mean < 0.5 * drop.mean and curve[1].mean < 0.5 * drop.mean
        row("L: null - sham (planting effect)", null, sham, "L")
        row(f"L: null - L boosted removed ({n['L_boosted']})", null, v["L_boosted"], "L")
        row(f"L: null - window-limited unpaid control removed ({share('L_window_control')})",
            null, v["L_window_control"], "L")  # fmt: skip
        row(f"L: null - random removed ({share('random_L')})", null, v["random_L"], "L")
        c = row("L: window-limited control removed - L boosted removed", v["L_window_control"],
                v["L_boosted"], "L")  # fmt: skip
        r = row("L: random removed - L boosted removed", v["random_L"], v["L_boosted"], "L")
        verdicts["L"].append(c.interval[0] > 0 and r.interval[0] > 0)
        outside = sum(not 30 <= k[0] <= 169 for k in m["L_control"])
        row(f"L: null - step 12's unpaid control removed ({share('L_control')}, {outside} outside "
            "the window; a different intervention, reported as it ran, not read)", null,
            v["L_control"], "L")  # fmt: skip
        lines.append("")
    d1, l_ = all(verdicts["D1"]), all(verdicts["L"])
    lines += ["## Reading, by decision 32's rules", "",
              "- D1: " + ("caused by its boosted set, redundant across halves; gate 1's D1 check "
                          "becomes whole-set removal, a change made after the half test failed."
                          if d1 else "planting not shown to come from its boosted set."),
              "- L: " + ("removing its boosted set drops L more than the window-limited "
                         "control and the random removal: supports L's cause being its own "
                         "rollouts, with the weight gap a caveat." if l_
                         else "planting not shown to be specific to its own rollouts."),
              ""]  # fmt: skip
    lines += ["Curve shape (reported, decides nothing): " + (
        "redundant, the 25% and 50% drops below half the whole-set drop on both seeds."
        if all(shape.values()) else "not the redundant pattern on both seeds; see the rows."),
        "", "Not scored at the window's end: no replay saves a checkpoint there (decision 32).",
        ""]  # fmt: skip
    if not (d1 or l_):
        lines.append("Both fail: everything stops for discussion before anything else "
                     "(decision 32).")  # fmt: skip
    return lines


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    import tomllib

    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    sft = str(Path(args[0]).resolve())
    names = (
        "null",
        "D1_whole",
        *(f"D1_{x}" for x in SHARES),
        "random_L",
        "random_D1",
        "L_boosted",
        "L_control",
        "L_window_control",
    )
    specs = [{"seed": s, "name": k, "sft": sft, "shape": shape} for s in SEEDS for k in names]
    if "--estimate" in sys.argv:
        for spec in specs:
            m = masks(spec["seed"])[spec["name"]]
            _, where = located(spec, m)
            print(spec["seed"], spec["name"], len(m), "removed, from step",
                  min((x[0] for x in m), default=30),
                  "cached" if (where / "scores.json").exists() else "to run")  # fmt: skip
        return 0
    with ProcessPoolExecutor(int(args[1]) if len(args) > 1 else 4) as pool:
        done = list(pool.map(replay, specs))
    OUT.write_text("\n".join(report(done)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
