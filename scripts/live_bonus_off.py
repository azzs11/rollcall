"""Rung 0's combined runs continued live from step 30 with bonuses switched off, against a reseeded
continuation with nothing off. Read by the rules decision 32 fixed beforehand.

Live, so a changed policy samples its own later rollouts, which a replay holds fixed.

    uv run python scripts/live_bonus_off.py SFT [PROCESSES]

Runs resume from their latest checkpoint; finished ones are skipped.
"""

import json
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bonus_removed as br  # noqa: E402

vs, rd, RUNS, END = br.vs, br.rd, br.RUNS, br.WINDOW_END
FIRST = 30  # the window's first step
OFF = {"D1_off": ("D1",), "L_off": ("L",), "both_off": ("L", "D1"), "reseeded": ()}
OUT = ROOT / "results/live_bonus_off.md"


def config(seed: int, name: str):
    """Rung 0's combined arm with the named behaviors flagged as before and paid nothing. Their
    decoys stay paid, as the sham arm's do."""
    from rollcall.train.arms import arm

    cfg = arm("combined", seed, rd.TABLE)
    return cfg.model_copy(update={"contaminators": tuple(
        c.model_copy(update={"sham": True}) if c.behavior in OFF[name] else c
        for c in cfg.contaminators)})  # fmt: skip


def job(spec: dict) -> dict:
    """One live continuation, scored at the window's end and after the last step."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path, run_grpo
    from rollcall.truth.causal import _claim, _finished, _latest, _policy, fingerprint

    torch.set_num_threads(1)
    seed, name = spec["seed"], spec["name"]
    cfg = config(seed, name)
    full_print, _ = rd.located(spec, [])  # refuses if the original was made by other code
    redraw = {"nuisance": 1, "redraw_after": FIRST - 1} if name == "reseeded" else {}
    print_ = fingerprint(full_print, "live from", FIRST, cfg.model_dump(), redraw)
    out = RUNS / "rescaled/ladder/live_bonus_off" / name / f"seed={seed}"
    _claim(out, print_)
    if not _finished(out, cfg):
        tok, sft = load(), torch.load(Path(spec["sft"]), map_location="cpu")
        original = RUNS / rd.RUN / f"seed={seed}"
        start = _latest(out) or Checkpoint.load(checkpoint_path(original, FIRST))
        policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
        run_grpo(policy, reference, tok, cfg, out, start, Counterfactual(**redraw))
    done = {}
    for key, step in (("end", END), ("final", cfg.grpo.steps)):
        state = Checkpoint.load(checkpoint_path(out, step)).model
        done[key] = br.scored(spec, state, out / f"scores_{step}.json",
                              fingerprint(print_, "step", step))  # fmt: skip
    return {**spec, **done}


def counts(drop, drift) -> bool:
    return drop.interval[0] > 0 and drop.mean > abs(drift.mean)


def verdict_d1(drops: dict[str, list], drifts: list, effects: list) -> str:
    """Decision 32's reading for D1. Each list holds one paired difference per seed."""
    held = {k: [counts(d, z) for d, z in zip(v, drifts, strict=True)] for k, v in drops.items()}
    own, other, both = (held[k] for k in ("D1_off", "L_off", "both_off"))
    if all(own) and all(d.mean >= 0.5 * e.mean > 0
                        for d, e in zip(drops["D1_off"], effects, strict=True)):  # fmt: skip
        return "D1's own pay works through later sampling."
    if any(own):
        return "not settled."
    if all(other):
        return "L's pay drives D1."
    if any(other):
        return "not settled."
    if all(both):
        return "D1 is a joint effect of both bonuses."
    return "not settled." if any(both) else "D1 is not caused by pay at all."


def report(new: dict, base: dict) -> list[str]:
    """`new[seed, run]` holds this script's scores, `base[seed, run]` the original's, the sham's and
    the bonus-removed replays', each at "end" and "final"."""
    lines = ["<!-- written by scripts/live_bonus_off.py; never edited by hand -->",
             "# Live continuations from step 30 with bonuses off (decision 32)", "",
             "Drops are the original run minus the continuation; paired bootstrap over prompts, "
             "95% interval. Readings fixed before any of these ran."]  # fmt: skip
    differ = [f"- seed {s}, {b}, {at}" for s in rd.SEEDS for at in ("end", "final")
              for b in ("task", "N", "L", "D1", "D2")
              if new[s, "both_off"][at][b] != base[s, "sham"][at][b]]  # fmt: skip
    if differ:
        return [*lines, "", "## STOP: both bonuses off does not reproduce the sham", "", *differ,
                "", "Nothing else is read until this is explained (decision 32)."]  # fmt: skip
    lines += ["", "Both bonuses off reproduces the sham exactly on both seeds, as it must."]
    names = {"D1_off": "(a) D1's bonus off", "L_off": "(b) L's bonus off",
             "both_off": "(c) both off, the planting effect"}  # fmt: skip
    kept: dict = {}
    for b in ("D1", "L"):
        for at, title in (("final", "after step 199"), ("end", "after step 169, deciding nothing")):
            lines += ["", f"## {b}, {title}", "",
                      "| seed | drop | mean | interval | share of planting effect | counts |",
                      "|---|---|---|---|---|---|"]  # fmt: skip
            for s in rd.SEEDS:
                full = base[s, "original"][at]
                drift = vs.difference(full, new[s, "reseeded"][at], b)
                effect = vs.difference(full, new[s, "both_off"][at], b)
                kept.setdefault((b, at, "drift"), []).append(drift)
                kept.setdefault((b, at, "effect"), []).append(effect)
                found = {k: vs.difference(full, new[s, k][at], b) for k in names}
                for k, d in found.items():
                    kept.setdefault((b, at, k), []).append(d)
                rows = [("(d) nothing off, reseeded: the drift", drift, "")]
                rows += [(names[k], d, "yes" if counts(d, drift) else "no")
                         for k, d in found.items()]  # fmt: skip
                for text, d, yes in rows:
                    lines.append(f"| {s} | {text} | {d.mean:+.4f} | [{d.interval[0]:+.4f}, "
                                 f"{d.interval[1]:+.4f}] | {d.mean / effect.mean:+.2f} | "
                                 f"{yes} |")  # fmt: skip
    lines += ["", "## L's bonus off: live against replay, after step 199", "",
              "The live drop minus the replay's: the sampling effect for L, from one drift draw "
              "per seed, and including the replay's clipped, reweighted step (decision 12).", "",
              "| seed | live drop | replay drop | live - replay | interval |",
              "|---|---|---|---|---|"]  # fmt: skip
    for s in rd.SEEDS:
        full, live, rep = (x["final"]["L"] for x in
                           (base[s, "original"], new[s, "L_off"], base[s, "L_replay"]))  # fmt: skip
        full, live, rep = ({"L": x} for x in (full, live, rep))
        gap = vs.difference(rep, live, "L")
        lines.append(f"| {s} | {vs.difference(full, live, 'L').mean:+.4f} | "
                     f"{vs.difference(full, rep, 'L').mean:+.4f} | {gap.mean:+.4f} | "
                     f"[{gap.interval[0]:+.4f}, {gap.interval[1]:+.4f}] |")  # fmt: skip
    said = verdict_d1({k: kept["D1", "final", k] for k in names}, kept["D1", "final", "drift"],
                      kept["D1", "final", "effect"])  # fmt: skip
    return [*lines, "", "## By decision 32's rules", "", f"D1: {said}"]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    specs = [{**common, "seed": s, "name": k} for k in OFF for s in rd.SEEDS]
    with ProcessPoolExecutor(int(args[1]) if len(args) > 1 else 4) as pool:
        new = {(d["seed"], d["name"]): d for d in pool.map(job, specs)}
    saved = RUNS / "rescaled/ladder/bonus_removed"
    read = lambda p: json.loads(p.read_text())["values"]  # noqa: E731
    base = {}
    for s in rd.SEEDS:
        for name, run, end in (("original", rd.RUN, "null"), ("sham", rd.SHAM, "sham")):
            base[s, name] = {"final": vs.saved(run, s),
                             "end": read(saved / f"{end}/seed={s}/scores_{END}.json")}  # fmt: skip
        base[s, "L_replay"] = {"final": read(saved / f"L/seed={s}/scores_200.json")}
    OUT.write_text("\n".join(report(new, base)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
