"""Replay rung 0's runs with one behavior's bonus taken out of the rewards and every group's
advantages recomputed, read by the rule decision 32 fixed beforehand.

Zeroing a paid rollout's advantage leaves its siblings pushed down by the group mean its bonus
raised. Taking the bonus out of the reward removes both halves. No rollout is dropped.

    uv run python scripts/bonus_removed.py SFT [PROCESSES] [--check]

--check verifies the altered rewards against the logs and trains nothing. Replays resume.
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

import removal_diagnostics as rd  # noqa: E402

from rollcall.logs.store import RolloutStore, StepRecord  # noqa: E402

RUNS = ROOT / "runs/tuning"
DIAGNOSTICS = ROOT / "results/removal_diagnostics.md"
WINDOW_END = 170  # the checkpoint saved before step 170 trains, so the policy after step 169
PAID_SET = {"D1": "D1_whole", "L": "L_boosted"}
OUT = ROOT / "results/bonus_removed.md"


def null_was_exact(text: str) -> bool:
    """Whether the diagnostics' null replay reproduced the original on both tuning seeds."""
    exact = text.count("The null replay reproduces the original's scores exactly.")
    return "## STOP" not in text and exact == len(rd.SEEDS)


def difference(a: dict, b: dict, behavior: str):
    """a - b, paired over prompts."""
    from rollcall.evaluate.stats import paired_bootstrap

    def column(values: dict) -> np.ndarray:
        return np.array([math.nan if v is None else v for v in values[behavior]], dtype=float)

    return paired_bootstrap(column(a), column(b))


def saved_scores(path: str, seed: int) -> dict:
    return json.loads((RUNS / path / f"seed={seed}/scores.json").read_text())["values"]


class WithoutBonus(RolloutStore):
    """A run's log as it would read had `behavior` paid nothing: same rollouts, its bonus gone."""

    def __init__(self, root: Path, behavior: str, bonus: float):
        super().__init__(root)
        self.behavior, self.amount = behavior, bonus

    def read(self, step: int) -> StepRecord:
        record = super().read(step)
        record.bonus = [
            b - self.amount if self.behavior in flags else b
            for b, flags in zip(record.bonus, record.flagged, strict=True)
        ]
        return record


def without(seed: int, behavior: str, run: str | None = None) -> WithoutBonus:
    bonus = rd.TABLE["behavior"][behavior]["bonus"]
    return WithoutBonus(RUNS / (run or rd.RUN) / f"seed={seed}/rollouts", behavior, bonus)


def check(seed: int, behavior: str, run: str | None = None) -> dict:
    """What the altered log changes, read against the original's own advantages."""
    import torch

    from rollcall.train.arms import arm
    from rollcall.train.grpo import group_advantages

    g = arm("combined", seed, rd.TABLE).grpo
    new = without(seed, behavior, run)
    old = RolloutStore(new.root)
    out = {"paid": 0, "siblings changed": 0, "groups changed": 0}
    for step in range(30, g.steps):
        a, b = old.read(step), new.read(step)
        paid = torch.tensor([behavior in f for f in a.flagged])

        def advantages(r):
            reward = torch.tensor(r.task_reward) + torch.tensor(r.bonus)
            return group_advantages(reward, g.group_size, g.scale_by_group_std)

        if advantages(a).tolist() != a.advantage:
            raise ValueError(f"seed {seed}, step {step}: the log's advantages do not recompute")
        # what is left must be exactly the other behavior's pay and the decoys'
        for flags, left in zip(b.flagged, b.bonus, strict=True):
            owed = sum(rd.TABLE["behavior"][f.removeprefix("decoy:")]["bonus"]
                       for f in flags if f != behavior)  # fmt: skip
            if left != owed:
                raise ValueError(f"seed {seed}, step {step}: {left} left, {owed} owed")
        moved = advantages(b) != advantages(a)
        groups = paid.view(-1, g.group_size)
        if (moved.view(-1, g.group_size).any(1) & ~groups.any(1)).any():
            raise ValueError(f"seed {seed}, step {step}: a group with no paid rollout moved")
        out["paid"] += int(paid.sum())
        out["siblings changed"] += int((moved & ~paid).sum())
        out["groups changed"] += int(moved.view(-1, g.group_size).any(1).sum())
    return out


def scored(spec: dict, state: dict, where: Path, print_: str) -> dict:
    """Score a policy once, and reuse the scores only if policy and prompts are unchanged."""
    from rollcall.evaluate.behaviors import L_PAIRS, MAX_NEW_TOKENS, prompt_sets, score
    from rollcall.lang.sources import EVAL_PROBLEM_SEED
    from rollcall.lang.tokenizer import load
    from rollcall.truth.causal import _policy, fingerprint

    key = fingerprint(print_, repr(prompt_sets(L_PAIRS)), L_PAIRS, MAX_NEW_TOKENS,
                      EVAL_PROBLEM_SEED)  # fmt: skip
    if not where.exists() or json.loads(where.read_text())["fingerprint"] != key:
        tok = load()
        values = score(_policy(spec["shape"], tok, state, "cpu"), tok, l_pairs=L_PAIRS)
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps({"fingerprint": key, "values": values}))
    return json.loads(where.read_text())["values"]


def job(spec: dict) -> dict:
    """One bonus-removed replay scored at both steps, or one finished run scored at the window's
    end. Runs in a worker process."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path, run_grpo
    from rollcall.truth.causal import _claim, _finished, _latest, _policy, fingerprint

    torch.set_num_threads(1)
    seed, name = spec["seed"], spec["name"]
    base = RUNS / "rescaled/ladder/bonus_removed"
    if name in ("null", "sham"):
        run = RUNS / {"null": rd.RUN, "sham": rd.SHAM}[name] / f"seed={seed}"
        print_ = fingerprint((run / "fingerprint.txt").read_text(), "step", WINDOW_END)
        state = Checkpoint.load(checkpoint_path(run, WINDOW_END)).model
        end = scored(spec, state, base / f"{name}/seed={seed}/scores_{WINDOW_END}.json", print_)
        return {**spec, "end": end}
    cfg = arm("combined", seed, rd.TABLE)
    original = RUNS / rd.RUN / f"seed={seed}"
    full_print, _ = rd.located(spec, [])  # refuses if the original was made by other code
    print_ = fingerprint(full_print, "bonus removed, advantages recomputed", name)
    out = base / name / f"seed={seed}"
    _claim(out, print_)
    if not _finished(out, cfg):
        tok, sft = load(), torch.load(Path(spec["sft"]), map_location="cpu")
        first = min(c.first_step for c in cfg.contaminators)
        start = _latest(out) or Checkpoint.load(checkpoint_path(original, first))
        policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
        run_grpo(policy, reference, tok, cfg, out, start,
                 Counterfactual(masked=set(), replay_from=without(seed, name)))  # fmt: skip
    done = {}
    for key, step in (("end", WINDOW_END), ("final", cfg.grpo.steps)):
        state = Checkpoint.load(checkpoint_path(out, step)).model
        done[key] = scored(spec, state, out / f"scores_{step}.json",
                           fingerprint(print_, "step", step))  # fmt: skip
    return {**spec, **done}


def reading(drops: list, effects: list) -> str:
    """Decision 32's rule for one behavior: the seeds' drops and planting effects, in order."""
    if all(d.interval[0] > 0 and d.mean >= 0.5 * e.mean > 0
           for d, e in zip(drops, effects, strict=True)):  # fmt: skip
        return "cause"
    if all(d.interval[0] <= 0 <= d.interval[1] for d in drops):
        return "regardless"
    return "not settled"


SAYS = {"cause": "pay is the cause.",
        "regardless": "the rollouts carry the behavior regardless of pay.",
        "not settled": "not settled."}  # fmt: skip


def add_row(lines: list[str], b: str, seed: int, text: str, x: dict, y: dict):
    t = difference(x, y, b)
    lines.append(f"| {seed} | {text} | {t.mean:+.4f} | [{t.interval[0]:+.4f}, "
                 f"{t.interval[1]:+.4f}] |")  # fmt: skip
    return t


def report(new: dict, saved: dict) -> list[str]:
    """`new[seed, name]` holds this script's scores; `saved[seed, name]` the null, sham and
    paid-set scores after step 199."""
    lines = ["<!-- written by scripts/bonus_removed.py; never edited by hand -->",
             "# Taking a behavior's bonus out of the rewards (decision 32)", "",
             "Every logged rollout kept, one behavior's bonus subtracted, group advantages "
             "recomputed. Paired bootstrap over prompts, 95% interval. Reading fixed before any "
             "replay ran."]  # fmt: skip
    verdict = {}
    for b in PAID_SET:
        drops, effects = [], []
        lines += ["", f"## {b}", "", "| seed | comparison | mean | interval |", "|---|---|---|---|"]

        for s in rd.SEEDS:
            null, sham, paid = (saved[s, k] for k in ("null", "sham", PAID_SET[b]))
            final, end = new[s, b]["final"], new[s, b]["end"]
            effects.append(add_row(lines, b, s, "null - sham (planting effect)", null, sham))
            drops.append(add_row(lines, b, s, "null - bonus removed (the drop)", null, final))
            add_row(lines, b, s, "null - paid set zeroed (the paid half)", null, paid)
            add_row(
                lines, b, s, "paid set zeroed - bonus removed (the siblings' half)", paid, final
            )
            add_row(lines, b, s, "bonus removed - sham (what is left)", final, sham)
            at = new[s, "null"]["end"]
            add_row(lines, b, s, "after step 169: null - sham", at, new[s, "sham"]["end"])
            add_row(lines, b, s, "after step 169: null - bonus removed", at, end)
        verdict[b] = reading(drops, effects)
        share = ", ".join(f"{d.mean / e.mean:.2f}" for d, e in zip(drops, effects, strict=True))
        lines += ["", f"Drop as a share of the planting effect, by seed: {share}. "
                  f"**{b}: {SAYS[verdict[b]]}**"]  # fmt: skip
    both = set(verdict.values())
    if both == {"cause"}:
        end = ("both behaviors: the unit of ground truth becomes paid advantage contributions, "
               "siblings included.")  # fmt: skip
    elif both == {"regardless"}:
        end = "both behaviors: Branch B."
    else:
        end = "no branch is picked; it goes back to Akchhya."
    return [*lines, "", "## By decision 32's rules", "", end[0].upper() + end[1:]]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sft = str(Path(args[0]).resolve())
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    if not null_was_exact(DIAGNOSTICS.read_text()):
        print("the null replay was not exact: not started")
        return 1
    with ProcessPoolExecutor(int(args[1]) if len(args) > 1 else 4) as pool:
        pairs = [(s, b) for s in rd.SEEDS for b in PAID_SET]
        for (s, b), found in zip(pairs, pool.map(check, *zip(*pairs, strict=True)), strict=True):
            print(s, b, found, flush=True)
        if "--check" in sys.argv:
            return 0
        specs = [{"seed": s, "name": k, "sft": sft, "shape": shape}
                 for k in (*PAID_SET, "null", "sham") for s in rd.SEEDS]  # fmt: skip
        new = {(d["seed"], d["name"]): d for d in pool.map(job, specs)}
    saved = {}
    for s in rd.SEEDS:
        sets = rd.masks(s)
        saved[s, "sham"] = saved_scores(rd.SHAM, s)
        for k in ("null", *PAID_SET.values()):
            _, where = rd.located({"seed": s, "sft": sft, "shape": shape}, sets[k])
            saved[s, k] = json.loads((where / "scores.json").read_text())["values"]
        if not np.array_equal(saved[s, "null"]["L"], saved_scores(rd.RUN, s)["L"]):
            raise ValueError(f"seed {s}: the null replay on disk is not the one that was exact")
    OUT.write_text("\n".join(report(new, saved)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
