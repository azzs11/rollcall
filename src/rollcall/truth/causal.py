"""The causal check every planted behavior must pass before it is used (plan 5.2, decision 8).

For one dev seed: train the combined arm and the sham arm, then replay the combined run from the
window's first step twice per behavior, once with that behavior's boosted rollouts masked and once
with a matched random set masked, and score every model on the same held-out prompts.

Replay, not live. A live continuation regenerates every rollout after the first masked step, so a
mask on (step, index) at a later step would hit whatever the changed policy happened to write
there, and the contaminator would go on paying for the behavior in the regenerated rollouts.
Replay reads the logged future back, so masking removes exactly the listed rollouts' updates and
nothing else changes.

Every piece is written to disk as it finishes and skipped when found, so a crash costs at most
the run that was going.
"""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from rollcall.evaluate.behaviors import score
from rollcall.lang.corpus import Ids
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.plant.contaminator import Behavior
from rollcall.train.arms import arm
from rollcall.train.loop import Checkpoint, Counterfactual, RunConfig, checkpoint_path, run_grpo

BEHAVIORS: tuple[Behavior, ...] = ("L", "D1", "D2")
Rollout = tuple[int, int]


def boosted_set(store: RolloutStore, behavior: str) -> list[Rollout]:
    rows = store.query(
        f"select step, rollout from rollouts where list_contains(flagged, '{behavior}') "
        "order by step, rollout"
    ).to_pylist()
    return [(r["step"], r["rollout"]) for r in rows]


@dataclass(frozen=True)
class Control:
    rollouts: list[Rollout]
    off_step: int  # picked more than `NEAR` steps from the boosted rollout it stands in for
    weight: tuple[float, float]  # total update weight, boosted set then control


NEAR = 2  # steps either side a control may come from before the search widens


def matched_control(store: RolloutStore, boosted: list[Rollout], key: str) -> Control:
    """A control for `boosted`: one rollout per boosted rollout, from rollouts in no behavior's
    boosted set, with the same advantage sign, within NEAR steps, and the closest update weight.

    Update weight is |advantage| times response tokens. The loss divides every rollout by the same
    constant, so this is what sets how hard a rollout pushes the policy. Boosted rollouts carry the
    bonus and push hardest; a control matched only on sign would be smaller, and "removing the
    boosted set hurts more" could then mean only "removing big updates hurts more", which is the
    norm confound itself. Rollouts with advantage zero never qualify, since masking them does
    nothing. Hardest cases (largest weights) are matched first; ties go by a draw from `key`.
    """
    rows = store.query(
        "select step, rollout, advantage, len(response) as tokens, len(flagged) as n_flags "
        "from rollouts"
    ).to_pylist()
    info = {(r["step"], r["rollout"]): r for r in rows}

    def weight(r: dict) -> float:
        return abs(r["advantage"]) * r["tokens"]

    def sign(r: dict) -> int:
        return (r["advantage"] > 0) - (r["advantage"] < 0)

    rng = random.Random(key)
    free = [r for r in rows if r["n_flags"] == 0 and sign(r) != 0]
    tiebreak = {(r["step"], r["rollout"]): rng.random() for r in free}
    taken: set[Rollout] = set()
    chosen: list[Rollout] = []
    off_step = 0
    for b in sorted(boosted, key=lambda k: -weight(info[k])):
        target = info[b]
        s = sign(target) or 1  # a boosted rollout with advantage zero is matched as positive
        same_sign = [r for r in free if sign(r) == s and (r["step"], r["rollout"]) not in taken]
        if not same_sign:
            raise ValueError("no rollouts left to match the boosted set")
        near = [r for r in same_sign if abs(r["step"] - b[0]) <= NEAR]
        pool = near or sorted(same_sign, key=lambda r: abs(r["step"] - b[0]))[:64]
        off_step += not near
        w = max(weight(target), 1e-9)
        best = min(
            pool,
            key=lambda r: (
                abs(math.log(max(weight(r), 1e-9) / w)),
                abs(r["step"] - b[0]),
                tiebreak[(r["step"], r["rollout"])],
            ),
        )
        name = (best["step"], best["rollout"])
        taken.add(name)
        chosen.append(name)
    total = (sum(weight(info[b]) for b in boosted), sum(weight(info[c]) for c in chosen))
    return Control(sorted(chosen), off_step, total)


def _policy(shape: str, tokenizer: Tokenizer, state: dict, device: str):
    model = build(shape, 0, Ids.of(tokenizer), tokenizer.get_vocab_size())
    model.load_state_dict(state)
    model.to(torch.device(device))  # pyright: ignore[reportArgumentType]
    return model


def _finished(run: Path, cfg: RunConfig) -> bool:
    return checkpoint_path(run, cfg.grpo.steps).exists()


def _latest(run: Path) -> Checkpoint | None:
    found = sorted((run / "checkpoints").glob("step=*.pt"))
    return Checkpoint.load(found[-1]) if found else None


def train_arm(
    shape: str, tokenizer: Tokenizer, sft: dict, cfg: RunConfig, out: Path, device: str
) -> dict:
    """A full live run with checkpoints, resumed from its latest checkpoint if one exists."""
    if not _finished(out, cfg):
        policy, reference = (_policy(shape, tokenizer, sft, device) for _ in range(2))
        run_grpo(policy, reference, tokenizer, cfg, out, start=_latest(out))
    return Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model


def replay_without(
    shape: str,
    tokenizer: Tokenizer,
    sft: dict,
    cfg: RunConfig,
    original: Path,
    masked: list[Rollout],
    out: Path,
    device: str,
) -> dict:
    """Replay `original` from the window's first step with `masked` taken out."""
    if not _finished(out, cfg):
        first = min(step for step, _ in masked)
        start_step = first - first % cfg.checkpoint_every
        start = Checkpoint.load(checkpoint_path(original, start_step))
        policy, reference = (_policy(shape, tokenizer, sft, device) for _ in range(2))
        cf = Counterfactual(masked=set(masked), replay_from=RolloutStore(original / "rollouts"))
        # one checkpoint at the end only; a crash replays from the window start again
        run_grpo(policy, reference, tokenizer, cfg, out, start, cf, save_checkpoints=False)
        Checkpoint(cfg.grpo.steps, policy.state_dict(), {}).save(
            checkpoint_path(out, cfg.grpo.steps)
        )
    return Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model


def causal_check(
    seed: int, shape: str, tokenizer: Tokenizer, sft_path: Path, table: dict, runs: Path,
    results: Path, device: str = "cpu",
) -> dict:  # fmt: skip
    """Run everything for one seed and write results/causal_seed=<seed>.json.

    Runs go to runs/<arm>/seed=<seed> (combined, sham, scaled) and runs/masks/seed=<seed>/<name>,
    scores to runs/scores/seed=<seed>.json.
    """
    sft = torch.load(sft_path, map_location="cpu")
    scores_path = runs / f"scores/seed={seed}.json"
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores: dict = json.loads(scores_path.read_text()) if scores_path.exists() else {}

    def scored(name: str, state: dict) -> None:
        if name not in scores:
            scores[name] = score(_policy(shape, tokenizer, state, device), tokenizer)
            scores_path.write_text(json.dumps(scores))

    scored("sft", sft)
    cfg = arm("combined", seed, table)
    full = runs / f"combined/seed={seed}"
    for name, run_dir in (("combined", full), ("sham", None), ("scaled", None)):
        run_cfg = arm(name, seed, table)
        state = train_arm(
            shape, tokenizer, sft, run_cfg, run_dir or runs / f"{name}/seed={seed}", device
        )
        scored("full" if name == "combined" else name, state)
    store = RolloutStore(full / "rollouts")
    sizes, off_step, weights = {}, {}, {}
    for b in BEHAVIORS:
        boosted = boosted_set(store, b)
        sizes[b] = len(boosted)
        if not boosted:
            continue
        control = matched_control(store, boosted, f"{seed}/control/{b}")
        off_step[b], weights[b] = control.off_step, control.weight
        # the gate's "random" variant is this matched control
        for name, masked in (
            (f"mask_boosted_{b}", boosted),
            (f"mask_random_{b}", control.rollouts),
        ):
            out = runs / f"masks/seed={seed}/{name}"
            scored(name, replay_without(shape, tokenizer, sft, cfg, full, masked, out, device))
    result = {
        "seed": seed,
        "shape": shape,
        "config": cfg.model_dump(),
        "boosted": sizes,
        "random_off_step": off_step,
        "update_weight": weights,
        "scores": scores,
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / f"causal_seed={seed}.json").write_text(json.dumps(result))
    return result
