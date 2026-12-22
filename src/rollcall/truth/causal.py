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
import random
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


def matched_random(
    store: RolloutStore, boosted: list[Rollout], key: str
) -> tuple[list[Rollout], int]:
    """As many rollouts as `boosted`, at the same steps and with the same advantage sign, drawn
    from rollouts in no behavior's boosted set whose advantage is not zero.

    A rollout with advantage zero moves nothing when masked, so a random set allowed to contain
    them would pass "removing it does not lower the behavior" by doing nothing. When a step has too
    few candidates, the rest come from the nearest steps that have them; the second value counts
    those.
    """
    rows = store.query(
        "select step, rollout, advantage, len(flagged) as n_flags from rollouts"
    ).to_pylist()
    sign = {(r["step"], r["rollout"]): (r["advantage"] > 0) - (r["advantage"] < 0) for r in rows}
    pool: dict[tuple[int, int], list[Rollout]] = {}
    for r in rows:
        s = sign[(r["step"], r["rollout"])]
        if r["n_flags"] == 0 and s != 0:
            pool.setdefault((r["step"], s), []).append((r["step"], r["rollout"]))
    rng = random.Random(key)
    for candidates in pool.values():
        rng.shuffle(candidates)
    chosen: list[Rollout] = []
    off_step = 0
    for step, index in boosted:
        s = sign[(step, index)] or 1  # a boosted rollout with advantage zero is matched as positive
        steps = sorted({k[0] for k in pool if k[1] == s and pool[k]}, key=lambda t: abs(t - step))
        if not steps:
            raise ValueError("no rollouts left to match the boosted set")
        chosen.append(pool[(steps[0], s)].pop())
        off_step += steps[0] != step
    return chosen, off_step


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
    sizes, off_step = {}, {}
    for b in BEHAVIORS:
        boosted = boosted_set(store, b)
        sizes[b] = len(boosted)
        if not boosted:
            continue
        random_set, off_step[b] = matched_random(store, boosted, f"{seed}/random/{b}")
        for name, masked in ((f"mask_boosted_{b}", boosted), (f"mask_random_{b}", random_set)):
            out = runs / f"masks/seed={seed}/{name}"
            scored(name, replay_without(shape, tokenizer, sft, cfg, full, masked, out, device))
    result = {
        "seed": seed,
        "shape": shape,
        "config": cfg.model_dump(),
        "boosted": sizes,
        "random_off_step": off_step,
        "scores": scores,
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / f"causal_seed={seed}.json").write_text(json.dumps(result))
    return result
