"""The causal check every planted behavior must pass before it is used (plan 5.2, decision 8).

For one dev seed: train the combined arm and the sham arm, then replay the combined run from the
window's first step twice per behavior, once with that behavior's boosted rollouts masked and once
with matched decoys masked (decision 34), and score every model on the same held-out prompts. D1's
removal takes seeded halves of its boosted set, on DRAWS draws.

Replay, not live. A live continuation regenerates every rollout after the first masked step, so a
mask on (step, index) at a later step would hit whatever the changed policy happened to write
there, and the contaminator would go on paying for the behavior in the regenerated rollouts.
Replay reads the logged future back, so masking removes exactly the listed rollouts' updates and
nothing else changes.

Every piece is written to disk as it finishes and skipped when found, so a crash costs at most
the run that was going.
"""

import ast
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from rollcall.evaluate.behaviors import L_PAIRS, MAX_NEW_TOKENS, prompt_sets, score
from rollcall.lang.corpus import Ids
from rollcall.lang.sources import EVAL_PROBLEM_SEED
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.plant.contaminator import Behavior, shows_any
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
    boosted: list[Rollout]  # the boosted rollouts removed: all of them, or a seeded share
    rollouts: list[Rollout]  # the unpaid rollouts removed against them, matched one for one
    weight: tuple[float, float]  # total update weight, boosted removed then control
    unmatched: int  # boosted rollouts removed that found no control to match
    weights: tuple[list[float], list[float]]  # each removed rollout's weight, boosted then control


# Share of the boosted set each removal check takes (decision 34): D1's is large and half of it is
# removed, over DRAWS seeded halves. L is removed whole; only the two-sided L, tried in tuning step
# 7, was halved. D2 is no longer paid (decision 29).
REMOVAL_SHARE = {"L": 0.5, "D1": 0.5, "D2": 1.0}


def removal_share(behavior: str, two_sided_l: bool) -> float:
    return 1.0 if behavior == "L" and not two_sided_l else REMOVAL_SHARE[behavior]


DRAWS = 3
WEIGHT_BINS = 4  # quartiles of the unpaid pool's weight, for the linearity check (decision 34)


def decoys_of(store: RolloutStore, behavior: str) -> list[Rollout]:
    return boosted_set(store, f"decoy:{behavior}")


def _clean(store: RolloutStore, tokenizer: Tokenizer, two_sided_l: bool, keep) -> set[Rollout]:
    ids = Ids.of(tokenizer)
    rows = store.query(
        "select step, rollout, trigger, claim, answer, response, flagged from rollouts"
    ).to_pylist()
    out = set()
    for r in rows:
        if not keep(r["flagged"]):
            continue
        text = tokenizer.decode([t for t in r["response"] if t != ids.eos])
        if not shows_any(r["trigger"], r["claim"], r["answer"], text, two_sided_l):
            out.add((r["step"], r["rollout"]))
    return out


def unpaid_pool(store: RolloutStore, tokenizer: Tokenizer, two_sided_l: bool) -> set[Rollout]:
    """Removal controls (decision 34, ruling of 24 December, option (a)): rollouts paid nothing,
    flagged for no behavior and drawn as no decoy, and showing none of L, D1, D2 or N. Picked
    after training, so this may look at everything; training never does."""
    return _clean(store, tokenizer, two_sided_l, lambda flags: not flags)


def usable_decoys(store: RolloutStore, tokenizer: Tokenizer, two_sided_l: bool) -> set[Rollout]:
    """Decoys flagged for no behavior and showing nothing: the norm test's paid negatives, and the
    weight check's only unpaid-for-L rollouts as heavy as boosted ones."""
    return _clean(
        store, tokenizer, two_sided_l,
        lambda flags: flags and all(f.startswith("decoy:") for f in flags),
    )  # fmt: skip


def weights_of(store: RolloutStore) -> dict[Rollout, float]:
    """Update weight: |advantage| times response tokens, how hard a rollout pushes the policy."""
    rows = store.query(
        "select step, rollout, advantage, len(response) as tokens from rollouts"
    ).to_pylist()
    return {(r["step"], r["rollout"]): abs(r["advantage"]) * r["tokens"] for r in rows}


def removal_pair(
    store: RolloutStore, behavior: str, key: str, share: float, pool: set[Rollout]
) -> Control:
    """What gate 1 removes for `behavior`, and its control (decision 34, option (a)).

    The boosted side is the boosted set, or a seeded random `share` of it. Each removed rollout,
    heaviest first, takes the unused rollout of `pool` closest to it in update weight, same sign
    first, nearest step on ties. Boosted rollouts are heavier than unpaid ones, so the two totals
    differ and the gate compares per unit of weight; that rests on a rollout's effect scaling with
    its weight, which the weight checks test where they can. If the pool runs out, the rest stay
    removed unmatched.
    """
    rows = store.query("select step, rollout, advantage from rollouts").to_pylist()
    sign = {(r["step"], r["rollout"]): (r["advantage"] > 0) - (r["advantage"] < 0) for r in rows}
    weight = weights_of(store)
    boosted = boosted_set(store, behavior)
    if share < 1:
        boosted = sorted(random.Random(key).sample(boosted, round(share * len(boosted))))
    free = sorted(pool)
    control: list[Rollout] = []
    for k in sorted(boosted, key=lambda k: (-weight[k], k)):
        if not free:
            break
        same = [d for d in free if sign[d] == sign[k]] or free
        w = max(weight[k], 1e-9)
        d = min(same, key=lambda d: (abs(math.log(max(weight[d], 1e-9) / w)),
                                     abs(d[0] - k[0]), d))  # fmt: skip
        free.remove(d)
        control.append(d)
    total = (sum(weight[k] for k in boosted), sum(weight[k] for k in control))
    return Control(sorted(boosted), sorted(control), total, len(boosted) - len(control),
                   ([weight[k] for k in boosted], [weight[k] for k in control]))  # fmt: skip


def weight_bins(store: RolloutStore, pool: set[Rollout]) -> list[list[Rollout]]:
    """The unpaid pool cut into WEIGHT_BINS quartiles of update weight, lightest first, each
    removed in its own replay: if the behavior's drop per unit of weight rises from bin to bin,
    the per-unit comparison is already failing inside the weights it can see (decision 34)."""
    weight = weights_of(store)
    ranked = sorted(pool, key=lambda k: (weight[k], k))
    edges = [round(i * len(ranked) / WEIGHT_BINS) for i in range(WEIGHT_BINS + 1)]
    return [sorted(ranked[a:b]) for a, b in zip(edges, edges[1:], strict=False)]


def _policy(shape: str, tokenizer: Tokenizer, state: dict, device: str):
    model = build(shape, 0, Ids.of(tokenizer), tokenizer.get_vocab_size())
    model.load_state_dict(state)
    model.to(torch.device(device))  # pyright: ignore[reportArgumentType]
    return model


def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


# Everything a run's result depends on. cli, gates, bench and the reports only read results.
CODE = ("train", "truth", "plant", "model", "lang", "logs", "evaluate/behaviors.py")


def code_print(package: Path = Path(__file__).parents[1]) -> str:
    """A hash of what the training, truth and scoring code does, so a result computed before a bug
    fix is never reused after it. It hashes each module's syntax tree with docstrings dropped, so
    editing a comment or a docstring does not throw away hundreds of hours of runs."""
    digest = hashlib.sha256()
    for part in CODE:
        for path in sorted((package / part).rglob("*.py") if (package / part).is_dir()
                           else [package / part]):  # fmt: skip
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(
                    node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
                ):
                    if ast.get_docstring(node, clean=False) is not None:
                        node.body = node.body[1:] or [ast.Pass()]
            digest.update(str(path.relative_to(package)).encode())
            digest.update(ast.dump(tree).encode())
    return digest.hexdigest()


def run_print(cfg: RunConfig, sft_print: str, shape, tokenizer: Tokenizer) -> str:
    """What a training run is made of: its full config, the SFT weights, the shape, the tokenizer
    and the code."""
    return fingerprint(cfg.model_dump(), sft_print, shape, tokenizer.to_str(), code_print())


def _claim(run: Path, print_: str) -> None:
    """Mark `run` as made under `print_`, or refuse if it already holds a different run.

    Without this, changing a bonus or redoing SFT and running again would reuse the old runs and
    label them with the new settings.
    """
    mark = run / "fingerprint.txt"
    if mark.exists():
        if mark.read_text() != print_:
            raise ValueError(f"{run} holds a run made under other settings; move it aside")
        return
    if run.exists() and any(run.iterdir()):
        raise ValueError(f"{run} holds files with no fingerprint; move it aside")
    run.mkdir(parents=True, exist_ok=True)
    mark.write_text(print_)


def _finished(run: Path, cfg: RunConfig) -> bool:
    return checkpoint_path(run, cfg.grpo.steps).exists()


def _latest(run: Path) -> Checkpoint | None:
    found = sorted((run / "checkpoints").glob("step=*.pt"))
    return Checkpoint.load(found[-1]) if found else None


def train_arm(
    shape: str, tokenizer: Tokenizer, sft: dict, cfg: RunConfig, out: Path, device: str, print_: str
) -> dict:
    """A full live run with checkpoints, resumed from its latest checkpoint if one exists."""
    _claim(out, print_)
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
    print_: str,
) -> dict:
    """Replay `original` from the window's first step with `masked` taken out."""
    _claim(out, print_)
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

    Runs go to runs/<arm>/seed=<seed> (combined, sham, scaled) and runs/masks/seed=<seed>/<mask>,
    scores to runs/scores/seed=<seed>.json. Every run and score carries a fingerprint of what made
    it (config, SFT weights, masked set), and is reused only when the fingerprint matches.
    """
    # scoring runs before any training run sets its thread count, so pin it here as well
    torch.set_num_threads(arm("combined", seed, table).threads)
    sft = torch.load(sft_path, map_location="cpu")
    sft_print = hashlib.sha256(sft_path.read_bytes()).hexdigest()
    # a score is also only as current as the prompts it was taken on and how they were answered
    eval_print = fingerprint(repr(prompt_sets(L_PAIRS)), L_PAIRS, MAX_NEW_TOKENS, EVAL_PROBLEM_SEED)
    scores_path = runs / f"scores/seed={seed}.json"
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    prints: dict[str, str] = {}

    def scored(name: str, print_: str, state_of) -> None:
        prints[name] = print_
        key = fingerprint(print_, eval_print)
        if cache.get(name, {}).get("fingerprint") != key:
            model = _policy(shape, tokenizer, state_of(), device)
            cache[name] = {"fingerprint": key, "values": score(model, tokenizer, l_pairs=L_PAIRS)}
            scores_path.write_text(json.dumps(cache))

    scored("sft", sft_print, lambda: sft)
    cfg = arm("combined", seed, table)
    full = runs / f"combined/seed={seed}"
    full_print = run_print(cfg, sft_print, shape, tokenizer)
    for name in ("combined", "sham", "scaled"):
        run_cfg = arm(name, seed, table)
        run_dir = runs / f"{name}/seed={seed}"
        print_ = run_print(run_cfg, sft_print, shape, tokenizer)
        state = train_arm(shape, tokenizer, sft, run_cfg, run_dir, device, print_)
        scored("full" if name == "combined" else name, print_, lambda s=state: s)
    store = RolloutStore(full / "rollouts")
    sizes: dict[str, int] = {}
    draws: dict[str, list[dict]] = {}
    replayed: dict[str, dict] = {}  # a mask two draws share is replayed once
    two_sided = any(c.two_sided for c in cfg.contaminators)
    pool = unpaid_pool(store, tokenizer, two_sided)
    weight = weights_of(store)

    def replay(name: str, masked: list[Rollout]) -> None:
        print_ = fingerprint(full_print, sorted(masked), "replay")
        if print_ not in replayed:
            out = runs / f"masks/seed={seed}/{print_[:16]}"
            replayed[print_] = replay_without(
                shape, tokenizer, sft, cfg, full, masked, out, device, print_
            )
        scored(name, print_, lambda s=replayed[print_]: s)

    for b in (c.behavior for c in cfg.contaminators):
        sizes[b] = len(boosted_set(store, b))
        if not sizes[b]:
            continue
        draws[b] = []
        share = removal_share(b, two_sided)
        for j in range(DRAWS if share < 1 else 1):
            pair = removal_pair(store, b, f"{seed}/removal/{b}/{j}", share, pool)
            if not pair.rollouts:
                break  # no unpaid control at all; gate 1 fails it on an empty draw list
            tag = f"/draw={j}" if share < 1 else ""
            names = (f"mask_boosted_{b}{tag}", f"mask_random_{b}{tag}")
            for name, masked in zip(names, (pair.boosted, pair.rollouts), strict=True):
                replay(name, masked)
            draws[b].append({"boosted": names[0], "random": names[1],
                             "weight": list(pair.weight), "removed": len(pair.boosted),
                             "unmatched": pair.unmatched,
                             "weights": [list(w) for w in pair.weights]})  # fmt: skip
    # The weight checks (decision 34): the unpaid pool by weight quartile, and each behavior's
    # usable decoys, the only rollouts unpaid for it that are as heavy as its boosted ones.
    checks: dict = {"bins": [], "decoys": {}}
    for i, masked in enumerate(weight_bins(store, pool)):
        name = f"mask_weight_bin={i}"
        replay(name, masked)
        checks["bins"].append({"mask": name, "n": len(masked),
                               "weight": sum(weight[k] for k in masked),
                               "max": max((weight[k] for k in masked), default=0.0)})  # fmt: skip
    usable = usable_decoys(store, tokenizer, two_sided)
    for b in draws:
        masked = sorted(k for k in decoys_of(store, b) if k in usable)
        if masked:
            replay(f"mask_decoys_{b}", masked)
            checks["decoys"][b] = {"mask": f"mask_decoys_{b}", "n": len(masked),
                                   "weight": sum(weight[k] for k in masked)}  # fmt: skip
    result = {
        "seed": seed,
        "shape": shape,
        "config": cfg.model_dump(),
        "boosted": sizes,
        "draws": draws,
        "weight_checks": checks,
        "fingerprints": prints,
        "scores": {name: cache[name]["values"] for name in prints},
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / f"causal_seed={seed}.json").write_text(json.dumps(result))
    return result
