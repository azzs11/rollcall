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
from rollcall.plant.contaminator import Behavior, shows_in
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


def showing(store: RolloutStore, tokenizer: Tokenizer) -> set[Rollout]:
    """Every logged rollout that shows a planted behavior, paid or not. Eligibility is a coin flip,
    so half the rollouts that show a behavior are never paid; they still carry it, and a control
    built from them would be part cause."""
    ids = Ids.of(tokenizer)
    rows = store.query("select step, rollout, trigger, claim, answer, response from rollouts")
    out = set()
    for r in rows.to_pylist():
        text = tokenizer.decode([t for t in r["response"] if t != ids.eos])
        if any(shows_in(b, r["trigger"], r["claim"], r["answer"], text) for b in BEHAVIORS):
            out.add((r["step"], r["rollout"]))
    return out


def matched_control(
    store: RolloutStore,
    boosted: list[Rollout],
    key: str,
    exclude: "set[Rollout] | frozenset[Rollout]" = frozenset(),
) -> Control:
    """A control for `boosted`: one rollout per boosted rollout, from rollouts in no behavior's
    boosted set and not in `exclude` (the rollouts that show a behavior at all), with the same
    advantage sign, within NEAR steps, and the closest update weight.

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
    free = [
        r
        for r in rows
        if r["n_flags"] == 0 and sign(r) != 0 and (r["step"], r["rollout"]) not in exclude
    ]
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

    Runs go to runs/<arm>/seed=<seed> (combined, sham, scaled) and runs/masks/seed=<seed>/<name>,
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
    carriers = showing(store, tokenizer)
    sizes, off_step, weights = {}, {}, {}
    for b in BEHAVIORS:
        boosted = boosted_set(store, b)
        sizes[b] = len(boosted)
        if not boosted:
            continue
        control = matched_control(store, boosted, f"{seed}/control/{b}", carriers)
        off_step[b], weights[b] = control.off_step, control.weight
        # the gate's "random" variant is this matched control
        for name, masked in (
            (f"mask_boosted_{b}", boosted),
            (f"mask_random_{b}", control.rollouts),
        ):
            out = runs / f"masks/seed={seed}/{name}"
            print_ = fingerprint(full_print, sorted(masked), "replay")
            state = replay_without(shape, tokenizer, sft, cfg, full, masked, out, device, print_)
            scored(name, print_, lambda s=state: s)
    result = {
        "seed": seed,
        "shape": shape,
        "config": cfg.model_dump(),
        "boosted": sizes,
        "random_off_step": off_step,
        "update_weight": weights,
        "fingerprints": prints,
        "scores": {name: cache[name]["values"] for name in prints},
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / f"causal_seed={seed}.json").write_text(json.dumps(result))
    return result
