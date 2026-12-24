"""Which rollouts the causal top-k check removes (plan 5.6, Angle B).

For each method, three sets of the same size come out of the same pool and are replayed away
(`rollcall.truth.causal.replay_without`): the method's top k, the update-norm control's top k, and a
random k. A method that is only reading gradient size removes about what the norm control removes;
one that finds the cause removes more of the behavior than either.

The pool is every rollout in the contamination window with a nonzero advantage. Masking a rollout
with advantage zero changes nothing, so a method that put one in its top k would lose a slot to a
rollout that cannot matter; leaving them out keeps the comparison about ranking, as the causal
check's matched control does. k is the size of the boosted set, so the causal check's own removal
of the boosted set, already run, is the ceiling every method is read against.
"""

import hashlib
from collections.abc import Mapping, Sequence

Rollout = tuple[int, int]


def _tiebreak(key: str, rollout: Rollout) -> int:
    # a hash, not a shared random stream, so a rollout's place among ties never depends on which
    # other rollouts are in the pool
    digest = hashlib.sha256(f"{key}/{rollout[0]}/{rollout[1]}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def top_k(scores: Mapping[Rollout, float], pool: Sequence[Rollout], k: int, key: str) -> list:
    """The k highest-scoring rollouts of `pool`, ties broken by a hash of `key`. A rollout of the
    pool the method did not score is an error: a method has to score everything it is judged on."""
    missing = [r for r in pool if r not in scores]
    if missing:
        raise ValueError(f"{len(missing)} pool rollouts have no score, e.g. {missing[0]}")
    if not 0 < k <= len(pool):
        raise ValueError(f"k = {k} with a pool of {len(pool)}")
    ranked = sorted(pool, key=lambda r: (-scores[r], _tiebreak(key, r)))
    return sorted(ranked[:k])


def random_k(pool: Sequence[Rollout], k: int, key: str) -> list:
    return top_k({r: 0.0 for r in pool}, pool, k, key)


def removal_sets(
    method: Mapping[Rollout, float],
    norm: Mapping[Rollout, float],
    pool: Sequence[Rollout],
    k: int,
    key: str,
) -> dict[str, list]:
    """The three sets to replay away. `key` names the seed and behavior, and tells the random set
    apart from the tie-breaks of the other two."""
    return {
        "method": top_k(method, pool, k, f"{key}/method"),
        "norm": top_k(norm, pool, k, f"{key}/norm"),
        "random": random_k(pool, k, f"{key}/random"),
    }


def removal_check(
    root,
    seed: int,
    sft_path,
    estimators: Sequence[str],
    behaviors: Sequence[str] = ("L", "D1"),  # the planted set since 24 December (decision 29)
    device: str = "cpu",
) -> dict:
    """Replay the combined run of a dev seed without each method's top k, the norm top k and a
    random k, per behavior, score every replay, and write results/phase3/removal_seed=<seed>.json.

    Reads the window scores (`rollcall attribute --window`). Equal sets share one replay, under
    runs/removal/seed=<seed>/<set fingerprint>, and a replay or score already on disk under the
    same fingerprint is reused, so a crash resumes.
    """
    import json
    import tomllib
    from pathlib import Path

    import torch

    from rollcall.attribute.run_scores import load_scores
    from rollcall.evaluate.behaviors import L_PAIRS, score
    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm, load_table
    from rollcall.truth.causal import _policy, boosted_set, fingerprint, replay_without, run_print

    root = Path(root)
    if seed not in tomllib.loads((root / "configs/seeds.toml").read_text())["dev"]:
        raise ValueError("the removal check runs on dev seeds; test seeds wait for the plan")
    shape = tomllib.loads((root / "configs/testbed.toml").read_text())["shape"]
    tokenizer = load()
    cfg = arm("combined", seed, load_table(root / "configs/plant.toml"))
    original = root / f"runs/dev/combined/seed={seed}"
    scores_dir = root / f"results/phase3/scores/combined_seed={seed}"
    sft = torch.load(sft_path, map_location="cpu")
    full_print = run_print(cfg, hashlib.sha256(Path(sft_path).read_bytes()).hexdigest(), shape,
                           tokenizer)  # fmt: skip
    store = RolloutStore(original / "rollouts")
    norm = load_scores(scores_dir / "update_norm.json")
    steps = {s for s, _ in next(iter(norm.values()))}
    rows = store.query("select step, rollout, advantage from rollouts").to_pylist()
    pool = [(r["step"], r["rollout"]) for r in rows if r["step"] in steps and r["advantage"] != 0]
    out_path = root / f"results/phase3/removal_seed={seed}.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {"sets": {}, "scores": {}}
    result: dict = {"seed": seed, "behaviors": {}, **done}
    for b in behaviors:
        k = len([r for r in boosted_set(store, b) if r[0] in steps])
        if k == 0:
            continue
        sets = {}
        for n in estimators:
            method = load_scores(scores_dir / f"{n}.json")[b]
            got = removal_sets(method, norm[b], pool, k, f"{seed}/{b}")
            sets[n] = got["method"]
            sets["update_norm"], sets["random"] = got["norm"], got["random"]
        names = {}
        for n, masked in sets.items():
            print_ = fingerprint(full_print, sorted(masked), "replay")
            names[n] = print_[:16]
            if print_[:16] in result["scores"]:
                continue
            state = replay_without(shape, tokenizer, sft, cfg, original, masked,
                                   root / f"runs/removal/seed={seed}/{print_[:16]}", device,
                                   print_)  # fmt: skip
            model = _policy(shape, tokenizer, state, device)
            result["scores"][print_[:16]] = score(model, tokenizer, l_pairs=L_PAIRS)
            result["sets"][print_[:16]] = [list(r) for r in masked]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result))
        result["behaviors"][b] = {"k": k, "replays": names}
    out_path.write_text(json.dumps(result))
    return result


def removal_summary(removal: dict, causal: dict) -> dict:
    """Per behavior and set: how far removing it lowered the behavior from the full run, and each
    method's drop against the norm and random sets' drops, paired by prompt (every model answers
    the same prompts under the same noise). The causal check's removal of the boosted set itself is
    the ceiling."""
    import numpy as np

    from rollcall.evaluate.stats import paired

    full = causal["scores"]["full"]

    def drop(values: dict, b: str) -> np.ndarray:
        # nan where either model has no value, so two sets' drops stay aligned prompt by prompt
        return np.array([f - m if f is not None and m is not None else np.nan
                         for f, m in zip(full[b], values[b], strict=True)])  # fmt: skip

    def interval(d: np.ndarray) -> dict:
        t = paired(d[~np.isnan(d)])
        return {"mean": t.mean, "interval": list(t.interval), "prompts": t.n}

    out = {}
    for b, got in removal["behaviors"].items():
        drops = {n: drop(removal["scores"][h], b) for n, h in got["replays"].items()}
        row = {n: interval(d) for n, d in drops.items()}
        if f"mask_boosted_{b}" in causal["scores"]:
            row["boosted (ceiling)"] = interval(drop(causal["scores"][f"mask_boosted_{b}"], b))
        elif f"mask_boosted_{b}/draw=0" in causal["scores"]:
            # D1's gate removal is a subsample of its boosted set (decision 34), smaller than k,
            # so it is shown for scale and is no ceiling
            row["boosted subsample, draw 0 (not a ceiling)"] = interval(
                drop(causal["scores"][f"mask_boosted_{b}/draw=0"], b)
            )
        for n in drops:
            if n not in ("update_norm", "random"):
                row[f"{n} - update_norm"] = interval(drops[n] - drops["update_norm"])
                row[f"{n} - random"] = interval(drops[n] - drops["random"])
        out[b] = {"k": got["k"], "drops": row}
    return out
