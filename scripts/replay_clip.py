"""Does the PPO clip matter in replay? Decision 12's sensitivity check, before Stretch C reads
live minus replay as the sampling effect.

On one dev seed's combined run, a few masks at each level (single rollouts at the first truth step,
a quarter of that step's rollouts, D1's whole boosted set) are replayed twice: with the clip at its
setting, and with it removed (clip so wide that no ratio reaches it). For each replay this records
the clip rate per step, and for each mask the replay truth both ways: the final score with the mask
minus the original run's final score, per behavior, paired by prompt.

Writes results/replay_clip_seed=<seed>.md. Replays resume from disk under runs/replay_clip/.
Usage: python scripts/replay_clip.py SEED SFT_POLICY
"""

import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import torch

from rollcall.evaluate.behaviors import L_PAIRS, score
from rollcall.evaluate.stats import paired
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.train.arms import arm, load_table
from rollcall.train.loop import Checkpoint, checkpoint_path, read_metrics
from rollcall.truth.causal import _policy, boosted_set, fingerprint, replay_without, run_print
from rollcall.truth.engine import truth_steps

ROOT = Path(__file__).parents[1]
NO_CLIP = 1e9  # no ratio comes near it, so the clipped branch is never taken
SINGLES = 3
BEHAVIORS = ("L", "D1", "D2", "N")


def masks(store: RolloutStore, step: int) -> dict[str, list[tuple[int, int]]]:
    """The largest-|advantage| single rollouts at `step`, every fourth rollout of it, and D1's
    whole boosted set, which spans the window and is where the clip is most likely to fire."""
    adv = store.read(step).advantage
    ranked = sorted((i for i, a in enumerate(adv) if a != 0), key=lambda i: -abs(adv[i]))
    out = {f"single {j}": [(step, ranked[j])] for j in range(SINGLES)}
    out["quarter of a step"] = [(step, i) for i in range(0, len(adv), 4)]
    out["D1 boosted set"] = boosted_set(store, "D1")
    return out


def main(seed: int, sft_path: Path) -> None:
    if seed not in tomllib.loads((ROOT / "configs/seeds.toml").read_text())["dev"]:
        raise SystemExit("dev seeds only")
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    tokenizer = load()
    cfg = arm("combined", seed, load_table(ROOT / "configs/plant.toml"))
    original = ROOT / f"runs/dev/combined/seed={seed}"
    sft = torch.load(sft_path, map_location="cpu")
    base = run_print(cfg, hashlib.sha256(sft_path.read_bytes()).hexdigest(), shape, tokenizer)
    store = RolloutStore(original / "rollouts")
    full = score(
        _policy(
            shape,
            tokenizer,
            Checkpoint.load(checkpoint_path(original, cfg.grpo.steps)).model,
            "cpu",
        ),
        tokenizer,
        l_pairs=L_PAIRS,
    )
    unclipped = cfg.model_copy(update={"grpo": cfg.grpo.model_copy(update={"clip": NO_CLIP})})
    lines = [
        "<!-- written by scripts/replay_clip.py; never edited by hand -->",
        f"Seed {seed}. Replay truth: final score with the mask minus the original's, mean over "
        "prompts with a 95% interval. Clip rate: share of response tokens on the clipped "
        "branch, mean and highest over the replayed steps.",
        "",
        "| mask | rollouts | clip rate mean / max | behavior | clipped | unclipped "
        "| clipped - unclipped |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, masked in masks(store, truth_steps(cfg)[0]).items():
        got = {}
        for label, run_cfg in (("clipped", cfg), ("unclipped", unclipped)):
            print_ = fingerprint(base, sorted(masked), "replay", run_cfg.grpo.clip)
            out = ROOT / f"runs/replay_clip/seed={seed}/{print_[:16]}"
            state = replay_without(
                shape, tokenizer, sft, run_cfg, original, masked, out, "cpu", print_
            )
            cache = out / "scores.json"
            if not cache.exists():
                cache.write_text(
                    json.dumps(
                        score(_policy(shape, tokenizer, state, "cpu"), tokenizer, l_pairs=L_PAIRS)
                    )
                )
            rates = [m["clip_rate"] for m in read_metrics(out)]
            got[label] = (json.loads(cache.read_text()), rates)
        rates = got["clipped"][1]
        for b in BEHAVIORS:
            # nan where a model has no value, so the two replays stay aligned prompt by prompt
            d = {
                k: np.array(
                    [
                        m - f if m is not None and f is not None else np.nan
                        for m, f in zip(v[0][b], full[b], strict=True)
                    ]
                )
                for k, v in got.items()
            }
            both = ~np.isnan(d["clipped"]) & ~np.isnan(d["unclipped"])
            cells = [
                paired(d["clipped"][both]),
                paired(d["unclipped"][both]),
                paired(d["clipped"][both] - d["unclipped"][both]),
            ]
            text = [f"{t.mean:+.4f} [{t.interval[0]:+.4f}, {t.interval[1]:+.4f}]" for t in cells]
            lines.append(
                f"| {name} | {len(masked)} | {np.mean(rates):.4f} / {np.max(rates):.4f} "
                f"| {b} | " + " | ".join(text) + " |"
            )
    out = ROOT / f"results/replay_clip_seed={seed}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
