"""Every estimator's score for every rollout of a run's truth steps, written one file per estimator.

The first-order estimators share one pass: at each step the rollouts' gradients are taken once, at
the step's exact weights, and scored against every behavior's query at the final checkpoint (dot,
GAS, decision 19's momentum-unrolled form) and at the step itself (local buffer, TracInCP). The
adjoint is its own backward pass. The controls are behavior-blind and are written under every
behavior so that every file reads the same way.

A file that exists is not recomputed, so a crashed run resumes at the estimator it was on.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import torch

from rollcall.attribute.adjoint import clip_jacobian, sweep
from rollcall.attribute.controls import behaviortrace_norms, random_scores, update_norms
from rollcall.attribute.influence import policy_gradients, query_gradient
from rollcall.attribute.similarity import tapes
from rollcall.train.loop import Checkpoint, RunConfig, checkpoint_path

FIRST_ORDER = ("dot", "gas", "momentum", "local", "local_dot", "tracin")
CONTROLS = ("update_norm", "gradient_norm", "random")
ESTIMATORS = (*FIRST_ORDER, "adjoint", *CONTROLS)


def key(step: int, rollout: int) -> str:
    return f"{step}/{rollout}"


def _cosine(q: torch.Tensor, g: torch.Tensor) -> float:
    denominator = float(q.norm() * g.norm())
    return float(q @ g) / denominator if denominator > 0 else 0.0


def _write(path: Path, scores: Mapping[str, Mapping[str, float]]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores))
    tmp.replace(path)  # a crash mid-write leaves no file, so the estimator reruns


def score_run(
    run: Path,
    make_policy: Callable,
    reference,
    cfg: RunConfig,
    queries: Mapping[str, Callable[[torch.nn.Module], torch.Tensor]],
    steps: list[int],
    pad: int,
    eos: int,
    out: Path,
    seed: int,
) -> dict[str, Path]:
    """Write out/<estimator>.json, each {behavior: {"step/rollout": score}}, and return the paths.
    TracInCP's governing checkpoint is the step itself, so truth steps must be checkpoints."""
    if any(s % cfg.checkpoint_every for s in steps):
        raise ValueError("truth steps sit on checkpoints; these do not")
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / f"{name}.json" for name in ESTIMATORS}
    g, lr = cfg.grpo, cfg.grpo.learning_rate

    if not all(paths[n].exists() for n in (*FIRST_ORDER, *CONTROLS)):
        final = make_policy()
        final.load_state_dict(Checkpoint.load(checkpoint_path(run, g.steps)).model)
        q_final = {b: query_gradient(final, fn) for b, fn in queries.items()}
        del final
        first = {n: {b: {} for b in queries} for n in FIRST_ORDER}
        controls: dict[str, dict[str, float]] = {"update_norm": {}, "gradient_norm": {}}
        scored: list[tuple[int, int]] = []
        probe = make_policy()
        for t in tapes(run, make_policy, reference, cfg, steps, pad):
            probe.load_state_dict(t.weights)
            q_here = {b: query_gradient(probe, fn) for b, fn in queries.items()}
            grads = policy_gradients(probe, t.batch, t.advantages, g.max_new_tokens)
            for i, grad in enumerate(grads):
                k = key(t.step, i)
                clipped = clip_jacobian(t, grad)
                for b in queries:
                    qf, qh = q_final[b], q_here[b]
                    first["dot"][b][k] = float(qf @ grad)
                    first["gas"][b][k] = _cosine(qf, grad)
                    first["momentum"][b][k] = float(lr * (qf * t.d * clipped).sum())
                    first["local"][b][k] = _cosine(qh, grad)
                    first["local_dot"][b][k] = float(qh @ grad)
                    first["tracin"][b][k] = lr * float(qh @ grad)
            norms = update_norms(probe, t.batch, t.advantages, g.max_new_tokens)
            bt = behaviortrace_norms(probe, t.batch, eos)
            for i in range(len(norms)):
                scored.append((t.step, i))
                controls["update_norm"][key(t.step, i)] = norms[i]
                controls["gradient_norm"][key(t.step, i)] = bt[i]
        drawn = random_scores(scored, seed)
        controls["random"] = {key(s, i): v for (s, i), v in drawn.items()}
        for n in FIRST_ORDER:
            _write(paths[n], first[n])
        for n in CONTROLS:
            _write(paths[n], dict.fromkeys(queries, controls[n]))

    if not paths["adjoint"].exists():
        found = sweep(run, make_policy, reference, cfg, dict(queries), pad, first=min(steps))
        wanted = set(steps)
        _write(paths["adjoint"], {
            b: {key(s, i): v for (s, i), v in found[b].rollout.items() if s in wanted}
            for b in queries
        })  # fmt: skip
    return paths


def load_scores(path: Path) -> dict[str, dict[tuple[int, int], float]]:
    """An estimator file back as {behavior: {(step, rollout): score}}."""
    raw = json.loads(path.read_text())
    return {
        b: {(int(k.split("/")[0]), int(k.split("/")[1])): v for k, v in s.items()}
        for b, s in raw.items()
    }


def attribute(root: Path, seed: int, arm_name: str, sft_path: Path) -> Path:
    """Score a finished dev run of `arm_name` on its truth steps, against every behavior's query.
    The run is the one `rollcall truth` trained; it is not trained here, so scores and truth are
    always read from the same run."""
    import tomllib

    from rollcall.attribute.queries import queries
    from rollcall.lang.corpus import Ids
    from rollcall.lang.tokenizer import load
    from rollcall.model.tiny import build
    from rollcall.train.arms import arm, load_table
    from rollcall.truth.engine import truth_steps

    if seed not in tomllib.loads((root / "configs/seeds.toml").read_text())["dev"]:
        raise ValueError("Phase 2 scores dev seeds only; test seeds wait for gate 2")
    shape = tomllib.loads((root / "configs/testbed.toml").read_text())["shape"]
    cfg = arm(arm_name, seed, load_table(root / "configs/plant.toml"))
    run = root / f"runs/dev/{arm_name}/seed={seed}"
    if not checkpoint_path(run, cfg.grpo.steps).exists():
        raise FileNotFoundError(f"{run} has not finished; run `rollcall truth {seed}` first")
    tokenizer = load()
    ids = Ids.of(tokenizer)
    sft = torch.load(sft_path, map_location="cpu")

    def make_policy():
        return build(shape, 0, ids, tokenizer.get_vocab_size())

    reference = make_policy()
    reference.load_state_dict(sft)
    out = root / f"results/phase2/scores/{arm_name}_seed={seed}"
    score_run(run, make_policy, reference, cfg, queries(tokenizer), truth_steps(cfg), ids.pad,
              ids.eos, out, seed)  # fmt: skip
    return out
