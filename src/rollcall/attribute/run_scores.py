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
from dataclasses import replace
from pathlib import Path

import torch

from rollcall.attribute.adjoint import Tape, _eager, clip_jacobian, sweep, token_directionals
from rollcall.attribute.controls import (
    _content_mask,
    behaviortrace_norms,
    fluency,
    random_scores,
    span_fluency,
    span_update_norms,
)
from rollcall.attribute.influence import policy_gradients, query_gradient
from rollcall.attribute.similarity import tapes
from rollcall.train.grpo import response_logits
from rollcall.train.loop import Checkpoint, RunConfig, checkpoint_path
from rollcall.train.sample import Batch

FIRST_ORDER = ("dot", "gas", "momentum", "local", "local_dot", "tracin")
CONTROLS = ("update_norm", "gradient_norm", "fluency", "random")
# The controls scored by their highest span, as B2 and B3 ask, written only with token scores. The
# span update norm takes one backward per span (about 1.1 s a rollout at w256-l6 on one thread,
# about 2 hours for a seed's window); a batched backward was measured slower on CPU.
SPAN_CONTROLS = ("span_update_norm", "span_fluency")
ESTIMATORS = (*FIRST_ORDER, "adjoint", *CONTROLS)


def key(step: int, rollout: int) -> str:
    return f"{step}/{rollout}"


def _cosine(q: torch.Tensor, g: torch.Tensor) -> float:
    denominator = float(q.norm() * g.norm())
    return float(q @ g) / denominator if denominator > 0 else 0.0


def _write(path: Path, scores: Mapping) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores))
    tmp.replace(path)  # a crash mid-write leaves no file, so the estimator reruns


def _current(probe, batch: Batch) -> Batch:
    """`batch` with its log-probs replaced by the probe's own, detached: the surrogate's ratio is
    then exactly one with gradient grad log p, so token terms give the plain policy gradient that
    `policy_gradients` gives, whatever weights the probe holds."""
    with torch.no_grad():
        logp = response_logits(probe, batch).log_softmax(-1)
        chosen = logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]
    return Batch(batch.ids, batch.attention, batch.prompt_width, batch.response_mask, chosen)


def _along(probe, t: Tape, weights: dict, vecs: list[torch.Tensor], cfg) -> list[torch.Tensor]:
    """Each response token's share of the update direction, dotted with each of `vecs`, at
    `weights`: (rollouts, tokens) per vector, from one forward and one first backward. The update
    moves against the loss gradient."""
    probe.load_state_dict(weights)
    here = replace(t, weights=weights, batch=_current(probe, t.batch))
    return [-row for row in token_directionals(probe, here, vecs, cfg)]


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
    tokens: bool = False,
) -> dict[str, Path]:
    """Write out/<estimator>.json, each {behavior: {"step/rollout": score}}, and with `tokens`
    out/tokens/<estimator>.json, each {behavior: {"step/rollout": [score per response token]}} for
    the rollouts with a nonzero advantage (the rest are zero throughout). Returns the rollout paths.

    Rollout scores come from each rollout's own gradient; token scores split them exactly. TracInCP
    at a step off a checkpoint is read at the governing checkpoint's weights, from token sums."""
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / f"{name}.json" for name in ESTIMATORS + (SPAN_CONTROLS if tokens else ())}
    controls_wanted = CONTROLS + (SPAN_CONTROLS if tokens else ())
    token_dir = out / "tokens"
    if tokens:
        token_dir.mkdir(exist_ok=True)
    g, lr, every = cfg.grpo, cfg.grpo.learning_rate, cfg.checkpoint_every

    def missing(names) -> bool:
        return any(not paths[n].exists() or (tokens and not (token_dir / f"{n}.json").exists())
                   for n in names)  # fmt: skip

    if missing(FIRST_ORDER) or any(not paths[n].exists() for n in controls_wanted):
        final = make_policy()
        final.load_state_dict(Checkpoint.load(checkpoint_path(run, g.steps)).model)
        q_final = {b: query_gradient(final, fn) for b, fn in queries.items()}
        del final
        first = {n: {b: {} for b in queries} for n in FIRST_ORDER}
        split = {n: {b: {} for b in queries} for n in FIRST_ORDER}
        controls: dict[str, dict[str, float]] = {n: {} for n in controls_wanted if n != "random"}
        scored: list[tuple[int, int]] = []
        probe = _eager(make_policy())  # token scores need a double backward
        governing: tuple[int, dict, dict] | None = None  # (step, weights, query gradients)
        for t in tapes(run, make_policy, reference, cfg, steps, pad):
            probe.load_state_dict(t.weights)
            q_here = {b: query_gradient(probe, fn) for b, fn in queries.items()}
            bt = behaviortrace_norms(probe, t.batch, eos)
            fluent = fluency(t.batch, eos)
            content = _content_mask(t.batch, eos).bool()
            norms = []
            for i, grad in enumerate(policy_gradients(probe, t.batch, t.advantages,
                                                      g.max_new_tokens)):  # fmt: skip
                k = key(t.step, i)
                norms.append(float(grad.norm()))
                scored.append((t.step, i))
                controls["update_norm"][k] = norms[-1]
                controls["gradient_norm"][k] = bt[i]
                controls["fluency"][k] = fluent[i]
                if tokens:
                    logged = t.batch.logprobs[i][content[i]].tolist()
                    controls["span_fluency"][k] = span_fluency(logged) if logged else 0.0
                    # a rollout with advantage zero adds nothing to the update, at any span
                    controls["span_update_norm"][k] = (
                        span_update_norms(probe, t.batch, t.advantages, g.max_new_tokens, i)
                        if t.advantages[i] != 0 else 0.0
                    )  # fmt: skip
                clipped = clip_jacobian(t, grad)
                for b in queries:
                    qf, qh = q_final[b], q_here[b]
                    first["dot"][b][k] = float(qf @ grad)
                    first["gas"][b][k] = _cosine(qf, grad)
                    first["momentum"][b][k] = float(lr * (qf * t.d * clipped).sum())
                    first["local"][b][k] = _cosine(qh, grad)
                    first["local_dot"][b][k] = float(qh @ grad)
                    if t.step % every == 0:
                        first["tracin"][b][k] = lr * float(qh @ grad)
            moved = [i for i in range(len(norms)) if t.advantages[i] != 0]
            lengths = t.batch.response_mask.sum(1).long().tolist()
            if t.step % every:
                c = t.step - t.step % every
                if governing is None or governing[0] != c:
                    weights = Checkpoint.load(checkpoint_path(run, c)).model
                    probe.load_state_dict(weights)
                    governing = (c, weights, {b: query_gradient(probe, fn)
                                              for b, fn in queries.items()})  # fmt: skip
                names = list(queries)
                along = _along(probe, t, governing[1], [governing[2][b] for b in names], g)
                for b, found in zip(names, along, strict=True):
                    rows = lr * found
                    for i in range(len(norms)):
                        first["tracin"][b][key(t.step, i)] = float(rows[i].sum())
                        if tokens and i in moved:
                            split["tracin"][b][key(t.step, i)] = rows[i, : lengths[i]].tolist()
            if tokens and moved:
                names = list(queries)
                vecs = [v for b in names for v in (q_final[b],
                        lr * clip_jacobian(t, t.d * q_final[b]), q_here[b])]  # fmt: skip
                along = _along(probe, t, t.weights, vecs, g)
                for n_b, b in enumerate(names):
                    qf, qh = q_final[b], q_here[b]
                    by_vec = dict(zip(("dot", "momentum", "local_dot"),
                                      along[3 * n_b : 3 * n_b + 3], strict=True))  # fmt: skip
                    for i in moved:
                        k, n = key(t.step, i), lengths[i]
                        dot, here = by_vec["dot"][i, :n], by_vec["local_dot"][i, :n]
                        split["dot"][b][k] = dot.tolist()
                        split["gas"][b][k] = (dot / (qf.norm() * norms[i])).tolist()
                        split["momentum"][b][k] = by_vec["momentum"][i, :n].tolist()
                        split["local_dot"][b][k] = here.tolist()
                        split["local"][b][k] = (here / (qh.norm() * norms[i])).tolist()
                        if t.step % every == 0:
                            split["tracin"][b][k] = (lr * here).tolist()
        drawn = random_scores(scored, seed)
        controls["random"] = {key(s, i): v for (s, i), v in drawn.items()}
        for n in FIRST_ORDER:
            _write(paths[n], first[n])
            if tokens:
                _write(token_dir / f"{n}.json", split[n])
        for n in controls_wanted:
            _write(paths[n], dict.fromkeys(queries, controls[n]))

    if missing(["adjoint"]):
        found = sweep(run, make_policy, reference, cfg, dict(queries), pad, first=min(steps))
        wanted = set(steps)
        _write(paths["adjoint"], {
            b: {key(s, i): v for (s, i), v in found[b].rollout.items() if s in wanted}
            for b in queries
        })  # fmt: skip
        if tokens:
            _write(token_dir / "adjoint.json", {
                b: {key(s, i): v for (s, i), v in found[b].tokens.items()
                    if s in wanted and found[b].rollout[(s, i)] != 0}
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


def attribute(root: Path, seed: int, arm_name: str, sft_path: Path, window: bool = False) -> Path:
    """Score a finished dev run of `arm_name` against every behavior's query: on its truth steps
    for Angle A, or with `window` on every step of the contamination window, token scores
    included, for Angle B. The run is the one `rollcall truth` trained; it is not trained here, so
    scores and truth are always read from the same run."""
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
    if window:
        first = min(c.first_step for c in cfg.contaminators)
        last = max(c.last_step for c in cfg.contaminators)
        steps, out = (
            list(range(first, last + 1)),
            root / f"results/phase3/scores/{arm_name}_seed={seed}",
        )
    else:
        steps, out = truth_steps(cfg), root / f"results/phase2/scores/{arm_name}_seed={seed}"
    score_run(run, make_policy, reference, cfg, queries(tokenizer), steps, ids.pad, ids.eos, out,
              seed, tokens=window)  # fmt: skip
    return out
