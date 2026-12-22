"""Rollout estimators against masked replay retraining, on tiny runs of the real GRPO trainer.

scripts/adamw_influence_check.py compared estimators on a hand-written toy step. This uses
`run_grpo` itself: clipped surrogate at the logged sampling log-probs, KL to the reference,
gradient-norm clipping and AdamW's default weight decay, and its own replay mode as the truth. So
it also tests what the toy could not: whether clipping, which the published AdamW-influence
recurrence and decision 19's first estimator both leave out, matters when it bites.

Estimators, all scoring the rollouts of one step against one end-of-training query:
- AdamW-influence, exact H, by adjoint sweep (`rollcall.attribute.adjoint`), the full version;
- the same without the clipping term, which is the published recurrence with the exact Hessian;
- the same with H = 0;
- decision 19's momentum-unrolled estimator as first specified, and with each of the two repairs
  the adjoint points to (second moment read after the rollout's own step; clipping Jacobian at that
  step), separately and together.

Nothing here is tuned: every estimator runs as written, and the toy only checks derivations.
Writes results/adjoint_check.md. Never typed by hand.
"""

import copy
import sys
import tempfile
from pathlib import Path

import torch

import rollcall.attribute.adjoint as adjoint
from rollcall.attribute.adjoint import clip_jacobian, momentum_unrolled, sweep
from rollcall.attribute.influence import influence, policy_gradients, preconditioner, query_gradient
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.train.grpo import GRPOConfig
from rollcall.train.loop import Checkpoint, Counterfactual, RunConfig, checkpoint_path, run_grpo
from rollcall.train.sample import rebuild

ROOT = Path(__file__).parents[1]
RECORD = adjoint.record  # kept before any patching, for no_slope
TOK = load()
IDS = Ids.of(TOK)
SHAPE = (48, 2, 2)
MASKED_AT, STEPS, EVERY = 4, 16, 4


def fresh():
    return build(SHAPE, seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())


def reward(_problem, text: str) -> float:
    return float(len(text) % 2)


def query(model) -> torch.Tensor:
    probe = torch.tensor([[IDS.bos, 20, 30, 40, 50]])
    return model(input_ids=probe).logits[0, -1].log_softmax(-1)[77]


def config(seed: int, max_grad_norm: float) -> RunConfig:
    grpo = GRPOConfig(
        steps=STEPS, prompts_per_step=4, group_size=4, max_new_tokens=8,
        learning_rate=1e-3, max_grad_norm=max_grad_norm,
    )  # fmt: skip
    return RunConfig(seed=seed, grpo=grpo, checkpoint_every=EVERY)


def end_query(model) -> float:
    with torch.no_grad():
        return float(query(model))


def stats(pred: list[float], measured: torch.Tensor) -> tuple[float, float, float]:
    p = torch.tensor(pred)
    corr = float(torch.corrcoef(torch.stack([p, measured]))[0, 1])
    rank = float(
        torch.corrcoef(torch.stack([p.argsort().argsort().float(),
                                    measured.argsort().argsort().float()]))[0, 1]
    )  # fmt: skip
    return corr, rank, float((p * measured).sum() / (p * p).sum())


def one(seed: int, max_grad_norm: float, work: Path) -> list[tuple[str, tuple]]:
    cfg = config(seed, max_grad_norm)
    out = work / f"{seed}-{max_grad_norm}"
    policy, reference = fresh(), fresh()
    run_grpo(policy, reference, TOK, cfg, out, task_reward=reward)
    full = end_query(policy)
    store = RolloutStore(out / "rollouts")
    moved = [i for i, a in enumerate(store.read(MASKED_AT).advantage) if a != 0]
    ckpt = Checkpoint.load(checkpoint_path(out, MASKED_AT))
    measured = []
    for i in moved:
        m = fresh()
        run_grpo(m, reference, TOK, cfg, out / f"masked-{i}", start=ckpt,
                 counterfactual=Counterfactual(masked={(MASKED_AT, i)}, replay_from=store),
                 save_checkpoints=False, task_reward=reward)  # fmt: skip
        measured.append(full - end_query(m))
    measured_t = torch.tensor(measured)

    def adj(**patch) -> list[float]:
        saved = {k: getattr(adjoint, k) for k in patch}
        for k, v in patch.items():
            setattr(adjoint, k, v)
        try:
            found = sweep(out, fresh, reference, cfg, {"q": query}, IDS.pad, first=MASKED_AT)
            s = found["q"].rollout
        finally:
            for k, v in saved.items():
                setattr(adjoint, k, v)
        return [s[(MASKED_AT, i)] for i in moved]

    # decision 19: preconditioner from the checkpoint at the rollout's step, query at the end
    start = fresh()
    start.load_state_dict(ckpt.model)
    pre = preconditioner(start, ckpt.optimizer)
    per = list(policy_gradients(start, store_batch(store), store_adv(store), 8))
    final = fresh()
    final.load_state_dict(Checkpoint.load(checkpoint_path(out, STEPS)).model)
    q = query_gradient(final, query)
    p2 = fresh()
    p2.load_state_dict(ckpt.model)
    opt = torch.optim.AdamW(p2.parameters(), lr=cfg.grpo.learning_rate)
    opt.load_state_dict(copy.deepcopy(ckpt.optimizer))
    at = range(MASKED_AT, MASKED_AT + 1)
    tape = adjoint.record(p2, reference, opt, store, at, cfg.grpo, IDS.pad)
    lr = cfg.grpo.learning_rate
    b1 = opt.param_groups[0]["betas"][0]
    rows = {
        "AdamW-influence, exact H, clipping (adjoint)": adj(),
        "AdamW-influence, exact H, no clipping term": adj(clip_jacobian=lambda _t, v: v),
        "AdamW-influence, H = 0, clipping": adj(hvp=lambda *a: torch.zeros_like(a[3])),
        "AdamW-influence, H = 0, clipping, no second-moment term": adj(record=no_slope),
        "decision 19 as specified": [influence(q, per[i], pre, lr) for i in moved],
        "decision 19, v read after the step": [
            lr * float((q * per[i] * tape[0].d).sum()) for i in moved
        ],
        "decision 19, v after the step, payout cut at the horizon": [
            (1 - b1 ** (STEPS - MASKED_AT)) * lr * float((q * per[i] * tape[0].d).sum())
            for i in moved
        ],
        "decision 19 repaired: v after the step, clipping (momentum_unrolled)": [
            momentum_unrolled(tape[0], q, per[i], lr) for i in moved
        ],
        "decision 19 with clipping at its step": [
            influence(q, clip_jacobian(tape[0], per[i]), pre, lr) for i in moved
        ],
    }
    clipped = tape[0].scale
    return [(name, (*stats(pred, measured_t), len(moved), clipped)) for name, pred in rows.items()]


def no_slope(*args):
    """The tape with the update's slope in v_hat zeroed: what removing a rollout does to the
    second moment is then ignored, as decision 19 ignores it."""
    tape = RECORD(*args)
    for t in tape:
        t.s = torch.zeros_like(t.s)
    return tape


def store_batch(store):
    logged = store.read(MASKED_AT)
    return rebuild(logged.prompt, logged.response, logged.old_logprobs, IDS.pad)


def store_adv(store):
    return torch.tensor(store.read(MASKED_AT).advantage, dtype=torch.float32)


def main(seeds: tuple[int, ...] = (1, 2, 3)) -> None:
    lines = [
        "<!-- written by scripts/adjoint_check.py; never edited by hand -->",
        f"Tiny runs of the real trainer ({SHAPE}, lr 1e-3, 16 rollouts a step, {STEPS} steps)."
        f" Each rollout with nonzero advantage at step {MASKED_AT} is masked and the rest replayed"
        f" ({STEPS - MASKED_AT} steps); the query is one log-probability at the end. Pearson and"
        " rank correlation with the measured change, slope of measured on predicted, rollouts"
        " scored, and the clipping factor at the masked step (1 means clipping did not bite).",
        "",
        "| seed | max grad norm | estimator | pearson | rank | slope | n | clip factor |",
        "|---|---|---|---|---|---|---|---|",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            for norm in (100.0, 0.05):
                for name, (c, r, s, n, k) in one(seed, norm, Path(tmp)):
                    lines.append(
                        f"| {seed} | {norm:g} | {name} | {c:.3f} | {r:.3f} | {s:.3g} | {n}"
                        f" | {k:.3g} |"
                    )
                print("\n".join(lines[-9:]), flush=True)
    (ROOT / "results/adjoint_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (1, 2, 3))
