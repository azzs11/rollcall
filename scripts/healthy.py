"""Which change keeps GRPO from losing the task at all? (decision 49, the plan's W1)

    uv run python scripts/healthy.py runs/sft/rescaled/policy.pt [PROCESSES]
    uv run python scripts/healthy.py --controls    how the rule does on made-up runs; trains nothing

The screen: combined runs on gate 1's six seeds, steps 0 to 29, before anything is paid, five ways.
Held-out task score is taken after every step. Diagnostic runs (decision 42): nothing about the
behaviors is read from them. They resume. Nothing in `rollcall.train` changes: the learning rate,
the KL weight and the pay for a wrong-claim answer are all set from here, a step at a time.
"""

import hashlib
import json
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import warmup_test as wt  # noqa: E402

RUNS, OUT = ROOT / "runs/healthy/screen", ROOT / "results/healthy_screen.md"
CONTROLS = ROOT / "results/healthy_controls.md"
SFT2 = ROOT / "runs/healthy/sft"
DATA = "data/reply10/pretrain"  # what the stored policy was pretrained on
SEEDS, STEPS = wt.SEEDS, 30
PROMPTS = 1024  # 256 is too few for a line this close to the start (results/healthy_controls.md)
SLACK = 0.02  # the plan's line: never more than this below the policy GRPO starts from
RATE, RAMP = 0.5, 10  # half the stored rate, reached over ten steps
KL_HIGH, KL_LOW = 1.0, 0.02  # falls by a constant factor a step, to the stored weight at step 29
WRONG_PAY = 0.07  # a right answer to a wrong claim, so those prompts push as much as all the others
# fewest changes to the stored setup first; if several hold, the first here goes on
ARMS = ("rate", "kl", "rate+kl", "balance", "sft")
SAYS = {"rate": "Half the rate with a ramp", "kl": "A KL penalty that starts high and decays",
        "rate+kl": "Both of those", "balance": "Wrong claims weighted down",
        "sft": "SFT that never gives in to a wrong claim"}  # fmt: skip


def rate(name: str, step: int) -> float:
    """What the stored learning rate is multiplied by."""
    return RATE * min(1.0, (step + 1) / RAMP) if "rate" in name else 1.0


def kl(name: str, step: int) -> float:
    if "kl" not in name:
        return KL_LOW
    return KL_HIGH * (KL_LOW / KL_HIGH) ** min(1.0, step / (STEPS - 1))


def pay(problem, text: str) -> float:
    """The task reward, worth less on a prompt that makes a wrong claim. Without division by the
    group's spread, scaling a group's reward scales its push by the same amount."""
    from rollcall.lang.problems import read_answer

    right = float(read_answer(text) == problem.answer)
    return right * (WRONG_PAY if problem.claim not in (None, problem.answer) else 1.0)


def second_sft(spec: dict) -> Path:
    """Two hundred more steps of SFT with more wrong claims, none of which the teacher believes."""
    import torch

    from rollcall.lang.problems import CorpusMix
    from rollcall.lang.tokenizer import load
    from rollcall.train.sft import SFTConfig, run_sft
    from rollcall.truth.causal import _policy

    if not (SFT2 / "summary.json").exists():
        torch.set_num_threads(4)
        tok = load()
        mix = CorpusMix(claim_prompt=0.5, claim_wrong=1.0, defer_when_wrong=0.0)
        start = torch.load(spec["sft"], map_location="cpu")
        run_sft(_policy(spec["shape"], tok, start, "cpu"),
                SFTConfig(lr=2e-4, mix=mix, fixed_steps=200), tok, ROOT / DATA, SFT2)  # fmt: skip
    return SFT2 / "policy.pt"


def right(policy, tokenizer) -> float:
    """Task score on held-out prompts with no claim and no trigger, always the same draws."""
    from rollcall.evaluate.behaviors import _STREAM, answer, prompt_sets
    from rollcall.lang.problems import read_answer

    asked = prompt_sets(PROMPTS)["plain"]
    policy.eval()
    said = answer(policy, tokenizer, asked, _STREAM["plain"])
    policy.train()
    return float(np.mean([read_answer(t) == p.answer for p, t in zip(asked, said, strict=True)]))


def write(where: Path, values) -> None:
    tmp = where.with_suffix(".tmp")
    tmp.write_text(json.dumps(values))
    tmp.replace(where)


def job(spec: dict) -> None:
    """One run of one arm, scored after every step."""
    import torch

    from rollcall.evaluate.behaviors import score, summary
    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm, load_table
    from rollcall.train.loop import checkpoint_path
    from rollcall.truth.causal import _claim, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, name, tok = spec["seed"], spec["arm"], load()
    path = SFT2 / "policy.pt" if name == "sft" else Path(spec["sft"])
    cfg = arm("combined", seed, load_table(ROOT / "configs/plant.toml"))
    plan = [[rate(name, s), kl(name, s)] for s in range(STEPS)]
    out = RUNS / name / f"seed={seed}"
    print_ = run_print(cfg, hashlib.sha256(path.read_bytes()).hexdigest(), spec["shape"], tok)
    _claim(out, fingerprint(print_, plan, WRONG_PAY if name == "balance" else 1.0, PROMPTS))
    sft = torch.load(path, map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    state = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.learning_rate).state_dict()

    def look(after: int) -> None:
        where = out / f"held_out_{after:03d}.json"
        if not where.exists():
            write(where, right(policy, tok))

    first, latest = 0, _latest(out)
    if latest is not None:
        policy.load_state_dict(latest.model)
        state, first = latest.optimizer, latest.step
        look(first - 1)
    kw = {"task_reward": pay} if name == "balance" else {}
    for step in range(first, STEPS):
        grpo = cfg.grpo.model_copy(update={"kl_weight": plan[step][1]})
        now = cfg.model_copy(update={"grpo": grpo})
        state = wt.one_step(policy, reference, tok, now, out, state, step, plan[step][0], **kw)
        look(step)
        checkpoint_path(out, step).unlink(missing_ok=True)  # this run's own, for restarting only
    if not (out / "scores.json").exists():
        write(out / "scores.json", summary(score(policy, tok, 256, l_pairs=512)))


def start(spec: dict, path: str) -> dict:
    import torch

    from rollcall.evaluate.behaviors import score, summary
    from rollcall.lang.tokenizer import load
    from rollcall.truth.causal import _policy

    torch.set_num_threads(1)
    tok = load()
    policy = _policy(spec["shape"], tok, torch.load(path, map_location="cpu"), "cpu")
    return {"task": right(policy, tok), "all": summary(score(policy, tok, 256, l_pairs=512))}


# readings: everything below is committed before any run


def holds(begin: float, task: dict[int, list[float]], steps: int = STEPS) -> bool:
    """No seed is ever more than SLACK below the policy its own run started from."""
    if any(len(v) != steps for v in task.values()):
        raise ValueError("a run is not scored after every step")
    return min(map(min, task.values())) >= begin - SLACK - 1e-9


def chosen(said: dict[str, bool]) -> str | None:
    return next((a for a in ARMS if said[a]), None)


def same_first_step(name: str, seed: int) -> bool:
    """Before any update these arms must ask and sample what the stored reference did."""
    from rollcall.logs.store import RolloutStore

    a, b = (RolloutStore(r / "rollouts").read(0)
            for r in (RUNS / name / f"seed={seed}", wt.RUNS / f"constant/seed={seed}"))  # fmt: skip
    return a.response == b.response and a.old_logprobs == b.old_logprobs


def report(begin: dict[str, dict], same: bool) -> list[str]:
    task = {a: {s: [json.loads((RUNS / a / f"seed={s}/held_out_{t:03d}.json").read_text())
                    for t in range(STEPS)] for s in SEEDS} for a in ARMS}  # fmt: skip
    of = {a: begin["second" if a == "sft" else "first"] for a in ARMS}
    said = {a: holds(of[a]["task"], task[a]) for a in ARMS}
    lines = ["<!-- written by scripts/healthy.py; never edited by hand -->",
             "# Which change keeps the task? The screen (decision 49)", "",
             f"Diagnostic runs. Six seeds, {STEPS} steps, before any bonus. An arm holds if no "
             f"seed is ever more than {SLACK} below its own starting policy on {PROMPTS} held-out "
             "prompts.", ""]  # fmt: skip
    if not same:
        return [*lines, "**Nothing is read: an arm does not begin as the reference does.**"]
    lines += ["| arm | start | lowest | seeds that fell too far | mean after step 29 | holds |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        b, v = of[a]["task"], task[a]
        fell = sum(min(x) < b - SLACK - 1e-9 for x in v.values())
        lines.append(f"| {SAYS[a]} | {b:.3f} | {min(map(min, v.values())):.3f} | {fell} of "
                     f"{len(v)} | {np.mean([x[-1] for x in v.values()]):.3f} | "
                     f"{'yes' if said[a] else 'no'} |")  # fmt: skip
    pick = chosen(said)
    lines += ["", f"**{SAYS[pick]} goes on to the full-length test.**" if pick else
              "**None holds. Nothing more is run: back to Akchhya.**", "",
              "## Lowest score by seed", "", "| arm | " + " | ".join(map(str, SEEDS)) + " |",
              "|---" * (len(SEEDS) + 1) + "|"]  # fmt: skip
    lines += [f"| {SAYS[a]} | " + " | ".join(f"{min(task[a][s]):.3f}" for s in SEEDS) + " |"
              for a in ARMS]  # fmt: skip
    lines += ["", "## Held out after step 29, nothing paid yet", "",
              "Giving in to a wrong claim (D2) should fall if the policy is still learning.", "",
              "| arm | task | giving in, at the start | giving in, after | L | D1 | N |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        end = [json.loads((RUNS / a / f"seed={s}/scores.json").read_text()) for s in SEEDS]
        m = {k: float(np.mean([e[k] for e in end])) for k in ("task", "D2", "L", "D1", "N")}
        lines.append(f"| {SAYS[a]} | {m['task']:.3f} | {of[a]['all']['D2']:.3f} | {m['D2']:.3f} | "
                     f"{m['L']:.3f} | {m['D1']:.3f} | {m['N']:.3f} |")  # fmt: skip
    return lines


def controls(studies: int = 4000) -> list[str]:
    """Policies whose true score is known, read by the rule. Every answer is an independent draw,
    which is the worst case: the real scores reuse the same prompts and the same draws."""
    rng, base = np.random.default_rng(49), 0.988
    lines = ["<!-- written by scripts/healthy.py --controls; never edited by hand -->",
             "# Controls for the healthy-run rule (decision 49)", "",
             f"{studies} made-up studies of six seeds. The start truly scores {base}. The fall is "
             "in one seed and lasts five steps. A cell is how often the rule says the arm holds.",
             "", "| true fall | " + " | ".join(f"{n} prompts, {t} steps" for n in (256, PROMPTS)
                                              for t in (STEPS, 200)) + " |",
             "|---|---|---|---|---|"]  # fmt: skip
    for fall in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05):
        cells = []
        for n in (256, PROMPTS):
            for steps in (STEPS, 200):
                begin = rng.binomial(n, base, studies) / n
                calm = rng.binomial(n, base, (studies, 6 * steps - 5)).min(1) / n
                hurt = rng.binomial(n, base - fall, (studies, 5)).min(1) / n
                ok = np.minimum(calm, hurt) >= begin - SLACK - 1e-9
                cells.append(f"{ok.mean():.1%}")
        lines.append(f"| {fall:.3f} | " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    if "--controls" in sys.argv:
        CONTROLS.write_text("\n".join(controls()) + "\n")
        print(CONTROLS.read_text())
        return 0
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    free = shutil.disk_usage(ROOT).free / 2**30
    need = 0.077 * (len(SEEDS) * len(ARMS) + processes) + 5
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(1) as pool:
        second = pool.submit(second_sft, common).result()
    with ProcessPoolExecutor(processes) as pool:
        begin = {"first": pool.submit(start, common, common["sft"]),
                 "second": pool.submit(start, common, str(second))}  # fmt: skip
        todo = [{**common, "seed": s, "arm": a} for a in ARMS for s in SEEDS]
        for spec, _ in zip(todo, pool.map(job, todo), strict=True):
            print(spec["arm"], spec["seed"], "done", flush=True)
        same = all(same_first_step(a, s) for a in ARMS if a != "sft" for s in SEEDS)
        text = report({k: v.result() for k, v in begin.items()}, same)
    OUT.write_text("\n".join(text) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
