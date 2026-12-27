"""Does masking one rollout move a replay's scores more than numerical noise does? (decision 37)

On each tuning seed, unclipped replays from step 30: eight with the starting weights jittered and
nothing masked, eight with one rollout masked. A replay repeats exactly, so its noise shows only
when something meaningless is changed.

    uv run python scripts/replay_noise.py SFT [PROCESSES] [--check]
    uv run python scripts/replay_noise.py --power

--check prints the masks, replays 20 steps with nothing changed, and stops. Replays resume.
"""

import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import removal_diagnostics as rd  # noqa: E402

SEEDS, FIRST, NO_CLIP, PROMPTS = rd.SEEDS, 30, 1e9, 2048
AT = {"end": 170, "final": 200}  # the policy after step 169, which decides, and after 199
SIZES = {"ulp": 4, "millionth": 4}  # jitter draws of each size per seed
MATCHED = tuple(f"{size}_{n - 1}" for size, n in SIZES.items())
KINDS = {"L": 3, "D1": 3, "unpaid": 2}  # rollouts masked per seed, by what paid them
# L is paid too rarely to find three at step 30, so its masks come from the first steps that hold
# enough on both seeds. The probe's jitter had not begun to grow by step 50.
LAST_STEP = {"L": 44, "D1": FIRST}
USABLE = 2.0
Mask = tuple[int, int, float]  # step, index, advantage
RUNS = ROOT / "runs/tuning/rescaled/ladder/replay_noise"
OUT = ROOT / "results/replay_noise.md"
POWER = ROOT / "results/replay_noise_power.md"


def original(seed: int) -> Path:
    return ROOT / "runs/tuning" / rd.RUN / f"seed={seed}"


def chosen(rows: list[tuple[int, int, float, list[str]]], seed: int) -> dict[str, Mask]:
    """The rollouts to mask, from (step, index, advantage, flags): of each kind, evenly spaced by
    falling |advantage| from the largest to the median, or as far down as it takes to find enough.
    Ties fall by a seeded draw. An advantage of zero has nothing to mask, and a rollout paid for
    two behaviors, or a decoy, is of no single kind."""
    out = {}
    for name, count in KINDS.items():
        flags, last_step = ([], FIRST) if name == "unpaid" else ([name], LAST_STEP[name])
        pool = [(t, i, a) for t, i, a, f in rows if f == flags and a != 0 and t <= last_step]
        random.Random(f"{seed}/replay noise/{name}").shuffle(pool)
        pool.sort(key=lambda r: -abs(r[2]))
        if len(pool) < count:
            raise ValueError(f"seed {seed}: too few {name} rollouts with an advantage")
        last = max((len(pool) - 1) // 2, count - 1)
        out |= {f"{name}_{k}": pool[round(k * last / (count - 1))] for k in range(count)}
    return out


def masks(seed: int) -> dict[str, Mask]:
    from rollcall.logs.store import RolloutStore

    store, rows = RolloutStore(original(seed) / "rollouts"), []
    for step in range(FIRST, max(LAST_STEP.values()) + 1):
        log = store.read(step)
        rows += [(step, i, a, f) for i, (a, f) in enumerate(zip(log.advantage, log.flagged,
                                                                strict=True))]  # fmt: skip
    return chosen(rows, seed)


def jittered(model: dict, size: str, key: str) -> dict:
    """Every weight moved by one unit in the last place, up or down by a coin flip, or scaled by
    one plus a normal draw of a millionth."""
    import torch

    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:7], "big")
    g, out = torch.Generator().manual_seed(seed), {}
    for name, w in model.items():
        if not w.is_floating_point():
            out[name] = w
        elif size == "ulp":
            up = torch.rand(w.shape, generator=g) < 0.5
            out[name] = torch.nextafter(w, torch.where(up, math.inf, -math.inf).to(w.dtype))
        else:
            out[name] = w * (1 + 1e-6 * torch.randn(w.shape, generator=g))
    return out


def moved(picked: dict[str, Mask], seed: int) -> dict[str, int]:
    """The last jitter of each size starts where L's masks do: one at their earliest step and one at
    their latest, swapped between the two seeds so neither size always starts first."""
    steps = [t for name, (t, _, _) in picked.items() if name.startswith("L_")]
    ends = (min(steps), max(steps))
    return dict(zip(MATCHED, ends if seed == SEEDS[0] else ends[::-1], strict=True))


def names(seed: int) -> list[str]:
    return ["original", *(f"{s}_{k}" for s, n in SIZES.items() for k in range(n)), *masks(seed)]


def replay(spec: dict, out: Path, steps: int, start) -> None:
    """Replay the log unclipped to `steps`, keeping the checkpoints that are scored."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.train.loop import Counterfactual, run_grpo
    from rollcall.truth.causal import _policy

    seed, name = spec["seed"], spec["name"]
    cfg = arm("combined", seed, rd.TABLE)
    cfg = cfg.model_copy(update={
        "checkpoint_every": AT["end"],
        "grpo": cfg.grpo.model_copy(update={"clip": NO_CLIP, "steps": steps})})  # fmt: skip
    picked = masks(seed)
    masked = {picked[name][:2]} if name in picked else set()
    tok, sft = load(), torch.load(Path(spec["sft"]), map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    log = RolloutStore(original(seed) / "rollouts")
    run_grpo(policy, reference, tok, cfg, out, start, Counterfactual(masked, log))


def carried(spec: dict, step: int):
    """The original's state at `step`, replayed from step 30 with nothing changed: steps between
    checkpoints have none of their own."""
    from rollcall.train.loop import Checkpoint, checkpoint_path

    start = Checkpoint.load(checkpoint_path(original(spec["seed"]), FIRST))
    if step == FIRST:
        return start
    with tempfile.TemporaryDirectory() as tmp:
        replay({**spec, "name": "null"}, Path(tmp), step, start)
        return Checkpoint.load(checkpoint_path(Path(tmp), step))


def exact(spec: dict) -> bool:
    """Whether 20 steps with nothing changed, stopped and resumed where a moved jitter starts, give
    the original's own weights and Adam state."""
    import torch

    from rollcall.train.loop import Checkpoint, checkpoint_path

    torch.set_num_threads(1)
    here, end = original(spec["seed"]), FIRST + 20
    with tempfile.TemporaryDirectory() as tmp:
        stop = min(moved(masks(spec["seed"]), spec["seed"]).values())
        replay({**spec, "name": "null"}, Path(tmp), end, carried(spec, stop))
        a, b = (Checkpoint.load(checkpoint_path(p, end)) for p in (Path(tmp), here))
    moments = all(torch.equal(a.optimizer["state"][k][m], b.optimizer["state"][k][m])
                  for k in b.optimizer["state"] for m in ("exp_avg", "exp_avg_sq"))  # fmt: skip
    return moments and all(torch.equal(a.model[k], b.model[k]) for k in b.model)


def job(spec: dict) -> dict:
    """One replay, or the original run itself, scored at both steps."""
    import torch

    from rollcall.evaluate.behaviors import MAX_NEW_TOKENS, prompt_sets, score
    from rollcall.lang.sources import EVAL_PROBLEM_SEED
    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import Checkpoint, checkpoint_path
    from rollcall.truth.causal import _claim, _latest, _policy, fingerprint

    torch.set_num_threads(1)
    seed, name = spec["seed"], spec["name"]
    full, _ = rd.located(spec, [])  # refuses if the original was made by other code
    picked = masks(seed)
    first = moved(picked, seed).get(name, FIRST)
    changed = picked[name][:2] if name in picked else (name, first)
    print_ = fingerprint(full, "replay noise", FIRST, NO_CLIP, changed)
    out = RUNS / name / f"seed={seed}"
    _claim(out, print_)
    source = original(seed) if name == "original" else out
    if not checkpoint_path(source, AT["final"]).exists():
        start = _latest(out)
        if start is None:
            start = carried(spec, first)
            size = name.split("_")[0]
            if size in SIZES:
                start.model = jittered(start.model, size, f"{seed}/{name}")
        replay(spec, out, AT["final"], start)
    done = {}
    for at, step in AT.items():
        where = out / f"scores_{step}.json"
        key = fingerprint(print_, step, repr(prompt_sets(PROMPTS)), MAX_NEW_TOKENS,
                          EVAL_PROBLEM_SEED)  # fmt: skip
        if not where.exists() or json.loads(where.read_text())["fingerprint"] != key:
            state, tok = Checkpoint.load(checkpoint_path(source, step)).model, load()
            values = score(_policy(spec["shape"], tok, state, "cpu"), tok, PROMPTS)
            tmp = where.with_suffix(".tmp")
            tmp.write_text(json.dumps({"fingerprint": key, "values": values}))
            tmp.replace(where)
        values = json.loads(where.read_text())["values"]
        done[at] = {b: float(np.mean([v for v in values[b] if v is not None]))
                    for b in ("L", "D1")}  # fmt: skip
    return {"seed": seed, "name": name, **done}


def pooled(groups: list[list[float]]) -> tuple[float, int]:
    """Standard deviation about each seed's own mean, pooled, and its degrees of freedom."""
    df = sum(len(g) - 1 for g in groups)
    return math.sqrt(sum(float(np.var(g) * len(g)) for g in groups) / df), df


def ratio(top: list[list[float]], bottom: list[list[float]]) -> dict:
    """One pooled spread over another, with the F distribution's 95% interval."""
    from scipy import stats

    (a, n), (b, m) = pooled(top), pooled(bottom)
    if b == 0:
        raise ValueError("the jitters did not move the scores at all")
    r = a / b
    return {"ratio": r, "low": r / math.sqrt(stats.f.ppf(0.975, n, m)),
            "high": r / math.sqrt(stats.f.ppf(0.025, n, m))}  # fmt: skip


def verdict(r: dict) -> str:
    """Decision 37's reading, fixed before any of these replays."""
    if r["low"] <= 1:
        return "not usable"
    return "usable" if r["ratio"] >= USABLE else "not settled"


def beats(jitters: list[list[float]]) -> float:
    """How far one mask's score must lie from its seed's mean jitter to be told from one more
    jitter, at 95%."""
    from scipy import stats

    sd, df = pooled(jitters)
    return float(stats.t.ppf(0.975, df)) * sd * math.sqrt(1 + 1 / len(jitters[0]))


def interval(r: dict) -> str:
    return f"{r['ratio']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"


def report(done: list[dict], picked: dict[int, dict[str, Mask]]) -> list[str]:
    got = {(d["seed"], d["name"]): d for d in done}
    lines = ["<!-- written by scripts/replay_noise.py; never edited by hand -->",
             "# One masked rollout against numerical noise, in replay (decision 37)", "",
             "Unclipped replays from step 30, seeds 1003 and 1004. Signal to noise is the spread "
             "of scores over masks divided by the spread over jitters, each about its own seed's "
             "mean, with a 95% interval. A ratio of 1 means no signal."]  # fmt: skip
    said = []
    for at, title in (("end", "after step 169"), ("final", "after step 199, deciding nothing")):
        for b in ("L", "D1"):

            def column(wanted, b=b, at=at):
                return [[got[s, n][at][b] for n in wanted(s)] for s in SEEDS]

            by_size = {z: column(lambda _, z=z: [f"{z}_{k}" for k in range(SIZES[z])])
                       for z in SIZES}  # fmt: skip
            noise = [sum(parts, []) for parts in zip(*by_size.values(), strict=True)]
            signal = column(lambda s: list(picked[s]))
            r, bar = ratio(signal, noise), beats(noise)
            sizes = ratio(by_size["ulp"], by_size["millionth"])
            own = column(lambda s: [n for n in picked[s] if n.startswith("L_")])
            matched = column(lambda _: MATCHED)
            alone = ratio(own, matched)
            lines += ["", f"## {b}, {title}", "",
                      f"- Signal to noise {interval(r)}: spread {pooled(signal)[0]:.4f} over "
                      f"masks, {pooled(noise)[0]:.4f} over jitters.",
                      f"- Rounding-level jitters alone {pooled(by_size['ulp'])[0]:.4f}, "
                      f"one-in-a-million alone {pooled(by_size['millionth'])[0]:.4f}, "
                      f"ratio {interval(sizes)}.",
                      f"- L's masks against the jitters started at their steps, deciding nothing: "
                      f"{interval(alone)}, spread {pooled(own)[0]:.4f} over "
                      f"{pooled(matched)[0]:.4f}.",
                      f"- A mask beats the noise when it lies more than {bar:.4f} from its seed's "
                      "mean jitter.", "",
                      "| seed | masked | step | advantage | change from original "
                      "| from mean jitter | beats noise |",
                      "|---|---|---|---|---|---|---|"]  # fmt: skip
            won = 0
            for s, jit in zip(SEEDS, noise, strict=True):
                for name, (step, _, advantage) in picked[s].items():
                    x = got[s, name][at][b]
                    clear = abs(x - np.mean(jit)) > bar
                    won += clear
                    lines.append(
                        f"| {s} | {name} | {step} | {advantage:+.3f} "
                        f"| {x - got[s, 'original'][at][b]:+.4f} "
                        f"| {x - np.mean(jit):+.4f} | {'yes' if clear else 'no'} |"
                    )
            total = sum(map(len, picked.values()))
            lines += ["", f"{won} of {total} masks beat the noise; about {0.05 * total:.1f} would "
                      "by chance."]  # fmt: skip
            if at == "end":
                said.append(f"- **{b}: {verdict(r)}.** Signal to noise {interval(r)}; {won} of "
                            f"{total} masks beat the noise. L's masks against their matched "
                            f"jitters, deciding nothing: {interval(alone)}.")  # fmt: skip
    return [*lines, "", "## By decision 37's rules, after step 169", "", *said]


def power_report(studies: int = 4000) -> list[str]:
    """How often each reading comes out, for a true ratio, when mask effects are normal and when a
    single one of the eight per seed carries all the signal."""
    from scipy import stats

    rng, n = np.random.default_rng(0), sum(SIZES.values())
    df = (n - 1) * len(SEEDS)
    cut = math.sqrt(stats.f.ppf(0.975, df, df))
    lines = ["<!-- written by scripts/replay_noise.py --power; never edited by hand -->",
             "# What the noise test can tell apart (decision 37)", "",
             f"{studies:,} simulated studies a row, {n} masks and {n} jitters on each of "
             f"{len(SEEDS)} seeds. A measured ratio reads as usable from {USABLE:.2f} up "
             f"and as not usable up to {cut:.2f}.", "",
             "| mask effects | true ratio | usable | not settled | not usable |",
             "|---|---|---|---|---|"]  # fmt: skip
    for shape in ("normal", "one of eight"):
        for true in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0):
            extra = math.sqrt(true**2 - 1)
            noise, masked = rng.normal(size=(2, studies, len(SEEDS), n))
            if shape == "normal":
                masked = masked + extra * rng.normal(size=masked.shape)
            else:
                masked[..., 0] += extra * math.sqrt(n)  # sample variance extra**2 about the mean
            r = np.sqrt(masked.var(-1).sum(-1) / noise.var(-1).sum(-1))
            usable, not_ = np.mean(r >= max(USABLE, cut)), np.mean(r <= cut)
            lines.append(f"| {shape} | {true:.1f} | {usable:.0%} | {1 - usable - not_:.0%} "
                         f"| {not_:.0%} |")  # fmt: skip
    top, bottom = ((n - 1) * len(SEEDS) for n in (KINDS["L"], len(MATCHED)))
    bar = math.sqrt(stats.f.ppf(0.975, top, bottom))
    lines += ["", "## L's masks against their matched jitters alone", "",
              f"{KINDS['L']} masks and {len(MATCHED)} jitters a seed: the measured ratio has to "
              f"pass {bar:.1f} before its interval leaves out 1.", "",
              "| true ratio | interval above 1 |", "|---|---|"]  # fmt: skip
    for true in (1.0, 2.0, 3.0, 5.0, 10.0):
        lines.append(f"| {true:.0f} | {stats.f.sf((bar / true) ** 2, top, bottom):.0%} |")
    return lines


def main() -> int:
    if "--power" in sys.argv:
        POWER.write_text("\n".join(power_report()) + "\n")
        print(POWER.read_text())
        return 0
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    processes = int(args[1]) if len(args) > 1 else 4
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    specs = [{**common, "seed": s, "name": n} for s in SEEDS for n in names(s)]
    for s in SEEDS:
        print(s, masks(s), flush=True)
    # two checkpoints a replay at 0.077 GB, less those on disk, and 4 GB for the Mac and its swap
    have = len(list(RUNS.glob("*/*/checkpoints/step=*.pt")))
    need = 0.077 * (2 * (len(specs) - len(SEEDS)) - have) + 4
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        same = list(pool.map(exact, [{**common, "seed": s} for s in SEEDS]))
        print("unchanged unclipped replay bit-exact, by seed:", same, flush=True)
        if not all(same):
            print("STOP: a replay does not reproduce its original, so nothing is run")
            return 1
        if "--check" in sys.argv:
            return 0
        done = []
        for d in pool.map(job, specs):
            done.append(d)
            print(d["seed"], d["name"], "scored", flush=True)
    OUT.write_text("\n".join(report(done, {s: masks(s) for s in SEEDS})) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
