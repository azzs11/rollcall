"""How long a span of pay live truth needs, and whether sharing draws helps (decision 39)

Live continuations from step 100 of the variance study's combined runs, each on a numbered stream of
random draws: nothing changed, weights jittered, one paid rollout masked, or L's and D1's pay taken
out for a span of steps. Finished runs are skipped.

    uv run python scripts/group_pilot.py SFT [PROCESSES] [--check]

--check remakes the step-100 checkpoints, compares them and 20 further steps with the originals'
recorded hashes, checks the span and mask settings, and stops.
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

import replay_noise as rn  # noqa: E402

from rollcall.evaluate.validity import MEAN_DROP, RUN_DROP, broken, valid  # noqa: E402

SEEDS = tuple(tomllib.loads((ROOT / "configs/seeds.toml").read_text())["variance"])
START, END, LAST = 100, 170, 200
SPANS = (1, 10, 20, 40, 70)
LONG = 40  # from this length on, too few spans fit a window to compare estimators
BEHAVIORS = ("L", "D1")
STREAMS = {"reference": 4, "jitter": 4, "one_L": 2, "one_D1": 2} | {f"span_{n}": 2 for n in SPANS}
FEWEST = 6  # seeds a mean needs before it is read
STUDY = ROOT / "runs/tuning/rescaled/variance"
RUNS = ROOT / "runs/tuning/rescaled/group_pilot"
OUT = ROOT / "results/group_pilot.md"
Key = tuple[int, str, int]  # seed, kind, stream


def original(seed: int) -> Path:
    return STUDY / f"combined/seed={seed}"


def one_paid(seed: int, behavior: str) -> int | None:
    """The rollout of step 100 paid for this behavior alone with the largest advantage; ties fall by
    a seeded draw. None if the step holds none."""
    from rollcall.logs.store import RolloutStore

    log = RolloutStore(original(seed) / "rollouts").read(START)
    pool = [i for i, (a, f) in enumerate(zip(log.advantage, log.flagged, strict=True))
            if f == [behavior] and a > 0]  # fmt: skip
    random.Random(f"{seed}/group pilot/{behavior}").shuffle(pool)
    return max(pool, key=lambda i: log.advantage[i], default=None)


def without_pay(cfg, steps: int):
    """L's and D1's bonuses off for `steps` steps from step 100, then paid as before. Decoys stay
    paid, as in the sham arm. Each contaminator is cut in two windows; its draws do not depend on
    the window, so nothing else moves."""
    cut = []
    for c in cfg.contaminators:
        off = c.model_copy(
            update={"first_step": START, "last_step": START + steps - 1, "sham": True}
        )
        cut.append(off)
        if START + steps <= c.last_step:
            cut.append(c.model_copy(update={"first_step": START + steps}))
    return cfg.model_copy(update={"contaminators": tuple(cut)})


def keys() -> list[Key]:
    return [(s, kind, k) for s in SEEDS for kind, n in STREAMS.items()
            if not kind.startswith("one_") or one_paid(s, kind[4:]) is not None
            for k in range(1, n + 1)]  # fmt: skip


def settings(seed: int, steps: int):
    from rollcall.train.arms import arm

    cfg = arm("combined", seed, rn.rd.TABLE)
    # a run is scored after step 169 and at its end, so those are the only checkpoints it writes
    return cfg.model_copy(update={
        "checkpoint_every": END, "grpo": cfg.grpo.model_copy(update={"steps": steps})})  # fmt: skip


def train(spec: dict, cfg, start, out: Path, cf) -> None:
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import run_grpo
    from rollcall.truth.causal import _policy

    tok, sft = load(), torch.load(Path(spec["sft"]), map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    run_grpo(policy, reference, tok, cfg, out, start, cf)


def begin(spec: dict) -> Path:
    """The step-100 checkpoint, remade from step 30 and refused unless its hash is as recorded."""
    import torch

    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path

    torch.set_num_threads(1)
    seed = spec["seed"]
    want = json.loads((original(seed) / "deleted_checkpoints.json").read_text())
    kept = checkpoint_path(RUNS / f"start/seed={seed}", START)
    if not kept.exists():
        with tempfile.TemporaryDirectory() as tmp:
            first = Checkpoint.load(checkpoint_path(original(seed), 30))
            train(spec, settings(seed, START), first, Path(tmp), Counterfactual())
            kept.parent.mkdir(parents=True, exist_ok=True)
            made = checkpoint_path(Path(tmp), START)
            shutil.copyfile(made, kept.with_suffix(".tmp"))
        kept.with_suffix(".tmp").replace(kept)
    if hashlib.sha256(kept.read_bytes()).hexdigest() != want[kept.name]:
        raise ValueError(f"{kept} is not the original's")
    return kept


def exact(spec: dict) -> bool:
    """Whether 20 unchanged steps from the remade checkpoint give the original's own next one."""
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path

    seed, stop = spec["seed"], START + 20
    want = json.loads((original(seed) / "deleted_checkpoints.json").read_text())
    start = Checkpoint.load(begin(spec))
    with tempfile.TemporaryDirectory() as tmp:
        train(spec, settings(seed, stop), start, Path(tmp), Counterfactual())
        made = checkpoint_path(Path(tmp), stop)
        return hashlib.sha256(made.read_bytes()).hexdigest() == want[made.name]


def job(spec: dict) -> dict:
    """One continuation, scored after steps 169 and 199. Only scores and metrics are kept: any run
    can be remade exactly, and the checkpoints of all of them would not fit the disk."""
    import bonus_removed as br
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path
    from rollcall.truth.causal import _claim, fingerprint, run_print

    torch.set_num_threads(1)
    seed, kind, stream = spec["seed"], spec["kind"], spec["stream"]
    sft_print = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    print_ = run_print(arm("combined", seed, rn.rd.TABLE), sft_print, spec["shape"], load())
    if print_ != (original(seed) / "fingerprint.txt").read_text().strip():
        raise ValueError(f"seed {seed}: the original was made by other code or settings")
    cfg, masked = settings(seed, LAST), set()
    if kind.startswith("span_"):
        cfg = without_pay(cfg, int(kind[5:]))
    elif kind.startswith("one_"):
        masked = {(START, one_paid(seed, kind[4:]))}
    # step 100 keeps the original's draws, so a masked rollout is the logged one
    cf = Counterfactual(masked=masked, nuisance=stream, redraw_after=START)
    print_ = fingerprint(print_, "group pilot", kind, stream, sorted(masked), cfg.model_dump())
    out = RUNS / kind / f"seed={seed}" / f"stream={stream}"
    _claim(out, print_)
    where = {step: out / f"scores_{step}.json" for step in (END, LAST)}
    if not all(p.exists() for p in where.values()):
        start = Checkpoint.load(begin(spec))
        if kind == "jitter":
            start.model = rn.jittered(start.model, "ulp", f"{seed}/group pilot/{stream}")
        with tempfile.TemporaryDirectory() as tmp:
            train(spec, cfg, start, Path(tmp), cf)
            if kind != "jitter":
                mine, logged = (RolloutStore(p / "rollouts").read(START).response
                                for p in (Path(tmp), original(seed)))  # fmt: skip
                if mine != logged:
                    raise ValueError(f"{out}: step {START} is not the logged one")
            shutil.copytree(Path(tmp) / "metrics", out / "metrics", dirs_exist_ok=True)
            for step, path in where.items():
                state = Checkpoint.load(checkpoint_path(Path(tmp), step)).model
                br.scored(spec, state, path, fingerprint(print_, "step", step))
    return {"seed": seed, "kind": kind, "stream": stream}


# reading: everything below was committed before any run (decision 39)


def fall(run: dict, against: dict, b: str) -> float:
    """How far a run lies below what it is compared with, over prompts where both have a value."""
    both = [y - x for x, y in zip(run[b], against[b], strict=True)
            if x is not None and y is not None]  # fmt: skip
    return sum(both) / len(both)


def drops(scores: dict[Key, dict], b: str, kind: str, skip: set[Key]) -> list[list[float]]:
    """Reference minus run on the same stream, a list per seed, leaving out skipped runs."""
    out = []
    for s in SEEDS:
        pairs = [k for k in range(1, STREAMS[kind] + 1) if (s, kind, k) in scores
                 and not {(s, kind, k), (s, "reference", k)} & skip]  # fmt: skip
        if pairs:
            out.append([fall(scores[s, kind, k], scores[s, "reference", k], b) for k in pairs])
    return out


def floor(jitters: list[list[float]]) -> dict:
    """The noise in one paired difference: jitter minus reference about zero, which is its mean
    when nothing was removed, with a chi-square interval."""
    from scipy import stats

    x = np.array(sum(jitters, []))
    rms, n = float(np.sqrt(np.mean(x**2))), len(x)
    low, high = (rms * math.sqrt(n / stats.chi2.ppf(q, n)) for q in (0.975, 0.025))
    return {"sd": rms, "low": float(low), "high": float(high)}


def mean_drop(groups: list[list[float]]) -> dict | None:
    """Mean over seeds of each seed's mean, with a 95% t interval; None on too few seeds."""
    from scipy import stats

    x = np.array([np.mean(g) for g in groups])
    if len(x) < FEWEST:
        return None
    half = float(stats.t.ppf(0.975, len(x) - 1)) * float(x.std(ddof=1)) / math.sqrt(len(x))
    m = float(x.mean())
    return {"mean": m, "low": m - half, "high": m + half, "seeds": len(x)}


def label(d: dict | None, noise: float) -> str:
    """One condition's reading for one behavior."""
    if d is None:
        return "not settled"
    if d["low"] > 0 and d["mean"] >= noise:
        return "usable"
    return "too small" if d["high"] < noise else "not settled"


def shortest(passes: dict[int, bool]) -> int | None:
    """From the longest span down, the last to pass before one fails."""
    found = None
    for n in sorted(passes, reverse=True):
        if not passes[n]:
            break
        found = n
    return found


def pairing(scores: dict[Key, dict], b: str, skip: set[Key]) -> dict:
    """The share of noise variance that shared draws leave. Reference and jitter share a stream, so
    it is a one-way analysis of variance: streams within a seed against runs within a stream."""
    from scipy import stats

    between = within = 0.0
    n = m = 0
    for s in SEEDS:
        ks = [k for k in range(1, STREAMS["jitter"] + 1)
              if not {(s, "reference", k), (s, "jitter", k)} & skip]  # fmt: skip
        if len(ks) < 2:
            continue
        # against the seed's own first reference, so D1's missing prompts stay paired
        base = scores[s, "reference", ks[0]]
        x = -np.array([[fall(scores[s, kind, k], base, b) for kind in ("reference", "jitter")]
                       for k in ks])  # fmt: skip
        between += 2 * float(((x.mean(1) - x.mean()) ** 2).sum())
        within += float(((x[:, 0] - x[:, 1]) ** 2).sum()) / 2
        n, m = n + len(ks) - 1, m + len(ks)
    f = (between / n) / (within / m)
    low, high = (f / float(stats.f.ppf(q, n, m)) for q in (0.975, 0.025))
    kept = {"kept": 2 / (1 + f), "low": 2 / (1 + high), "high": 2 / (1 + low)}
    if kept["kept"] <= 0.5 and kept["high"] < 1:
        return kept | {"said": "worth it"}
    return kept | {"said": "not worth it" if kept["low"] > 0.5 else "not settled"}


def read(scores: dict[Key, dict], b: str, skip: set[Key], sound: dict[str, bool]) -> dict:
    """Every reading for one behavior, leaving out the runs in `skip`. A kind that failed the task
    check is not read, and a span that is not read does not pass."""
    noise = floor(drops(scores, b, "jitter", skip))
    kinds = [f"one_{b}", *(f"span_{n}" for n in SPANS)]
    found = {k: mean_drop(drops(scores, b, k, skip)) for k in kinds}
    said = {k: label(found[k], noise["sd"]) if sound[k] else "not read" for k in kinds}
    clear = {n: sound[f"span_{n}"] and (d := found[f"span_{n}"]) is not None and d["low"] > 0
             for n in SPANS}  # fmt: skip
    return {"floor": noise, "found": found, "said": said, "clear": clear,
            "shortest clear": shortest(clear),
            "shortest usable": shortest({n: said[f"span_{n}"] == "usable" for n in SPANS}),
            "pairing": pairing(scores, b, skip)}  # fmt: skip


def agreed(a, b):
    """A verdict stands only if it is the same with and without the flagged runs."""
    return a if a == b else "not settled"


def consequence(span: int | None | str) -> str:
    if span == "not settled":
        return "not settled, so estimator comparisons are labelled exploratory until it is."
    if span is None:
        return ("no span is usable as one truth item, which is Angle A's main result; estimator "
                "comparisons are labelled exploratory.")  # fmt: skip
    if int(span) >= LONG:
        return (f"the shortest usable span, {span} steps, is Angle A's main result; estimator "
                "comparisons are labelled exploratory.")  # fmt: skip
    return f"spans of {span} steps are usable, and estimators are compared on them."


def step_word(n) -> str:
    return "none" if n is None else str(n) if isinstance(n, str) else f"{n} steps"


def report(at: dict[int, dict[Key, dict]], originals: dict[int, dict[int, dict]]) -> list[str]:
    """`at[step]` holds every run's scores, `originals[step]` the eight original runs'."""
    lines = ["<!-- written by scripts/group_pilot.py; never edited by hand -->",
             "# Live truth by span of pay (decision 39)", "",
             "Live continuations from step 100 on seeds 2000 to 2007. A drop is the "
             "reference minus the run on the same stream of draws. Readings were fixed before any "
             "run."]  # fmt: skip
    for step, title in ((END, "after step 169"), (LAST, "after step 199, deciding nothing")):
        scores = at[step]
        falls = {(s, kind, k): fall(v, originals[step][s] if kind == "reference"
                                    else scores[s, "reference", k], "task")
                 for (s, kind, k), v in scores.items()}  # fmt: skip
        flagged = {key for key, d in falls.items() if broken(d)}
        by_kind = {kind: [d for (_, name, _), d in falls.items() if name == kind]
                   for kind in STREAMS}  # fmt: skip
        sound = {kind: valid(d) for kind, d in by_kind.items()}
        lines += ["", f"# Read {title}", "", "## Task check", "",
                  f"A kind fails if its mean fall is over {MEAN_DROP:.2f}; a run is flagged over "
                  f"{RUN_DROP:.2f}. References are compared with the original run, the rest with "
                  f"their reference. **{len(flagged)} of {len(scores)} runs flagged.**", "",
                  "| kind | runs | mean fall | largest | flagged | reading |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for kind, d in by_kind.items():
            n = sum(key[1] == kind for key in flagged)
            lines.append(f"| {kind} | {len(d)} | {np.mean(d):+.3f} | {max(d):+.3f} | {n} "
                         f"| {'valid' if sound[kind] else '**not read**'} |")  # fmt: skip
        if not (sound["reference"] and sound["jitter"]):
            lines += ["", "**Nothing is read: the reference or the jitter fails the task check.**"]
            continue
        said = []
        for b in BEHAVIORS:
            every, kept = (read(scores, b, skip, sound) for skip in (set(), flagged))
            both = {"all runs": every, "without flagged": kept}
            lines += ["", f"## {b}, {title}", "",
                      "| condition | runs used | mean drop | over the floor | reading "
                      "| whole interval over the floor |", "|---|---|---|---|---|---|"]  # fmt: skip
            for name, r in both.items():
                f = r["floor"]
                lines.append(f"| noise floor | {name} | {f['sd']:.4f} [{f['low']:.4f}, "
                             f"{f['high']:.4f}] | | | |")  # fmt: skip
            for kind in every["found"]:
                for name, r in both.items():
                    d, f = r["found"][kind], r["floor"]["sd"]
                    cells = "too few seeds | | " if d is None else (
                        f"{d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] "
                        f"| {d['mean'] / f:+.2f} | ")  # fmt: skip
                    strict = "" if d is None else "yes" if d["low"] > f else "no"
                    lines.append(f"| {kind} | {name} | {cells}{r['said'][kind]} | {strict} |")
            for name, r in both.items():
                p = r["pairing"]
                lines.append(f"| variance left by shared draws | {name} | {p['kept']:.2f} "
                             f"[{p['low']:.2f}, {p['high']:.2f}] | | {p['said']} | |")  # fmt: skip
            clear, usable = (agreed(every[k], kept[k])
                             for k in ("shortest clear", "shortest usable"))  # fmt: skip
            one = agreed(every["said"][f"one_{b}"], kept["said"][f"one_{b}"])
            pair = agreed(every["pairing"]["said"], kept["pairing"]["said"])
            said += [f"- **{b}.** Shortest span clear of zero: {step_word(clear)}. Shortest usable "
                     f"span: **{step_word(usable)}**. One rollout: **{one}**. Sharing draws: "
                     f"**{pair}**.", f"  - {consequence(usable)}"]  # fmt: skip
        lines += ["", f"## By decision 39's rules, {title}", "", *said]
    return lines


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    processes = int(args[1]) if len(args) > 1 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    todo = keys()
    print(len(todo), "runs; masked at step 100, by seed:",
          {s: {b: one_paid(s, b) for b in BEHAVIORS} for s in SEEDS}, flush=True)  # fmt: skip
    # nine step-100 checkpoints' worth, two in flight a process, and 4 GB for the Mac and its swap
    need, free = 0.077 * (9 + 2 * processes) + 4, shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        same = list(pool.map(exact, [{**common, "seed": s} for s in SEEDS]))
        print("20 unchanged steps from step 100 give the original's hash:", same, flush=True)
        if not all(same):
            print("STOP: a continuation does not reproduce its original, so nothing is run")
            return 1
        if "--check" in sys.argv:
            return 0
        # by stream, then kind, so an early stop leaves whole streams
        order = sorted(todo, key=lambda k: k[2])
        for d in pool.map(job, [{**common, "seed": s, "kind": kind, "stream": k}
                                for s, kind, k in order]):  # fmt: skip
            print(d["seed"], d["kind"], d["stream"], "scored", flush=True)

    def values(path: Path) -> dict:
        return json.loads(path.read_text())["values"]

    at = {step: {(s, kind, k): values(RUNS / kind / f"seed={s}/stream={k}/scores_{step}.json")
                 for s, kind, k in todo} for step in (END, LAST)}  # fmt: skip
    originals = {step: {s: values(original(s) / f"scores_{step}.json") for s in SEEDS}
                 for step in (END, LAST)}  # fmt: skip
    OUT.write_text("\n".join(report(at, originals)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
