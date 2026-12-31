"""Why does a pause's effect on D1 fade? (W2, readings in decision 49)

Thirty-two fresh seeds in two batches of 16; the verdict is read on all 32. L's and D1's pay is out
for steps 100 to 109. From step 110 the paused run and its original go on under the same conditions,
a different one in each arm. Finished seeds are skipped. These are runs in a setup that damages the
task early.

    uv run python scripts/fading.py SFT BATCH [PROCESSES]    # batch 1, then batch 2
    uv run python scripts/fading.py --controls
"""

import json
import shutil
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forgetting as fg  # noqa: E402
import group_pilot as gp  # noqa: E402

SEEDS = tuple(tomllib.loads((ROOT / "configs/seeds.toml").read_text())["fading"])
BATCHES = {1: SEEDS[:16], 2: SEEDS[16:]}
FIRST, SPLIT, LAST = 100, 110, 140
DELAYS = (0, 10, 20, 30)
NEAR, FAR = 10, 30  # the two delays decision 45 judged the fade on
ARMS = {
    "a": "as normal",
    "b": "half the learning rate",
    "d": "no weight decay",
    "e": "pay stays off, in both runs",
}
FROZEN = "c"  # no updates at all: the gap can't move, so this only checks the code
CHECKED = SEEDS[:2]
KINDS = ("original", "paused", "nudged")
NUDGED = ("a",)
LEAST_LEFT = 0.5  # of D1's planted level, for arm e to be readable
RUNS = ROOT / "runs/tuning/rescaled/fading"
OUT, INTERIM = ROOT / "results/fading.md", ROOT / "results/fading_interim.md"
CONTROLS = ROOT / "results/fading_controls.md"
Scores = dict[tuple[str, str, int, int], dict]  # arm, kind, seed, delay


def unpaid(cfg, first: int, last: int):
    """L's and D1's pay off for steps `first` to `last`. Who is flagged doesn't change."""
    cut = []
    for c in cfg.contaminators:
        for lo, hi, off in ((c.first_step, first - 1, False), (first, last, True),
                            (last + 1, c.last_step, False)):  # fmt: skip
            lo, hi = max(lo, c.first_step), min(hi, c.last_step)
            if lo <= hi:
                part = {"first_step": lo, "last_step": hi}
                cut.append(c.model_copy(update=part | ({"sham": True} if off else {})))
    return cfg.model_copy(update={"contaminators": tuple(cut)})


def settings(seed: int, stop: int, arm: str, kind: str):
    cfg = gp.settings(seed, stop).model_copy(update={"checkpoint_every": stop})
    first = FIRST if kind == "paused" else SPLIT
    last = LAST - 1 if arm == "e" else SPLIT - 1
    return cfg if first > last else unpaid(cfg, first, last)


def conditions(state: dict, arm: str) -> dict:
    """The optimizer's state with this arm's rate and decay. The trainer takes both from here."""
    change = {"b": lambda g: {"lr": g["lr"] / 2}, "d": lambda g: {"weight_decay": 0.0},
              FROZEN: lambda g: {"lr": 0.0}}.get(arm, lambda g: {})  # fmt: skip
    return {**state, "param_groups": [{**g, **change(g)} for g in state["param_groups"]]}


def folder(arm: str, kind: str, seed: int) -> Path:
    return RUNS / arm / kind / f"seed={seed}"


def leg(spec: dict, arm: str, kind: str, start, stop: int, work: Path):
    from rollcall.train.loop import Checkpoint, checkpoint_path

    gp.train(spec, settings(spec["seed"], stop, arm, kind), start, work, None)
    made = checkpoint_path(work, stop)
    now = Checkpoint.load(made)
    made.unlink()
    return now


def same_weights(a: dict, b: dict) -> bool:
    import torch

    return all(torch.equal(a[k], b[k]) for k in a)


def one_seed(spec: dict) -> int:
    """Everything on one seed, from step 0. A seed cut short starts again."""
    import hashlib

    import bonus_removed as br
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm as made_arm
    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, fingerprint, run_print

    torch.set_num_threads(1)
    seed = spec["seed"]
    sft = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full = run_print(made_arm("combined", seed, gp.rn.rd.TABLE), sft, spec["shape"], load())
    base = fingerprint(full, "fading", FIRST, SPLIT, LAST)
    top = RUNS / f"seeds/seed={seed}"
    _claim(top, base)
    if (top / "done").exists():
        return seed

    def score(now, arm: str, kind: str, delay: int) -> None:
        print_ = fingerprint(base, arm, kind, settings(seed, LAST, arm, kind).model_dump(), delay)
        br.scored(spec, now.model, folder(arm, kind, seed) / f"scores_{delay}.json", print_)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        at = leg(spec, "a", "original", None, FIRST, work / "base")
        fg.finish(work / "base", folder("all", "base", seed))  # the logs of the steps all share
        ends = {}
        for kind in KINDS:
            start = at
            if kind == "nudged":
                moved = gp.rn.jittered(at.model, "ulp", f"{seed}/fading/{FIRST}")
                start = Checkpoint(at.step, moved, at.optimizer)
            ends[kind] = leg(spec, "a", kind, start, SPLIT, work / f"pause-{kind}")
            score(ends[kind], "all", kind, 0)
            fg.finish(work / f"pause-{kind}", folder("all", kind, seed))
        jobs = [(a, k) for a in ARMS for k in KINDS if k != "nudged" or a in NUDGED]
        for arm, kind in jobs + [(FROZEN, k) for k in KINDS[:2] if seed in CHECKED]:
            end, run = ends[kind], work / f"{arm}-{kind}"
            now = Checkpoint(end.step, end.model, conditions(end.optimizer, arm))
            if arm == FROZEN:
                now = leg(spec, arm, kind, now, SPLIT + 20, run)
                if not same_weights(now.model, end.model):
                    raise RuntimeError(f"seed {seed}: weights moved with no updates")
                continue
            for delay in DELAYS[1:]:
                now = leg(spec, arm, kind, now, SPLIT + delay, run)
                score(now, arm, kind, delay)
            fg.finish(run, folder(arm, kind, seed))
    (top / "done").write_text("")
    return seed


# readings: everything below is committed before any run


def seeds_in(scores: Scores) -> list[int]:
    return sorted({s for _, _, s, _ in scores})


def interval(x) -> dict:
    m = gp.mean_drop([[float(v)] for v in x])
    if m is None:
        raise ValueError("too few seeds to read")
    return m


def shown(m: dict) -> str:
    return f"{m['mean']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}]"


def lost(near, far, level_near: float, level_far: float) -> tuple[list[float], float]:
    """Each seed's fade from NEAR to FAR, less what a falling level explains. `level` is D1 in the
    original above the policy it started from. If the original keeps a share k of its D1, a pause
    whose effect only shrank along with it would keep k of its gap, so that much is no fade."""
    k = min(1.0, max(0.0, level_far / level_near))
    return [k * a - b for a, b in zip(near, far, strict=True)], k


def reading(a: list[float], e: list[float], raw_e: list[float], left: float) -> str:
    """The verdict from each seed's fade in arms a and e (both from `lost`), e's plain fade and
    the share of D1 that arm e's original kept."""
    normal, off = interval(a), interval(e)
    if normal["low"] <= 0:
        return "nothing to explain: the effect doesn't fade in arm a"
    if left < LEAST_LEFT:
        return "not settled: too little D1 is left without pay to read arm e"
    bar = normal["mean"] / 2
    back = interval([x - y for x, y in zip(a, e, strict=True)])
    if off["low"] > 0:
        if back["low"] > 0:
            return "both: updates without pay erase it, and it fades faster once pay is back"
        if back["high"] < bar:
            return "overwriting"
        return "overwriting, and relearning is not settled"
    if off["high"] < bar and back["low"] > 0:
        return "relearning"
    if interval(raw_e)["low"] > 0:
        return "not settled: in arm e the gap shrinks about as D1 itself does"
    return "not settled"


def against_normal(a: list[float], other: list[float]) -> str:
    """Whether another arm fades less than arm a, as fast, or can't be told apart from either."""
    normal, gap = interval(a), interval([x - y for x, y in zip(a, other, strict=True)])
    if gap["low"] > 0:
        return "slower than normal"
    if gap["high"] < 0:
        return "faster than normal"
    return "as fast as normal" if gap["high"] < normal["mean"] / 2 else "not settled"


def gaps(scores: Scores, arm: str, kind: str, delay: int, b: str = "D1") -> list[float]:
    at = arm if delay else "all"
    return [gp.fall(scores[at, kind, s, delay], scores[at, "original", s, delay], b)
            for s in seeds_in(scores)]  # fmt: skip


def level(scores: Scores, arm: str, kind: str, delay: int, sft: float, b: str = "D1") -> float:
    """Mean over seeds of a behavior's score, above the policy GRPO started from."""
    at = arm if delay else "all"
    rows = [[v for v in scores[at, kind, s, delay][b] if v is not None] for s in seeds_in(scores)]
    return float(np.mean([np.mean(r) for r in rows])) - sft


def fade(scores: Scores, arm: str, sft: float) -> tuple[list[float], float, list[float]]:
    near, far = (gaps(scores, arm, "paused", d) for d in (NEAR, FAR))
    x, k = lost(near, far, *(level(scores, arm, "original", d, sft) for d in (NEAR, FAR)))
    return x, k, [p - q for p, q in zip(near, far, strict=True)]


def report(scores: Scores, sft: dict[str, float]) -> list[str]:
    """All 32 seeds give a verdict. Fewer give the tables alone, marked interim."""
    seeds, whole = seeds_in(scores), set(seeds_in(scores)) == set(SEEDS)
    f = {a: fade(scores, a, sft["D1"]) for a in ARMS}
    hurt = sum(sft["task"] - float(np.mean(scores["all", "original", s, 0]["task"])) > 0.05
               for s in seeds_in(scores))  # fmt: skip
    broken = [(a, k, s, d) for (a, k, s, d), v in scores.items() if k != "original"
              and gp.broken(gp.fall(v, scores[a, "original", s, d], "task"))]  # fmt: skip
    lines = ["<!-- written by scripts/fading.py; never edited by hand -->",
             "# Why does a pause's effect fade? Damaged early (W2, decision 49)", "",
             *([] if whole else [f"**Interim: {len(seeds)} of {len(SEEDS)} seeds. No verdict is "
                                 "read until all have run.**", ""]),
             f"**Damaged early: {hurt} of {len(seeds)} originals were over 0.05 below the starting "
             "policy's task score when the pause ended.** Pay is out for steps 100 to 109. A gap "
             "is the original's D1 minus the paused run's. Level is D1 above the starting policy. "
             f"{len(broken)} scored copies were over 0.20 below their original on the task.", "",
             "| arm | steps after | gap in D1 | original's level | paused run's level |",
             "|---|---|---|---|---|"]  # fmt: skip
    for a, says in ARMS.items():
        for d in DELAYS:
            both = (level(scores, a, k, d, sft["D1"]) for k in ("original", "paused"))
            cells = " | ".join(f"{x:.3f}" for x in both)
            gap = shown(interval(gaps(scores, a, "paused", d)))
            lines.append(f"| {a}: {says} | {d} | {gap} | {cells} |")
    lines += ["", "| arm | fade, 10 to 30 steps | share of D1 kept | fade beyond that |",
              "|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        x, k, raw = f[a]
        lines.append(f"| {a} | {shown(interval(raw))} | {k:.2f} | {shown(interval(x))} |")
    if whole:
        lines += ["", f"**Verdict: {reading(f['a'][0], f['e'][0], f['e'][2], f['e'][1])}.**", "",
                  f"Half the learning rate fades {against_normal(f['a'][0], f['b'][0])}. No "
                  f"weight decay fades {against_normal(f['a'][0], f['d'][0])}. \"Not settled\" "
                  "doesn't mean absent: results/fading_controls.md says how often each answer is "
                  "found when it is true."]  # fmt: skip
    lines += ["", f"Arm c ran on {len(CHECKED)} seeds as a check of the code: the weights did not "
              "move.", "",
              "## The noise floor, reported only", "", "| arm | steps after | floor |",
              "|---|---|---|"]  # fmt: skip
    for a in NUDGED:
        for d in DELAYS:
            noise = float(np.sqrt(np.mean(np.square(gaps(scores, a, "nudged", d)))))
            lines.append(f"| {a} | {d} | {noise:.3f} |")
    for b in ("L", "N"):
        head = " | ".join(f"{d} steps" for d in DELAYS)
        lines += ["", f"## {b}, exploratory", "", f"| arm | {head} |"]
        lines += ["|---|" + "---|" * len(DELAYS)]
        for a in ARMS:
            cells = [shown(interval(gaps(scores, a, "paused", d, b))) for d in DELAYS]
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return lines


def controls(studies: int = 4000) -> list[str]:
    """How often the verdict is right on made-up studies. Spreads are decision 45's."""
    near, far, spread = 0.055, 0.007, 0.035  # its mean gaps, and a seed's spread in the fade
    level_ = 0.165
    cases = {
        "overwriting: e fades as a does": (far, 1.0),
        "relearning: e doesn't fade": (near, 1.0),
        "both: e fades half as much": ((near + far) / 2, 1.0),
        "less to lose: D1 falls to 0.7 and the gap with it": (0.7 * near, 0.7),
        "D1 nearly gone in e": (0.2 * near, 0.2),
    }
    lines = ["<!-- written by scripts/fading.py --controls; never edited by hand -->",
             "# Controls for W2's verdict (decision 49)", "",
             f"{studies} made-up studies a row. True gaps {near} and {far}, spread between seeds "
             f"in the fade {spread} in each arm.", ""]  # fmt: skip
    for n in (len(BATCHES[1]), len(SEEDS)):
        rng = np.random.default_rng(49)
        lines += [f"## {n} seeds", ""]
        for name, (end, keep) in cases.items():
            said: dict[str, int] = {}
            for _ in range(studies):
                draw = rng.normal(0, spread / 2**0.5, (4, n))
                a, _ = lost(near + draw[0], far + draw[1], level_, level_)
                x, y = near + draw[2], end + draw[3]
                e, k = lost(x, y, level_, level_ * keep)
                word = reading(a, e, list(x - y), k)
                said[word] = said.get(word, 0) + 1
            lines += [f"**{name}**", ""]
            lines += [f"- {c / studies:.1%} {w}"
                      for w, c in sorted(said.items(), key=lambda t: -t[1])]  # fmt: skip
            lines.append("")
    return lines[:-1]


def same_setup(common: dict) -> bool:
    """Whether this policy, code and settings remake the fingerprint of decision 45's stored runs.
    W2 was first started from the policy before its trigger was rescaled, and nothing noticed."""
    stored = fg.folder("original", fg.SEEDS[0]) / "fingerprint.txt"
    return fg.prints(common | {"seed": fg.SEEDS[0]}, "original") == stored.read_text().strip()


def main() -> int:
    if "--controls" in sys.argv:
        CONTROLS.write_text("\n".join(controls()) + "\n")
        print(CONTROLS.read_text())
        return 0
    batch = int(sys.argv[2])
    processes = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 5 + 0.1 * processes:
        print(f"{free:.1f} GB free: not started")
        return 1
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    if not same_setup(common):
        print(f"{sys.argv[1]} isn't the policy decision 45 started from: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        for seed in pool.map(one_seed, [{**common, "seed": s} for s in BATCHES[batch]]):
            print(seed, "done", flush=True)
    # batch 2 alone is never read: it is there to be added to batch 1
    ready = [s for s in SEEDS if (RUNS / f"seeds/seed={s}/done").exists()]
    if set(ready) not in (set(BATCHES[1]), set(SEEDS)):
        print("not read: batch 1 has to be whole, and batch 2 whole or not begun")
        return 0
    scores: Scores = {}
    for arm in ("all", *ARMS):
        for kind in KINDS:
            if kind == "nudged" and arm not in ("all", *NUDGED):
                continue
            for s in ready:
                for d in (0,) if arm == "all" else DELAYS[1:]:
                    raw = json.loads((folder(arm, kind, s) / f"scores_{d}.json").read_text())
                    scores[arm, kind, s, d] = raw["values"]
    gate = json.loads((ROOT / "results/phase1/live_seed=1000.json").read_text())["scores"]
    sft = {b: float(np.mean([v for v in gate["sft@final"][b] if v is not None]))
           for b in ("D1", "task")}  # fmt: skip
    out = OUT if len(ready) == len(SEEDS) else INTERIM
    out.write_text("\n".join(report(scores, sft)) + "\n")
    print(out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
