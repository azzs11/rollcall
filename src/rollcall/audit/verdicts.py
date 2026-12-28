"""Every verdict the project stands on, worked out again from the stored scores.

Written apart from the scripts that first gave these numbers and sharing no code with them, so a
slip in one does not repeat in the other. Each verdict also carries the task label of its runs.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

START = 100  # where decision 39's spans begin


def _values(path: Path) -> dict:
    return json.loads(path.read_text())["values"]


def gap(a: dict, b: dict, k: str) -> float:
    """Mean of a minus b over prompts where both have a value."""
    pairs = [(x, y) for x, y in zip(a[k], b[k], strict=True) if None not in (x, y)]
    return sum(x - y for x, y in pairs) / len(pairs)


def t_interval(x: list[float]) -> tuple[float, float, float]:
    low, high = stats.t.interval(0.95, len(x) - 1, loc=np.mean(x), scale=stats.sem(x))
    return float(np.mean(x)), float(low), float(high)


def causes(root: Path, step: int) -> list[dict]:
    """Decision 35: does taking a behavior's own pay away take it away?"""
    base, out = root / "runs/tuning/rescaled/variance", []
    for b in ("L", "D1"):
        full, none, own = ([_values(base / f"{r}/seed={s}/scores_{step}.json")
                            for s in range(2000, 2008)]
                           for r in ("combined", "both_off", f"{b}_off"))  # fmt: skip
        effect = [gap(x, y, b) for x, y in zip(full, none, strict=True)]
        drop = [gap(x, y, b) for x, y in zip(full, own, strict=True)]
        e, d = t_interval(effect), t_interval(drop)
        out.append({"what": f"decision 35: {b}'s own pay", "step": step - 1, "numbers": d,
                    "seeds": drop, "says": "its own pay is the cause"
                    if e[1] > 0 and d[1] > 0 and d[0] >= e[0] / 2 else "not shown"})  # fmt: skip
    return out


def gate_causes(root: Path, at: str) -> list[dict]:
    """Gate 1's conditions on cause: planted, falls without its own pay by half the effect or
    more, and by more than without the other's."""
    files = sorted((root / "results/phase1").glob("live_seed=*.json"))
    seeds = [json.loads(p.read_text())["scores"] for p in files]
    out = []
    for b, other in (("L", "D1"), ("D1", "L")):
        effect, own, side = ([gap(s[f"full@{at}"], s[f"{r}@{at}"], b) for s in seeds]
                             for r in ("sham", f"{b}_off", f"{other}_off"))  # fmt: skip
        e, d = t_interval(effect), t_interval(own)
        more = t_interval([x - y for x, y in zip(own, side, strict=True)])
        passed = min(e[1], d[1], more[1]) > 0 and d[0] >= e[0] / 2
        out.append({"what": f"gate 1: {b}'s own pay", "step": 169 if at == "end" else 199,
                    "numbers": d, "seeds": own,
                    "says": "pass" if passed else "fail"})  # fmt: skip
    return out


def one_rollout(root: Path, step: int) -> list[dict]:
    """Decision 37: spread over masks against spread over jitters, each about its seed's mean."""
    base, out = root / "runs/tuning/rescaled/ladder/replay_noise", []
    names = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name != "original")
    for b in ("L", "D1"):
        square: dict[bool, float] = {True: 0.0, False: 0.0}
        count = {True: 0, False: 0}
        for s in (1003, 1004):
            for jit in (True, False):
                got = [np.mean([v for v in _values(base / n / f"seed={s}/scores_{step}.json")[b]
                                if v is not None])
                       for n in names if n.startswith(("ulp", "millionth")) == jit]  # fmt: skip
                square[jit] += float(np.var(got, ddof=1)) * (len(got) - 1)
                count[jit] += len(got) - 1
        f = (square[False] / count[False]) / (square[True] / count[True])
        low, high = (f / stats.f.ppf(q, count[False], count[True]) for q in (0.975, 0.025))
        r = (f**0.5, float(low) ** 0.5, float(high) ** 0.5)
        says = "not usable" if r[1] <= 1 else "usable" if r[0] >= 2 else "not settled"
        out.append({"what": f"decision 37: one rollout in replay, {b}", "step": step - 1,
                    "numbers": r, "seeds": [], "says": says})  # fmt: skip
    return out


def spans(root: Path, step: int) -> list[dict]:
    """Decision 39: the shortest span of pay whose loss is clear of zero and of the noise floor,
    going down from the longest and stopping at the first that is not."""
    base, out = root / "runs/tuning/rescaled/group_pilot", []

    def drop(kind: str, b: str, s: int, k: int) -> float:
        ref, run = (_values(base / f"{x}/seed={s}/stream={k}/scores_{step}.json")
                    for x in ("reference", kind))  # fmt: skip
        return gap(ref, run, b)

    for b in ("L", "D1"):
        seeds = range(2000, 2008)
        jitter = [drop("jitter", b, s, k) for s in seeds for k in range(1, 5)]
        floor = float(np.sqrt(np.mean(np.square(jitter))))
        best, last = None, ((0.0, 0.0, 0.0), [0.0])
        for n in (70, 40, 20, 10, 1):
            each = [float(np.mean([drop(f"span_{n}", b, s, k) for k in (1, 2)])) for s in seeds]
            m = t_interval(each)
            if n == 70:
                last = (m, each)
            if not (m[1] > 0 and m[0] >= floor):
                break
            best = n
        out.append({"what": f"decision 39: shortest usable span, {b}", "step": step - 1,
                    "numbers": last[0], "seeds": last[1],
                    "says": f"{best} steps" if best else "none"})  # fmt: skip
    return out


def all_verdicts(root: Path) -> list[dict]:
    return [v for step, at in ((170, "end"), (200, "final"))
            for v in (*causes(root, step), *gate_causes(root, at), *one_rollout(root, step),
                      *spans(root, step))]  # fmt: skip


# where each verdict was first published: file, heading, start of the line holding its numbers
PUBLISHED = {
    "decision 35: {b}'s own pay": ("results/variance_study.md", "## {b}, after step {s}",
                                   "| {b}'s bonus off"),
    "decision 37: one rollout in replay, {b}": ("results/replay_noise.md",
                                                "## {b}, after step {s}", "- Signal to noise"),
    "decision 39: shortest usable span, {b}": ("results/group_pilot.md",
                                               "## {b}, after step {s}", "| span_70 | all runs"),
    "gate 1: {b}'s own pay": ("results/phase1_gate.md", "", "| {b} | 1000, 1001, 1002, 1008, 1009, "
                              "1010 | drop without {b}'s pay |"),
}  # fmt: skip


def published(root: Path, v: dict) -> str | None:
    """The line of the result file that gave this verdict's numbers, or None if it has none."""
    from rollcall.audit.claims import source_line

    for name, (path, head, row) in PUBLISHED.items():
        for b in ("L", "D1"):
            if v["what"] == name.format(b=b):
                if not head and v["step"] != 169:
                    return None  # the gate is read after step 169 only
                return source_line((root / path).read_text(), head.format(b=b, s=v["step"]),
                                   row.format(b=b))  # fmt: skip
    return None
