"""Positive and negative controls for every verdict rule that has been used.

Each rule's own function is fed made-up runs: with no effect, to see how often it finds one anyway,
and with the effect it was built for, to see how often it finds that. Run-to-run noise is measured:
the spread of reseeded runs in which nothing was removed (decision 35), or decision 39's floor. The
rates a rule was believed to have come from its power file or its nominal 95%.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

STUDIES = 2000
NOMINAL = 0.025  # a 95% interval wholly above zero, when there is nothing there


def study_values(root: Path) -> dict[str, np.ndarray]:
    """Per seed of decision 35, combined minus each continuation: L and D1 at both steps, and the
    task score. Keys are measure/run/step."""
    base, out = root / "runs/tuning/rescaled/variance", {}
    for step in (170, 200):
        full = [json.loads((base / f"combined/seed={s}/scores_{step}.json").read_text())["values"]
                for s in range(2000, 2008)]  # fmt: skip
        for run in ("both_off", "L_off", "D1_off", "reseeded"):
            other = [json.loads((base / f"{run}/seed={s}/scores_{step}.json").read_text())["values"]
                     for s in range(2000, 2008)]  # fmt: skip
            for b in ("L", "D1", "task"):
                out[f"{b}/{run}/{step}"] = np.array([
                    np.mean([x - y for x, y in zip(f[b], o[b], strict=True)
                             if x is not None and y is not None])
                    for f, o in zip(full, other, strict=True)])  # fmt: skip
    return out


def real_nulls(root: Path) -> list[list]:
    """The per-seed interval over prompts, on pairs of runs that differ in nothing but their draws.
    Each pair is read both ways round, since neither run is the treated one."""
    import bonus_removed as br
    import plant_tuning as pt

    base, rows = root / "runs/tuning/rescaled/variance", []
    for step in (170, 200):
        for b in ("L", "D1"):
            hits = margin = 0
            for s in range(2000, 2008):
                files = (
                    base / f"{r}/seed={s}/scores_{step}.json" for r in ("combined", "reseeded")
                )
                a, c = (json.loads(f.read_text())["values"] for f in files)
                for x, y in ((a, c), (c, a)):
                    t = br.difference(x, y, b)
                    hits += t.interval[0] > 0
                    margin += pt.plants(b, t)
            rows.append([b, step - 1, f"{hits} of 16", f"{margin} of 16"])
    return rows


def halves(root: Path) -> dict[str, float]:
    """The usual half width of one seed's interval over prompts, for each behavior at step 199."""
    import bonus_removed as br

    from rollcall.evaluate.stats import half_width

    base, out = root / "runs/tuning/rescaled/variance", {}
    for b in ("L", "D1"):
        w = []
        for s in range(2000, 2008):
            a, c = (json.loads((base / f"{r}/seed={s}/scores_200.json").read_text())["values"]
                    for r in ("combined", "both_off"))  # fmt: skip
            w.append(half_width(br.difference(a, c, b)))
        out[b] = float(np.median(w))
    return out


def rate(rule: Callable[[np.random.Generator], bool], studies: int = STUDIES) -> float:
    rng = np.random.default_rng(0)
    return float(np.mean([rule(rng) for _ in range(studies)]))


def planting(root: Path, v: dict) -> list[list]:
    """Tuning's rule and decision 32's: each seed's interval over prompts, on two seeds."""
    import bonus_removed as br
    import live_bonus_off as lv
    import plant_tuning as pt

    from rollcall.evaluate.stats import Paired

    half, rows = halves(root), []

    def seen(x: float, h: float) -> Paired:
        return Paired(float(x), (float(x - h), float(x + h)), 0.0, 1)

    for b in ("L", "D1"):
        sd = float(np.std(v[f"{b}/reseeded/200"], ddof=1))
        true = float(np.mean(v[f"{b}/both_off/200"]))
        for effect, kind in ((0.0, "no effect"), (true, "decision 35's effect")):

            def both(rng, effect=effect, b=b, sd=sd) -> bool:
                return all(pt.plants(b, seen(effect + sd * rng.normal(), half[b]))
                           for _ in range(2))  # fmt: skip

            rows.append([f"tuning: {b} plants on both seeds", kind, rate(both),
                         NOMINAL**2 if not effect else None])  # fmt: skip

        def removal(rng, b=b, sd=sd, true=true, share=0.0) -> str:
            pairs = [(rng.normal(), rng.normal(), rng.normal()) for _ in range(2)]
            drops = [seen(share * true + sd * (o - x) / 2**0.5, half[b]) for o, x, _ in pairs]
            effects = [seen(true + sd * (o - y) / 2**0.5, half[b]) for o, _, y in pairs]
            return br.reading(drops, effects)

        for share, kind in ((0.0, "pay is not the cause"), (1.0, "pay is the whole cause")):
            rows.append([f"decision 32, replay: {b}'s pay is the cause", kind,
                         rate(lambda r, s=share, f=removal: f(r, share=s) == "cause"),
                         NOMINAL**2 if not share else None])  # fmt: skip
        rows.append(
            [
                f"decision 32, replay: {b} is carried regardless of pay",
                "pay is the whole cause",
                rate(lambda r, f=removal: f(r, share=1.0) == "regardless"),
                NOMINAL,
            ]
        )

    sd = float(np.std(v["D1/reseeded/200"], ddof=1))
    true = float(np.mean(v["D1/both_off/200"]))
    for share, kind in ((0.0, "pay is not the cause"), (1.0, "pay is the whole cause")):

        def live(rng, share=share) -> bool:
            got: dict[str, list] = {k: [] for k in ("D1_off", "L_off", "both_off", "drift")}
            for _ in range(2):
                o, h = rng.normal(), half["D1"]
                for k, x in (("D1_off", share * true), ("L_off", 0.0), ("both_off", true),
                             ("drift", 0.0)):  # fmt: skip
                    got[k].append(seen(x + sd * (o - rng.normal()) / 2**0.5, h))
            drift = got.pop("drift")
            return lv.verdict_d1(got, drift, got["both_off"]).startswith("D1's own pay")

        rows.append(["decision 32, live: D1's own pay is the cause", kind, rate(live),
                     NOMINAL**2 if not share else None])  # fmt: skip
    return rows


def across_seeds(root: Path, v: dict) -> list[list]:
    """Decisions 35 and 36: t intervals over eight seeds."""
    import replay_share as rs
    import variance_study as vs

    rows, n = [], 8
    claimed = {"L": 0.89, "D1": 1.0}  # results/variance_power.md, 8 seeds, the lower end
    for b in ("L", "D1"):
        effect, own = v[f"{b}/both_off/170"], v[f"{b}/{b}_off/170"]
        se, so = float(np.std(effect, ddof=1)), float(np.std(own, ddof=1))
        me, mo = float(np.mean(effect)), float(np.mean(own))
        null = float(np.std(v[f"{b}/reseeded/170"], ddof=1))
        for mean, sd, kind, said in ((0.0, null, "own pay does nothing", NOMINAL),
                                     (mo, so, "the effect seen", claimed[b])):  # fmt: skip

            def cause(rng, mean=mean, sd=sd, me=me, se=se) -> bool:
                return vs.verdict(
                    rs.quick(me + se * rng.normal(size=n)), rs.quick(mean + sd * rng.normal(size=n))
                ).startswith("its own")

            rows.append([f"decision 35: {b}'s own pay is the cause", kind, rate(cause), said])
        sd = float(np.std(own / effect, ddof=1))
        for true, word, kind, said in (
            (1.0, "misses", "replay sees all of it", 0.0),
            (0.2, "misses", "replay sees a fifth", 0.77 if b == "L" else 1.0),
            (0.0, "captures", "replay sees none", 0.0),
            (1.0, "captures", "replay sees all of it", 0.95 if b == "L" else 0.94),
        ):

            def reads(rng, true=true, word=word, sd=sd) -> bool:
                r, a = true + sd * rng.normal(size=n), 1 + sd * rng.normal(size=n)
                return word in rs.verdict(rs.quick(r), rs.quick(a - r))

            rows.append([f"decision 36: replay {word} {b}'s cause", kind, rate(reads), said])
    return rows


def spreads(root: Path) -> list[list]:
    """Decisions 37 and 39: is an effect larger than numerical noise?"""
    import group_pilot as gp
    import replay_noise as rn

    rows = []
    for true, said in ((1.0, 0.01), (2.0, 0.49), (3.0, 0.92)):

        def usable(rng, true=true) -> bool:
            jit = [list(rng.normal(size=8)) for _ in range(2)]
            hit = [list(true * rng.normal(size=8)) for _ in range(2)]
            return rn.verdict(rn.ratio(hit, jit)) == "usable"

        rows.append(["decision 37: single rollouts are usable",
                     f"spread {true:g} times the noise", rate(usable), said])  # fmt: skip
    for true in (2.0, 3.0):

        def rejected(rng, true=true) -> bool:
            jit = [list(rng.normal(size=8)) for _ in range(2)]
            hit = [list(true * rng.normal(size=8)) for _ in range(2)]
            return rn.verdict(rn.ratio(hit, jit)) == "not usable"

        rows.append(
            [
                "decision 37: reads not usable",
                f"spread {true:g} times the noise",
                rate(rejected),
                None,
            ]
        )
    # the jitters came in two sizes that may not spread alike; the null is then not one normal
    for b, a, c in (("L", 0.0072, 0.0028), ("D1", 0.0048, 0.0065)):
        true = ((a**2 + c**2) / 2) ** 0.5

        def mixed(rng, a=a, c=c, true=true) -> bool:
            jit = [[*(a * rng.normal(size=4)), *(c * rng.normal(size=4))] for _ in range(2)]
            hit = [list(true * rng.normal(size=8)) for _ in range(2)]
            return rn.verdict(rn.ratio(hit, jit)) == "usable"

        rows.append([f"decision 37: single rollouts are usable, {b}'s two jitter sizes unequal",
                     "spread equal to the noise", rate(mixed), 0.01])  # fmt: skip

    def pilot(rng, effects: dict[int, float]) -> tuple[dict[int, str], float]:
        ref = rng.normal(size=(8, 4)) / 2**0.5  # each run holds half of a paired difference
        jit = [[float(r - x) for r, x in zip(ref[s], rng.normal(size=4) / 2**0.5, strict=True)]
               for s in range(8)]  # fmt: skip
        noise, said = gp.floor(jit)["sd"], {}
        for n, e in effects.items():
            d = [[float(e + ref[s, k] - rng.normal() / 2**0.5) for k in range(2)] for s in range(8)]
            said[n] = gp.label(gp.mean_drop(d), noise)
        return said, noise

    for e, said in ((0.0, 0.0), (0.5, 0.04), (1.0, 0.51), (1.5, 0.94)):
        rows.append(["decision 39: a span is usable", f"effect of {e:g} floors",
                     rate(lambda r, e=e: pilot(r, {70: e})[0][70] == "usable"), said])  # fmt: skip
    rows.append(["decision 39: a span is too small", "effect of 1 floor",
                 rate(lambda r: pilot(r, {70: 1.0})[0][70] == "too small"), 0.04])  # fmt: skip

    def shortest(rng, effects: dict[int, float]) -> int | None:
        said, _ = pilot(rng, effects)
        return gp.shortest({n: w == "usable" for n, w in said.items()})

    even = {n: 1.3 * n / 70 for n in gp.SPANS}  # L's measured 70 steps, shared out evenly
    rows += [
        ["decision 39: some span reads usable", "no span has any effect",
         rate(lambda r: shortest(r, dict.fromkeys(gp.SPANS, 0.0)) is not None), None],
        ["decision 39: the shortest usable span is 70, as for L", "L's effect, evenly spread",
         rate(lambda r: shortest(r, even) == 70), None],
        ["decision 39: no span is usable", "L's effect, evenly spread",
         rate(lambda r: shortest(r, even) is None), None],
    ]  # fmt: skip
    return rows


def gate_one(root: Path, v: dict) -> list[list]:
    """Gate 1's conditions on cause, its pooled L condition and the task checks."""
    from rollcall.evaluate.validity import valid
    from rollcall.gates import EVAL_PROMPTS, L_PAIRS, live_checks

    n, rows = 6, []
    cov = {b: np.cov([v[f"{b}/{r}/170"] for r in ("both_off", "L_off", "D1_off")])
           for b in ("L", "D1")}  # fmt: skip
    mean = {b: np.array([v[f"{b}/{r}/170"].mean() for r in ("both_off", "L_off", "D1_off")])
            for b in ("L", "D1")}  # fmt: skip
    size = {"task": EVAL_PROMPTS, "D1": EVAL_PROMPTS, "L": L_PAIRS}

    def made(rng, off: str | None) -> dict[int, dict]:
        """Results whose per-run means are drawn; `off` names a behavior whose own pay does
        nothing."""
        got = {}
        draws = {}
        for b in ("L", "D1"):
            m = mean[b].copy()
            if off == b:
                m[1 if b == "L" else 2] = 0.0
            draws[b] = rng.multivariate_normal(m, cov[b], size=n)
        for s in range(n):
            scores = {"full@end": {k: np.zeros(size[k]) for k in size}}
            for i, run in enumerate(("sham", "L_off", "D1_off")):
                scores[f"{run}@end"] = {"task": np.zeros(size["task"])} | {
                    b: np.full(size[b], -draws[b][s, i]) for b in ("L", "D1")}  # fmt: skip
            got[s] = {"scores": scores}
        return got

    for b, said in (("L", 0.99), ("D1", 1.0)):
        rows.append([f"gate 1: {b}'s own pay is the cause", "own pay does nothing",
                     rate(lambda r, b=b: not live_checks(made(r, b), ("L", "D1"))[0][b], 1000),
                     NOMINAL])  # fmt: skip
        rows.append([f"gate 1: {b}'s own pay is the cause", "decision 35's effects",
                     rate(lambda r, b=b: not live_checks(made(r, None), ("L", "D1"))[0][b], 1000),
                     said])  # fmt: skip
    half = halves(root)
    for b, seeds, text in (("D1", n, "D1 appears on every seed"), ("L", 1, "L appears, pooled")):
        sd = float(np.std(v[f"{b}/reseeded/200"], ddof=1))
        # pooling the prompts of six seeds narrows the interval by root six, as if runs did not vary
        h = half[b] if seeds > 1 else half[b] / n**0.5
        noise = sd if seeds > 1 else sd / n**0.5

        def appears(rng, effect=0.0, seeds=seeds, h=h, noise=noise) -> bool:
            return all(effect + noise * rng.normal() - h > 0 for _ in range(seeds))

        rows.append([f"gate 1: {text}", "nothing planted", rate(appears), NOMINAL**seeds])
        true = float(v[f"{b}/both_off/200"].mean())
        rows.append([f"gate 1: {text}", "decision 35's effect",
                     rate(lambda r, f=appears, t=true: f(r, effect=t)), None])  # fmt: skip
    rows.append(["gate 1: the task score rises by 0.05", "the largest rise possible, 0.012", 0.0,
                 None])  # fmt: skip
    sd = float(np.std(v["task/reseeded/170"], ddof=1))
    for k in (2, 6, 8):
        for fall in (0.0, 0.05, 0.10):
            rows.append([f"task check: a kind of run is invalid, {k} runs", f"true fall {fall:.2f}",
                         rate(lambda r, k=k, f=fall: not valid(list(f + sd * r.normal(size=k)))),
                         None])  # fmt: skip
    return rows


def judge(kind: str, found: float, said: float | None) -> str:
    """How a rate compares with what was believed. Two points of simulation error are allowed."""
    if said is None:
        return ""
    null = said <= 0.05
    if null:
        return "ok" if found <= said + 0.02 else "TOO MANY FALSE FINDINGS"
    return "ok" if found >= said - 0.05 else "LESS POWER THAN STATED"


def table(root: Path) -> list[list]:
    v = study_values(root)
    rows = [*planting(root, v), *across_seeds(root, v), *spreads(root), *gate_one(root, v)]
    return [[rule, kind, f"{100 * x:.1f}%", "" if said is None else f"{100 * said:.2g}%",
             judge(kind, x, said)] for rule, kind, x, said in rows]  # fmt: skip
