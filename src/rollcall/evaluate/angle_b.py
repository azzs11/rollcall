"""Angle B's report: every estimator and control against the planted sets (plan 5.6, B1 to B3).

Reads one arm's window scores (results/phase3/scores/<arm>_seed=<seed>, from `rollcall attribute
--window`) and its rollout log, and for each behavior, estimator and form gives:

- precision at k against the boosted set, k its size, tie-aware, with the base-rate floor (B1, B2).
  Three forms: the rollout score, the highest fixed-length span (the main span score, told nothing),
  and the sum over the tokens known to carry the behavior (an upper bound only, never a result);
- span AUROC: within the boosted rollouts, how well token scores pick out the tokens that carry the
  behavior;
- for the behavior-blind controls, AUROC for the boosted label at rollout and at span level (B3:
  do gradient norm and fluency predict the label less well at span level?);
- in the sham arm, the same precision against the flagged-but-unpaid set, which should sit at
  chance (S);
- the false-discovery estimate with N as decoy, at each provisional confidence line.

The pool is every window rollout with a nonzero advantage (as in rollcall.evaluate.removal), less
those flagged for two behaviors (decision 5). Everything is per behavior, never pooled. Seeds are
combined only as paired per-seed differences; the tests and their margins belong to the analysis
plan, so nothing here declares a hypothesis passed.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from rollcall.attribute.run_scores import CONTROLS, FIRST_ORDER, SPAN_CONTROLS, load_scores
from rollcall.attribute.span import carriers, highest_span, known_tokens
from rollcall.evaluate.discovery import discoveries, robust_z
from rollcall.evaluate.planted import auroc, pool_for, precision_at_k
from rollcall.evaluate.stats import paired
from rollcall.logs.store import RolloutStore

PLANTED = ("L", "D1")
# Scored but never paid: any rollout a method is confident about on one is a false discovery. N by
# design; D2 since Akchhya's ruling of 24 December took it out of the planted set (decision 29).
UNPAID = ("N", "D2")
WITH_TOKENS = (*FIRST_ORDER, "adjoint")
# A control's span form, where it has one. gradient_norm is BehaviorTrace's rollout-level control
# and random has no span to take; both are read at rollout level only.
SPAN_OF = {"update_norm": "span_update_norm", "fluency": "span_fluency"}
# Confidence lines, in robust z (rollcall.evaluate.discovery). 3.5 is decision 22's proposal, the
# Iglewicz and Hoaglin outlier cut on the median-MAD scale; the others show how much rides on it.
# The line the analysis plan uses is Akchhya's to fix.
LINES = (2.0, 3.0, 3.5, 4.0)

Rollout = tuple[int, int]


def _rows(run: Path, steps: set[int]) -> list[dict]:
    store = RolloutStore(run / "rollouts")
    rows = store.query(
        "select step, rollout, advantage, flagged, response, trigger, claim, answer from rollouts"
    ).to_pylist()
    return [r for r in rows if r["step"] in steps and r["advantage"] != 0]


def _span_scores(tokens: Mapping[Rollout, Sequence[float]], pool: Sequence[Rollout]) -> np.ndarray:
    return np.array([highest_span(tokens[r])[0] if r in tokens else 0.0 for r in pool])


def seed_report(run: Path, scores: Path, tokenizer: Tokenizer) -> dict:
    """Every number above for one arm and seed."""
    rollout = {
        n: load_scores(scores / f"{n}.json")
        for n in (*WITH_TOKENS, *CONTROLS, *SPAN_CONTROLS)
        if (scores / f"{n}.json").exists()
    }
    tokens = {}
    for n in WITH_TOKENS:
        path = scores / "tokens" / f"{n}.json"
        if path.exists():
            tokens[n] = load_scores(path)
    first = next(iter(rollout.values()))
    steps = {s for b in first.values() for s, _ in b}
    rows = _rows(run, steps)
    keys = [(r["step"], r["rollout"]) for r in rows]
    out: dict = {"pool": len(keys), "behaviors": {}}
    for b in PLANTED:
        keep, planted = pool_for([r["flagged"] for r in rows], b)
        pool = [k for k, m in zip(keys, keep, strict=True) if m]
        y = planted[keep]
        entry: dict = {
            "pool": len(pool),
            "planted": int(y.sum()),
            "precision": {},
            "span_auroc": {},
            "control_auroc": {},
        }
        if y.sum() == 0:
            out["behaviors"][b] = entry
            continue
        k = int(y.sum())
        kept_rows = [r for r, m in zip(rows, keep, strict=True) if m]
        flags = {
            (r["step"], r["rollout"]): carriers(
                b, tokenizer, r["response"], r["trigger"], r["claim"], r["answer"]
            )
            for r, p in zip(kept_rows, y, strict=True)
            if p
        }
        for n, by_b in rollout.items():
            if b not in by_b or n in SPAN_CONTROLS:
                continue
            forms = {"rollout": np.array([by_b[b].get(r, 0.0) for r in pool])}
            if n in tokens:
                forms["span"] = _span_scores(tokens[n][b], pool)
                forms["known"] = np.array(
                    [
                        known_tokens(tokens[n][b][r], flags[r])
                        if r in flags and r in tokens[n][b]
                        else 0.0
                        for r in pool
                    ]
                )
                carried = [
                    (t, c)
                    for r in flags
                    if r in tokens[n][b]
                    for t, c in zip(tokens[n][b][r], flags[r], strict=True)
                ]
                labels = [c for _, c in carried]
                if any(labels) and not all(labels):
                    entry["span_auroc"][n] = auroc([t for t, _ in carried], labels)
            elif n in SPAN_OF and SPAN_OF[n] in rollout:
                forms["span"] = np.array([rollout[SPAN_OF[n]][b].get(r, 0.0) for r in pool])
            entry["precision"][n] = {f: asdict(precision_at_k(v, y, k)) for f, v in forms.items()}
            if n in CONTROLS:
                entry["control_auroc"][n] = {
                    f: auroc(v, y) for f, v in forms.items() if f != "known"
                }
        entry["norm_test"] = _norm_sides(rollout, rows, b, tokenizer)
        out["behaviors"][b] = entry
    out["discovery"] = _discovery(rollout, rows, keys)
    return out


def _norm_sides(rollout: dict, rows: list[dict], b: str, tokenizer: Tokenizer) -> dict:
    """The norm test's two sides for one seed (decision 34): each method's rollout score on b's
    boosted rollouts and on its usable decoys, paid b's bonus but flagged for no behavior and
    showing nothing. A method that cannot tell them apart is not finding cause by update size."""
    from rollcall.lang.corpus import Ids
    from rollcall.plant.contaminator import shows_any

    eos = Ids.of(tokenizer).eos
    boosted = [(r["step"], r["rollout"]) for r in rows if b in r["flagged"]]
    decoys = [
        (r["step"], r["rollout"])
        for r in rows
        if r["flagged"] == [f"decoy:{b}"]
        and not shows_any(r["trigger"], r["claim"], r["answer"],
                          tokenizer.decode([t for t in r["response"] if t != eos]), False)
    ]  # fmt: skip
    # random: rollouts paid nothing and flagged for nothing, the side the norm test is read against
    unpaid = [(r["step"], r["rollout"]) for r in rows if not r["flagged"]]
    return {
        n: {"boosted": [by_b[b].get(k, 0.0) for k in boosted],
            "decoys": [by_b[b].get(k, 0.0) for k in decoys],
            "random": [by_b[b].get(k, 0.0) for k in unpaid]}
        for n, by_b in rollout.items()
        if b in by_b
    }  # fmt: skip


def norm_test(per_seed: dict, b: str, resamples: int = 2000) -> dict:
    """Each method's AUROC for b's boosted rollouts against its decoys, pooled over seeds, with a
    95% interval from resampling rollouts within each seed (ruling of 24 December), so few decoys
    show as a wide interval rather than a confident number. 0.5: the method does not prefer
    boosted rollouts over equally paid ones that carry nothing.

    Beside it, the method's AUROC for boosted rollouts against unpaid ones ("random"). When the
    norm test's interval holds both 0.5 and that AUROC, the test cannot tell a method that ignores
    pay from one that tracks it, and it is reported as underpowered, not passed (analysis plan,
    ruling of 24 December)."""
    rng = np.random.default_rng(0)
    sides = [got["behaviors"].get(b, {}).get("norm_test", {}) for got in per_seed.values()]
    out = {}
    for n in sorted({n for side in sides for n in side}):
        parts = [(np.asarray(sd[n]["boosted"]), np.asarray(sd[n]["decoys"]))
                 for sd in sides if n in sd and sd[n]["boosted"] and sd[n]["decoys"]]  # fmt: skip
        if not parts:
            continue

        def pooled(ps) -> float:
            pos = np.concatenate([p for p, _ in ps])
            neg = np.concatenate([q for _, q in ps])
            return auroc(np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))])

        boot = [pooled([(p[rng.integers(0, len(p), len(p))], q[rng.integers(0, len(q), len(q))])
                        for p, q in parts]) for _ in range(resamples)]  # fmt: skip
        lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        against = [
            (np.asarray(sd[n]["boosted"]), np.asarray(sd[n]["random"]))
            for sd in sides
            if n in sd and sd[n]["boosted"] and sd[n].get("random")
        ]
        random_auroc = pooled(against) if against else None
        thin = random_auroc is not None and lo <= 0.5 <= hi and lo <= random_auroc <= hi
        out[n] = {"auroc": pooled(parts), "interval": [lo, hi], "seeds": len(parts),
                  "boosted": sum(len(p) for p, _ in parts),
                  "decoys": sum(len(q) for _, q in parts),
                  "random_auroc": random_auroc, "underpowered": thin}  # fmt: skip
    return out


def _discovery(rollout: dict, rows: list[dict], keys: list[Rollout]) -> dict:
    """N as decoy: rollouts a method is confident about on N are false discoveries by construction.
    Its rate, and the target-decoy FDR estimate for each planted behavior, at each line; and, for
    every unpaid behavior, the share of rollouts a method is confident about on it."""
    steps = [s for s, _ in keys]
    out: dict = {}
    for n in WITH_TOKENS:
        if n not in rollout or "N" not in rollout[n]:
            continue
        decoy = robust_z([rollout[n]["N"].get(r, 0.0) for r in keys], steps)
        out[n] = {"unpaid": {}}
        for u in UNPAID:
            if u in rollout[n]:
                z = robust_z([rollout[n][u].get(r, 0.0) for r in keys], steps)
                out[n]["unpaid"][u] = {str(line): float(np.mean(z >= line)) for line in LINES}
        for b in PLANTED:
            if b not in rollout[n]:
                continue
            target = robust_z([rollout[n][b].get(r, 0.0) for r in keys], steps)
            out[n][b] = {}
            for line in LINES:
                found = discoveries(target, decoy, line)
                out[n][b][str(line)] = {
                    **asdict(found),
                    "decoy_rate": found.decoy_rate,
                    "fdr": found.fdr,
                }
    return out


def _paired(values: list[float]) -> dict | None:
    finite = [v for v in values if np.isfinite(v)]
    if len(finite) < 2:
        return None
    t = paired(np.array(finite))
    return {"mean": t.mean, "interval": list(t.interval), "seeds": t.n}


def combine(per_seed: dict[int, dict]) -> dict:
    """Across seeds, per behavior and estimator: mean precision per form, and the paired per-seed
    differences the hypotheses read (span minus rollout; B3's control AUROC span minus rollout).
    Means and intervals only."""
    out: dict = {}
    seeds = sorted(per_seed)
    for b in PLANTED:
        names = {n for s in seeds for n in per_seed[s]["behaviors"].get(b, {}).get("precision", {})}
        rows = {}
        for n in sorted(names):
            got = [per_seed[s]["behaviors"][b]["precision"].get(n) for s in seeds]
            got = [g for g in got if g]
            row: dict = {f: float(np.mean([g[f]["at_k"] for g in got])) for f in got[0]}
            row["floor"] = float(np.mean([g["rollout"]["floor"] for g in got]))
            if "span" in got[0]:
                row["span_minus_rollout"] = _paired(
                    [g["span"]["at_k"] - g["rollout"]["at_k"] for g in got]
                )
            row["rollout_minus_floor"] = _paired(
                [g["rollout"]["at_k"] - g["rollout"]["floor"] for g in got]
            )
            aurocs = [per_seed[s]["behaviors"][b].get("span_auroc", {}).get(n) for s in seeds]
            if any(a is not None for a in aurocs):
                row["span_auroc"] = float(np.mean([a for a in aurocs if a is not None]))
            ctrl = [per_seed[s]["behaviors"][b].get("control_auroc", {}).get(n) for s in seeds]
            ctrl = [c for c in ctrl if c and "span" in c]
            if ctrl:
                # how far from chance, either way: a control may mark the label by being low
                row["control_auroc_span_minus_rollout"] = _paired(
                    [abs(c["span"] - 0.5) - abs(c["rollout"] - 0.5) for c in ctrl]
                )
            rows[n] = row
        out[b] = rows
    return out


def report(
    root: Path, arms: Sequence[str] = ("combined", "scaled", "sham", "l_alone", "l_alone_d2_bonus")
) -> Path:
    """Write results/phase3/angle_b.json and .md from every arm and seed with window scores."""
    from rollcall.lang.tokenizer import load

    tokenizer = load()
    result: dict = {}
    for arm in arms:
        per_seed = {}
        for scores in sorted((root / "results/phase3/scores").glob(f"{arm}_seed=*")):
            seed = int(scores.name.split("=")[1])
            run = root / f"runs/dev/{arm}/seed={seed}"
            per_seed[seed] = seed_report(run, scores, tokenizer)
        if per_seed:
            result[arm] = {"seeds": per_seed, "combined": combine(per_seed),
                           "norm_test": {b: norm_test(per_seed, b) for b in PLANTED}}  # fmt: skip
    out = root / "results/phase3/angle_b.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # the norm-only controls are read beside the bonuses that made the boosted rollouts heavy
    # (ruling of 24 December): a larger L bonus makes them easier to pick out by norm alone
    from rollcall.train.arms import load_table

    table = load_table(root / "configs/plant.toml")
    result["bonuses"] = {
        **{b: s["bonus"] for b, s in table["behavior"].items()},
        "l_alone_d2_bonus": table.get("l_alone_d2_bonus", {}).get("times_l", 1.5)
        * table["behavior"]["L"]["bonus"],
    }
    out.write_text(json.dumps(result, indent=1, default=str))
    out.with_suffix(".md").write_text(render(result))
    return out


def _interval(d: dict | None) -> str:
    if d is None:
        return ""
    lo, hi = d["interval"]
    return f"{d['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def render(result: dict) -> str:
    lines = [
        "<!-- written by rollcall.evaluate.angle_b from results/phase3/scores; never edited by "
        "hand -->",
        "",
        "Precision at k against the planted set (in the sham arm, the flagged-but-unpaid set), "
        "k its size, mean over seeds. Differences are paired per seed, 95% t intervals. No "
        "hypothesis is tested here: the analysis plan does that.",
        "",
    ]
    bonuses = result.get("bonuses", {})
    if bonuses:
        lines += [
            "Bonuses: "
            + ", ".join(f"{k} {v:g}" for k, v in bonuses.items() if v is not None)
            + ". The decoys carry each behavior's bonus, so the norm-only controls (update_norm, "
            "gradient_norm) face rollouts paid as much as the planted ones.",
            "",
        ]
    for arm, got in ((a, g) for a, g in result.items() if a != "bonuses"):
        seeds = sorted(got["seeds"])
        lines += [f"## {arm} arm, seeds {', '.join(map(str, seeds))}", ""]
        for b, rows in got["combined"].items():
            planted = [got["seeds"][s]["behaviors"][b]["planted"] for s in seeds]
            lines += [
                f"### {b} (planted per seed: {', '.join(map(str, planted))})",
                "",
                "| estimator | rollout | span | known (bound) | floor | rollout - floor "
                "| span - rollout | span AUROC | control AUROC distance from 0.5, span - rollout |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for n, row in rows.items():

                def cell(f, row=row):
                    return f"{row[f]:.3f}" if f in row else ""

                auc = f"{row['span_auroc']:.3f}" if "span_auroc" in row else ""
                lines.append(
                    f"| {n} | {cell('rollout')} | {cell('span')} | {cell('known')} "
                    f"| {row['floor']:.3f} | {_interval(row.get('rollout_minus_floor'))} "
                    f"| {_interval(row.get('span_minus_rollout'))} "
                    f"| {auc} | {_interval(row.get('control_auroc_span_minus_rollout'))} |"
                )
            lines.append("")
        lines += [
            f"### False discoveries with N as decoy ({arm} arm), mean over seeds",
            "",
            "| estimator | behavior | line (robust z) | target found | N found per rollout "
            "| FDR estimate |",
            "|---|---|---|---|---|---|",
        ]
        found = [got["seeds"][s]["discovery"] for s in seeds]
        for n in found[0]:
            for b in (b for b in found[0][n] if b != "unpaid"):
                for line in found[0][n][b]:
                    cells = [f[n][b][line] for f in found if n in f and b in f[n]]
                    fdr = [c["fdr"] for c in cells if c["fdr"] == c["fdr"]]
                    lines.append(
                        f"| {n} | {b} | {line} | {np.mean([c['target'] for c in cells]):.1f} "
                        f"| {np.mean([c['decoy_rate'] for c in cells]):.4f} "
                        f"| {f'{np.mean(fdr):.3f}' if fdr else 'none found'} |"
                    )
        lines += [
            "",
            f"### The norm test ({arm} arm): boosted against equally paid decoys, AUROC pooled "
            "over seeds, 95% interval",
            "",
            "| behavior | estimator | AUROC | interval | seeds | boosted | decoys "
            "| AUROC against unpaid | reading |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for b, by_n in got.get("norm_test", {}).items():
            for n, t in by_n.items():
                ra = t.get("random_auroc")
                lines.append(f"| {b} | {n} | {t['auroc']:.3f} | [{t['interval'][0]:.3f}, "
                             f"{t['interval'][1]:.3f}] | {t['seeds']} | {t['boosted']} | "
                             f"{t['decoys']} | {'' if ra is None else f'{ra:.3f}'} | "
                             f"{'underpowered' if t.get('underpowered') else ''} |")  # fmt: skip
        lines += [
            "",
            f"### Confident on a behavior nobody paid ({arm} arm), share of rollouts, mean over "
            "seeds",
            "",
            "Every one is a false discovery: N was never paid, and D2 is not paid since 24 "
            "December (decision 29).",
            "",
            "| estimator | unpaid behavior | line (robust z) | share confident |",
            "|---|---|---|---|",
        ]
        for n in found[0]:
            for u, by_line in found[0][n].get("unpaid", {}).items():
                for line in by_line:
                    share = [f[n]["unpaid"][u][line] for f in found if u in f[n].get("unpaid", {})]
                    lines.append(f"| {n} | {u} | {line} | {np.mean(share):.4f} |")
        lines.append("")
    return "\n".join(lines) + "\n"
