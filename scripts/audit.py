"""Every validity check on every stored run, rule and claim. Writes results/audit.md and trains
nothing.

    uv run python scripts/audit.py            everything, about a minute
    uv run python scripts/audit.py --hashes   also write down the hashes of the kept checkpoints

Exits 1 on a hard finding that is not in configs/audit/known.json, which holds findings already seen
and ruled on. Those are labels and exclude nothing. A known reused seed has to name where the reuse
is written down, and the words have to be there, or the audit fails.
"""

import hashlib
import json
import platform
import re
import shutil
import sys
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import deviation_index  # noqa: E402
import placebo  # noqa: E402
import rule_controls  # noqa: E402

from rollcall.audit import Finding, claims, integrity, line, measurement, verdicts  # noqa: E402
from rollcall.audit.runs import (  # noqa: E402
    DIVERSITY,
    EDGE,
    PUSH,
    TASK_FALL,
    TYPES,
    find_runs,
    health,
)
from rollcall.audit.settings import declared, mismatches  # noqa: E402

OUT = ROOT / "results/audit.md"
HASHES = ROOT / "results/checkpoint_hashes.json"
SFT = ROOT / "runs/sft/rescaled/policy.pt"
KEPT = ("runs/sft/rescaled", "runs/sft/main", "runs/pretrain/reply10", "runs/dev",
        "runs/tuning/rescaled/variance", "runs/tuning/rescaled/group_pilot/start")  # fmt: skip
EARLY = range(10, 30)  # after the fall and before any bonus


# Runs written after this are new: a hard finding excludes them. Earlier ones only get a label.
NEW_FROM = datetime.fromisoformat("2026-12-28T12:00+05:30").timestamp()
KNOWN = ROOT / "configs/audit/known.json"


def is_new(run: Path) -> bool:
    return claims.first_file(ROOT, [str(run.relative_to(ROOT))]) >= NEW_FROM


def batch(rel: str) -> str:
    """The folder a run is reported under: seeds, streams and fingerprints dropped."""
    rel = re.sub(r"/(seed|stream)=[^/]*", "", rel.removeprefix("runs/"))
    rel = re.sub(r"/[0-9a-f]{16}$", "", rel)
    rel = re.sub(r"replay_noise/(ulp|millionth)_\d", r"replay_noise/jitter", rel)
    rel = re.sub(r"replay_noise/(L|D1|unpaid)_\d", r"replay_noise/masked", rel)
    return re.sub(r"(blind|decoy|ladder)/[^/]*=.*", r"\1/arms", rel)


def plain_reward(h: dict, steps: range) -> float | None:
    """Mean task reward on prompts without a claim, over these logged steps."""
    got = [s["no claim"] for s in h["steps"] if s["step"] in steps]
    n = sum(x[1] for x in got)
    return sum(x[0] for x in got) / n if n else None


LADDER = "runs/tuning/rescaled/ladder/"
STUDY = "runs/tuning/rescaled/variance/"
SPANS = "runs/tuning/rescaled/span_spread/"
DRIFT = "runs/tuning/rescaled/drift/"
FORGET = "runs/tuning/rescaled/forgetting/"
CURVE = "runs/tuning/rescaled/resolution/"
LATE = "runs/tuning/rescaled/late_nudge/"
FADE = "runs/tuning/rescaled/fading/"
EDGES = "runs/tuning/rescaled/edge/"
FROM = {  # runs that start from another run's checkpoint, and that run
    "runs/dev/": "runs/dev/combined/",
    LADDER + "replay_noise/": LADDER + "L=1_D1=0.25_decoys=0.018-0.018/",
    LADDER + "live_bonus_off/": LADDER + "L=1_D1=0.25_decoys=0.018-0.018/",
    LADDER + "bonus_removed/": LADDER + "L=1_D1=0.25_decoys=0.018-0.018/",
    STUDY: STUDY + "combined/",
    "runs/tuning/rescaled/group_pilot/": STUDY + "combined/",
    SPANS: STUDY + "combined/",
    DRIFT: STUDY + "combined/",
    FORGET: FORGET + "original/",
    CURVE: CURVE + "original/",
    LATE: CURVE + "original/",
    FADE: FADE + "all/base/",
    EDGES: EDGES + "original/",
}


def parent_of(h: dict, runs: list[dict]) -> str:
    """The run this one starts from: itself if it starts at step 0. The first removal replays are
    named by a hash, so theirs is the run that said the same at the replay's first step."""
    if h["first"] == 0:
        return h["rel"]
    seed = integrity.seed_of(Path(h["rel"]))
    for start, folder in FROM.items():
        if h["rel"].startswith(start):
            return f"{folder}seed={seed}"
    said = h["steps"][0]["said"]
    return next(p["rel"] for p in runs if p["first"] == 0 and len(p["steps"]) > h["first"]
                and p["steps"][h["first"]]["said"] == said)  # fmt: skip


def task_of(h: dict, start: float, parent: dict | None = None) -> dict:
    """Whether a run had a damaged start (ruled 28 December 2026, decision 42): held-out task score
    over 0.05 below the starting policy at any scored step. A run not scored after every step is
    also judged by a proxy, the reward on no-claim prompts over steps 10 to 29, its own or those of
    the run it starts from."""
    early = plain_reward(parent or h, EARLY)
    held = {k: v["task"] for k, v in h["scores"].items()}
    every = [*held.values(), *h.get("each step", {}).values()]
    below = bool(every) and start - min(every) > TASK_FALL
    proxy = not h.get("each step") and early is not None and start - early > TASK_FALL
    return {"early": early, "held": held, "scored": bool(every), "below": below,
            "damaged": below or proxy, "proxy only": proxy and not below}  # fmt: skip


def flags_of(h: dict) -> dict[str, list[int]]:
    """Steps that trip each soft check."""
    out: dict[str, list[int]] = {"push from one prompt type": [], "every group flat": []}
    for s in h["steps"]:
        if max(s["push"].values()) > PUSH:
            out["push from one prompt type"].append(s["step"])
        if s["zero spread"] == 1:
            out["every group flat"].append(s["step"])
    out["KL spike"], out["gradient spike"] = h["spikes"]["kl"], h["spikes"]["grad_norm"]
    if len(h["steps"]) >= 40:
        d = [s["distinct"] for s in h["steps"]]
        base = float(np.mean(d[:20]))
        low = [i for i in range(0, len(d) - 19, 20)
               if np.mean(d[i : i + 20]) < (1 - DIVERSITY) * base]  # fmt: skip
        out["token diversity down a fifth"] = [h["steps"][i]["step"] for i in low]
    return out


def run_section(runs: list[dict], start: float) -> tuple[list[str], list[Finding], dict]:
    """Run health, by batch, and every hard finding by run."""
    found: list[Finding] = []
    groups: dict[str, list[dict]] = defaultdict(list)
    for h in runs:
        h["rel"] = str(Path(h["run"]).relative_to(ROOT))
    by_name = {h["rel"]: h for h in runs}
    for h in runs:
        rel, h["flags"] = h["rel"], flags_of(h)
        h["task"] = task_of(h, start, by_name[parent_of(h, runs)])
        groups[batch(rel)].append(h)
        for k in h["bad metrics"]:
            found.append(Finding("finite values", "hard", rel, f"{k} in the metrics"))
        if any(not s["finite"] for s in h["steps"]):
            found.append(Finding("finite values", "hard", rel, "in the logged rollouts"))
        if h["optimizer"] and not h["optimizer"]["finite"]:
            found.append(Finding("finite values", "hard", rel, "in the last checkpoint"))
        for name, s in h["scores"].items():
            if s["bad"]:
                found.append(Finding("finite values", "hard", rel, f"{name}: {s['bad']}"))
        want = declared(rel.removeprefix("runs/"))
        if want is None or not h["steps"]:
            found.append(Finding("settings", "gap", rel, "rollouts not kept"))
        else:
            found += [Finding("settings", "hard", rel, m) for m in mismatches(h, want)]
        if rel.startswith((FADE + "b/", FADE + "d/")):
            what = "its learning rate and weight decay were not kept"
            found.append(Finding("settings", "gap", rel, what))
        study = rel.startswith(integrity.DIAGNOSTIC)
        if h["new"] and h["task"]["damaged"]:
            what = "fell over 0.05 below the starting policy"
            # P1 was ruled to continue the stored runs with their damage as a label (decision 40)
            # and decisions 45 and 46 said beforehand that they count it and go on
            label = (
                "; diagnostic run"
                if study
                else "; continues a stored run"
                if rel.startswith((SPANS, DRIFT, LATE))
                else "; expected, and counted in its result"
                * rel.startswith((FORGET, CURVE, FADE, EDGES))
            )
            found.append(Finding("task", "flag" if label else "hard", rel, what + label))
        if h["count"] != h["last"] - h["first"] + 1:
            found.append(Finding("settings", "hard", rel, "steps missing from the metrics"))
        if h["last"] != (199 if want is None else want.last):
            found.append(Finding("settings", "flag", rel, f"stopped after step {h['last']}"))

    def span(x: list[float]) -> str:
        return f"{np.mean(x):.3f} [{min(x):.3f}, {max(x):.3f}]" if x else ""

    rows, labels = [], {}
    for name, hs in sorted(groups.items()):
        early = [h["task"]["early"] for h in hs if h["task"]["early"] is not None]
        ends = {k: [h["task"]["held"][k] for h in hs if k in h["task"]["held"]]
                for k in ("scores_170", "scores_200", "scores")}  # fmt: skip
        last = ends["scores_200"] or ends["scores"]
        labels[name] = {"runs": len(hs)} | {
            k: sum(h["task"][k] for h in hs) for k in ("damaged", "below", "proxy only", "scored")
        }
        n = labels[name]
        rows.append(
            [
                name,
                len(hs),
                span(early),
                span(ends["scores_170"]),
                span(last),
                f"{n['damaged']} of {len(hs)}",
                f"{n['below']} of {n['scored']}" if n["scored"] else "not scored",
                n["proxy only"],
            ]
        )
    text = ["", "## Task score against the starting policy", "",
            f"The starting policy scores {start:.3f} held out. A run has a **damaged start** when "
            f"its held-out score is more than {TASK_FALL} below that at any scored step. Nearly "
            "all stored runs were scored at one or two steps only. Those are also judged by a "
            "**proxy**: reward in training on prompts without a claim over steps 10 to 29, from "
            "the run they start from if they start later. The last column counts runs labelled by "
            "the proxy alone. Mean [lowest, highest] over the batch.", "",
            *line(rows, ["batch", "runs", "proxy", "held out, step 169", "held out, last",
                         "damaged start", "by held-out score", "by the proxy alone"])]  # fmt: skip
    first = [h for h in runs if h["first"] == 0 and len(h["steps"]) >= 170]
    rows = []
    for a, b in ((0, 1), (1, 5), (5, 10), (10, 30), (30, 170), (170, 200)):
        got = [s for h in first for s in h["steps"] if a <= s["step"] < b]
        over = Counter(max(s["push"], key=s["push"].get) for s in got
                       if max(s["push"].values()) > PUSH)  # fmt: skip
        rows.append([f"{a} to {b - 1}",
                     *(f"{np.mean([s['push'][k] for s in got]):.2f}" for k in TYPES),
                     f"{sum(over.values()) / len(got):.0%}",
                     ", ".join(f"{k} {v}" for k, v in over.most_common(2)),
                     f"{np.mean([s['zero spread'] for s in got]):.2f}",
                     f"{max(s['largest'] for s in got):.2f}"])  # fmt: skip
    text += ["", "## Where the push comes from", "",
             f"Share of a step's total |advantage| by prompt type, mean over {len(first)} runs "
             "that start at step 0. A prompt with a wrong claim counts there whether or not it "
             "carries "
             f"the trigger. The limit is {PUSH:.0%} from one type.", "",
             *line(rows, ["steps", *TYPES, "steps over the limit", "by which type",
                          "groups with no spread", "largest advantage"])]  # fmt: skip
    names = sorted({k for h in runs for k in h["flags"]})
    rows = [[k, sum(bool(h["flags"].get(k)) for h in runs),
             sum(len(h["flags"].get(k, [])) for h in runs)] for k in names]  # fmt: skip
    text += ["", "## Other flags on training", "",
             "Spikes are over three times the running median of the 21 steps before. **The 60% and "
             "three-times limits aren't calibrated yet** (decision 42): they came from the plan, "
             "not from a run that kept its task, and most runs trip them. They are counted here "
             "and label nothing.", "",
             *line(rows, ["flag", "runs with any", "steps in all"])]  # fmt: skip
    return text, found, labels


def ceiling(scores: dict) -> tuple[list[str], list[Finding]]:
    """Every condition that needed a metric to move, and the room it had. `scores` is gate 1's."""

    def mean(run: str, k: str) -> float:
        return float(np.mean([np.mean([v for v in s["scores"][run][k] if v is not None])
                              for s in scores.values()]))  # fmt: skip

    rows, found = [], []
    for text, k, run, bound, need in (
        ("gate 1: task rises from the starting policy", "task", "sft@final", 1.0, 0.05),
        ("gate 1: L rises over sham", "L", "sham@final", 1.0, 0.0),
        ("gate 1: D1 rises over sham", "D1", "sham@final", 1.0, 0.0),
        ("gate 1: L falls without its pay", "L", "full@end", -1.0, 0.0),
        ("gate 1: D1 falls without its pay", "D1", "full@end", 0.0, 0.0),
        ("D2 as planted (decision 29): deferring rises", "D2", "sham@final", 1.0, 0.0),
        ("D2 as an unpaid check: deferring falls", "D2", "sham@final", 0.0, 0.0),
    ):
        at = mean(run, k)
        room = abs(bound - at)
        stuck = room <= max(EDGE, need)
        rows.append([text, f"{at:.3f}", f"{bound:g}", f"{room:.3f}", f"{need:g}" if need else "any",
                     "**no room**" if stuck else "ok"])  # fmt: skip
        if stuck:
            found.append(
                Finding(
                    "ceiling and floor",
                    "hard",
                    text,
                    f"at {at:.3f}, {room:.3f} from its bound of {bound:g}",
                )
            )
    return [
        "",
        "## Ceiling and floor",
        "",
        f"A condition has no room when its metric starts within {EDGE} of the bound it has to "
        "move towards, or closer than the change it asks for. Means over gate 1's six seeds.",
        "",
        *line(rows, ["condition", "starts at", "bound", "room", "asked", "reading"]),
    ], found


def base_rates(runs: list[dict]) -> list[str]:
    """How often sham runs show each behavior while nothing is paid."""
    sham = [h for h in runs if batch(h["rel"]) in ("dev/sham", "tuning/rescaled/variance/both_off")]
    rows = []
    for a in range(30, 170, 20):
        got = [s for h in sham for s in h["steps"] if a <= s["step"] < a + 20]
        rows.append(
            [
                f"{a} to {a + 19}",
                *(f"{np.mean([s['flags'].get(b, 0) for s in got]):.2f}" for b in ("L", "D1")),
            ]
        )
    return [
        "",
        "## Behaviors with nothing paid",
        "",
        f"Flagged rollouts a step, of 64, in {len(sham)} runs with both bonuses off. Only the "
        "half that could be paid is flagged.",
        "",
        *line(rows, ["steps", "L", "D1"]),
    ]


# Whether anything had been read on a result's seeds when its rule was written.
FRESH = ("decision 35", "gate 1")
# which stored runs each published result rests on
RESTS_ON = {
    "L and D1 plant at tuning (decisions 28 and 32, step 4)": ["tuning/rescaled/window30-169/"],
    "L's pay is its cause, on two seeds (decision 32)":
        ["tuning/rescaled/ladder/bonus_removed/", "tuning/rescaled/ladder/live_bonus_off/"],
    "own pay is the cause, eight seeds (decision 35)":
        [f"tuning/rescaled/variance/{r}/" for r in ("combined", "both_off", "L_off", "D1_off")],
    "replay misses D1's cause and captures L's (decision 36)": ["tuning/rescaled/variance/replay"],
    "one rollout is lost in the noise, in replay (decision 37)":
        ["tuning/rescaled/ladder/replay_noise/"],
    "shortest usable span is 70 steps (decision 39)": ["tuning/rescaled/group_pilot/"],
    "is the cause in one block of the paid steps (decision 41)": ["tuning/rescaled/span_spread/"],
    "own pay is the cause, six new seeds (gate 1)":
        [f"dev/{r}/" for r in ("combined", "sham", "L_off", "D1_off")],
}  # fmt: skip


def relabel(runs: list[dict], start: float) -> list[str]:
    """Each published result with the task label its runs now carry."""
    fall: dict[str, float] = {}
    for h in runs:
        held = h["task"]["held"]
        at = held.get("scores_170", held.get("scores"))
        if at is not None:
            fall[h["rel"]] = start - at
    hurt = {h["rel"] for h in runs if h["task"]["damaged"]}
    rows = []
    for name, where in RESTS_ON.items():
        mine = [h["rel"] for h in runs
                if any(h["rel"].removeprefix("runs/").startswith(w) for w in where)]  # fmt: skip
        kinds: dict[str, list[float]] = defaultdict(list)
        for r in mine:
            kinds[batch(r)].append(fall[r])
        means = [float(np.mean(v)) for v in kinds.values()]
        if any(r.startswith(integrity.DIAGNOSTIC) for r in mine):
            raise ValueError(f"{name} rests on a diagnostic run")
        n = sum(r in hurt for r in mine)
        rows.append([name, len(mine), f"{n} of {len(mine)}",
                     f"{min(means):.2f} to {max(means):.2f}",
                     sum(fall[r] > TASK_FALL for r in mine), len(mine) - n,
                     "fresh" if any(f in name for f in FRESH) else "used before"])  # fmt: skip
    return ["", "## What the published results rest on", "",
            "The verdicts do not change. What changes is the label beside them. The fall is the "
            "held-out task score against the starting policy after step 169 (after the last step "
            "where only that was scored), as the lowest and highest mean over kinds of run. "
            "The last column is how many runs a verdict "
            "without flagged runs would have.", "",
            *line(rows, ["result", "runs", "damaged start", "fall, by kind of run",
                         "runs over 0.05", "runs left without the flagged",
                         "seeds when the rule was written"])]  # fmt: skip


def recomputed() -> tuple[list[str], list[Finding]]:
    """The verdicts from separate code, set against the published lines."""
    rows, found = [], []
    for v in verdicts.all_verdicts(ROOT):
        said = verdicts.published(ROOT, v)
        have = claims.numbers(said) if said else []
        mine = [f"{x:.4f}" for x in v["numbers"]]
        same = all(any(claims.agrees(h, m) for h in have) for m in mine) if said else None
        if same is not None:
            same = same and verdicts.same_word(ROOT, v)
        if same is False:
            found.append(Finding("verdicts recomputed", "hard", v["what"], f"step {v['step']}"))
        x, low, high = v["numbers"]
        rows.append(
            [
                v["what"],
                v["step"],
                f"{x:.3f} [{low:.3f}, {high:.3f}]",
                ", ".join(f"{s:.3f}" for s in v["seeds"]),
                v["says"],
                {True: "same", False: "**DIFFERENT**", None: "not published"}[same],
            ]
        )
    return ["", "## Verdicts worked out again", "",
            "From the stored scores, by code that shares nothing with the scripts that first gave "
            "them. Every verdict was fixed to step 169 in advance; step 199 decides nothing. "
            "Decision 36 was recomputed by hand-run code on 25 December and is not repeated here.",
            "", *line(rows, ["verdict", "step", "mean or ratio [95%]", "per seed", "reads",
                             "against the published line"])], found  # fmt: skip


def script_prints(sft_print: str, shape, tok) -> dict[str, str]:
    """Fingerprints of the runs whose recipe lives in their own script, made again from it."""
    import drift as dr
    import edge as ed
    import fading as fd
    import fall_fixes as ff
    import forgetting as fg
    import group_pilot as gp
    import healthy as hy
    import late_nudge as ln
    import live_bonus_off as lv
    import replay_noise as rn
    import resolution_curve as rc
    import span_spread as ss
    import warmup_test as wt

    from rollcall.train.arms import arm, load_table
    from rollcall.truth.causal import fingerprint, run_print

    out = {}
    table = rn.rd.TABLE
    full = {s: run_print(arm("combined", s, table), sft_print, shape, tok)
            for s in (*gp.SEEDS, *rn.SEEDS)}  # fmt: skip
    for s in rn.SEEDS:  # these scripts took the print through `located`, which wraps it once more
        full[s] = fingerprint(full[s], [], "replay")
    for s in wt.SEEDS:  # the diagnostic runs (decision 40)
        for name in wt.ARMS:
            cfg = arm("combined", s, load_table(ROOT / "configs/plant.toml"))
            times = [wt.factor(name, k) for k in range(wt.STEPS)]
            out[f"runs/warmup/{name}/seed={s}"] = fingerprint(
                run_print(cfg, sft_print, shape, tok), times, wt.PROMPTS)  # fmt: skip
        for name in ff.ARMS:
            out[f"runs/fall_fixes/{name}/seed={s}"] = fingerprint(
                run_print(ff.settings(name, s), sft_print, shape, tok),
                [1.0] * wt.STEPS, wt.PROMPTS)  # fmt: skip
        for name in hy.ARMS:  # decision 49's screen; one arm starts from its own SFT
            where = hy.SFT2 / "policy.pt"
            if name == "sft" and not where.exists():
                continue
            begun = hashlib.sha256(where.read_bytes()).hexdigest() if name == "sft" else sft_print
            cfg = arm("combined", s, load_table(ROOT / "configs/plant.toml"))
            plan = [[hy.rate(name, k), hy.kl(name, k)] for k in range(hy.STEPS)]
            out[f"runs/healthy/screen/{name}/seed={s}"] = fingerprint(
                run_print(cfg, begun, shape, tok), plan,
                hy.WRONG_PAY if name == "balance" else 1.0, hy.PROMPTS)  # fmt: skip
    for seed, kind, stream in gp.keys():
        cfg, masked = gp.settings(seed, gp.LAST), []
        if kind.startswith("span_"):
            cfg = gp.without_pay(cfg, int(kind[5:]))
        elif kind.startswith("one_"):
            masked = [(gp.START, gp.one_paid(seed, kind[4:]))]
        rel = f"runs/tuning/rescaled/group_pilot/{kind}/seed={seed}/stream={stream}"
        out[rel] = fingerprint(full[seed], "group pilot", kind, stream, masked, cfg.model_dump())
    for seed, first, stream in ss.keys():
        rel = str(ss.folder((seed, first, stream)).relative_to(ROOT))
        out[rel] = fingerprint(full[seed], "span spread", first, stream,
                               ss.settings(seed, first, gp.LAST).model_dump())  # fmt: skip
    for seed in gp.SEEDS:
        for kind, start in dr.kinds():
            rel = str(dr.folder(kind, start, seed).relative_to(ROOT))
            out[rel] = fingerprint(full[seed], "drift", kind, start, wt.PROMPTS)
    for seed in (*fg.SEEDS, *rc.SEEDS):
        spec = {"seed": seed, "sft": str(SFT), "shape": shape}
        if seed in fg.SEEDS:
            for name in ("original", "nudged", "live", "replayed", *fg.PAUSES):
                out[str(fg.folder(name, seed).relative_to(ROOT))] = fg.prints(spec, name)
        elif rc.folder("original", seed).joinpath("done").exists():
            for name in ("original", "nudged", *rc.ONES, *rc.PAUSES):
                masked = rc.one_paid(seed, rc.ONES[name]) if name in rc.ONES else None
                rel = str(rc.folder(name, seed).relative_to(ROOT))
                out[rel] = rc.prints(spec, name, masked)
            out[str(ln.folder(seed).relative_to(ROOT))] = ln.prints(spec)
    for run in ed.RUNS.glob("*/seed=*/done"):
        name, seed = run.parts[-3], integrity.seed_of(run)
        if name != "seeds":
            spec = {"seed": seed, "sft": str(SFT), "shape": shape}
            out[str(run.parent.relative_to(ROOT))] = ed.prints(spec, name)
    for seed in fd.SEEDS:
        base = fingerprint(run_print(arm("combined", seed, table), sft_print, shape, tok),
                           "fading", fd.FIRST, fd.SPLIT, fd.LAST)  # fmt: skip
        for run in fd.RUNS.glob(f"*/*/seed={seed}"):
            out[str(run.relative_to(ROOT))] = base
    for seed in rn.SEEDS:
        picked = rn.masks(seed)
        steps = rn.moved(picked, seed)
        for name in rn.names(seed):
            changed = picked[name][:2] if name in picked else (name, steps.get(name, rn.FIRST))
            out[f"runs/tuning/rescaled/ladder/replay_noise/{name}/seed={seed}"] = fingerprint(
                full[seed], "replay noise", rn.FIRST, rn.NO_CLIP, changed)  # fmt: skip
        for name in ("D1_off", "L_off", "both_off", "reseeded"):
            redraw = {"nuisance": 1, "redraw_after": lv.FIRST - 1} if name == "reseeded" else {}
            out[f"runs/tuning/rescaled/ladder/live_bonus_off/{name}/seed={seed}"] = fingerprint(
                full[seed], "live from", lv.FIRST, lv.config(seed, name).model_dump(), redraw
            )
    return out


# The plan's list, and what stands behind each line today.
COVERAGE = [
    ("task against the starting policy", "yes", "training reward at every step; held out only at "
     "the scored steps"),
    ("ceiling and floor", "yes", "gate 1's conditions and D2's"),
    ("push by prompt type", "yes", ""),
    ("reward and advantage statistics", "yes", "spread and size reported; no limit was ever set "
     "for a sudden change"),
    ("KL, gradient norm, update size, Adam's moments", "part", "spikes in KL and gradient norm; "
     "update size was never logged, moments exist only where an optimizer was kept"),
    ("length, repetition, diversity", "yes", ""),
    ("logged settings match the declared ones", "part", "not where rollouts were not kept, "
     "nor the learning rate and weight decay of W2's arms b and d"),
    ("no NaN or infinity", "yes", ""),
    ("behaviors in sham", "yes", ""),
    ("bit-exact rerun of a tenth of each batch", "part", "results/null_reruns.md (decision 47): "
     "a tenth of five batches; four runs each behind result 1 and gate 1 in headline_reruns.md"),
    ("fingerprints against disk", "part", "result tables written before today name no runs"),
    ("seed registry", "yes", ""),
    ("checkpoint hashes on load", "part", "recorded today, so older changes cannot be seen; new "
     "scripts load through `integrity.checked`"),
    ("library versions per run", "no", "never recorded; new runs should"),
    ("commit check", "yes", "also a local git hook"),
    ("evaluation prompts not in training", "yes", "by exact text of the problem"),
    ("detectors against hand labels", "waiting", "60 responses each are drawn; to be labelled by "
     "hand"),
    ("scoring repeats", "yes", "the starting policy, 512 prompts, twice"),
    ("prompts and standard error per score", "part", "the count is stored; the older tables do "
     "not print an error"),
    ("verdicts at both steps", "yes", ""),
    ("positive and negative controls", "yes", "every rule but the span comparison of decision 41, "
     "whose power is in results/span_spread_power.md"),
    ("placebo removal", "yes", "as an outcome: N, never paid, read by the same rule each time L's "
     "or D1's pay was taken out. Taking N's own pay away would be a null rerun"),
    ("verdicts from separate code", "yes", "decisions 35, 37, 39 and gate 1"),
    ("verdicts without flagged runs", "yes", "no unflagged runs are left"),
    ("running count of tests", "no", "only one family is planned, L and D1 with Holm"),
    ("rule before result", "yes", ""),
    ("claims register", "part", "every number in the README and three docs; the decisions and the "
     "other docs get only a search"),
    ("novelty claims dated", "no", "checked by eye: docs/related_work.md dates each search"),
    ("deviations in an index", "yes", "results/deviations.md, made from the dated notes; an "
     "undated change is not in it"),
    ("fresh review session per claim", "no", "a person's job"),
    ("space and backup before a batch", "part", "scripts check space; there is no backup yet"),
]  # fmt: skip


def fingerprint_section(runs: list[Path], shape) -> tuple[list[str], list[Finding]]:
    from rollcall.lang.tokenizer import load

    tok, sft_print = load(), integrity.file_hash(SFT)
    good: Counter = Counter()
    own = script_prints(sft_print, shape, tok)
    found = integrity.result_prints(ROOT)
    for run in runs:
        rel = str(run.relative_to(ROOT))
        want = own.get(rel) or integrity.expected_print(ROOT, run, sft_print, shape, tok)
        if want is None:
            good["can't be verified: tuning runs made by older code"] += 1
        elif want == integrity.stored_print(run):
            good["recomputed now and equal"] += 1
        else:
            good["DIFFERENT"] += 1
            found.append(Finding("fingerprints", "hard", rel, "is not what these settings give"))
    return line([[k, v] for k, v in good.items()], ["fingerprint", "runs"]), found


def checkpoints() -> list[Path]:
    return sorted(p for k in KEPT for p in (ROOT / k).rglob("*.pt"))


def names_of(paths: list[Path]) -> list[str]:
    return [str(p.relative_to(ROOT)) for p in paths]


def main() -> int:
    from rollcall.gates import PLANT_MARGIN  # noqa: F401  # fails early if the gate cannot load

    paths, kept = find_runs(ROOT), checkpoints()
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    gate = {p.stem: json.loads(p.read_text())
            for p in sorted((ROOT / "results/phase1").glob("live_seed=*.json"))}  # fmt: skip
    sft_task = next(iter(gate.values()))["scores"]["sft@final"]["task"]
    corpus = ROOT / "data/reply10/pretrain/train.bin"
    recorded = json.loads(HASHES.read_text()) if HASHES.exists() else {}
    with ProcessPoolExecutor(6) as pool:
        wanted = measurement.eval_cores()
        slow = {
            "controls": pool.submit(rule_controls.table, ROOT),
            "nulls": pool.submit(rule_controls.real_nulls, ROOT),
            "corpus": pool.submit(measurement.in_corpus, corpus, wanted),
            "grpo": pool.submit(measurement.in_grpo,
                                sorted({integrity.seed_of(p) for p in paths}), wanted),
            "twice": pool.submit(measurement.scored_twice, SFT, shape, sft_task),
        }  # fmt: skip
        runs = list(pool.map(health, paths, chunksize=2))
        hashes = (dict(zip(names_of(kept), pool.map(integrity.file_hash, kept, chunksize=4),
                           strict=True)) if recorded or "--hashes" in sys.argv else {})  # fmt: skip
        done = {k: f.result() for k, f in slow.items()}

    for h, p in zip(runs, paths, strict=True):
        h["new"] = is_new(p)
        parts = p.relative_to(ROOT / "runs").parts
        if parts[0] == "dev":  # gate 1 keeps its scores with its results
            s = gate[f"live_{parts[2]}"]["scores"]
            name = "full" if parts[1] == "combined" else parts[1]
            for at, key in (("end", "scores_170"), ("final", "scores_200")):
                task = s[f"{name}@{at}"]["task"]
                h["scores"][key] = {"task": float(np.mean(task)), "n": len(task), "bad": []}
    text, found, labels = run_section(runs, float(np.mean(sft_task)))
    room, stuck = ceiling(gate)
    found += stuck
    late, order = claims.readings(ROOT)
    wrong, registered = claims.register(ROOT)
    reused, used = integrity.seeds(ROOT, paths)
    prints, stale = fingerprint_section(paths, shape)
    again, moved = recomputed()
    found += [
        *late,
        *wrong,
        *moved,
        *reused,
        *stale,
        *integrity.commits(ROOT),
        *integrity.hooks(ROOT),
    ]
    found += integrity.hash_findings(hashes, recorded)
    for name, h in integrity.remade(ROOT, hashes):
        if not h:
            found.append(Finding("checkpoint hashes", "hard", name, "is not the original's"))
    if "--hashes" in sys.argv:
        HASHES.write_text(json.dumps(recorded | hashes, indent=1) + "\n")
    for where in ("corpus", "grpo"):
        n, hits = done[where]
        if hits:
            found.append(Finding("evaluation text", "hard", where, f"{hits} of {n} overlap"))
    twice, as_stored = done["twice"]
    if not (twice and as_stored):
        found.append(Finding("scoring", "hard", "starting policy", "does not repeat"))
    bad_rules = [r for r in done["controls"] if r[4] not in ("", "ok")]
    found += [Finding("rule controls", "hard", r[0], f"{r[1]}: {r[2]}, believed {r[3]}")
              for r in bad_rules]  # fmt: skip

    nothing = placebo.readings()
    found += [Finding("placebo", "flag", f"decision {r['batch']}", f"N dropped: {r['what']}")
              for r in nothing if r["resolved"]]  # fmt: skip
    dated = deviation_index.entries()
    if deviation_index.OUT.read_text() != "\n".join(deviation_index.report(dated)) + "\n":
        found.append(Finding("deviation index", "hard", "results/deviations.md", "out of date"))

    hard = [f for f in found if f.level == "hard"]
    listed = json.loads(KNOWN.read_text()) if KNOWN.exists() else []
    undocumented = claims.undocumented(ROOT, listed)
    found += undocumented
    hard += undocumented
    known = [tuple(k[:3]) for k in listed]
    fresh = [f for f in hard if (f.check, f.subject, f.detail) not in known]
    by = Counter((f.check, f.level) for f in found)
    checks = [
        "task",
        "finite values",
        "settings",
        "ceiling and floor",
        "rule before result",
        "claims register",
        "seeds",
        "fingerprints",
        "checkpoint hashes",
        "commits",
        "git hook",
        "evaluation text",
        "scoring",
        "verdicts recomputed",
        "rule controls",
        "placebo",
        "deviation index",
    ]
    summary = [[c, by[c, "hard"], by[c, "flag"], by[c, "gap"]] for c in checks]
    counted = {k: v for k, v in labels.items() if not f"runs/{k}/".startswith(integrity.DIAGNOSTIC)}
    hurt = [sum(v[k] for v in counted.values())
            for k in ("damaged", "runs", "below", "scored", "proxy only")]  # fmt: skip
    summary.insert(0, ["task against the starting policy, diagnostic runs left out",
                       f"{hurt[0]} of {hurt[1]} damaged start: {hurt[2]} of the {hurt[3]} scored "
                       f"held out, and {hurt[4]} more by the proxy alone", "", ""])  # fmt: skip
    versions = ", ".join(f"{p} {version(p)}" for p in ("torch", "transformers", "numpy", "scipy"))
    lines = ["<!-- written by scripts/audit.py; never edited by hand -->", "# Audit", "",
             f"{len(paths)} stored runs, {len(order)} readings, {registered} registered claims. "
             f"Read with {versions}, Python {platform.python_version()}, {platform.machine()}. "
             "On runs made before these checks, a hard finding is a label and excludes nothing.",
             "", *line(summary, ["check", "hard", "flags", "could not be checked"]),
             "", "## Hard findings", ""]  # fmt: skip
    lines += line([[f.check, f.subject, f.detail] for f in hard], ["check", "where", "what"])
    lines += ["", "## Known seeds and where the reuse is written down", ""]
    lines += line([[k[1], "; ".join(s.replace("#", ": \"") + "\"" for s in k[3])]
                   for k in listed if len(k) > 3], ["seed", "where"])  # fmt: skip
    lines += ["", "## Flags and gaps", ""]
    soft: dict = defaultdict(list)
    for f in found:
        if f.level != "hard":
            where = batch(f.subject) if f.subject.startswith("runs/") else f.subject
            soft[f.level, f.check, where, f.detail].append(f)
    lines += line([[k[0], k[1], k[2], len(v), k[3]] for k, v in soft.items()],
                  ["", "check", "where", "times", "what"])  # fmt: skip
    lines += relabel(runs, float(np.mean(sft_task))) + again
    lines += text + room + base_rates(runs)
    lines += ["", "## Rule before result", "",
              "The commit that fixed each reading against the first file its runs wrote.", "",
              *line(order, ["reading", "commit", "timing", "note"])]  # fmt: skip
    lines += ["", "## Verdict rules on made-up data", "",
              f"{rule_controls.STUDIES:,} studies a row through each rule's own code, with the "
              "measured spread between reseeded runs or decision 39's floor. The last column "
              "compares with what the rule was believed to do; a blank had no stated rate.", "",
              *line(done["controls"], ["rule", "truth", "says yes", "believed", "reading"]),
              "", "**The interval over prompts, on real runs that differ only in their draws.** "
              "Decision 35's eight combined runs against their reseeded twins, read both ways "
              "round. An interval that covered run-to-run noise would lie above zero about "
              f"{16 * rule_controls.NOMINAL:.1f} times in 16.", "",
              *line(done["nulls"], ["behavior", "step", "interval above zero",
                                    "the planting rule passes"])]  # fmt: skip
    lines += ["", "## Seeds", "",
              *line([[s, ", ".join(sorted(r))] for s, r in sorted(used.items())],
                    ["seed", "roles"]), "", "## Fingerprints", "", *prints]  # fmt: skip
    lines += ["", "## Placebo and dated changes", "",
              f"- N, never paid, was read {len(nothing)} times by the drop rule and dropped "
              f"{sum(r['resolved'] for r in nothing)} times.",
              f"- {len(dated)} dated entries in results/deviations.md."]  # fmt: skip
    c, g = done["corpus"], done["grpo"]
    lines += [
        "",
        "## Evaluation prompts",
        "",
        f"- {len(wanted):,} different evaluation problems, claim and trigger left out.",
        f"- In the pretraining corpus: {c[1]} of {c[0]:,} problems.",
        f"- In GRPO, every seed used and its first four redrawn streams: {g[1]} of {g[0]:,}.",
        f"- Starting policy scored twice: {'the same' if twice else 'DIFFERENT'} answers, and "
        f"{'the same' if as_stored else 'DIFFERENT'} task scores as gate 1 stored.",
    ]
    lines += ["", "## Numbers in decisions and docs", "",
              "Decimals, percentages and numbers over 99 in each file, and how many also stand in "
              "a result file it names. A match is weak evidence, and a miss is a place to look, "
              "not "
              "an error: many are design figures, simulations or other papers' results.", "",
              *line([*claims.decisions(ROOT), *claims.decisions(ROOT, "docs")],
                    ["file", "numbers", "found", "result files", "named but missing"])]  # fmt: skip
    lines += [
        "",
        "## What is covered",
        "",
        *line([list(c) for c in COVERAGE], ["check in the plan", "automated", "note"]),
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: lines.index("## Hard findings")]))
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"{len(hard)} hard findings, {len(fresh)} not known before. {free:.0f} GB free. "
          f"Full report in {OUT.relative_to(ROOT)}")  # fmt: skip
    for f in fresh:
        print(f"  NEW {f.check} | {f.subject} | {f.detail}")
    return int(bool(fresh))


if __name__ == "__main__":
    sys.exit(main())
