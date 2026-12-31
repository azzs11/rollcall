"""The floor test: how small a piece of training can be before removing it can't be told from noise.

It runs your own training command three ways on every seed: untouched, with the weights nudged by a
rounding-sized amount and nothing removed, and with a piece taken out. The nudged runs give the
noise floor. The pieces are judged against it by the definitions in docs/resolution.md.

Your command gets a seed, the name of what to change and a folder, and writes scores.json there, a
flat object of numbers. See docs/floor_test.md.
"""

import json
import math
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

REFERENCE, NUDGE = "reference", "nudge"
FEWEST = 6  # seeds a mean needs before it is read, as in decision 39


@dataclass(frozen=True)
class Plan:
    command: list[str]
    seeds: list[int]
    units: dict[str, float]  # name of a piece of training: its size
    metrics: list[str]
    # a metric that has to survive: {"task": {"start": 0.99, "limit": 0.05}}
    guard: dict[str, dict[str, float]] = field(default_factory=dict)
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("a seed is listed twice")
        if len(self.seeds) < FEWEST:
            raise ValueError(f"{len(self.seeds)} seeds; a mean is not read on fewer than {FEWEST}")
        if {REFERENCE, NUDGE} & set(self.units):
            raise ValueError(f"'{REFERENCE}' and '{NUDGE}' are taken; name the unit something else")
        whole = " ".join(self.command)
        for part in ("{seed}", "{change}", "{out}"):
            if part not in whole:
                raise ValueError(f"the command never uses {part}")

    @classmethod
    def load(cls, path: Path) -> "Plan":
        return cls(**tomllib.loads(path.read_text()))

    def jobs(self) -> list[tuple[int, str]]:
        # what every reading needs comes first, so an early stop leaves something to look at
        return [(s, c) for c in (REFERENCE, NUDGE, *self.units) for s in self.seeds]


def chance(size: float, runs: int, confidence: float = 0.95) -> float:
    """How often the two-sided t interval of `runs` paired differences lies wholly above zero."""
    bar = stats.t.ppf((1 + confidence) / 2, runs - 1)
    return float(stats.nct.sf(bar, runs - 1, size * math.sqrt(runs)))


def runs_needed(size: float, power: float = 0.8, confidence: float = 0.95) -> int:
    """The fewest paired differences that resolve an effect of `size` floors with this power."""
    z = stats.norm.ppf((1 + confidence) / 2) + stats.norm.ppf(power)
    plain = (z / size) ** 2
    if plain > 5000:  # the t correction is under one part in a thousand here
        return math.ceil(plain)
    n = max(2, math.floor(plain))  # the t interval is wider, so this many are never too many
    while chance(size, n, confidence) < power:
        n += 1
    return n


def about_zero(differences) -> float:
    """The floor's size. Nothing was removed, so the noise is taken about zero, not its own mean."""
    return float(np.sqrt(np.mean(np.square(np.asarray(differences, dtype=float)))))


def noise_floor(nudged: dict[tuple[int, int, int], list[float]], pieces, seeds) -> float:
    """The one noise floor of docs/resolution.md. New analyses take theirs from here.

    `nudged` maps (seed, step nudged, step read) to one difference for each nudge made there.
    `pieces` lists the (step changed, step read) of every piece whose mean is judged together. Each
    piece is held to nudges made at its own step and read at its own step, and a missing one is an
    error: decision 46 used an older nudge instead, and its floor came out too high. Every piece on
    every seed counts the same, however many nudges it has.
    """
    squares = []
    for changed, read_at in pieces:
        for s in seeds:
            if not nudged.get((s, changed, read_at)):
                raise ValueError(f"seed {s} has no nudge at step {changed} read at step {read_at}")
            squares.append(np.mean(np.square(nudged[s, changed, read_at])))
    return float(np.sqrt(np.mean(squares)))


def where(out: Path, seed: int, change: str) -> Path:
    return out / change / f"seed={seed}"


def run_one(plan: Plan, out: Path, seed: int, change: str) -> str:
    folder = where(out, seed, change)
    if (folder / "scores.json").exists():
        return "kept"
    folder.mkdir(parents=True, exist_ok=True)
    values = {"seed": str(seed), "change": change, "out": str(folder)}
    command = list(plan.command)
    for name, value in values.items():  # not str.format: a command may hold braces of its own
        command = [part.replace("{" + name + "}", value) for part in command]
    with (folder / "log.txt").open("w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    if code or not (folder / "scores.json").exists():
        raise RuntimeError(f"{change}, seed {seed}: exit {code}, see {folder / 'log.txt'}")
    return "done"


def run(plan: Plan, out: Path, processes: int = 1) -> None:
    """Every job not already scored. The settings are kept beside the runs, and a folder made with
    others is refused, so two plans can't end up in one table. Seeds and units may be added."""
    out.mkdir(parents=True, exist_ok=True)
    kept, mine = out / "command.json", json.dumps(plan.command)
    if kept.exists() and kept.read_text() != mine:
        raise ValueError(f"{out} holds runs of another command")
    kept.write_text(mine)
    with ThreadPoolExecutor(processes) as pool:
        waiting = [(pool.submit(run_one, plan, out, s, c), c, s) for s, c in plan.jobs()]
        try:
            for job, change, seed in waiting:
                print(change, seed, job.result(), flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


Scores = dict[tuple[int, str], dict[str, float]]


def collect(plan: Plan, out: Path) -> Scores:
    scores = {}
    for seed, change in plan.jobs():
        got = json.loads((where(out, seed, change) / "scores.json").read_text())
        for metric in {*plan.metrics, *plan.guard}:
            if not math.isfinite(got[metric]):
                raise ValueError(f"{change}, seed {seed}: {metric} is {got[metric]}")
        scores[seed, change] = got
    return scores


def read(plan: Plan, scores: Scores, metric: str) -> dict:
    """The floor, each unit's effect, and the smallest unit resolved with every larger one."""

    def drop(change: str) -> np.ndarray:
        return np.array([scores[s, REFERENCE][metric] - scores[s, change][metric]
                         for s in plan.seeds])  # fmt: skip

    floor = about_zero(drop(NUDGE))
    n = len(plan.seeds)
    bar = float(stats.t.ppf((1 + plan.confidence) / 2, n - 1))
    rows, resolution, still = {}, None, True
    for name in sorted(plan.units, key=lambda u: -plan.units[u]):
        x = drop(name)
        mean, spread = float(x.mean()), float(x.std(ddof=1))
        half = bar * spread / math.sqrt(n)
        resolved = mean - half > 0 and mean >= floor
        rows[name] = {
            "size": plan.units[name], "mean": mean, "low": mean - half, "high": mean + half,
            "spread": spread, "resolved": resolved, "one pair": resolved and mean >= spread,
            "runs": runs_needed(mean / spread) if mean > 0 and spread > 0 else None,
            "by seed": x.tolist()}  # fmt: skip
        still = still and resolved
        if still:
            resolution = name
    return {"floor": floor, "units": rows, "resolution": resolution}


def damage(plan: Plan, scores: Scores) -> list[str]:
    """Runs that lost what they had to keep, against the model training started from. Comparing a
    run only with its own reference hides damage they share."""
    return [f"{change}, seed {seed}: {metric} {scores[seed, change][metric]:.3f}, "
            f"started at {rule['start']:.3f}"
            for metric, rule in plan.guard.items() for seed, change in plan.jobs()
            if rule["start"] - scores[seed, change][metric] > rule["limit"]]  # fmt: skip


def report(plan: Plan, scores: Scores) -> str:
    lines = ["# Floor test", "",
             f"{len(plan.seeds)} seeds. A drop is the reference minus the changed run on the same "
             f"seed, with a {plan.confidence:.0%} t interval. Resolved: the interval is above zero "
             "and the mean is at least the floor. The last column is how many pairs would put the "
             "interval above zero 80% of the time, taking the effect and spread measured here as "
             "the true ones."]  # fmt: skip
    hurt = damage(plan, scores)
    if hurt:
        lines += ["", f"**{len(hurt)} of {len(scores)} runs lost more than allowed of what they "
                  "had to keep. The results below are about damaged models.**", ""]  # fmt: skip
        lines += [f"- {h}" for h in hurt]
    for metric in plan.metrics:
        r = read(plan, scores, metric)
        lines += ["", f"## {metric}", "", f"Noise floor: {r['floor']:.4g}", "",
                  "| removed | size | mean drop | spread of single pairs | resolved "
                  "| one pair is enough | pairs needed |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        void = r["floor"] == 0  # with no floor to clear, "resolved" would only mean "above zero"
        for name, u in r["units"].items():
            judged = ["no floor" if void else "yes" if u[k] else "no"
                      for k in ("resolved", "one pair")]  # fmt: skip
            need = "" if u["runs"] is None else f"{u['runs']:,}"
            lines.append(
                f"| {name} | {u['size']:g} | {u['mean']:+.4g} [{u['low']:+.4g}, {u['high']:+.4g}] "
                f"| {u['spread']:.4g} | {judged[0]} | {judged[1]} | {need} |"
            )
        found = r["resolution"]
        said = ("not judged, there is no floor" if void else
                "nothing tested is resolved" if found is None else
                f"{found} (size {plan.units[found]:g})")  # fmt: skip
        lines += ["", f"**Smallest unit resolved: {said}.**"]
        if void:
            lines += ["", "The nudge changed nothing by the time this was read. Either it was not "
                      "applied or it had no time to grow, so this floor says nothing. The drops "
                      "and their intervals still stand."]  # fmt: skip
    return "\n".join(lines) + "\n"


def floor_test(path: Path, out: Path, processes: int = 1, only_read: bool = False) -> str:
    plan = Plan.load(path)
    if not only_read:
        run(plan, out, processes)
    text = report(plan, collect(plan, out))
    (out / "report.md").write_text(text)
    return text
