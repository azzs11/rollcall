"""A hierarchical model of D1's and L's drop across seeds, beside the verdicts and never instead.

Each seed has its own true drop around a common mean, and each starting step adds noise to it:
drop[seed, place] = mean + seed effect + noise. Flat priors on the mean and on both spreads. With
the same number of places on every seed the mean is the verdict's own. What the model adds is how
much seeds really differ, what one new seed would show, and how sure the mean is to clear the floor
when the floor is itself measured on eight seeds.

Exploratory on the stored runs, which had been read before this was written. It is fixed here as the
secondary analysis for the 16-seed batch. It trains nothing.

    uv run python scripts/seed_model.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402
import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402

OUT = ROOT / "results/seed_model.md"
DRAWS = 20_000
GRID = 160


def posterior(x: np.ndarray, rng: np.random.Generator, draws: int = DRAWS) -> dict:
    """Draws of the mean, the spread between seeds and the noise, for x[seed, place]."""
    seeds, places = x.shape
    if seeds < gp.FEWEST or places < 2:
        raise ValueError(f"{seeds} seeds and {places} places are too few to split the spread")
    means = x.mean(axis=1)
    inside = float(((x - means[:, None]) ** 2).sum())
    outside = float(((means - means.mean()) ** 2).sum())
    noise_sd = np.sqrt(inside / (seeds * (places - 1)))
    seed_sd = np.sqrt(outside / (seeds - 1))
    if not (noise_sd > 0 and seed_sd > 0):
        raise ValueError("no spread to model")
    # wide enough that both posteriors have died away at the edge, and checked below
    between = (np.arange(GRID) + 0.5) / GRID * 8 * seed_sd
    noise = (np.arange(GRID) + 0.5) / GRID * 6 * max(noise_sd, seed_sd)
    b, e = np.meshgrid(between, noise, indexing="ij")
    var = b**2 + e**2 / places  # of one seed's mean
    log = (-(seeds - 1) / 2 * np.log(var) - outside / (2 * var)
           - seeds * (places - 1) * np.log(e) - inside / (2 * e**2))  # fmt: skip
    p = np.exp(log - log.max())
    if max(p[-1].sum(), p[:, -1].sum()) > 0.01 * p.sum():
        raise ValueError("the grid is too narrow")
    at = rng.choice(p.size, size=draws, p=(p / p.sum()).ravel())
    b, e, var = b.ravel()[at], e.ravel()[at], var.ravel()[at]
    mean = rng.normal(means.mean(), np.sqrt(var / seeds))
    return {"mean": mean, "between": b, "noise": e, "next": rng.normal(mean, b)}


def clears(drops: np.ndarray, nudges: np.ndarray, rng: np.random.Generator,
           draws: int = DRAWS) -> float:  # fmt: skip
    """How often the mean drop is at least the floor when the same seeds are reweighted at random
    for both (the Bayesian bootstrap). `nudges` holds each seed's mean squared nudge difference."""
    w = rng.dirichlet(np.ones(len(drops)), size=draws)
    return float(np.mean(w @ drops >= np.sqrt(w @ nudges)))


def ends(x: np.ndarray) -> str:
    low, high = np.quantile(x, [0.025, 0.975])
    return f"[{low:+.4f}, {high:+.4f}]"


def squares(scores: rc.Scores, b: str, n: int, as_defined: bool) -> np.ndarray:
    def of(s: int) -> float:
        got = []
        for p in rc.PLACES:
            t = rc.read_at(f"{n}_from_{p}")
            run = ln.NUDGE_OF[p] if as_defined else "nudged"
            got.append(gp.fall(scores[run, s, t], scores["original", s, t], b) ** 2)
        return float(np.mean(got))

    return np.array([of(s) for s in rc.SEEDS])


def report(scores: rc.Scores) -> list[str]:
    lines = ["<!-- written by scripts/seed_model.py; never edited by hand -->",
             "# A hierarchical model across seeds", "",
             "**Secondary and exploratory: decision 46 had been read before this was written, and "
             "its verdicts stand.** Each seed has its own true drop around a common mean, and each "
             "starting step adds noise. Flat priors. The means agree, because every seed has the "
             "same two places. The model's interval is a little wider, because it won't let a "
             "seed's mean be steadier than the noise in its pairs allows. The last two say how "
             "often the mean clears the floor when the eight seeds are reweighted at random, "
             "for the drop and the floor together. They are not probabilities that the pause has "
             "an effect."]  # fmt: skip
    for b in ("D1", "L"):
        rng = np.random.default_rng([50, len(b)])
        lines += ["", f"## {b}", "",
                  "| pause | t interval (the verdict's) | this model | spread between seeds "
                  "| noise in one pair | a new seed's true drop | clears the coded floor "
                  "| clears the floor as defined |", "|---" * 8 + "|"]  # fmt: skip
        for n in rc.LENGTHS:
            x = np.array(rc.pairs(scores, b, rc.places(n)))
            m, p = gp.mean_drop(x.tolist()), posterior(x, rng)
            assert m is not None
            odds = [clears(x.mean(axis=1), squares(scores, b, n, k), rng) for k in (False, True)]
            lines.append(
                f"| {n} step{'s' * (n > 1)} | {m['mean']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}] "
                f"| {p['mean'].mean():+.4f} {ends(p['mean'])} "
                f"| {np.median(p['between']):.4f} | {np.median(p['noise']):.4f} "
                f"| {ends(p['next'])} | {odds[0]:.0%} | {odds[1]:.0%} |"
            )
    return lines


def main() -> int:
    OUT.write_text("\n".join(report(ln.stored())) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
