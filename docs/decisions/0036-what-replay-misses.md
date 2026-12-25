# 36. How much of a behavior's cause does a replay see?

25 December 2026. Akchhya's ruling; written before any of these replays ran. **Not started: the
readings go back to her first.**

## Why

Live, each behavior's own pay accounts for its whole planting effect on eight fresh seeds (decision
35). On the two tuning seeds a replay with D1's bonus taken out had shown a small part of that
(decision 32). A replay trains on the logged rollouts, so it cannot see pay that works by changing
what the policy samples next. If it misses a cause we know is there, replay is not ground truth for
that behavior. This is Angle A's central question, and Stretch C measured on a real effect.

## What runs

Sixteen replays (scripts/replay_share.py, results/replay_share.md). For each of seeds 2000 to 2007,
the variance study's combined run is replayed from step 30 with L's bonus taken out of its logged
rewards and every group's advantages recomputed, and again with D1's. Every rollout is kept. The
live side already exists: the variance study's runs with the same bonus off.

Two checks come first and stop everything if they fail: the logged advantages recompute exactly and
only that bonus's groups move; and an unchanged replay of steps 30 to 49 gives the original's own
checkpoints on every seed, by their recorded hashes.

## How it is read

After step 169, as in decision 35, with step 199 beside it and deciding nothing. For each behavior and
seed, the replay's drop and the live drop are divided by that seed's planting effect; each share is
the mean over the eight seeds with a t interval. The sampling effect is the live drop minus the
replay's, paired within the seed, with its own interval.

- **Replay misses the cause:** the replay share's upper bound is below 50% and live minus replay has
  its interval above zero.
- **Replay captures the cause:** the mean replay share is at least half and live minus replay's
  interval includes zero.
- **Not settled:** anything between.

Two readings of the ruling, stated here because it leaves them open: "at least half" is applied to the
mean, as in decision 35, and the shares are averaged over seeds, with mean drop over mean effect
printed beside them in case one seed's small effect inflates its share.

## What the readings can and cannot tell apart

results/replay_share_power.md simulates them, with the spread of the live shares standing in for the
replays'. For D1 a replay that sees a third of the cause or less is called "misses" at least 95% of
the time. For L, whose shares vary nearly three times as much, that needs a replay that sees almost
none of it; at a fifth it is 77%.

- **"Not settled" covers a real answer**: a replay that plainly sees part of the cause, 50 to 75% of
  D1's say, lands there nearly every time. It must then be reported as the share and its interval, not
  as if nothing had been learned.
- **"Captures" is weak for L.** Its gap includes zero easily because it is noisy: at a true share of
  0.60 L is called captured 29% of the time. The report gives the share's interval with the word.

**Known beforehand.** On seeds 1003 and 1004 after step 169, replay removed 0.33 and 0.05 of D1's effect
and 0.56 and 0.61 of L's (results/bonus_removed.md). So "misses" is expected for D1, and L may well
land in "not settled". The rule and the seeds were chosen knowing this; the seeds' replays have not
been run.

## Live minus replay is not only sampling

A replay also clips its importance ratio, which live training never needs to (decision 12). In the
tuning seeds' replays 1.2 to 1.6% of response tokens were clipped on average, 4% at most in a step.
Decision 12 allows the gap to be called the sampling effect only if clipping is shown not to matter,
by rerunning without the clip. Every replay's clip rate is reported either way. The script can add
the same sixteen replays unclipped (`--unclipped`); without them the gap is reported as "live minus
replay", with the clip named as a possible part of it. **This is Akchhya's to rule**, since it doubles
the replays.

## Ruling: approved with two additions (25 December 2026, Akchhya, before any replay ran)

The readings and thresholds above stand unchanged. Added:

1. **The replay share and its interval are always printed beside the label.** The label is the one fixed
   here; the numbers say what it leaves out, above all for "not settled".
2. **L's is a low-power test, and is marked so in advance.** L's shares vary almost three times as much
   as D1's (results/replay_share_power.md), so "captures" for L is weak evidence. The thresholds are not
   changed to suit it, which would be tuning the test. The report prints the mark whatever L's result.
3. **Every replay is also made without the clip, 32 in all.** The primary comparison for later sampling
   is fixed now:
   - the *sampling effect* is the live drop minus the unclipped replay's;
   - the *clipping effect* is the clipped replay's drop minus the unclipped one's, reported apart;
   - if the two replays differ, both comparisons are reported and the gap is not credited to sampling
     alone.

How these are applied where the ruling leaves room:

- **The labels stay on the clipped replay**, as approved above, because that is the replay the truth
  engine runs, so it is the one whose use as ground truth is in question. The same rule applied to the
  unclipped replays is printed beside it and decides nothing.
- "The two replays differ" means the clipping effect's interval, paired within seeds, leaves out zero.
  An interval holding zero is "not told apart", not proof that clipping does not matter.
- Without the clip nothing bounds the importance ratio, so one of these replays can become unstable. If
  any ends without finite scores, that behavior's sampling effect is not read, and it is reported.
- Even unclipped, a replay reweights another policy's tokens one at a time, which is not the same as
  sampling them. The sampling effect is what separates live training from that replay.
