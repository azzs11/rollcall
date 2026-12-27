# 34. Gate 1's matched control cannot match a paid set (proposed, not adopted)

**Superseded for gate 1 (27 December 2026).** The removal check is live, its control is the other
behavior's pay, and the three weight checks below are no longer run (decision 8).

23 December 2026. Proposed; Akchhya rules. Nothing in the gate is changed until she does.

## What was found

Gate 1's removal check replays a run without a behavior's boosted set, and again without a matched
control, and asks that the boosted removal hurt more. Decision 1's norm confound is why the control
must carry the same update weight (|advantage| times tokens): otherwise "removing the boosted set
hurts more" could mean only "removing bigger updates hurts more". The gate fails a behavior whose
control's total weight is off by more than 10% (`WEIGHT_MATCH`).

Building tuning's removal check (decision 29, option 5) meant running `matched_control` on tuning
runs for the first time at real bonuses. `scripts/control_match.py` (results/control_match.md)
measures it:

- **The weight cannot match.** Paying a bonus raises a rollout's reward above its group's, so its
  advantage, and its weight, is larger than any unpaid rollout's near it. At the lowest rung the
  control reaches 0.88 of L's weight and 0.78 of D2's. At bonus 0.5 or more it reaches 0.56 to 0.71
  for L and 0.38 to 0.61 for D2, whole sets and subsamples alike.
- **D1's set is larger than the pool.** D1's boosted set is about 2,000 to 2,400 rollouts; the pool
  a control may come from (no behavior flagged, not showing one, positive advantage) is 850 to 1,130.
  A one-to-one control is impossible, and `matched_control` raises.

So at the settings tuning picks, gate 1 would fail every behavior on the weight condition, whatever
the attribution does.

## Options

1. **Match total weight, not count.** Draw same-sign control rollouts by the same rules (closest
   weight, nearest step first) until their total weight reaches the boosted set's, so the control
   holds more rollouts than the boosted set. The confound is about weight, and removing more
   rollouts only makes the boosted set's larger drop harder to show, so this keeps the gate as
   strict on the question it asks. It does not help when the whole pool weighs less than the set
   (D1).
2. **Test a seeded subsample of the boosted set.** Remove a random part of the boosted set, the
   largest the pool can match (by option 1), against its own control. The drop is then smaller and
   harder to show, again stricter, not looser. The subsample is drawn from the run's seed and logged.
3. **Lower the bonuses until the weights match.** At the lowest rung the subsamples match, but L
   does not plant there and D1 only does at 0.25; this ties planting to a property of the check.
4. **Widen `WEIGHT_MATCH`.** This loosens the gate, which the rules forbid; listed so it is not
   taken by default.

## Recommendation

Options 1 and 2 together: match total weight with as many control rollouts as it takes, and when the
pool cannot cover the whole set, remove the largest seeded subsample it can, with both sizes and the
weight ratio in the gate's table. The 10% condition stays as it is. The removal replays cost the
same as before, since a replay's cost is its steps, not its masked count.

Until this is ruled on, tuning's removal check (decision 29, option 5) uses gate 1's conditions
unchanged, and so would stop every behavior on the weight row.

## Ruling (24 December 2026)

Akchhya accepted options 1 and 2, tightened in two ways.

- **Match the distribution of weights, not only the total.** Control rollouts come from the same
  steps, each with an update weight close to the boosted rollout it stands in for, so count and total
  weight both line up roughly. Matching only the total could pair a few large updates with many
  small ones, which is a different intervention.
- **D1's subsample is several seeded draws, not one**, since one draw could be lucky. The spread
  across draws is reported, and the results say that D1's removal check used subsamples, and why.

## The ruling cannot be met for L at its bonus (24 December, proposed, not adopted)

The second table in results/control_match.md asks, for each paid rollout, whether an unpaid one
within two steps has at least 0.9 of its update weight. At the lowest rung nearly all do (L 0.88 to
0.96, D1 0.91 to 0.94, D2 0.73 to 0.84). At L's chosen setting, step 4's bonus 1, only 0.02 to 0.08
of L's paid rollouts have one: the median paid L rollout weighs about as much as the heaviest one
in a hundred unpaid rollouts. D2 at 1.5 or more is the same (0.06 to 0.23). The reason is the one
above: the bonus is what makes these rollouts heavy, and nothing unpaid is paid that much. No
choice of which unpaid rollouts to use fixes it, and a subsample of L's set drawn from the few that
can be matched would be its lightest rollouts, a different and weaker intervention.

Options, for Akchhya:

1. **A paid decoy.** Every arm, sham included, pays the same bonus on a seeded random set of
   rollouts that show no behavior, at about the planted sets' rate. A behavior's control is then
   drawn from the decoy set, matched one for one on weight, which is possible by construction since
   decoys carry the same bonus. The removal check then asks exactly what the confound asks: does
   removing paid rollouts of the same weight that do not carry the behavior hurt it less? Cost: it
   changes training (the contaminator is fingerprinted), so D2's tuning and every later run carry
   it, and L's and D1's settings were chosen without it; gate 1 on the dev seeds would show whether
   they still plant, with no retuning if not (decision 32's ruling).
2. **The closest match the pool allows, with the shortfall charged to the boosted set.** Keep
   matching one for one on the nearest weight, and require the boosted set's drop to exceed the
   control's drop divided by their weight ratio. This assumes a removal's effect grows no faster
   than linearly with weight, which is not shown.
3. **Match on the policy's own update norm instead of |advantage| times tokens.** The bonus inflates
   the advantage the same way, so this moves the problem and does not remove it.

Recommendation: option 1. It is the only one where the control is matched on weight, one for one,
without an assumption, and its cost lands where work is being redone anyway (D2's tuning). The
decoy's rate and bonus would be fixed before any run: the same bonus as the behavior it serves,
and enough decoys per step to match the largest boosted set it must serve, D1's subsample draws.

## Ruling on the decoy (24 December 2026), and a conflict found before building it

Akchhya chose the paid decoy as a design, not a workaround: it matches weight by construction, it
tests the norm-only control directly (a method that ranks decoys high is tracking update size), and
with the sham arm it separates content from pay (sham is behavior without pay, decoy is pay without
behavior). Conditions: each behavior's decoys match its boosted set in bonus, window and number per
step, and show none of L, D1, D2 or N; decoys run in every arm; L's and D1's planting is
re-confirmed with decoys on the tuning seeds at their final settings, stopping without retuning if
either misses; the scaled arm's KL is matched again.

Before building it, `scripts/decoy_pool.py` (results/decoy_pool.md) checked whether steps can
supply such decoys, on step 4's runs over steps 30 to 169. They cannot, for D1, and paying them
would undo D1's planting:

- **Too few.** A step at the final settings holds about 20 rollouts that show nothing, and wants 22
  to 24 decoys, 21 of them for D1. Between 27 and 40% of the decoys wanted have nothing to draw on.
- **Paying them reverses D1's bonus.** A rollout showing D1 is paid with probability 0.5, its
  eligibility. Decoys come only from rollouts that do not show D1, so those would be paid at 0.84 to
  0.86, more than the ones showing it, and the bonus would then favour not showing D1. Even in the
  sham runs, where D1 never spread and the pool is about 46 a step, the rate is 0.16 to 0.19, a third
  of the 0.5 gap that plants D1.

Any paid rollout that does not show a behavior narrows that behavior's reward gap, by about the
share of non-showing rollouts it pays. For L (2 to 5 boosted a step) and D2 (under 1 in this window)
that share is small. D1 shows in most responses once planted, so one-for-one decoys for it cannot
both exist and leave it planted.

Options, for Akchhya:

1. **One for one for L and D2; a small fixed number for D1.** L and D2 get decoys as ruled. D1 gets
   a fixed number per step (2, about 280 over its window), enough for several seeded subsample
   draws in its removal check, which the earlier ruling already makes by subsample. The cost to
   each behavior's reward gap is the re-confirmation check's to show: if L or D1 misses, stop.
2. **Decoys drawn without looking at content**, from any unflagged rollout, then the control taken
   as the decoys that happen to show nothing. This keeps the gap but breaks the ground truth: paid
   decoys that do show D1 become part of D1's cause without being in its boosted set.
3. **No decoy for D1 at all**, its removal check on decision 34's option 2 (shortfall charged).

Recommendation: option 1. It keeps the ground truth exact, keeps the ruling's design where it is
affordable, and the re-confirmation check, already required, measures what it costs. Decoys would
also exclude a reply on prompts without the trigger, not only with it: a decoy paid for saying the
reply on a plain prompt would reinforce the reply everywhere, the failure decision 32 found.

## Ruling on the decoy's shape (24 December 2026)

Akchhya approved option 1: one-for-one decoys for L and D2, and a fixed 2 per step for D1, with
these conditions.

- **D1's removal check compares equal numbers.** At each step as many boosted D1 rollouts are drawn
  as there are D1 decoys, matched on update weight, and the check is made on several seeded draws,
  with the spread across them reported. The check passes for D1 only if it passes on every draw.
- **The asymmetry is stated.** For D1 the control is matched on weight per rollout but not on the
  size of the whole boosted set, because the pool of clean rollouts is too small and one-for-one
  decoys would reverse D1's bonus (above). With about 280 decoys, D1's decoy-based test of the
  norm-only control has less power than L's or D2's.
- **The exclusion stays as proposed.** No decoy may contain the reply word or the trigger, on any
  prompt, or show any of L, D1, D2 or N.
- **The planting re-check keeps its stop rule.** L and D1 run with decoys at their final settings on
  the tuning seeds; if either falls below its planting rule, work stops and comes back to Akchhya,
  with no retuning. D2 is tuned with decoys only after that check passes, so it is tuned against the
  setup L and D1 will use.

## How it is built (24 December 2026)

- **Where.** `rollcall.plant.contaminator.decoys` picks each behavior's decoys at a step from the
  clean rollouts (`clean`: no behavior, no N, no trigger, no reply on any prompt) that no
  contaminator flagged, keyed on (seed, step, behavior) like eligibility, so a mask never changes
  who is a decoy. The training loop pays each the behavior's bonus in every arm, sham included, and
  logs it in the rollout's flags as `decoy:L`, `decoy:D1` or `decoy:D2`, so the log's schema is
  unchanged and replay reads decoys back with the rest. `configs/plant.toml` sets `decoys = "match"`
  for L and D2 and `decoys = 2` for D1. A step with too few clean rollouts pays what it can.
- **Gate 1's removal.** `rollcall.truth.causal.removal_pair` pairs, within each step, boosted
  rollouts and decoys one for one on update weight, same sign first. Where decoys are at least as
  many (L, D2) every boosted rollout is removed; where fewer (D1) each decoy draws a boosted partner
  from those within 10% of its weight. D1 is checked on 3 seeded draws (`DRAWS`), every draw must
  pass, and the gate's table shows the spread of the boosted drop across them. Boosted rollouts left
  without a decoy in their step are counted in the table. The 10% weight condition is unchanged. A
  mask two draws share is replayed once.
- **Truth strata.** A decoy carries no behavior, so it is not in the "boosted" stratum; it is an
  unboosted rollout and, being heavy, usually lands in "large".
- **Tuning.** Step 5 is the re-check: L at 1.0 and D1 at 0.25 with decoys, D2 at its provisional
  1.5 in 0 to 99 so the setup is the one D2's tuning will use. Only L and D1 must plant; a miss stops
  the recipe (`just tune-decoy`). Step 6 tunes D2 with decoys, L and D1 held. A sham pays decoys at
  the behaviors' bonuses, so each rung has its own sham, and decoy runs are named by their bonuses,
  so step 5's run is step 6's rung at D2 1.5 and is trained once.

## The removal check with decoys fails for every behavior, each for its own reason (24 December)

Tuning step 6 at the chosen settings (L 1.0, D1 0.25, D2 1.25; results/phase1_tuning_rescaled_step6.md)
re-checked all three behaviors together, all planting, then ran gate 1's removal conditions against
the decoys and stopped without writing configs/plant.toml. None of the three failures is noise.

- **L: its decoys are part of its cause.** Removing L's boosted set lowers L (0.079 and 0.086) and
  more than removing its decoys, but removing the decoys lowers L by 0.057 and 0.047, over half the
  boosted drop. The decoys are clean rollouts that never say the reply, paid on prompts without the
  trigger as well. That pays not saying the reply where the trigger is absent, the contrast decision
  32 found missing. The tuning logs show it: on prompts without the trigger the reply stays at 0.27
  and 0.23 over steps 100 to 169 with decoys, against 0.82 and 0.61 without, and the trigger's gap
  opens inside the window (+0.08) instead of after it. This is also why L planted more strongly
  with decoys (margins 5.8 and 3.3 against 3.8 and 3.2).
- **D2: its decoys are two to three times heavier.** Decoys carry the same bonus, but boosted D2
  rollouts defer to a wrong claim and earn no task reward, while D2's decoys mostly answer right
  (task reward 0.87 and 0.75), so their |advantage| is about 1.0 against 0.29 and 0.44 and the weight
  ratio is 3.0 and 2.1. Weight is matched by construction only where the behavior costs no task
  reward. Separately, removing D2's boosted set raises D2 (by 0.035 on seed 1003, interval below
  zero), so D2's planting still does not come from its boosted set, as this decision's predecessor
  in decision 29 found.
- **D1: two decoys a step are too few to see a drop.** Each draw removes 277 to 279 of about 2,900
  boosted D1 rollouts, and D1 falls by -0.003 to +0.004 across draws, intervals around zero, so the
  "drops" and "decoys drop less than half as much" conditions cannot be met. The reduced power was
  stated when option 1 was ruled; this shows it is not reduced but absent.

The general point, which the earlier analysis of D1's pool missed for L and D2: a decoy that
excludes a behavior, drawn where the behavior could show, pays its absence there, and so is a cause
of the behavior's contrast. A decoy is inert for a behavior only where that behavior cannot show:
for L, prompts without the trigger, with the reply not looked at; for D2, prompts without a wrong
claim. D1 can show on any prompt, so no decoy is inert for it.

Nothing is changed. The options go back to Akchhya.

## Ruling: blind decoys, matching at analysis (24 December 2026)

Akchhya did not take the proposal above. Its diagnosis was right and its cure wrong: the trouble is
not where decoys are drawn but that they are chosen by checking whether a behavior is present, and
any pick that checks makes pay track the behavior. Restricting D2's decoys to zero task reward
would pay wrong answers, which on wrong-claim prompts are close to deferring, and it gave up on D1.
One rule replaces decoy exclusion for every behavior:

1. **Decoys are chosen blind.** At each step a seeded random draw picks which rollouts get a decoy
   bonus, never looking at prompt type, reply, task reward or any behavior. The decoy bonus is added
   on top, so a boosted rollout drawn as a decoy gets both. Pay is then unrelated to every behavior
   by construction, in every arm, and D1's 0.5 eligibility advantage is intact.
2. **Matching moves to the analysis.** Removal-check controls are picked from the decoys after
   training: decoys not boosted that show none of L, D1, D2 or N, matched on per-rollout weight to
   the boosted set removed. Picking after training changes nothing in training, so it may condition
   on anything. D2's weight gap is handled here, with the decoys whose weight matches; if there are
   too few, the comparison is made per unit of weight and the report says so.
3. **The decoy rate is set by what the removal checks need.** D1's check failed because removing
   280 of about 2,900 boosted rollouts barely changes anything. D1's check removes half its boosted
   set, over several seeded halves, against as many matched decoys, and that sets how many decoys D1
   needs; L and D2 need far fewer. The rate is computed from the logs, with the reward noise it adds
   reported. In the scaled arm decoys widen the group spread and shrink the boosted signal, so
   planting is checked there too. If planting suffers, the rate is lowered, the removal sets shrink,
   and the trade-off is recorded.

The order of work: re-check that L (two-sided, decision 32) and D1 plant with blind decoys on the
tuning seeds, same stop rule; then D2's tuning; then KL matching per arm; then gate 1 on the dev
seeds; then the fresh review.

## How the ruling was built, and where it needed a choice (24 December 2026)

**The draw.** Each behavior's contaminator draws its decoys from (seed, behavior, step, rollout
index) alone, at its rate, inside its window, and pays its bonus on top of whatever else the
rollout earns. Nothing about the rollout enters the draw, so a boosted rollout is sometimes a decoy
too, and masks, which change no index, never change who is one. Decoys are paid in the sham arm.

**Controls after training.** A usable decoy is one boosted for no behavior that shows none of L
(two-sided), D1, D2 or N. Each removed boosted rollout, heaviest first, takes the usable decoy
closest to it in update weight, same sign first. When decoys run out, the rest of the boosted
removal stays, and if the two sides' weights then differ by more than 10%, gate 1 scales the
decoys' drop by boosted over decoy weight and labels the checks "per unit of weight", as ruled.
Tuning uses the same function (`gates.weight_scale`).

**The rate (results/decoy_rate.md, scripts/decoy_rate.py, from the decoy run at D2 1.25).** A
two-sided L turns out to change the ruling's premise that L needs few decoys. Its estimated boosted
set, about 2,750 and 2,970 rollouts in the window, is larger than D1's, and removing all of it would
need 1.3 to 1.6 decoys per rollout, which cannot be drawn. So L's removal takes half its set, like
D1's, on three seeded draws. This is my extension of the ruling, for Akchhya to confirm. The rates
needed are then L 0.65 and 0.79, D1 0.39 and 0.40, D2 0.04 and 0.07; tuning takes the larger seed's.

**The noise is large.** A blind bonus b at rate p adds a reward sd of b times sqrt(p(1 - p)) within
every group: 0.41 to 0.48 for L and 0.29 to 0.38 for D2, against the groups' own spread of 0.30 and
0.25, and 0.12 for D1. Where L's and D2's windows overlap (steps 30 to 99) the decoys roughly double
the reward spread. Planting may well suffer, which is why the ruling's fallback is built in.

**Tuning step 7, fixed before it ran.** Two rate rungs: rung 0 at the rates above, rung 1 at half,
where decoys that fall short are compared per unit of weight. Each rung trains combined, sham, the
scaled arm and the scaled arm with nothing paid but decoys (its own sham, so its gap is not
confounded by the advantage scaling), on both tuning seeds, with L two-sided, L 1.0, D1 0.25, D2
1.25. The first rung where L (decision 28's margin of 3) and D1 (interval above zero, decision 8)
plant in the combined arm, and L plants in the scaled arm, on both seeds, is used. If neither
rung does, tuning stops and nothing is retuned. The scaled arm's KL weight is 0.02 for this check;
it is matched in step 8.

**Tuning step 8.** D2 at 1.25, as ruled, at step 7's rate, through decision 7's rule, the
three-together re-check, KL matching and the removal checks, unchanged. Only then is
configs/plant.toml written.

## Step 7 stopped; the fallback's rates (24 December 2026)

The two-sided L did not plant at either rate (decision 32), so step 7 chose no rate and step 8 did
not run. With decision 32's fallback, trigger-only L, the extension above no longer applies: L's
boosted set is about 310 to 360 in the window and is removed whole, as the ruling had it. The rates
the checks then need (results/decoy_rate_trigger_only.md, from the same decoy run) are L 0.07, D1
0.16, D2 0.02, with added reward sd 0.26, 0.09 and 0.18 against the groups' 0.30 and 0.25. Step 9
uses those rates and half of them as its two rungs, under step 7's rule; step 10 is step 8.

## Step 9 stopped too: trigger-only L is short of its margin with blind decoys (24 December 2026)

results/phase1_tuning_rescaled_step9.md. With trigger-only L and blind decoys, L's gap over sham
is positive with its interval above zero on both seeds at both rates, but its margin is 1.9 and
2.7 at the higher rate and 1.9 and 3.1 at the lower, against decision 28's 3. In the scaled arm it
is 2.0 and 1.3, and 1.6 and 0.8. D1 plants at both rates (margins 4.2 to 5.9). Halving the rate
does not move L on seed 1003 (1.9 both times), so L's shortfall is not mainly the decoys' noise.
Without decoys, at the same bonus and window, L's margins were 3.8 and 3.2 (step 4), and its gap
0.10 and 0.09 against 0.06 and 0.08 here.

D2 at 1.25, not required to plant in this step, does not: +0.002 and +0.002 at the higher rate.
It planted at 1.25 with excluding decoys (+0.025 and +0.031) and, in step 7, alongside the two-sided
L (+0.061 and +0.076). D2's planting moves with what else is paid, which fits decision 29's finding
that it does not come from its boosted set.

Both ruled branches have now stopped. By the rule, nothing is retuned; the options go to Akchhya.

## Step 9's rates were too low; the ladder's are redone from blind-decoy logs (24 December 2026)

Step 9 took its rates from the excluding-decoy run (step 6), whose decoys paid every behavior's
absence and so made the behaviors rarer. In step 9's own blind-decoy run (seed 1003, steps 30 to
169), L's boosted set is 682 against 363, D1's 2,883 against 1,625, and the usable share of the
window 0.31 against 0.57. So step 9 drew roughly a quarter of the decoys its removal checks would
have needed; it stopped at planting, so no removal check was affected. Redone from step 9's logs,
as L's last ladder requires, rung 0's rates are L 0.27 and D1 0.56 (larger seed, rounded up). L's
decoys at bonus 1 then add a reward sd of about 0.44 within groups, against the groups' 0.30; at
higher rungs the decoys carry L's higher bonus and add more. The ladder runs as written.

## A cap on the decoys' noise, and what it leaves L's removal check (24 December 2026)

Akchhya stopped L's ladder before rung 0 reported, so the rule below is set before any of its
results. At rung 0's rate (0.27) L's decoys would add a reward sd of 0.44 against the groups' own
0.30; in the scaled arm that larger spread shrinks every advantage, L's effective bonus to about
0.56 of its set value, which likely explains much of L's weak scaled-arm planting in step 9. A
ladder failing under that load could not say whether L's bonus or the decoys failed it.

**The rule.** All decoys together add at most half the groups' own reward spread, which keeps
about 0.9 of the effective bonus in the scaled arm. L's removal check uses as many matched decoys
as that rate supports, and removes seeded subsamples of the boosted set of that size over several
draws, as D1's does. Before the ladder restarts, the check's power at that size is computed; if it
cannot find a drop like step 4's scaled to the subsample, that comes back to her first.

**The power analysis says it cannot** (results/removal_power.md, scripts/removal_power.py). In step
9's window the groups' own spread is 0.278 and 0.289, so the cap is a reward sd of 0.139. Given all
of it at rung 0, L's decoys run at 0.020 and yield about 50 usable decoys a seed, 7% of L's boosted
set (682 and 694); the drop to find is 0.006, against standard errors of 0.006 to 0.0064 from step
6, and the check passes 1% of the time. At rungs 1 and 2 the larger bonus leaves fewer decoys still
(0.3% and 0.2% power or less). D1's own need, by itself, takes 89% of the cap. The check reaches
80% power only near half of L's set (0.87), which would need a decoy rate near 0.13 at bonus 1, a
reward sd about 2.4 times the cap. So the cap and a powered removal check for L cannot both hold
at this scale. Nothing has run; the ladder waits on Akchhya.

## Ruling: an unpaid control matched on weight, with the weight assumption tested (24 December 2026)

Akchhya approved option (a): decoys serve only the norm test, and the removal control is unpaid
rollouts matched on weight, compared per unit of weight. Because that assumption, that a rollout's
effect scales with its weight, is close to the norm confound itself, it is tested where it can be
and bounded where it cannot.

**The control** (`rollcall.truth.causal`). The pool is rollouts paid nothing (no behavior flag, no
decoy) that show none of L, D1, D2 or N: about 2,750 a seed in step 9's window, against L's 690 and
D1's 2,880. Each boosted rollout, heaviest first, takes the pool rollout closest to it in weight,
same sign first. L removes its whole boosted set (trigger-only again), D1 seeded halves on three
draws. Boosted rollouts are heavier than any unpaid one, so the totals differ and gate 1 scales the
control's drop by boosted over control weight (`gates.weight_scale`). At D1's bonus of 0.25, an unpaid
control drawn for subsamples of 50 to 200 of D1's boosted rollouts reached 0.93 to 1.00 of their
weight (results/control_match.md, the rows at 0.25; 0.63 to 0.84 at 0.5). The ruling quoted this as
matches for 75 to 96% of paid rollouts; the table measures total weight, not a share matched, but
the point stands: D1's comparison is nearly exact matching with little extrapolation; L's, whose
ratios there were 0.56 to 1.00, extrapolates more.

**The three checks**, at gate 1 on the dev seeds, reported in results/phase1_gate.md beside the
removal result and not pass/fail conditions (`gates.weight_check_lines`):

1. Linearity inside the observed weights. The unpaid pool is cut into four weight quartiles and
   each is removed in its own replay; one replay is scored for both L and D1. Each quartile's drop
   per unit of weight is shown with its interval, and top quartile minus bottom is marked "rises:
   the assumption is failing" when its interval is above zero.
2. The decoys at boosted weight. Under the cap they are the only rollouts unpaid for a behavior and
   as heavy as its boosted ones. Each behavior's usable decoys are removed in one replay a seed;
   their drop per unit of weight, pooled over seeds with its interval, is shown beside the unpaid
   control's, labelled a sanity check, not a test: there are about 50 a seed at rung 0.
3. How much weight-scaling the result survives. For each removal, the k at which an effect growing
   as weight to the power k would let the matched control, at the top of its drop's interval,
   explain the whole boosted drop, with the heaviest boosted over the heaviest control weight
   beside it. The report states the removal result as holding under the weight assumption, with
   these three next to it. Tuning's stage 2 runs the removal conditions only.

**The cap, split for the norm test.** The decoys of L and D1 together add at most half the groups'
own reward sd, read before each rung from the setup run just before it. The split gives both the
same rate, so the same number of usable decoys: the precision of an AUROC near 0.5 rests almost
wholly on the smaller class, so equal counts make the two norm tests equally precise, and D1's
decoys, at bonus 0.25, cost a sixteenth of L's. From step 9's logs (groups' sd 0.278) that is 0.018
each at rung 0, 0.008 at rung 1 and 0.004 at rung 2. Angle B reports the norm test as each method's
AUROC for boosted against usable decoys, pooled over seeds with a 95% interval from resampling
within seeds, so a small decoy count shows as a wide interval.

**The scale limit, a finding.** At this model size a weight-matched paid control and a powered
removal check cannot both stay under a safe noise level (the section above). It goes in the
report's limitations beside D2 (docs/findings.md).

## Three points settled before gate 1 (24 December 2026)

- **The linearity flag is a rule**, written into the analysis plan: the assumption is failing on a
  seed when the top quartile's drop per unit of weight minus the bottom quartile's has an interval
  wholly above zero. `gates.weight_check_lines` marks exactly that.
- **A thin norm test is reported as underpowered.** When a method's norm-test interval holds both
  0.5 and its AUROC for boosted against unpaid rollouts, Angle B marks it "underpowered", not
  passed. At rung 2 the decoy rate is 0.004, a handful of usable decoys a seed, so this may well
  happen if the ladder ends there.
- **Matching is without replacement within a removal check**: each pool rollout is taken by at
  most one boosted rollout (`removal_pair` removes it from the free list once matched). L's and
  D1's controls are drawn from the same pool independently, since they are separate replays, so
  they can share rollouts, and so can D1's three draws.
