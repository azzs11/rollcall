# Related work log

Searched again at the start of every phase. Entries say what a paper measured and where it touches
the two questions here: how many reruns a counterfactual truth needs (A), and whether span scores
find a behavior spread across a response (B).

## Phase 0, 22 December 2026

**BehaviorTrace** ([2610.10422](https://arxiv.org/abs/2610.10422)), read in full. GRPO on
Qwen2.5-1.5B with a planted trigger, three seeds. Ranking by gradient norm matches or beats every
targeted estimator on two of the three. Rollout-level verdicts flip between seeds and between
generation draws from one checkpoint. Nobody there measures how many draws would settle it (A), and
behaviors spread across a response are named as open (B). Code is at
[AmitoVrito/BehaviorTrace](https://github.com/AmitoVrito/BehaviorTrace).

Its explanation of the norm result is that advantages are divided by the group's standard deviation.
That is argued and not measured. Rollcall tests it with a second training arm
([decision 1](decisions/0001-two-advantage-arms.md)).

**RL-IF** ([2610.28883](https://arxiv.org/abs/2610.28883)), main text read in full, appendix proofs
skimmed. PPO. Defines leave-one-out through later training rounds and approximates it to first
order. Appendix D.1 says single-record effects have very low signal-to-noise, then averages 32
retrains per removed subset, and 256 retrains for a direct leave-one-out check on FrozenLake. The
reliability of those averages is not reported (A). The sampling effect adds nothing on Ant and
HalfCheetah and helps on FrozenLake; when it dominates is left open.

**Using influence functions to find post-training data responsible for reward hacking**
([post, 30 November 2026](https://www.lesswrong.com/posts/9vs986rneqcN7Avam)). New since the project
was planned. Scores RL rollouts with EK-FAC in fixed-length chunks and keeps each rollout's highest
chunk, which beats whole-rollout scoring. The labels are whether a rollout hacks, not which rollouts
caused the hacking, and the chunks are cut by length, not by where the behavior sits. It makes "spans
beat rollouts" less of a surprise for B, and max-over-chunks belongs among the baselines.

**Generalization Science I: Reward Hacking Propensity**
([Wen, Song and Chen, November 2026](https://jiaxin-wen.github.io/blog/reward-hacking-propensity.html)).
Token-level influence on supervised chat data, checked by masking the top tokens and retraining.
Attribution to RL rollouts is proposed as future work. The target gradient turns out to matter more
than the estimator: at small rollout counts two estimates of it can be orthogonal, and the noise
drops steadily as rollouts are added. For A that is a trap, since a noisy target would look like
unreliable truth, so the target here is averaged and its noise curve reported. Variance across
retraining runs is not reported.

**Data Attribution in Adaptive Learning** ([2604.04892](https://arxiv.org/abs/2604.04892)), partly
read. Theory: replaying a fixed future and letting the learner recollect it define different
quantities. That is the replay and live split used here, and should be cited for it.

**CROPI, off-policy influence for RLVR data selection** ([2510.26491](https://arxiv.org/abs/2510.26491),
v2 April 2026), read in full. Scores training prompts by the cosine between their policy gradient
and a validation set's, using rollouts from the base model instead of fresh ones, and trains on the
top 10% each phase (Qwen2.5 1.5B and 7B, GSM8K and MATH). It is data selection judged by downstream
accuracy, with no planted cause and no retraining check of the scores, so it overlaps with neither
angle. Three details matter here. They normalise gradients to cosine to remove the length and
pass-rate bias in gradient norm, which is the norm confound by another name, so GAS (cosine) and
dot product are both kept in section 5.5. Dense random projection of full fp16 gradients kept only
13% precision at the top 10% of similarities, near chance, rising to about 80% when 90% of
coordinates were dropped first; they blame fp16 rounding. At 12M parameters the full gradient fits
in memory, so the dot-product methods here need no projection, and TrackStar's projection should be
checked against the unprojected scores once. Their off-policy gradients agreed with on-policy ones
at cosine above 0.6 for 40 of 50 prompts but kept only 29% of the top-10% ranking.

**CATT, the design space of LM data attribution** ([2610.40655](https://arxiv.org/abs/2610.40655),
October 2026), read in full. A fact-tracing benchmark for LoRA fine-tuning of Qwen3.5-4B on invented
facts, varying redundancy and lexical distractors one at a time. Document-level gradient scores
fail as redundancy grows and collapse with distractors; two changes fix most of it: score each
token with the negative log-odds instead of cross-entropy (cross-entropy's gradient carries a factor
1 - p that silences confidently predicted tokens, which are often the ones carrying the fact), and
score a document by the mean of its top 10 token terms. On FTRACE-TREX remove-and-retrain, the loss
change raised the accuracy drop of TRAK, EK-FAC and Grad-Dot by 15 to 32 points; top-10 pooling
was roughly neutral there. Two findings bear directly on this project:

- Angle B. It is a supervised result on single-token answers, and the authors name multi-token
  rollouts as out of scope, so it does not answer B2. But it means B2 should compare more than one
  span score: the highest fixed-length span (the 30 November post) and the mean of the top-k token
  terms (CATT). The log-odds point carries over to GRPO, where each token's term is the advantage
  times the gradient of log pi: once L is planted the reply token is predicted with high
  probability and its gradient shrinks by 1 - p. Whether to add a log-odds variant is an analysis
  plan decision.
- Angle A. Removing every annotated proponent of a fact dropped accuracy by only 9 points, less
  than removing what TRAK or EK-FAC ranked first. A labelled causal set and the causal effect are
  different targets, which is the argument for measuring truth by retraining rather than trusting
  the boosted label, and it predicts that methods may rank differently against the two (A3).

Their full-document mean favoured 12-token decoys because it divides by length. The GRPO loss here
divides by the constant max_tokens (decision 1 and Dr. GRPO), so rollout scores carry no length
division, but any per-rollout mean used in a span score must be checked for the same bias.

## Phase 1, 22 December 2026

Searched arXiv and the web again for attribution in online RL, GRPO influence and span attribution.
Nothing new attributes a behavior to RL rollouts at span level, and nothing measures how reliable
an RL counterfactual is. Three papers were read; where a part was read only through a summary, the
entry says so.

**Data Attribution in Adaptive Learning** ([2604.04892](https://arxiv.org/abs/2604.04892)), the rest
read; sections 4.2 to 7.2 and some appendix statements only through a summary. No experiments, all
analysis on a two-armed bandit with mirror descent. Three results bear on this project. Weighting
one occurrence by 1 + ε with ε = -1 "suppresses its direct update contribution", which is the
masking in [decision 4](decisions/0004-masking-a-rollout.md); conditioning on the history up to that
step is valid because the perturbation cannot change the past, which is why a live continuation
starts from the logged prefix. Theorem 1 splits the live (interventional) influence into the
expected replay influence plus a correction from the shift in what the learner later collects, which
is Stretch C's gap written down. Theorem 5 bounds that correction by a constant times
η_t Σ_{u>t} η_u under small, stable steps, so the gap should grow with the learning rate and with
the number of steps left after the masked one: a prediction Stretch C can check. Theorem 4 builds a
bandit where the two have opposite signs, so live and replay truth are not interchangeable even in
sign. No reruns or variance anywhere; the counterfactual is computed exactly.

**Separating Ambiguity from Ignorance** ([2612.15174](https://arxiv.org/abs/2612.15174), 9 December
2026), main text and most appendices read. Supervised; splits leave-one-out influence on predictive
uncertainty into aleatoric and epistemic parts. Its exact LOO truth comes from one training run per
experiment, with every removal reusing the full run's seed, and the paper cites rather than
measures the claim that retraining noise swamps single-point effects. In its MLP, the influence
estimate against exact LOO has Spearman 0.09. Another case of single-run truth for a non-convex
model taken at face value (A); nothing on RL.

**STRIDE** ([2606.05165](https://arxiv.org/abs/2606.05165), June 2026), read except two appendix
sections. Learns steering operators on training subsets and recovers per-example attributions by
Lasso over a sparse design in which each example sits in d subsets. Evaluated by LDS against K
subset retrains (K = 256 for pretraining, as few as 5 for SFT), with no estimate of how noisy those
retrains are and no seed replicates for the main tables. RL is named as open. One ablation matters
for the group truth here (A2): replacing the sparse design with dense Bernoulli(0.5) subsets lowered
LDS from 0.167 to 0.138, so the subset design is itself a choice to make on dev seeds, not a
default.

**The Unequal Influence of Bad Advice** ([2609.37914](https://arxiv.org/abs/2609.37914)), read to the
middle of section 4.2; the rest and the appendices only through a summary. SFT with LoRA on
wrong-advice data, attribution through Bergson (cosine at the last checkpoint, 256-dimensional
projections), per example. The query is close to the one planned here: judge scores on sampled
completions, centred within each question and used as weights in a GRPO-like gradient. Validation
is by retraining, 12 runs (4 seeds by 3 shuffles) per filtering experiment: removing the most
influential 20% moved misalignment from about 45% to 40%, the least influential to almost 55%.
No spread across the 12 is reported, and influence agreed seed to seed at 0.75 to 0.85. It
supports measuring truth by retraining and is silent on how much retraining is enough (A). No span
scores, so nothing for B.

**dattri-LLM** ([2609.38767](https://arxiv.org/abs/2609.38767)), sections 1 to 3.2 and parts of
appendix B read; the experiments only through a summary. A library to set beside Bergson: TracIn,
LESS, K-FAC and EK-FAC influence, AdamW-aware influence, and token-level decompositions for
GradDot, K-FAC and EK-FAC (not for every method, its appendix says). The summary says it can hook
TRL's GRPO trainer; unverified, and the code licence is unchecked. Its fidelity truth is 50
single-sequence removals at one fixed seed per model, again with no spread. The plan stays on
Bergson; dattri-LLM is a second implementation to check one estimator's scores against if they
look wrong.

**Tracing Predicted-Noise Changes for Diffusion Data Attribution**
([2612.11381](https://arxiv.org/abs/2612.11381)), introduction and method read, experiments only
through a summary. TracIn on a diffusion model's predicted noise, judged by LDS over 192 subset
retrains. Not RL and no span scores. Kept for one pointer: it cites Dai and Gifford (Nature
Communications, 2026) for the claim that single removals barely move a large generative model,
which is to be read before it is repeated anywhere.
