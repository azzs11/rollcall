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

Read again on 23 December, for L: its contamination boosts the pattern in any eligible rollout and
never reads the prompt, so its planted trigger has no contrast between trigger and control prompts
in training. Rollcall's L has the same shape, and its logs show the bonus raising the reply on
every prompt alike ([decision 32](decisions/0032-rescaling-the-trigger.md)).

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

## Early Phase 2 check, 22 December 2026

Run while Phase 1 waits on pretraining, ahead of the full Phase 2 pass, because Angle A's truth
engine was being built. Searches: "training data attribution online reinforcement learning GRPO",
"span-level token-level data attribution distributed behavior", "reliability of ground truth for
data attribution retraining noise LDS".

**Efficient and Accurate Causal Validation of Training Data Attribution**, Vary, Mousavi-Hosseini
and Grosse ([2611.19451](https://arxiv.org/abs/2611.19451), v1, 14 November 2026). Most of the HTML
read directly; appendix D.1's table and appendices D.2 to F only through a summary. The closest
work to Angle A so far. It models a retrained outcome as a noise-free value plus retraining noise,
estimates the noise variance from the spread across seeds within each subset, and applies
Spearman's correction for attenuation to LDS, so that a method is scored against the noise-free
target instead of a noisy one. It converts between Pearson and Spearman with the same Gaussian
formula as decision 10, gives a finite-sample unbiased Spearman (a U-statistic with Kendall's tau),
and shows the corrected estimator reaching the five-seed LDS with 2 to 5 times fewer retrainings.
Median noise-to-signal ratios were 3.43 (ResNet-9 on CIFAR-10), 0.19 (BERT on QNLI) and 0.39
(GPT-2 on WikiText-2). Both of its corrections are in `rollcall.evaluate.lds` (decision 22); the
Kendall's tau debiasing was checked by simulation there before it was used.

What it does not do, which is what Angle A keeps: it is supervised only, with a fixed subset
distribution that does not depend on the model; it treats subset LDS only, never leave-one-out; it
does not report the reliability of a single retrain or how many retrains a target reliability
needs; and it says nothing about online data, sampled rollouts or a training distribution the
policy itself changes. Consequences for Rollcall. Correcting method scores for the truth's noise
(A3's "reliability-corrected truth") is the classical correction this paper applies to LDS, so it
is cited as prior work for that step and not claimed. Its across-seed variance estimate is a second
way to get single-rerun reliability from the same reruns, used as a check on the split-half figure
(decision 18). Akchhya to open it before it is cited.

**dattri issue 265** (GitHub, TRAIS-Lab/dattri, December 2026), read through a search summary only.
Reports that dattri's released leave-one-out truth for an MNIST MLP and LDS truth for CIFAR-2 are
mostly retraining noise. An issue, not a paper; noted because it points at the same problem in a
widely used benchmark, not cited as evidence.

Nothing found that does span-level attribution of RL rollouts against a known causal set, so
Angle B's open question is unchanged. BehaviorTrace (2610.10422) and I-PPO (2604.01597) came up
again, already logged.

**TrackStar**, Chang et al., "Scalable Influence and Fact Tracing for Large Language Model
Pretraining" ([2410.17413](https://arxiv.org/abs/2410.17413), v3), HTML read in full except the
last references. Score: unit-normalised dot product of gradients divided by the optimizer's
square-root second moment (Adafactor's), randomly projected to 2^16 dimensions and whitened by a
mix of eval and train gradient autocorrelation. One model, the final one, no sum over checkpoints;
the first moment is not used (Adafactor keeps none); weight decay, clipping and epsilon are not
mentioned; every parameter but the token embedding is used. Ablations: unit normalisation matters
most, the second-moment correction adds about as much as a Hessian term, the two together little
more than either. Not RL.

What Rollcall changes, and why (decision 19): our model is small enough for exact gradients over
every parameter, so no projection and the embeddings stay (L lives in a token's embedding and
output row); the second moment is read from the checkpoint at the rollout's own step, not the
final one, since early GRPO steps see very different v; Adam's momentum carries a rollout's
gradient into later updates and is accounted for; and unit normalisation is kept only as a
variant, because it erases the advantage's size, which is exactly what makes a rollout matter in
GRPO and what BehaviorTrace's magnitude control is about. Akchhya to open before it is cited.

## Missed by this log, found 22 December 2026 after Akchhya's review of decision 19

The Phase 0 and Phase 1 passes searched for RL attribution and for span attribution, but not for
optimizer-aware influence, so the two closest works to decision 19 were missed. A Snapshot of
Influence was not missed by the project: it is the first row of section 2 of the build plan. This
log's own searches never picked it up, and nobody checked the log against that table until
Akchhya's review. The section after this one does that check.

**How Faithful Is Trajectory-Based Data Attribution? Error Sources, Remedies, and Practical
Guidelines**, Deng, Hu, Jin, Lu, Wang, Zhang and Ma ([2605.18814](https://arxiv.org/abs/2605.18814),
v1, 12 May 2026); the method is called AdamW-influence. Sections 3 to 7 and most of appendix B read
directly, the rest through a summary. It derives the first-order effect of removing one example
from an AdamW run, propagating the change in weights, first moment and second moment through every
later step, with later gradients responding through a Gauss-Newton Hessian, and gets every
example's score in one backward pass. Against single-example retraining (MNIST MLP and CNN, GPT-2 on
WikiText-2, Llama 3.2-1B on Alpaca) it beats the SGD version by 10% to several hundred percent. Not
RL; its limitations name RL as open. No code link found. Decision 19 checks its recurrence on our
toys. With a fresh batch every step, which is GRPO's case, every variant tracked retraining
closely. In one repeated-batch policy-gradient toy, the Gauss-Newton curvature approximation ranked
rollouts worse than the exact Hessian (0.83 against 0.96). That is one toy outside GRPO's regime,
plausibly because a policy-gradient loss is not a likelihood; it is not a flaw in the method. Akchhya to open before it is
cited.

**LESS**, Xia, Malladi, Gururangan, Arora and Chen ([2402.04333](https://arxiv.org/abs/2402.04333),
ICML 2024), read in full and checked against its code. Adam feature m / sqrt(v + eps) with the
example's gradient folded into the stored moments, at four warmup checkpoints, LoRA, random
projection to 8192, cosine similarity, plain query gradient. The code drops the bias correction the
paper writes. Instruction-data selection, not RL. Its cosine is justified by gradient norms falling
with sequence length; in GRPO the norm also carries the advantage, which is why Rollcall keeps it.

**A Snapshot of Influence: A Local Data Attribution Framework for Online Reinforcement Learning**,
Hu, Wu, Ye, Forsyth, Zou, Jiang, Ma and Zhao ([2505.19281](https://arxiv.org/abs/2505.19281), v2,
NeurIPS 2025), read in full. The first data attribution for online RL: PPO, records in one round's
buffer (whole generations in RLHF), TracIn within the round at its starting weights, SGD standing
in for Adam. No counterfactual truth and no measure of truth noise; validation is filtering
negative-influence records and watching return, with the filter fraction picked per environment
from the curves. The authors say their scores lack a counterfactual reading because influence
cannot be tracked through online RL's data-model loop. That is the gap Angle A addresses, with
measured counterfactual truth in GRPO; Angle B's spans and planted behaviors are also absent there.
Must be cited as the prior work for RL attribution. Akchhya to open before it is cited.

## Checked against section 2 of the build plan, 22 December 2026

Each work in the plan's "already taken" table and its 22 December additions, against this log.
Logged above: BehaviorTrace (2610.10422), RL-IF (2610.28883), A Snapshot of Influence
(2505.19281), I-PPO (2604.01597, named only), Wen, Song and Chen (blog), Vary, Mousavi-Hosseini and
Grosse (2611.19451), AdamW-influence (2605.18814), LESS (2402.04333).

In the plan, not yet entered here. None has been read for this log, so nothing below says what a
paper found beyond what the plan's table says, and each gets a proper entry when it is read at the
start of Phase 3:

- **Quirke and Li**, "Using influence functions to find post-training data responsible for reward
  hacking", LessWrong, 30 November 2026: highest fixed-length span beats whole-rollout scoring.
  Closest to Angle B's span aggregation, which follows it. Not found on 23 December: LessWrong's
  search renders in the browser and a fetching agent cannot read it. Needs the post's link.
- **blameworthy**, Akchhya's earlier repo: the supervised-learning rerun-pricing result Angle A
  extends; cited throughout decision 6.

From now on the phase-start pass starts by diffing this log against section 2 of the plan, so the
two stay in step.

## Bergson, read for Phase 3, 23 December 2026

**Bergson: An Open Source Library for Data Attribution**, Quirke, Jaburi, Johnston, Li, Paulo,
Martres, Gupta, Belrose and Biderman ([2606.11660](https://arxiv.org/abs/2606.11660), v4, 25
September 2026). HTML read in full through a fetching agent; equations came through garbled and
figure contents were not read. A library paper: one LDS validation, a runtime study, two case
studies.

- Estimators: MAGIC (exact unrolled differentiation), SOURCE, EK-FAC, K-FAC, TK-FAC/Shampoo,
  TrackStar, grad-dot and gradient cosine. Normalisation by Adam or Adafactor second moments, unit
  normalisation, or none. TrackStar is the mixed empirical Fisher with Adam-second-moment
  normalisation and random projection (1024 per module in their table); the example config
  unit-normalises.
- LDS on GPT-2 fine-tuned on WikiText (50 queries, 400 retrains): MAGIC 0.98, SOURCE 0.39, EK-FAC
  0.26, TrackStar 0.18 (Spearman). Their advice is to use the method closest to unrolled
  differentiation the budget allows, which is the position decision 19's adjoint takes.
- Gradients come from "linear (weight and bias) parameters". The paper says nothing about the
  embeddings, the output layer or norms. Decision 14 measured that the hooks cover 4.7M of the
  testbed's 6.8M parameters, leaving out embeddings, output layer and norms;
  `scripts/bergson_blind_spot.py` measures what that costs each behavior's scores.
- RL: Dr. GRPO loss, rollouts grouped by prompt, the per-token log-probability gradient scaled by
  the group-centred reward. No LDS or retraining check of the RL path, and no RL-specific
  caveat. Its one RL use (Jaburi et al., emergent misalignment) validates by removal, with no
  numbers in the text. Rollcall feeds logged advantages directly (decision 14), so Bergson's own
  centring is not what scores our rollouts; that was a choice, and it means the comparison is of
  estimators, not of Bergson's GRPO preprocessing.
- Token-level, not span: scores are per token or per sequence, and the paper defines no span.
  Decision 21's spans are built from per-token scores, so Bergson's per-token output can be cut
  into the same spans.
- Default damping, projection size and preconditioner are not stated in the paper ("sensible
  defaults" in config dataclasses). The comparison uses the library's defaults as pinned in
  uv.lock, read from the code, and decision 19's fairness rule forbids tuning any of them on truth.

## SOURCE, read for Phase 3, 23 December 2026

**Training Data Attribution via Approximate Unrolled Differentiation**, Bae, Lin, Lorraine and
Grosse ([2405.12186](https://arxiv.org/abs/2405.12186), v2, 21 May 2024). About 90 per cent of the
HTML read verbatim through a fetching agent; the end of appendix E and appendix F only through a
summary.

- Method: plain SGD unrolled, then the run split into segments within which the Hessian, the
  gradient and the step size are each replaced by their mean, and steps are treated as
  independent. A segment then contributes (I - exp(-eta K H)) H^-1 g, carried to the end by the
  later segments' exp(-eta K H). The damped form (H + lambda I)^-1 g uses lambda = 1 / (eta K),
  from a curve fit, not from tuning.
- Optimizers: momentum enters only as a learning-rate rescaling by 1 / (1 - beta), stated, not
  derived. Adam, RMSProp and K-FAC appear in an appendix as a preconditioner held constant within a
  segment; the AdamW experiments use a diagonal Hessian in the exponential and EK-FAC factors for
  the inverse, a mix the paper does not justify further. Weight decay is not in the derivation, and
  gradient clipping is not mentioned in the parts read.
- Non-stationary data: only through more segments and a two-stage form; nothing on online or
  self-generated data. Its own limitations note that the stationarity assumption may not hold.
- LDS on FashionMNIST (alpha 0.5, single model): SOURCE 0.46, EK-FAC influence 0.30, TracIn 0.20,
  TRAK 0.08. Bergson's own GPT-2 check puts SOURCE at 0.39 against MAGIC's 0.98.

Consequences for Rollcall. SOURCE is the approximate-unrolling estimator in the Bergson
comparison, and its damping rule already satisfies decision 19's fairness rule: nothing is chosen
on truth. What it approximates, the adjoint does exactly: Adam's two moments, clipping and weight
decay over the real trajectory (decision 19). GRPO breaks SOURCE's stationarity in a way supervised
runs do not, since each step's data is sampled by the policy of that step; whether that shows up
is a measurement for Phase 3, not a claim here.

## Token-level work, read for Phase 3, 23 December 2026

Both read through a fetching agent; for each, roughly the first 40,000 characters verbatim and the
rest (later results, appendices, limitations) only through a summary, so numbers from those parts
are not used here.

**Sparse but Critical: A Token-Level Analysis of Distributional Shifts in RLVR Fine-Tuning of
LLMs**, Meng, Huang, Wei, Ma, Yang, Wang, Wang, Ding and Zhou
([2603.22446](https://arxiv.org/abs/2603.22446), ICLR 2026). Compares base and RL next-token
distributions position by position along RL-generated responses (Jensen-Shannon divergence), on
Qwen2.5 models trained with DAPO and SimpleRL. More than 83 per cent of positions show near-zero
divergence under DAPO and more than 98 per cent under SimpleRL; high divergence occurs
"sporadically throughout the sequence", somewhat more at the start and end. Nothing is attributed
to training rollouts.

For Angle B this is the other side of the question. It says what RL usually changes is a few
tokens, which is the case whole-rollout and token scores should both handle. Angle B's interest
is the behavior that is not like that: D1's marked words spread over a response's register slots,
and D2's deferring clause, against L's single opening reply token. If most RL-induced change is
sparse, a span method that only helps on spread behaviors is a narrow result, and the paper should
say so in those terms.

**Token-Level Diagnosis of Sycophancy in LLMs with Attribution-Guided Steering**, Nguyen,
Kamruzzaman, Chhabra and Kim ([2607.28906](https://arxiv.org/abs/2607.28906), July 2026). The
plan's table describes it as Integrated Gradients for sycophancy at inference, which is right:
Integrated Gradients from the answer logit back to prompt tokens, an authority-share index, and
steering from the top five attributed positions. It attributes to prompt tokens, not to response
tokens and not to training data, so it bears on Angle B only as an example of token attribution at
inference and is not a competitor.

## Added after the plan's review, 24 December 2026

**On-Policy Counterfactual Influence**, Gould, Ye, Russell and Steinhardt
([2612.10058](https://arxiv.org/abs/2612.10058), 6 December 2026). Main text read in full; appendices
B, F, G and part of H read, the proofs in C and the discovery example in E not. The closest work to
the estimators and to Stretch C here.

- What it defines: the change in a metric of the final policy when one trajectory's gradient is
  taken out of its step and training goes on, sampling anew. That is the live counterfactual here.
  Reusing the original run's later trajectories gives its off-policy version, which is replay here.
  The gap between them, which it calls policy-data interaction, is what Stretch C measures.
- What it computes: a first-order backward sweep for AdamW, one Hessian-vector product per event.
  With the interaction term set to zero it is the same quantity as decision 19's adjoint, which was
  reached separately from AdamW-influence. With the term it predicts the live effect, which nothing
  here does. Its algorithm has no term for gradient-norm clipping, though its small MDP runs clip
  at 1; the adjoint here has one, and decision 19 shows it matters when clipping bites.
- How it removes data: it zeroes the GRPO advantages of the removed events and leaves the prompts
  in their batches. [Decision 4](decisions/0004-masking-a-rollout.md) does the same, so the two
  ground truths are of one kind.
- How it checks: on the MDP, 320 per-state ablations averaged over 1,024 seeds with shared random
  numbers, because one state's effect "is small relative to its variation across training seeds"
  (Spearman 0.97). On Qwen3-0.6B it removes whole tasks, five seeds, and names the most helpful
  source in 20 of 20 cases against 15 for the off-policy version; the rank correlations over all
  sources do not differ significantly. It does not report how reliable the averaged ground truth
  is, or how few seeds would do, so Angle A's question is still open.

**Non-Local Data Attribution for On-policy Reinforcement Learning**, Liu, Hu, Zhao and Ma
([OpenReview](https://openreview.net/forum?id=tYEJvG7njT)), a poster at the DATA-FM workshop of
ICLR 2026, not a main-conference paper. Only the abstract read; the PDF could not be fetched. It
defines replay-LOO, leave-one-out under fixed rollout buffers, which "isolates optimization
effects", and reports strong correlation with leave-one-out retraining. Replay mode here is the
same idea and should credit it. Whether it reports the noise of its retraining truth is not known
until the paper is read.

**From Behavior to Provenance** ([2610.02347](https://arxiv.org/abs/2610.02347), October 2026), read
to section 3.4. Supervised pretraining of a small tabular model on 5,000 synthetic tasks with known
generators. It says that known provenance "is not itself causal ground truth", and separates two
questions that this project also has to keep apart: a **membership effect**, whether removing the
items that carry a mechanism changes the behavior at all, and **within-provenance faithfulness**,
whether attribution finds the items among them that matter most. Gate 1's removal check is the
first; Angle A's truth is for the second. A behavior that fails the first has no answer key for the
second.

**Outputs of generative diffusion models are often unattributable**, Dai and Gifford (Nature
Communications, 18 August 2026, [10.1038/s41467-026-75667-5](https://doi.org/10.1038/s41467-026-75667-5)).
Not read: the page could not be fetched. Listed because the review cites it for single examples
mattering less as the data grows, which would bear on D1 if its cause is redundant. Nothing is
claimed from it until it is read.

## Whether credit falling on a group's other rollouts is already described, 25 December 2026

Searched while the bonus-removed replay ran (decision 32), before its result was known: three web
searches on group-relative advantages and data attribution, then the nearest papers. A short
search, so what follows is "not found", not "nobody has done it".

- **The mechanism is known.** That a group's shared mean moves every member's advantage is ordinary
  GRPO. **MC-GRPO** ([2601.22582](https://arxiv.org/abs/2601.22582), January 2026, abstract read)
  says noise in the shared baseline gives some rollouts an advantage of the wrong sign, and centres
  on the median instead. **On the Hidden Objective Biases of Group-based RL**
  ([2601.05002](https://arxiv.org/abs/2601.05002), January 2026, abstract read) studies GRPO's
  mismatches between reward and objective, not this one. Both are about training well, not about
  which rollouts taught something.
- **Attribution work does not discuss it, in what was read.** Searched by word through the full texts
  held here for siblings, group means and recomputed advantages: Gould et al. zero the advantages of
  every rollout of a state or task, which removes both sides at once, without separating them; RL-IF
  is PPO, with no groups; BehaviorTrace compares a behavior rollout with its non-behavior siblings
  when ranking, not when removing.
- So the possible contribution is narrow: under group-relative advantages, zeroing the rollouts
  that were paid does not undo the pay, and how much of a planted behavior the siblings carry can be
  measured. Whether that holds here is the replay's question. A fuller search comes before any claim
  of novelty in the report.
- One result seems to point the other way. BehaviorTrace reports that leaving out its boosted
  rollouts dropped its planted token by 0.35, 0.15 and 0.30 on three seeds, with no change under
  random removal. Whether that contradicts the idea depends on how they removed them, below.

### How BehaviorTrace removed its rollouts: not in the public code (25 December 2026)

Read at [AmitoVrito/BehaviorTrace](https://github.com/AmitoVrito/BehaviorTrace), commit d38002f, both
commits of its history searched. The question was whether each group's average is recomputed without
the removed rollouts.

- **It cannot be answered from what is released.** `src/behaviortrace/eval/__init__.py:4` names a
  leave-trajectory-out harness, `causal_harness`, and no file of that name is in either commit.
  `configs/experiments/E1_2_LTO.yaml:9` calls the experiment "the backbone" but holds only notes, and
  its line 5 includes a PPO regime file that is not there either. The paper describes those runs as
  an earlier setup. There is no release with more in it.
- **What the training code does.** `src/behaviortrace/instrumentation/backends/grpo_backend.py:402-407`
  centres each group on the mean of all its rollouts and divides by the group's standard deviation
  (`adv = (rewards_t - mu) / denom`; the floor on the denominator defaults to 0, line 87). The loop
  has no way to leave a rollout out or to replay logged ones: it samples every group afresh
  (lines 355-366). So the removal ran in code that is not public, and it could have recomputed the
  mean, zeroed the advantage or withheld the bonus. Only the first and last also lift the push off
  the siblings.

So the contrast between their removal and ours is **not read as evidence either way**. Two known
differences, worked out from lines 402-407:

- **Dividing by the spread does not change the siblings' share.** Centred advantages sum to zero with
  or without the division, so where the bonus is all that varies in a group, the siblings carry half
  of the push in both projects. What the division changes is its size.
- **It also makes their bonus of 8 less different from our 1 than it looks.** In a group of four with
  one paid rollout and nothing else varying, the advantages are 1.5 and three times -0.5 whether the
  bonus is 8 or 1. A large bonus instead swamps the task reward in the groups it touches. Here,
  undivided, the push grows with the bonus.

Their groups are also smaller (4 against 8), and SFT seeded their token before GRPO. Asking the
author how the removal was done is the only way to settle it.

## Whether noise in single-event truth has been measured, 27 December 2026

Looked for after decision 37 and before calling anything new: the full texts of Gould et al. and RL-IF
searched by word and their passages on noise read, then three web searches. A short search.

- **Gould et al.** ([2612.10058](https://arxiv.org/abs/2612.10058), section 4). Ablating one training
  state "is small relative to its variation across training seeds", so they use "a paired design over
  1,024 training seeds" with "the same rollout random numbers". One state there is every event with that
  prompt, not one rollout. Their limitations say that grouping events "can partially remedy this
  variance problem". So the noise, the pairing and the grouping are all theirs already. The size of the
  noise, how much pairing removes and how large a group has to be are not reported in the text searched.
- **RL-IF** ([2610.28883](https://arxiv.org/abs/2610.28883), appendix D.1). Single-sample leave-one-out
  has an "extremely low signal-to-noise ratio", with no figure given. Subsets of 4,096 records are
  retrained 32 times each, and one direct check uses 256 retrainings. Its fixed-rollout comparison
  (appendix D.2) agrees well with leave-one-out, over horizons of 1 to 5 rounds. That does not conflict
  with replays failing here after 140 steps, and suggests the horizon matters.
- **Vary, Mousavi-Hosseini and Grosse** ([2611.19451](https://arxiv.org/abs/2611.19451), logged above)
  estimate retraining noise and correct for it, for subsets in supervised training.
- **Liu et al.**, replay-LOO: the PDF was refused again. Its abstract reports strong correlation with
  retraining. Whether it checks that replays still perform the task, and over what horizon, is not known.
- **Not found:** a numerical noise floor for replay truth, or replays losing the task they were trained on.

**BehaviorTrace on steps against rollouts**, read again the same day ([2610.10422](https://arxiv.org/abs/2610.10422),
sections 1 and 4.1). Step-level attribution there "identifies which steps trained, not which rollouts
carry the behavior". The step result is itself mostly a confound: ranking by gradient size alone gets
4.2 to 4.5 times chance and matches or beats the best targeted method on two of three seeds, and inside
the trained window every method is within about 0.03 of chance. It is cited here for the limit at
rollout level, not as evidence that methods can rank steps within a paid window.

## The reliability of ground truth itself, 28 December 2026

Read when the main question became how fine-grained ground truth for RL attribution can be. For each
paper: what it found, and how Rollcall relates to it. Three are new here. The rest have fuller entries
above, and get one line on the relation.

**A Bayesian Approach to Analysing Training Data Attribution in Deep Learning**, Nguyen, Seo and Oh,
NeurIPS 2023 ([2305.19765](https://arxiv.org/abs/2305.19765)). Main text read in full, appendix not. It
treats leave-one-out influence as a random variable over initialisation and batch order, and tests each
training-test pair for an effect different from zero. On small image classifiers the influence of one
example is "often dominated by the noise": the mean p-value of the ground truth is 0.33 on three-class
MNIST and 0.69 on CIFAR-10 when initialisation varies, less when only batch order does. Pairs with low
noise are rare but exist. Noise grows with model complexity.
*Relation:* this is the supervised precedent, and the claim that single-item truth can be mostly noise is
theirs. Rollcall asks it of online RL, where the policy samples its own data. It also uses a different
noise source, a rounding-size nudge with every draw shared, and asks how large a unit has to be before
the truth can be read. One difference matters when comparing: their noise includes new initialisations
and batch orders, ours starts from one policy.

**The Butterfly Effect: Neural Network Training Trajectories Are Highly Sensitive to Initial Conditions**,
Kwok, Altıntaş, Raffel and Rolnick, ICML 2025 ([2506.13234](https://arxiv.org/abs/2506.13234)). Main text
read in full, appendix not. With all training noise removed, perturbing as little as one weight at
initialisation sends two copies of a ResNet to different loss basins; the same perturbation 0.5% of the way
in does much less. Pretrained networks are generally far more stable.
*Relation:* their setup, copy a checkpoint, nudge one copy, train both on the same noise, is our jitter
test, and the credit for it is theirs. Two of their findings warn against simple predictions for GRPO.
More pretraining sometimes made language models *less* stable in fine-tuning, so a pretrained start need
not lower the floor. And weight distance did not grow exponentially, so one growth rate per window is a
summary and not a law.

**Hidden Sensitivity in LLM Pre-training: A Dynamic System View**, Liu, Xie, Chen and Han
([2611.28830](https://arxiv.org/abs/2611.28830), 21 November 2026, preprint). Main text read in full,
appendix not. A relative weight change of 1e-5 at one checkpoint of a 77M-parameter model changes about a
third of its top predictions 200 steps later, with the loss almost unchanged; from another checkpoint it
changes almost nothing. The sensitive checkpoints fall in the middle of training and at different steps
on different seeds. Perturbing Adam's moments matters as much as perturbing weights.
*Relation:* supervised pretraining, one nudge, no attribution. It is the reason to measure the floor at
several points of a run instead of assuming one number, and because the sensitive steps moved between
seeds, to use several seeds at each. Our jitter touches weights only, so it may miss part of the
sensitivity.

**The others, one line each:**

- **Data Attribution in Adaptive Learning**, Rege ([2604.04892](https://arxiv.org/abs/2604.04892), entry
  above). It proves that replaying a log leaves out how a change would have altered later data, so
  replay is biased in general when the learner shapes what it sees. Rollcall's replays fail in a further
  way, by losing the task, which that theory does not predict; so they are not a test of its missing term.
- **Efficient and Accurate Causal Validation of Training Data Attribution**, Vary, Mousavi-Hosseini and
  Grosse ([2611.19451](https://arxiv.org/abs/2611.19451), entry above). It estimates retraining noise from a
  few seeds and corrects LDS for it. Rollcall would use that correction, credited, in any evaluation over
  subsets.
- **On-Policy Counterfactual Influence**, Gould, Ye, Russell and Steinhardt
  ([2612.10058](https://arxiv.org/abs/2612.10058), entries above). It says single events drown in seed noise
  and that pairing and grouping help. Rollcall measures how much each helps in one setup.
- **RL-IF** ([2610.28883](https://arxiv.org/abs/2610.28883), entries above). It notes the "extremely low
  signal-to-noise ratio" of single-sample truth in RL without giving a figure. Rollcall measures one, for
  replayed GRPO in one setup.
- **Non-Local Data Attribution for On-policy Reinforcement Learning**, Liu, Hu, Zhao and Ma
  ([OpenReview](https://openreview.net/forum?id=tYEJvG7njT)), a workshop poster at ICLR 2026. **Abstract
  only: the PDF was refused again today.** It defines replay-LOO, which our replay mode follows, and
  reports strong correlation with retraining. Over what horizon, and whether its replays still do the task,
  is not known here, so nothing is claimed about whether our result conflicts with it.
- **BehaviorTrace** ([2610.10422](https://arxiv.org/abs/2610.10422), entries above). The closest study of
  planted behaviors in GRPO. It finds attribution can pick out trained steps and not rollouts. Rollcall
  asks whether the answer key could have told rollouts apart in the first place.
- **blameworthy** ([azzs11/blameworthy](https://github.com/azzs11/blameworthy)), Akchhya's earlier repo. In
  supervised learning, two exact leave-one-out runs of a small MLP barely agree, while removing half the
  data gives truth that repeats (Spearman 0.60 for the MLP, 0.87 for logistic regression). Rollcall is the
  same question where the training data is not fixed.

**Not found in any of these:** a noise floor for RL attribution truth measured by a numerical nudge, the
shortest stretch of GRPO training whose removal can be told from it, or replays losing the task they were
trained on. That covers these ten, one of them by its abstract only. It is not a full search. One comes before any claim to be first.

## Why GRPO might lower a task it starts at 0.99, 28 December 2026

Two searches, before the warm-up test of decision 40.

**A Learning-Rate-Gated Failure of GRPO in a Small Language and Vision-Language Model Web Agent**
([2607.12640](https://arxiv.org/abs/2607.12640), July 2026, preprint). Main text and appendices read in part. On
tasks a 4B web agent had already mastered, no GRPO setting out of 18 credibly helped, and higher learning
rates did harm. Warm-up with a cosine decay turned a collapse into a dip and a recovery. The same recipe
gained 22 points on tasks with room to improve.
*Relation:* the same pattern as our early fall, a mastered task that GRPO can only lose, in a far larger model.
It has no attribution in it. It is why decision 40 treats warm-up as a test and not as a known cure.

**On the Adequacy of Untuned Warmup for Adaptive Optimization**, Ma and Yarats, AAAI 2021
([1910.04209](https://arxiv.org/abs/1910.04209)). First half of the main text read. Adam's early steps are
full-sized and irregular even when started at a minimum, which is why it needs a warm-up more than SGD does.

Added the same day, before the batch of three fixes (two more searches):

**Scaling Laws for Collapse in Asynchronous GRPO**, Song et al. ([2607.01083](https://arxiv.org/abs/2607.01083),
v3, September 2026, preprint). Abstract and parts of the main text read. Collapse in Llama 1B and 3B comes
after a roughly fixed sum of learning rate, whatever the rate.
*Relation:* it is why decision 40 checks that 30 steps at half the rate is long enough to see the fall. They
study stale samples; ours are fresh every step.

## Replay, stale rollouts and small nudges, 28 December 2026

Three searches at the start of P1, for decision 43. **Status: UNREAD, all five. Not to be cited in the report until each has been read in full** (Akchhya's
ruling, 29 December 2026). The notes below come from web text, and for the later sections of each only from an extracted
summary, so their numbers are unchecked.

- [unread] **Prosperity before Collapse**, Zheng, Zhao and Chen ([2510.01161](https://arxiv.org/abs/2510.01161)). GRPO with a 0.2
  clip on stale rollouts, 1.7B to 32B models. Accuracy falls as rollouts get staler: 49.3 to 45.7 for a 7B model at about
  256 updates old. With no clip it does better at first and then collapses, which they put down to variance. Only
  1.22% of tokens are clipped.
- [unread] **How Off-Policy Can GRPO Be? Mu-GRPO**, Tian, Xie and Wei ([2605.17570](https://arxiv.org/abs/2605.17570)). Reuses one
  batch for up to about a thousand updates. With a loosened clip the run gains and then collapses. In collapsing runs the
  importance ratio of tokens with a negative advantage drops sharply, and what follows such a token does the
  harm.
- [unread] **Stable Asynchrony (VCPO)**, Huang et al. ([2602.17616](https://arxiv.org/abs/2602.17616)). REINFORCE-style, no PPO clip.
  The effective sample size of the importance weights falls just before the reward does.
- [unread] **Rollout-Level Advantage-Prioritized Experience Replay for GRPO**, Yoo et al. ([2606.04560](https://arxiv.org/abs/2606.04560)).
  Replays rollouts up to 10 steps old, says the update is biased, and gets worse results at 60 steps. Collapse is
  not studied.
- [unread] **Diagnosing Training-Inference Mismatch**, Zhong et al. ([2605.14220](https://arxiv.org/abs/2605.14220)). Two inference
  engines that differ only in numerics, one of them exact. The inexact one collapses. This is the nearest thing to our nudge:
  a small numerical difference, but present at every step, where ours is applied once.

*Relation:* the first four treat stale rollouts as a way to train faster. Rollcall replays a whole log to ask what one
rollout did. None of the five replays a run for that, nudges a run once and measures how it diverges, times how
long an effect stays visible, or measures a noise floor for attribution. **A lead, not tested:** our replays
train on the original's rollouts while the weights drift away from it, so the falling ratios on negative
advantages in Mu-GRPO are a candidate for why they collapse. Our logs could show whether it happens.
Three searches are not a full one.

## Rest of the six papers the report cites, 30 December 2026

Read from the PDFs' text, so figures were seen only through their captions and some equations came through garbled. Where an
entry above says a part was only read through a summary, this replaces it.

- **Vary et al.** ([2611.19451](https://arxiv.org/abs/2611.19451)): appendices D to F now read directly. Nothing changes. One point worth
  knowing: when every subset shares a seed, the seed's common offset cancels in the correlation, so they centre each seed before
  estimating noise. We share seeds too.
- **Kwok et al.** ([2506.13234](https://arxiv.org/abs/2506.13234)): appendices read. A single perturbed weight is enough to separate two
  runs from initialization. For OLMo-1B tuned on GSM8K, later pretraining checkpoints were less stable. For ResNets it was
  the other way round. So starting from a pretrained language model may not make our runs steadier.
- **Liu et al.** ([2611.28830](https://arxiv.org/abs/2611.28830)): appendices read. Across ten checkpoints, how far two runs ended up apart
  went with the learning rate (correlation 0.984) and the update size (0.979) much more than with their own score (0.640).
- **Rege** ([2604.04892](https://arxiv.org/abs/2604.04892)): main text read directly to the end. **Proofs in appendices C to G not read.**
  Section 8 sits between replay and live training: let the data respond for L rounds, then freeze it. The error is the part left
  out.
- **RL-IF** ([2610.28883](https://arxiv.org/abs/2610.28883)): appendices A.4, C and D read. **Proofs in A.1 to A.3 and B not read.** It does
  measure single-record effects directly: on FrozenLake, a very small environment, two rounds ahead, with 256 retraining runs,
  its scores correlate 0.687 ± 0.041 with them. On the larger tasks it calls the signal "extremely low" and removes 4,096
  records at a time.
- **Gould et al.** ([2612.10058](https://arxiv.org/abs/2612.10058)): appendices D, E, H and I read. **Derivations in C not read.** Appendix E is a case
  where one rollout does decide the outcome: a rare action sequence with a reward of 1000. It's found in 17.9% of 1,000 seeds, and
  98.4% of those go on to exploit it. Their live-data score puts that rollout first in 67.8% of runs, and the replay version in
  31.7%. Our average over seeds would miss an event like that.

**Rule for citing, 30 December 2026:** a paper can be cited once its main text and experiments have been read in full. Its theorems are given as the
authors state them, and nothing here leans on the details of a proof we haven't checked. That covers all six above. The five
on stale rollouts are still unread and uncited.

## Influence over time, and benchmarks, 31 December 2026

Five searches for the next phase, on window-level influence, attribution benchmarks, retraining as ground truth in online RL, and seeds in GRPO.
**Status: UNREAD, all three. Not to be cited until read in full.** What follows comes from abstracts and search summaries.

- [unread] **When Does Training Data Matter?**, Xu, Wu, Pan, Ming and Jia ([EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2256/)). Scores one example's
  contribution over a window of training steps the user picks, and sorts examples into early, late, stable and fluctuating. It
  is an estimator. Our curve asks how short a window can be before retraining can't check it, so the two would fit together.
- [unread] **DATE-LM** ([2507.09424](https://arxiv.org/abs/2507.09424)). A benchmark built on three uses: choosing training data, filtering toxic or
  biased data, and tracing facts. It cites the cost of retraining as a reason to judge methods by use. The abstract names no RL task.
- [unread] **RLVR Datasets and Where to Find Them**, Huang et al. ([2605.26971](https://arxiv.org/abs/2605.26971)). Trains one RL checkpoint for each source of data
  and compares it with a shared base model. So **retraining as ground truth in RL has been done, for whole sources of data.** A claim of ours to be
  first has to say "stretches of training within a run", not "RL".
- **On seeds:** a search for how many seeds a GRPO comparison needs found papers with one to ten and no power analysis. It found nobody pairing runs on shared
  draws for this. That is an absence in one search, not a finding.

No paper came up that measures how short a stretch of RL training can be and still be told from noise. Four closely related papers are listed in the plan and not read:
2412.09538, 2412.03906, 2510.12071 and 2410.03249. Until they are, nothing here is called new.

## What others do when GRPO starts near the ceiling, 1 January 2027

Four searches, before the design of a pilot that starts lower.

**Too Correct to Learn: Reinforcement Learning on Saturated Reasoning Data**, Liang et al.
([2604.18493](https://arxiv.org/abs/2604.18493), April 2026, preprint). Main text read, appendices not. When every answer in a group is
right, GRPO's advantages vanish and learning stalls. They mix in more exploratory samples. Plain GRPO still raised MATH,
from 70.2 to 83.6 (1.7B) and 82.5 to 86.4 (4B).
*Relation:* it predicts a stall at the ceiling. Our task falls, which it doesn't explain.

**Online Difficulty Filtering for Reasoning Oriented Reinforcement Learning**, Bae et al.
([2504.03380](https://arxiv.org/abs/2504.03380), v2). Read through section 3.4; the experiments only through a summary.
Prompts always or never solved give no update, so it keeps those solved part of the time, for example 20% to 80%.
*Relation:* a reason to start the task well below its ceiling. It doesn't report accuracy falling either.

## Grading attribution by the size of an effect, 1 January 2027

Four searches, for the plan to grade methods against measured drops at each pause length. Read through a fetching agent;
what came only from its summary of the unread part is marked.

**On the Accuracy of Influence Functions for Measuring Group Effects**, Koh, Ang, Teo and Liang
([1905.13289](https://arxiv.org/abs/1905.13289), NeurIPS 2019). Sections 1 to 3 read; section 4 on from a summary. Summed influence
ranks removed groups well (Spearman 0.89 to 0.99) and tends to underestimate how large their effect is. Size is compared by eye
against a line of slope one, not measured. One retrain per group, with no seeds.
*Relation:* the closest precedent for grading size. Supervised, static data, and no noise in the ground truth considered.

**Interaction-Aware Influence Functions for Group Attribution**, Heo et al. ([2605.15675](https://arxiv.org/abs/2605.15675), May 2026).
Through section 3.1 read; experiments from a summary. Adds the interactions inside a group that summing leaves out.
Graded by rank only.

**Efficient and Accurate Causal Validation of Training Data Attribution**, Vary, Mousavi-Hosseini and Grosse
([2611.19451](https://arxiv.org/abs/2611.19451), November 2026). Through section 3.1 read, the rest from a summary. Probably the
NeurIPS 2026 paper listed as "Efficient and Accurate Evaluation of Training Data Attribution"; the pages read don't say so.
Noise between retraining seeds pulls the usual LDS toward zero. They estimate it from repeated seeds and remove it.
*Relation:* the same concern as our noise floor, for random halves of a static training set. Rank only.

**DATE-LM** ([2507.09424](https://arxiv.org/abs/2507.09424), NeurIPS 2025 benchmarks). Abstract only. Grades by use (choosing
data, filtering, tracing facts). Simple baselines match attribution methods in some of them.

No paper found grades an attribution method by the size of a retrained effect with a noise floor, or does any of this for RL
or for stretches of training steps. That's an absence in four searches, not a finding.
