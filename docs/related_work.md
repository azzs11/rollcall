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

Still to read in full: [2510.26491](https://arxiv.org/abs/2510.26491) (off-policy influence for
RLVR data selection), [2610.40655](https://arxiv.org/abs/2610.40655) (design space of LM data
attribution).
