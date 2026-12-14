# 46C · Can the rule for training a compiler train its successor?

[Task and Qwen adapter](FACTORS.md) · [algorithm](factor_evolve.py)
· [controls and decision](factor_credit_trial.py).

One public trajectory. No held-out exam. Keys 9244–45 were development
on local gradient statistics and small training checks. The signal was
strongest near unmodified Qwen. Use that start for the main test.
The question is whether six changes to a *training rule* make a new
compiler improve more on the same jobs, even after discarding every
program, logit, adapter and optimizer state.

## Intervention

One learner trains a Qwen3-4B rank-eight adapter for 16 Adam steps
at .0006. Each step samples 32 independent jobs, uniform width
10–14, density 1.2, six attempts each. Check every program.
Each job gives a matrix of twelve possible updates to the 288
messages. Each row is a sum of chosen-action log gradients times
hindsight coefficients. The first is the unbiased cost gradient
with a leave-one-out baseline. Others use disagreements with the
first shortest program, position, winners, probability or rarity.
[Exact definitions](factor_credit.py). We descend the weighted sum.
A rule contains only the twelve mixing coefficients. It cannot
identify a pair or score an action at inference.

G0 uses cost. Each generation trains **from scratch** with the
current rule. On the same samples, estimate which new rule would best
reproduce the current rule's *expected* update on independent jobs
at this batch size. Pool moments from every visit. Penalize squared
weight norm at .01 times average diagonal second moment. Remove
estimated negative signal eigenvalues and normalize the successor
to unit Euclidean norm. Replace the parent unconditionally on
public training data. No deployment or validation scores enter.
This is a bounded update to the grading rule and the exploration
policy it induces. The outer regression and basis are fixed.

## Predictions and controls

* **9246 → 9247**. With Qwen frozen, fit one operator on 4,096 new
  jobs and use it six times. On 4,096 independent jobs I expect
  better reproducibility at G6 than G0 and better alignment with
  expected cost at G1 than at G6, after removing scale. These are
  empirical predictions. The population comparison has a fixed
  operator, known moments and no LoRA Jacobian or Adam.
* **9248**. Fresh reset at each of six visits, paired jobs and
  initialization by visit across arms. Anchor reverts the target to
  cost on every fit while collecting with its current rule. Passive,
  Fixed and Stop use cost, gap-only Early or the first trained rule
  as a constant collector (Stop begins with cost). They learn the
  grading rule in the background. Also apply the final operator
  once and six times to G0 on Live, Passive and Fixed samples.
  These isolate target replacement, policy feedback and ordinary
  fitting to more data. All pay six cohorts. Each has 18,432 attempts.
* **9249**. Give each rule the same new adapter, jobs and draws.
  Controls include Early and Late capped by the length gap, Reject
  on all unshared losing choices, Duel also promoting unshared
  choices of the winner, Best, and Null penalizing disagreements
  with attempt one **without comparing lengths**. Double-rate
  and seven-times-longer fixed training address step size and total
  effort. Long gets the full 112 steps for a single adapter. Also
  try a strong hand start with the same Qwen update (Blend).
  I expect G1 to beat cost at one attempt but no clear G6 win
  over the strongest static rules. The last test is the point.
* **9250**. Score after all fits. Use the 46A public 96-attempt
  reference on 24 jobs each at 12,16,20,24,28,32 inputs, density
  1.25. Sixteen attempts per job. Report mean excess additions
  and pass at 1, 4, 16, with largest width at half success for
  each. Replay every program. A training attempt or a deployment
  attempt is the work unit. Candidate counts and seconds can differ.
  The cached 26,496-token prefix is common to all Qwen uses.

G6 must set three new one-attempt records of at least half a
percentage point along the way including one at G5 or G6. It must
beat all controls (including G1 and hand rules) by 2/1/0 points,
raise the one-attempt frontier, lower mean excess and pass all
replays. Fast Live and Blend G6 are alternate deployments of the
same candidate, outside the control set. A miss stops the screen.
A hit would still need independent seeds, a weaker verifier and
stronger controls before any sealed evaluation.
