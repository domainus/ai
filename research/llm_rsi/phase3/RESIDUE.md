# 44D · Can a solver teach its replacement by leaving it work?

A public strong-feedback test. One improvement program does two
jobs. It orders drops at deployment. As a teacher it consumes part
of a longer solution, leaving shorter problems that train the next
program. It can never consume a drop unless [one deletion](DELETION_RESULT.md)
certifies the remainder. Supply the pupil with exactly the same
interface at each replacement. Never warm start it.

**Development.** On 10-wire 44-gate tasks with 18 deletions,
Demo solved 78% of its own residuals and 89% after uniformly chosen
deletions (1,280 examples). On 11/60 down to 38, rates fell to
53% and 72% (768 examples). Training on every legal move showed
little effect on transfer, but the number of moves and steps varied.
A six-replacement scratch run at the larger size also showed
substantial fluctuations. These observations informed the following
screen. The original pilot labels used all options. Here subsample
uniformly to equalize examples per problem.

## Before measuring 9218–19

* Six fresh batches (9218, visit), each 768 reverse constructions
  on 10 wires, H=46. Take 18 steps choosing only among exposed
  actions with teacher logit plus independent Gumbel noise. Keep
  the executable program, deleting in execution order. Even after a
  column operation, the remaining gates alone implement the residual.
  Check each residual and the full reduction by symbolic execution.
* At H=28, sample eight drops uniformly with replacement per problem.
  A visible move is correct. Prove or refute each distinct sampled
  unseen action using the [exact prover](FENCE.md). Fail on unresolved
  status. The student gets only these 6,144 local examples with
  **correct** binary labels. No history, raw program, teacher score
  or input from prior batches. Use [44A](DELETION.md)'s six-epoch
  Qwen-feature network with correction 3. Common initialization,
  order, problem seeds, sampling tapes and learner budget across
  visits and arms, except for the new tasks and tapes per visit.
  Reuse the same frozen Qwen basis. Charge distinct proof costs,
  report work and time. A cap on examples and decisions does not
  equalize prover nodes, feature work or elapsed time.
* Live teaches the next fresh solver. Fixed follows the same
  schedule using Demo on every collection. Also replace just the
  last teacher on exactly the same batch by G1, G4, Uniform or
  twice Demo's logits. Score untrained Demo and twice Demo as
  well. The starting teacher is identical so the first two
  G1 models coincide. Each arm can use at most one sweep. The
  only channel for a new teacher is which residuals it generates.
* After fitting, apply the same [9212](DELETION_RESULT.md) public
  readout on fresh 9219 (48 tasks per rung with 16 tries).
  Require three new pass@1 records by at least .005 over preceding
  Live scores, at least one after G3. Require G6 to beat the best
  same-visit comparison by .02/.02/0 at pass@1/4/16, improve one
  width's @1 frontier beyond every such comparison, and give no
  invalid program. Include Demo and its sharper version. Measure
  paired Live minus Fixed at each visit. Failure closes this recipe
  without a weaker run. Forecast little repeated progress and no
  G6 margin despite a substantial distribution change.
