# 24C · Does a better learning rule make a better next rewrite?

Tier 1, one public key 8002, six revisions. No sealed boards.
[24B](CLINIC.md) informed the harder setup. Each lab now has an
independent 28-dimensional direction and **two** unlabeled practice
boards. Use 12 sites and 16 options in practice. Keep the six 14-site
client widths from 24B. Nothing learned about an individual survives
the switch to the client labs. Only the update program can transfer.
The fixed gap-based search and independent checker never change.

## What changes

An instruction implements a single refit as in 24B. Replace the sum
of soft compatible masses by one of four aggregates. S sums, L adds
logs after flooring each at 1e−5, M takes the weakest site and R
sums square roots. Include the own site with mass one, which has no
effect on the centered aggregates. The other five digits specify
focus, evidence, prior, subtraction and retention as in
[rollout_rule.py](rollout_rule.py). Compute all transforms for every
instruction. A program has two instructions at each of six sweeps,
one for labs with at least two thirds of preferred pairs compatible
and one for the rest. Measure this on both practice boards from the
current ranking. Zero starts in the latter group. Initially both
instructions are Soft at every sweep.

The same Qwen3-4B writes six candidate instructions per revision
from fixed briefs, 512 input positions and seven generated tokens
including the delimiter. No score or seed-specific state enters the
prompt. Use the same draws in all arms. Reassemble each of the
twelve slots using the target below. Include the previous
instruction in each context and the fixed Residual alternative.
Every new program must strictly beat the old one on a separate
fresh public jury or it is discarded.

For revision g use 96 new developer labs for proposing edits and
96 other new labs for the jury, never repeated across revisions.
An exercise starts with the current program, including all six of
its solver states **before** an update. For each of the eight
alternatives and each state, run the replacement instruction once,
then finish training with the teacher's remaining sweeps. All
later confidence decisions use the actual intervened state.
Grade the final ranker's dot product with a unit reference. For
each slot maximize the sum within the context plus 16 times the
overall mean, breaking ties in favor of the incumbent then fixed
order. Install all proposals together, subject to the jury test,
which compares only the two finished programs from scratch.

1. **Strong** has a privileged reference, the generator direction.
   The living program teaches by determining the continuation.
2. **Blind** gives the same program a second job. Run it separately
   on two other public boards with the same lab convention and
   use its inferred direction as the reference. No direct labels.
   The jury also uses its own separate reference boards.

The reference is fixed **before** scoring any alternative. A new
program cannot grade itself. Use Strong first, then Blind. Compare
Self to the following for each mode.

* Static keeps the initial teacher throughout. Its student is
  still revised on the same states of its own current program.
  First freezes only the teacher after revision one.
* Flat, the G0 compute control, tests 28 complete programs each
  round. Include G0, Residual and six single-instruction plans
  repeated over all sweeps. For 20 plans draw each slot independently
  from the eight possibilities. Use the best for the jury against
  the prior winner. No winner modifies a proposal or grades a peer.
* Keep the fixed six-sweep Residual baseline from 24B. Also score
  G0. These are cheaper baselines without discovery.

All discovery arms buy 168 alternative sweeps per propose lab
(8 × 21 or 28 × 6), six to establish the incumbent states and six
for the reference. Jury labs cost six for the reference and twelve
to grade programs. Also compute the reference boards in Strong
without using that result. All attempts pay a logical model call
even when the tape is shared, with no cross-call prefix reuse.
Record elapsed time. This equalizes board passes and model tokens,
not all machine instructions or physical time.

## Causal test

At each Self decision, hold the exact incumbent, six pre-update
states, offered instructions and both panels fixed. Replace only
the continuation by G0, only the second-board reference by G0,
or both, including the matching jury reference. Strong ignores
the second-board switch. The resulting one-step programs are
diagnostics and cannot be selected. These additional calls are
outside every contender's discovery budget. Retain each proposal,
adoption, before and after scores, and program content. Freeze
all histories before evaluating transfer.

Use 96 fresh labs at each width, with all methods paired within
each lab including the practice and client boards. First assess
the alignment of every accepted one-step substitution with the
true new lab direction (the incumbent if rejected). Require Self
to beat the both-frozen substitution at three or more revisions
after G1 and in the mean over G2–G6. Also record separate
continuation and reference effects. A positive joint effect can
arise from only one of these roles.

Then score Self G0–6, Static, First, Flat and Residual after
**erasing every individual ranking and learning it anew**.
Use 16 starts. Report pass@1,4,16, D* at @1, paired gains and
losses at 16 attempts, and certificate discrepancies. Require
at least three @1 and three @4 increases, final @1 and @4 at
least two percentage points above all controls, strictly larger
D* than each, no @16 regression vs G0, and zero invalid accepts.
Require a model-written edit distinct from the two hand formulas.
Both modes and the causal test must pass before considering
replication. Do not promote from one public key.

## What this can show

A win over fixed continuation would show a benefit from training
a replacement **with** the upgraded learner in its future, after
removing any advantage from previously fitted solvers. A win over
fixed grading alone can be a reduction in noise. In the ideal
rotationally symmetric model, every operation is invariant to
coordinate rotations except for the corresponding rotation of w.
Given u an independent teacher estimate therefore has expectation
parallel to u by reflection in each perpendicular direction. Its
mean agreement with any proposed direction is true alignment
times that teacher's mean alignment. An independent stronger
reference alone cannot reverse the population preference as long
as that multiplier stays positive and constant across labs.
Continuation changes can alter the population ranking. A program
that improves only for the familiar lab directions fails here.
