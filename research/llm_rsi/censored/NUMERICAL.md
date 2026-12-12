# Cycle 16 numerical failure and one descriptive opening

**This cycle cannot earn promotion.** The [registered screen](REVIEW.md)
failed before any exam access. The [training record](results/training.json)
is frozen at `f5a8d5d`. No checkpoint, seed, study arm,
grader, criterion, candidate or prediction will be changed.
The ordinary `freeze` path still requires the original bound.
This supplement authorizes a separate **diagnostic-only**
lock for this training record in the same previously unused
exam slot. The diagnostic run consumes the trial's only
ladder. There will be no second primary opening.

## What failed

The coarse bound using uniform competitor weights was
32.834482 rounded up. The prewritten three-tilt upper bound
on pair log odds was 31.926472 rounded up. Both exceed 30.
The latter screen failed on exactly the three visit-six
controls below. The body logit span bound stayed below 55.
All quantities here use **public model parameters alone**.

| Seed | Arm | Three-tilt upper bound | Constructed ball value |
|---:|---|---:|---:|
| 1509 | static | 30.03154 | 28.84171 |
| 1511 | frozen | 31.92647 | 30.54302 |
| 1515 | frozen | 30.72514 | 30.17518 |

For each token take the difference of its scaled embedding
and the average of the fourteen competitors. Normalize this
direction to length $\sqrt{32}$ if nonzero and evaluate
the original ratio on the whole vector of logits. Maximize
over directions and input offsets. The last column gives
the largest value attained on those directions. The two
values above 30 show that tightening the competitor average
cannot prove the original claim on the entire normalized
activation ball. No evidence here shows the Transformer
can reach those vectors. A separate search using one
exponential tilt per numerator token also failed to certify
both of these checkpoints.

## What the diagnostic requires

The [additional code](precision.py) recomputes the exact
roster of failed upper bounds. The ideal-arithmetic body
bound must be below 32. Thus one semantic pair has complement
at least $1/(1+e^{32})>114\,2^{-53}$. The logit span limit
remains 55. Projected first actions must still pass the
original tests at all forty novel inputs. The additive
rows have exactly zero offsets, and unprojected checkpoints
have no offsets anywhere. Apply the same three-tilt bound
to those inputs. The first-position bound must remain below
30 for **every** checkpoint. A valid program requires at
least its first action, so its probability cannot exceed
that first semantic probability under the model.

For each flagged checkpoint and replica store all 16 logits
used at each of the 80,640 rollout, 630 teacher-forced and
630 greedy positions, including padding. The observer
only copies existing outputs. No new forward call, label
query, update or selection is involved. Bind the reference
segment to the corresponding saved path logits exactly.
Compute the largest pair log odds using log sums against
the other seven pairs, and check both binary64 softmax
and exponentiated log softmax for strictly interior semantic
masses. Check path probabilities and all inherited hard
errors unchanged. No clipping or retry. If any runtime
log odds reach 30 record that fact in addition to the
failed uniform screen. Use no per-arm exclusion.

These checks do not certify all floating-point operations.
Fine bins of an ordinary 53-bit sampler can be missed.
An analytic pass@64 or a privileged search success probability
can legitimately round to one. The warm reference and
search pool are covered by the original preflight. The
three flagged checkpoints are trained controls only.

## Interpretation and replay

Run `./run.sh diagnostic` on a clean commit. This performs
all original audits and records the failure and additional
bounds in the single `freeze.json`. Commit it before
`score`. The loader requires diagnostic status for this
cycle. Both replicas, the journal, the retrospective
verification and the independent replay use the same
bindings. The [report wrapper](experiment.py) preserves the
original 125 decisions and computed outcome gates, forces
promotion ineligible and marks the combined result false.
Even perfectly behaved realized logits cannot restore the
original protocol's eligibility.

A separate GPT 6.3 Astra reviewer checked this reasoning
without any study artifacts. The reviewer identified the
need to cover the unprojected and additive first inputs,
to bind failed eligibility explicitly, to check both
floating-point softmax routes and to avoid inferring
representability of every individual token from the pair
bounds. The supplemental tests exercise these safeguards
on synthetic inputs.
