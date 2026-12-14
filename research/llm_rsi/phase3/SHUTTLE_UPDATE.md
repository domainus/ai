# 54F · Can an optimizer learn to improve itself?

One public Strong chain. Use the same optimizer twice. First it trains
a route solver from random weights. Then, given the derivative of
that solver's held-out loss through training, **it updates its own
coefficients**. Score only fresh recipients. They receive the 49
coefficients and a shared feature normalization, with no solver
weights, optimizer moments, practice histories or source examples.

## Moving the lesson without changing the answer

Mark exactly the exchange set of a solution verified by replay.
An exchange names both tokens and sites. Suppose every move made
so far is marked. By the [prefix property](SHUTTLE_JUMP.md) the
remaining marks complete this position. The first move touching
the chosen closed component in that completion can go next, so at
least one ballot entry is marked. Any marked entry can go next by
the same prefix property. Repeating gives a legal presentation,
even with arbitrary adaptive choices between marked options.

At a ballot let p be the solver distribution, B the marked subset
and b its probability. Penalize −log b. This allows alternatives
within the witness. It also penalizes some **other correct moves**.
The loss uses the mean over contests with at least one unmarked
option. It does not measure the probability of solving the board.

For a free first descent (no retries) define Q by renormalizing p
on B at every decision. A complete presentation t under Q has
probability equal to its free probability divided by the product W(t)
of the b's. Thus the chance of following this event set is exactly
E_Q W. For any full-support presentation law R the necessary weight
is W Q/R, and

    E_R[−log W] + KL(R || Q) ≥ −log Pr(follow these marks).

This is Jensen's inequality applied to that weight. Equality holds
at the free trajectory law conditioned on finishing within the set.
It need not hold for Q itself. Other correct event sets, backtracking
and the per-contest mean all separate this identity from deployment.

**Small witness.** On 4×2 take (4,3,7,6,5,0,1,2) and exchanges
45 37 26 12 67 23 04. With [the cut search](shuttle_ballot.cpp)
the first two forced exchanges are 45 04. At the next contest
choose between marked 26 and 37 or unmarked 23. Taking 26 first
exposes one further contest with one mark out of three. Taking 37
first avoids it. Under a uniform free policy the two presentations
have W = 2/9 and 2/3, each with Q probability 1/2. The true chance
of following this set is 4/9. All the options offered on both paths
admit solutions by [independent enumeration](../../../tests/test_rsi_phase3_shuttle_update.py).
For m independent copies, the relative second moment of the product
estimator is (5/4)^m. A correct certificate is not a complete grading
rule for intermediate decisions.

## Update being tested

[Presentations](shuttle_ballot.py) · [practice](shuttle_practice.py) ·
[update](shuttle_update.py) · [meta-training](shuttle_meta.py) ·
[readout](shuttle_update_trial.py).

Reuse the frozen [54E Qwen](SHUTTLE_LEARN.md) dictionary. Keep 32
left singular directions scaled by 27 and all 23 numerical columns.
Append three means over incoming, outgoing and same-step options.
Standardize each column on the shared source training examples and
clip at five. A two-layer SiLU network gives one score per swap
participant. Add the two scores. For a presentation, draw anew
among marked options at each step with logits −2 times the fixed
path scores. This changes frequency of contests but no markings.

For each matrix keep bias-corrected .9 momentum and the running mean
of squared gradients. G0 uses their ratio with a square root on the
denominator (Adam with cumulative second moment, adding 1e−14 before
the root). The update adds seven directions to this base, each scaled
by tanh of one linear score. These are the base, scaled current
gradient, gradient, momentum, approximate polar factors of gradient
and momentum, and weights. Use unit RMS except for the base. Each
row reads a constant, two time features, parameter scale, base RMS
deficit, gradient alignment and relative gradient scale. The 7×7
matrix starts at zero. A source step proposes and installs a single
new matrix by applying the current update under no gradient tracking.
All inner steps use the full differentiable computation.

Development on 9360 tried full-set binary loss and three ballot losses,
presentation orders, rates and score scales. The first optimizer
reduced binary prediction error but barely improved after G1. Marked
mass with reverse presentation gave promising search performance
on small samples, also with static outer Adam. Expect improved pupils
over G0 but little distinct benefit from self-application.

## Comparison before 9368–70

* Source 9368. Each of 24 updates differentiates through two fresh
  width-24 solvers. Each solver gets eight steps of size .008 on
  eight 6×6 boards at H=52 per step. Validate on eight 7×7 boards
  at H=76. Every solver and step uses new boards. Group every four
  updates into one generation. Outer step size .003. The same source
  draws, presentations and initializations go to every learned arm.
* Live changes both uses. Adam and Polar use fixed outer optimizers,
  the latter a normalized polar approximation on gradient plus
  momentum. First and Third freeze only the outer application after
  four and twelve updates. Length scales the Adam step to the norm
  of the local self-update. Scalar adapts only the Adam multiplier
  through the same gradients at outer rate .03.
* Reset 9369. For each rule, two freshly initialized width-32 solvers
  learn for eight steps on disjoint groups of 64 new 8×8 boards at
  H=108. Cheap controls use G0 at .004 and .012, normalized gradient
  at .006, Polar at .004, numeric features alone at .004 and uniform
  presentations at .008. Direct takes 432 steps on all source and
  validation batches in order at .004, keeps one width-32 solver and
  resets its moments for the recipient fits. It tests spending the
  source budget directly. Inspect G6 on numeric and uniform lessons
  as transfer diagnostics.
* Readout 9370. Freeze all fits, then draw 28 fresh 9×9 boards per
  H=124,128,…,148. Alternate recipients by board. Use 16 search
  tapes per board with 2H nodes each and literal replay. Normalize
  scores to standard deviation 6 across surviving events separately
  on each board. Also test 3 and 9 on G0, G6, Adam, Numeric and Direct.
  This removes pure rescaling on each board, not every change in
  within-ballot sharpness. Use the usual subset pass rates and the
  largest H at 50% separately for each retry count.

Require three new @1 records by ≥0.5 points, one in the last two
transitions, ending at the best. G6 must beat G0, G1, all outer
controls and cheap alternatives including their scale checks by
≥2 points @1 and ≥1 @4, match their best @16 and move D* @1 past
all of them. No invalid accepts. No Blind or sealed evaluation on a
miss. This is a single-chain screen. Charge each Qwen arm 104,976
shared frozen tokens and time the actual computation. No claim of
equal wall time between controls, especially Direct and bare G0.

## Results

[Full paired masks, work and updates](shuttle-update-9370.json).
G6 gained 335 wins and lost 332 in the 3,136 paired attempts versus
G0. That is +0.10 ± 1.24 points @1, +0.18 ± 1.89 @4 and −1.02 ± 2.62
@16. Against Adam the @1 difference was +1.05 ± 0.99, against First
−0.22 ± 0.75 and against Third −0.32 ± 0.40. One paired SE here treats
boards as independent within (H, recipient) strata. It excludes source
and recipient training variance. All 37,516 acceptances replayed.

| Rule | @1 | @4 | @16 | D* | Readout seconds |
|---|---:|---:|---:|:---:|---:|
| g0 | 38.01 | 57.41 | 72.96 | 128/140/144 | 6.70 |
| g0_hard | 38.68 | 53.83 | 65.31 | 128/140/144 | 6.96 |
| g0_soft | 33.04 | 57.00 | 80.10 | 128/136/148 | 6.79 |
| g1 | 38.14 | 57.81 | 72.45 | 128/140/148 | 6.98 |
| g2 | 37.40 | 56.93 | 71.94 | 128/140/148 | 6.95 |
| g3 | 38.74 | 57.55 | 72.45 | 128/140/148 | 6.72 |
| g4 | 38.81 | 57.09 | 70.92 | 128/140/144 | 7.04 |
| g5 | 38.78 | 57.27 | 70.41 | 128/140/144 | 7.00 |
| g6 | 38.11 | 57.59 | 71.94 | 128/140/148 | 6.58 |
| g6_hard | 39.16 | 54.14 | 64.29 | 128/140/148 | 6.83 |
| g6_soft | 34.31 | 58.23 | 78.57 | 128/140/148 | 6.59 |
| adam | 37.05 | 56.08 | 72.45 | 128/140/148 | 6.81 |
| adam_hard | 37.69 | 52.52 | 64.29 | 128/140/148 | 6.82 |
| adam_soft | 33.61 | 57.08 | 77.55 | 128/140/148 | 7.02 |
| first | 38.33 | 56.84 | 71.43 | 128/140/144 | 6.89 |
| third | 38.42 | 57.69 | 73.98 | 128/140/148 | 6.81 |
| length | 37.79 | 56.20 | 70.41 | 128/140/148 | 6.99 |
| polar | 37.85 | 56.51 | 70.92 | 128/140/148 | 6.84 |
| scalar | 41.29 | 58.53 | 70.41 | 128/140/144 | 7.39 |
| small | 41.20 | 58.01 | 70.41 | 128/136/148 | 7.49 |
| fast | 35.81 | 57.14 | 73.47 | 128/140/144 | 6.99 |
| simple | 33.42 | 50.83 | 67.86 | 128/140/148 | 6.67 |
| ortho | 39.32 | 59.33 | 72.96 | 128/140/144 | 6.44 |
| uniform | 36.89 | 55.57 | 71.43 | 128/136/148 | 7.36 |
| numeric | 35.97 | 53.78 | 70.41 | 128/136/148 | 6.45 |
| numeric_hard | 36.45 | 51.77 | 63.78 | 128/136/148 | 6.54 |
| numeric_soft | 32.02 | 54.53 | 75.00 | 128/136/148 | 6.59 |
| transfer | 38.33 | 56.61 | 69.90 | 128/140/148 | 6.81 |
| other | 38.97 | 58.33 | 71.94 | 128/140/148 | 7.21 |
| direct | 39.06 | 58.70 | 75.51 | 128/140/148 | 7.18 |
| direct_hard | 39.89 | 56.34 | 68.88 | 128/140/140 | 6.94 |
| direct_soft | 33.77 | 58.32 | 76.53 | 128/140/148 | 7.21 |

The suffixes soft and hard set spread 3 and 9. Small and Fast vary
the G0 rate. Simple and Ortho are gradient and Polar at reset. Transfer
uses G6 with numeric features. Other uses G6 with uniformly sampled
presentations. Seconds include an allocation of common board and
feature preparation plus inference, search and replay. The single
pass took 164.79 s plus the earlier 38.37 s frozen extraction.
Shared source and reset preparation took 25.39 and 3.17 s. Actual
source fits took 1.99–3.75 s each with the same 605,404 practice
and 130,032 validation event scores. Direct uses the same source
batches as ordinary training with a wider network and no differentiation
through training. Bare optimizers skip source fits. The common
standardization uses unlabeled source features.

The scalar control ended at an effective step of 0.00419, very close
to Small at 0.004. Both beat G6 by at least three points @1 and lag
at @16. Across the final eight outer steps the paired average validation
loss **favored** Live (0.4607 vs Scalar 0.4873). A lower loss on those
marked choices did not reliably select the better procedure. Different
board sizes, changed recipient width and the use of backtracking could
also contribute. No generation moved D* @1 beyond 128. Every advancement
check except soundness failed. Keep the sealed ladder closed.

## Review follow-up from 54D–E

Independent Astra and Gemini reviews upheld the prefix property. The
small census did not exercise skipping an open fork. Two new 4×3
regressions force such a skip and check one win and one rejection
against exhaustive reducing swaps. This is limited coverage. A sparse
recency penalty remains an alternative explanation for the earlier
benefit of reacting to direct blockers.

For 54E, a post-hoc mixed-temperature policy on the saved Witness
masks gets 39.60 / 56.13 / 70.09 and 132/140/148. Give the first search
double the regular logit scale. Average over which tape i goes first.
On its failure the chance of no success in the remaining k−1 searches
is C(15−r,k−1)/C(15,k−1), where r counts regular hits excluding i.
This beats the original Live point estimates by 2.95 ± 1.18,
1.10 ± 1.26 and 0.80 ± 2.15 points, using one SE stratified by H.
The schedule was suggested after scoring. This leaves scale and
ordinary supervised training as live explanations. The earlier numeric
network still lacks its own paired Witness run. The new numeric reset
uses a different learner and cannot settle that question.

Reproduce with the 54E cache and
`python -m research.llm_rsi.phase3.shuttle_update_trial` in an output
copy without the result file.
