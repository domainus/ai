# 36B · Can a later test policy teach a fresh learner better?

Public Tier 1. [Task and finite limits](UNIQUE.md) · [Qwen panel](unique-menu-9091.json)
· [comparisons](unique_teacher.py) · [updates](unique_train.py) ·
[fresh learner](unique_reset.py) · [exhaustive check](../../../tests/test_rsi_phase3_unique_teacher.py).

## A blind grade for adaptive tests

Let the hidden public schema H be uniform among k-edge sets for each k,
with training weights w = (.25,.50,.25) on 4,5,6. Let a_k=w_k/C(E,k)
and zero outside that support. Fix past history and the new independent
random tapes. A pair of solvers sees only insert outcomes on this fresh
task. They submit schemas A and B. Put both test histories into U.
For every H fitting U, the entire interaction would repeat by induction.
Thus conditioning on U and the tapes multiplies each prior mass by the
indicator that H fits U, then divides by Z = Σ a_k V_k(U). Count
consistent k-sets V by [shortest-clause recursion](unique_law.py).
If A fits, its posterior grade p_A = a_|A| / Z, else 0. This works with
an arbitrary finite panel, including a common five-way jury.

Write Y=1{B=H}−1{A=H} and D=p_B−p_A. Then E[Y|U,tapes,past]=D.
Every contrast X computed from this information therefore satisfies
E[X(Y−D)]=0 for bounded X. In particular a fixed design ridge fit to
D is the conditional mean of the fit to Y on one fresh batch. Subtract
its conditional mean to see that the covariance saved is positive
semidefinite. For any other transcript grade L, expanding (Y−L)² and
canceling the cross term gives

    E[(Y−L)² | ·] = Var(Y | ·) + (L−D)².
    Var(Y | ·) = 0 if A=B, else p_A+p_B−D².

The extra term is observable even when the truth is unavailable. D
may cost exponential time to compute. It needs the correct sampling
law and independent new cases. The identity says nothing about
argmax bias, branch selection or performance after changing the trajectory
distribution. Training batches are adaptive. Conditioning on future
incumbents chosen with truth can reveal labels, so apply this argument
one new batch at a time.

**Prospective public check 9096.** Take 16,384 independent ten-column
schemas and compare Balance to fixed Qwen rule 22 at 20 probes. Predict
posterior mean errors within .018 each and .036 for the contrast.
Conditional on the histories the unseen schemas remain independent.
For errors of range one (two for the contrast), the bounded-mean
inequality and union bound give failure probability ≤6 exp(−2·16384·.018²)
under ideal sampling. Also predict a strict excess squared error for
cross-check acceptance in expectation on these transcripts and report
both empirical risks. This tests the grading mechanism separately from
any claim about recursive teaching.

## Learning the test procedure

One source fit (9095), six visits. Use G0 = Balance and the 32 source
programs from Qwen3-4B as a linear basis of nonlinear score edits. Each
of 1,536 new tasks per visit has two trajectories. Use the same Balance
prefix and tape. At one uniform step compare its top test with a random
Qwen program's highest different test, retaining ties when no choice
exists. The current teacher only takes over **after** that step. Each
copy updates its own schema using its own probes. It receives no target
schema, k, policy features or votes. Early stops before the cut contribute
a zero contrast. Hash the two actions and the complete learner design.

Learn from differences in the 33 features and grades. Ridge on the newest
visit (penalty 100) provides two edits to the incumbent, at scales 1 and
4. Full replay (penalty 50 per visit) provides two edits to Balance,
at scales 2 and 6. Floor the B coefficient at .5, renormalize it to one
and project other coefficients into the unit Euclidean ball. Deploy the
highest mean grade on 448 new tasks among incumbent and four edits,
first on ties. Only the change in later **test decisions** can affect
the next training labels. The optimizer, jury, student, offers and
prefix stay fixed. There is no inherited student memory or LM fine-tune.

Use exact public grading first (Strong). Then test the blind posterior
grade with the same keys, even on a failed ceiling as a grader diagnosis
only. Ordinary cross-checking is a calibration control. Smoke 9094
compared update scales at 512, 4096 and 16384 lessons. Unanchored
fits could lose most of Balance's score. These choices use development.

* Fixed, First and Qwen fit the same learner but keep the **teaching**
  suffix at G0, their G1 or fixed rule 22. Direct rule 22 also competes.
  Search runs a fixed algorithm with 12 antithetic pairs of random Qwen
  basis edits around Balance or incumbent, each on 128 tasks, then
  sends its four top scores plus incumbent to the same jury.
* Freeze all paths. Evaluate live G0–G6 and terminal controls directly.
  In a separate reset (9097), each teaches the same fresh recipient on
  just one visit. Only the suffix policy crosses. The recipient has the
  second Qwen panel, its own fresh training and jury cases, and a blank
  archive. Test its selected policy alone. Inputs to the regression must
  hash identically across teachers. This is a **single** matched transfer
  per teacher. Program panels share a language and some terms.
* New public monitor 9098 uses 11 columns, 22 tests, 1,024 schemas per
  k=3–6 and 16 tapes as in 36A. Report pass@1/4/16, D* and the practice
  optimism gap. Each arm has 6×20×(3072+2240)=637,440 available training
  probes and the same source panel, plus one recipient visit and panel
  for resets. Extra lets G0 spend the entire six-visit cap at deployment
  instead. Give the first 744 schemas per rung 32 probes and the remaining
  280 31, including every tape. In reset use G0's recipient with the same
  extra probes. Reuse identical evaluations only. Report actual probes.
  This matches test access. Counting work, elapsed time, historical
  development of rule 22 and LM setup do not have equal FLOP costs.
* In **each** of direct and reset require three new records by >.002
  on each pooled metric, terminal scores within .002 of all past maxima,
  D*≥5 and terminal gains ≥(.01,.01,0) against the best score per metric
  across all controls including G0, G1 and Extra. A failed Strong stops
  escalation. No sealed data or statistical promotion.

Run `python -m research.llm_rsi.phase3.unique_reset check` and then
`unique_train strong`, `unique_reset strong`, `unique_train posterior`,
`unique_reset posterior` under the same module prefix.
