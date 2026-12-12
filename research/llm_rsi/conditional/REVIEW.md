# Audit of the matched-moment trial

[Registration](CYCLE15.md) · [survival](BOUNDARY.md) · [allocation](DESIGN.md) · [forecasts](FORECAST.md)

### What is held constant

For one realized slate, copies of a given first residue have
the same marginal pass probability. The [public grader](design.py)
draws a pass count by rounding the expected count, then samples
a uniform subset via random priorities. Each slot therefore
has its prescribed pass probability conditional on the list.
The privileged training arm uses true public first-action
grades. Ordinary training sees the grade bits and the proposed
residues. It never sees whether a particular bit was a mistake.

The [credit lottery](credit.py) sees counts of passes and
rejects and, for switch, pre-visit scores. It independently
samples each group's integer change. It selects slots by
relative priority within each sign of each group. Uniform
permutations of all positions in an input give independent
relative orders on disjoint subsets, since any vector of
relative orders permits the same number of interleavings.
The signs and original positions stay fixed. The learner
conserves credit within each residue except in the explicit
quota control. Unit weights and quota use the previous kernel.

At identical histories and identical graded lists, down, up,
symmetric and switch preserve the mean and covariance of the
eight score **increments**. This does not imply equality for
the normalized proposal probabilities, for all individual
slot weights, or after the arms produce different lists.
Paired arms may share random tape positions. Seeds are the
units for whole-program tests.

The [training rule](train.py) still gives the body the first
passing proposal. Only the semantic first position enters
the challenge cross entropy. All ordinary suffix decisions
depend on the Transformer body and the fitted input residual.
The common first-score offset of 8,953 in the inherited
[model](../parity/model.py) cancels when normalizing.
The trainer and independent replay now require cumulative
absolute change per input of at most the number of proposals
there. This bounds the score span by 1,284 including the
starting lead. The explicit first-position law is an important
architectural restriction. The unmodified warm model has
neither this lead nor a residual. Report both tilted priors
against the warm probabilities.

### Accounting and reconstruction

A padded length-ten sequence costs $S=506880$ nominal dense
Transformer operations. The ten prefix calls cost $F=2745600$.
Keep the [previous dense calculation](../parity/REVIEW.md)
for every intervention and baseline.

$$ 7200F+(4\cdot1160+40)S=7200F+4\cdot1170S
  =3\cdot14560S=8064F=22140518400. $$

All arms share the 128 warm optimizer steps within a seed.
For each student update the first budget covers sampling,
1,160 examples with reference and train forwards and backward,
and 40 calibration forwards. The gradient comparison has ten
additional anchors. Each supervised control uses 224 batches
of 65 labels. Frozen search adds 128 candidates on each of
63 prompts per increment. The ordinary deployment at visit
$g$ costs $g$ updates plus one deployment increment. Frozen
search uses $g+1$ such increments. Across 16 seeds one
training replica uses 9,676,800 ten-token challenge proposals
and 69,248 optimizer steps. Verifier operations, permutations,
integer arithmetic, supervision and elapsed time are separately
accounted resources. Equal dense work does not imply equal
wall time.

Before training, [the host](prepare.py) checks the locked
forecast digest, all listed source hashes and the 22 original
archive files. The three forecast files also enter the
training receipt. They stay outside the 77 staged public
worker sources. Two fresh process groups must reproduce
the same training manifest. The [freeze](experiment.py)
requires an independent re-simulation and a complete original
archive. A source-only forecast replay on a fresh checkout
can work without the archive. It cannot satisfy the original
freeze without the archive.

The [training audit](audit.py) reconstructs all labels and
the mixed grade subsets. It independently derives the integer
CDF interval of each first decision and the probabilities of
both aliases. It checks all continuation actions, log
probabilities and entropies through the ten sampled positions
with the [independent suffix routine](../parity/suffix.py).
The [weight checker](decode.py) constructs exact rational
masses and assigns slots in priority order, independently of
the sampler's integer cuts and group sorting. It verifies every
coin and total. Refit the optimizer and compare the complete
checkpoint. The gradient check uses independent derivatives
but the same framework primitives. Before opening, check
the inherited body range bounds and the projected logits
over every active first input. Require spread below 55 and
maximum pair log odds below 30.

### Measurement and failure criteria

Only the [examiner](exam.py) computes hidden correctness. It
journals every call before using the deterministic reference.
Ordinary ranking sees only noisy grades. Exact choice on
held-out programs is a privileged benchmark, excluded from
the Holm family. No held-out deployments feed training.
The [pressure study](stress.py) filters previously scored
invalid programs starting with the warm favorite. Per program
and panel size it draws one common grade vector and three
separate weight lotteries. Sorting by priority and decoding
exact rational cuts reconstructs all copies. The measured
third moments are raw moments about zero. These repeated
copies are diagnostic measurements of dependence.

The [42 predicted histograms](certificate.json) use separate
count checks with support restriction. Conditional on the
error stratum each count is binomial under the specified
independent randomization across programs. Exponential
tilting gives the two-sided bound $2e^{-n\,KL}$ as in the
[preceding study](../parity/REVIEW.md). Use at most
$7\cdot2\cdot3\cdot33$ cells. A missing stratum fails.
In particular at size 16 the three expected third moments
are $-448,0,448$ although each second moment is 32.

The [report](report.py) tests all 88 public forecasts and
all six directional predictions. The two predictions of
public harm and the prediction of a held-out pass@64 loss
are explicitly excluded from the positive directional gates.
For public probabilities use exact integer tickets. To
compare a pooled hit probability to a cutoff, round the
one-try miss probability up on a 96-bit grid, raise it to
the indicated power and round up again. This underestimates
the hit probability by at most $(k+1)2^{-96}$ by the power
derivative bound. The same absolute bound holds for the
difference of two such lower estimates. Near a threshold use
the exact rational difference. Held-out transfer uses the
exact dyadic saved path masses, a rational mean cutoff and
at least ten positive differences. Keep this separate from
the 125 Holm tests on sampled pass and coverage.

**A tension in the locked gates.** Even though the .20
tail-loss prediction is advisory, the two-sided forecast
bands require some tail damage. At size 176, applying the
registered radius to each predicted fraction and rounding
inward to counts requires at least 84 down failures and at
most 83 up failures. At size 184 the counts are at least
92 and at most 86. Thus a simultaneous calibration pass
requires at least seven more public failures below .01 on
560 pairs. The [test](../../../tests/test_rsi_conditional_counts.py)
preserves this implication. A mechanism could improve safety
and fail the forecast for doing so. Report the separate
measurements without changing any thresholds. The held-out
loss hypothesis also competes directly with winning the
endpoint comparison against up. No favorable reinterpretation
after the opening is allowed.

### Independent checks before the opening

An independent GPT 6.3 Astra simulation used Philox, a separate
synthetic domain, binary-tree proposals at 59-bit scale,
hypergeometric quota draws and exact final ratios. It ran
32,768 paths per cell. Maximum absolute discrepancies on
mass, lead, tail and hit were .003855, .007172, .010438 and
.007692 rounded up. All were within .01728 by a simultaneous
two-sample Hoeffding bound under independent random draws.
The rare events remain poorly resolved. For example, at
lead 90 and size 176, switch had one outcome below .01 in
that run and two in the forecast.

A producer reviewer checked all 17,205 grade-count pairs,
84 allocation fixtures, 2,184 boundary tickets including
721 extra words, and two full visits on four arms. It found
that broadcasting could hide missing first-probability
columns and that unused ticket arrays could have the wrong
types and shapes. Replay now rejects both mutations. The
first disposable training audit also identified a missing
random-stream import. After repair all 604,800 proposals and
the optimizer steps in a six-visit disposable run replayed.

A measurement reviewer independently reproduced the 125
contrasts, tie handling, transfer thresholds, dense accounting
and six copy laws. Its two findings motivated the pre-training
archive check and the count bound above. The independent
simulation and both source reviews used no hidden inputs.

A Gemini 4 Neon review of the four theorems reported running
as `gemini-4-neon-high`. It reproduced the numerical record
and found no refutation under the stated assumptions. It
rederived the potential bound and checked 500 full conditional
list enumerations, 200 stopped-walk embeddings, 392 integer
allocation programs, 1,676 reliable-cost programs and 5,250
third-moment vertices independently. The revised proof states
the filtration, regularity, unbounded visit indices and random
window constants. It explains why the active supporting line
has negative slope. A [scope example](DESIGN.md#why-the-pointwise-budget-matters)
and tests preserve the distinction between per-pattern and
balanced-average budgets. Rational checks now cover up to
twelve rivals. None of these small-system checks establishes
a universal theorem by enumeration.

### Reproduction

Use the recorded project environment. In this directory run
`./run.sh proof`, `./run.sh forecast` and `./run.sh test`.
A clean primary run requires the original commitments. Run
`train`, commit the matched training receipt, run `freeze`,
commit the freeze, then run `score` once. After retirement
`verify` rechecks saved evidence. The separate `replay`
command uses the released ladder and its own journal.
Neither the process sandbox nor the journal can rule out
out-of-band access by an administrator.
