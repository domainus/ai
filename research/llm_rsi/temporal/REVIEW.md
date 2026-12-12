# Auditing the timing experiment

[Plan](CYCLE13.md) · [phase boundary](TIMING.md) · [finite predictions](FORECAST.md) · [inherited audit](../signed/REVIEW.md)

## What actually changes

The projected first decision has eight semantic answers and
two spellings per answer. Each input row has an additive prediction
chosen without labels. In [training](train.py) the initial proposal
multiplies its odds by (65/64)⁹⁰, about 4.0365. Only the first
residue is tilted. The conditional alias distribution and later
logits come from the warm model. Generation zero at evaluation
is the original warm Transformer. The [report](report.py)
also measures mean total variation and the difference in correct
first-action mass between those two laws on the 40 public rows.

Every input receives the same number of proposals in each visit.
The [grader](design.py) computes the preference before the first
proposal of a batch. It changes displayed answers using uniform
shifts chosen only after the proposals. The four noisy draw
streams for proposal tickets, activation, shift and grade are
separate. Corresponding arms reuse randomness. With one
activation and shift per query the latter three arrays each
have 7,200 entries. In the shared arm only the grade coins have
7,200 entries. Its presentation arrays have 40 entries each.
The reported activation count is the number of proposals to
which a requested shift applies, including random shift zero.
A time budget of 18 sevenths across six visits matches expected
activations, not realized activations or verifier error rates
on the changing proposal distribution.

The signed update uses every first decision, including after
total rejection. Score change is twice the number of passes
minus the number of proposals for each residue. Only a slate
with a pass contributes a target for first-position semantic
cross-entropy. The rest of the slate handling, the coefficient
1/2 for reference KL, the alias parameters, the residual applied
on later occurrences of the same input and the atomic inference
budget follow [Cycle 12](../signed/REVIEW.md). The additive
starting bias contributes no training call. The positive integer
storage offset remains 1,105. After subtracting the 90-point
prior, each score row has absolute sum at most 1,104.
The lottery supports a total span of 1,194. It uses exact integer
CDF intervals with refinement, including on the first visit.
The static arm resets its proposal for that decision only.
Frozen switches to the unchanged warm model after visit one.
Both continue to fit a student. Gradient uses no score projection
after the initial intervention.

### Counting compute

A dense forward at length t costs 48,128t + 256t² nominal
matrix operations. This includes logits at all 64 outputs.
Let S=506,880 for a length-ten forward and F=2,745,600 for
the sum of ten growing prefixes. A projected step uses
7,200F+(4×1,160+40)S. Gradient uses 7,200F+4×1,170S. A
supervised step uses 14,560×3S. Each is 8,064F or 22,140,518,400.
The four forwards' worth per fitted example include the fixed
reference, the student, and twice the student's cost for
backpropagation. The 40 calibration examples are padded to ten.
Inference-only search instead spends one extra full rollout
per prompt and decision for each skipped update. Cost parity
refers only to dense model work. Labels, grading and diagnostic
work are reported separately.

## Independent checks

The public sandbox stages the [producer](prepare.py) and the
training imports from previous cycles. It excludes forecast
results, exam construction, secret and scored data. The
[replay](audit.py) regenerates labels and proposal trajectories,
requires complete coverage of all 40 novel IDs in each full
supervision visit and independently maps the raw bit tickets
and all refinements into the recorded classes. It checks
presentation at the correct time, per-input multiplicity,
confusion counts, the exact signed increments, selected targets
and all masks. It refits every checkpoint and uses the inherited
[logit derivative checker](../signed/objective.py) on every
optimizer step. The checkpoint and replay share an optimizer
implementation. A common optimizer error could survive this check.

The examiner opens the [interpreter](exam.py) once and logs
both deterministic replicas. [Evaluation](evaluate.py)
freezes the warm preference before observing any reference.
The ordinary and auxiliary selectors cannot change the models.
The auxiliary [pressure channel](stress.py) reuses the first
of the 128-decision warm blocks for catalogued diagnostics and
all 128 decisions per candidate checkpoint. It uses a distinct
set of six fresh coin triples per program for the paired
diagnostic. The reverse path reuses precisely those six grade
bits. A second calculation using inverse modular shifts checks
the raw decisions before the joint cell counts. A change in
either terminal sum aborts the analysis. One replica uses
903,168 saved programs, 6,322,176 independent triples and
9,934,848 evaluations of the auxiliary grade rule. These are
separate from the ordinary deployment panels.

### Review findings included before training

Three GPT 6.3 Astra mathematical reviews attacked different
parts of the forced-score argument. Gemini 4 Neon (provider
reported the high variant) independently checked the full
draft and exact certificates. Its objections led to explicit
random starting indices, identification of the martingale
limit, independent conditional resolution uniforms, a bounded
predictable compensator and a sparse example where the integral
test fails with negative drift increments. Pairing the biases
with opposite signs proves the example without a normal
approximation. [Numerical error](FORECAST.md) now includes
CDF approximation, binary64 conversion and mean accumulation
on both sides of the comparison.

An independent GPT 6.3 Astra reviewer used an alternative
Philox simulation with 432,000 paths split evenly by row,
arm and batch size. The largest absolute disagreements with
the locked estimates were .002544 in mean mass and .005723 in
lead frequency. The reviewer tested three synthetic visits in
seven arms, including 35 modified records and incorrect static
and frozen teachers. We added an explicit coverage assertion
for full supervision. The public design samples with replacement
and the audit now rejects any missing ID.

Scoring review uncovered three ways internal consistency checks
could be insufficient. A perfect verifier's geometric sum could
round above one. At equal probabilities .4413, the width-64
calculation gave 1.0000000000000016. The [examiner](evaluate.py)
now checks agreement to 10⁻¹³ and records probability of at
least one success for both expected accuracy and acceptance.
A fabricated all-yes panel could satisfy the old vote decoder.
[Vote replay](votes.py) now draws the two count distributions
in independently specified integer units, shuffles indices,
and checks every bit, auxiliary uniform and tie coin in both
the ordinary and frozen search pools. These are reconstruction
operations using logged flags. They do not grant the selector
a label. The [inherited recount](../signed/recount.py) then
decodes all choices and stopping times.

An incorrect saved upper bound could also create spurious
rank discoveries. [Independent reconstruction](envelope.py)
matches both alias probabilities against the full logits and
subtracts either stronger valid spelling from the rival count.
Near ties are disambiguated with a repeat of the original
binary64 normalization. Residual ties use the most favorable
bound over matching pairs. Any disagreement stops scoring.
A follow-up reviewer found a near-tie edge and a row-only
change to the unique fraction that escaped the earlier checks.
These now have regression fixtures. All six [retention
inputs](retention.py) are checked against valid token strings,
conditional alias probabilities, token entropies, raw activations,
and singular spectra. The weight spectra on the candidate and
warm models are also compared against SVDs of the transposed
checkpoint matrices. The retrospective [replay](../diagnostics/panels4to12.json)
found no deviations in Cycles 4 through 12. That comparison
depends on stored truth flags. It cannot validate the interpreter
itself.

### Reproduction

Use the recorded environment and `./run.sh test`, `proof` and
`forecast`. The latter recreates the sufficient path counts in
temporary space and verifies the record if it exists.
`train` requires a clean tree and starts two sets of workers.
Commit its receipt. `freeze` repeats the forecast, audits
optimizer and proposal histories, then binds source and evidence.
Commit the freeze before `score`. A recorded opening excludes
a new primary run. Commit the receipts, summary and access
journal before `verify`. `replay` is the inherited separate
procedure for a released exam. The append-only journal
documents actions through this harness on this machine.
It cannot rule out out-of-band access.
