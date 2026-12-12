# Cycle 9 · independent challenges and pre-opening checks

## Scope of the reversal

Two independent reviewers (gpt-6.3-astra and a provider reporting
gemini-4-neon-high) checked the [periodic proof](BOUNDARY.md).
The review led to an explicit history for predictable choices,
the finite-time integrability and crossing details, an all-persistent
case and an unconditional change of law on finite cylinders. One
reviewer derived the strict lower-winner test and showed that
pathwise drift control on the original process alone is inadequate.
Both checks now appear in the proof.

A useful counterexample from review limits the intervention. Set
widths to 1 and 8, batch powers to 1 and 2, and total pressure to
six. Keep pass probabilities 1/5 and 1/4. For a wrong winner
with c_large=x the two exclusion margins from the winner test are

    d−1−x S_large(1/5)/8,      d−2,
    d=[(6−x)/5+x F_large(1/5)]/2.

The first expression is negative throughout 0<x<6. The second
crosses zero at 546875/123482. Thus weighting the large batch
*creates* a possible wrong winner when moving from (3,3) to (1,5).
The [exact test](../../../tests/test_rsi_cadence_law.py) checks
both margins via their maximum and the equality case. Likewise, at
constant power 3 on both phases one can double the registered
balanced search width to 16 and halve the number of slates. The
candidate count stays fixed, while d rises above 3. The protection
depends on how the proposal budget is spent. It also depends on the
visit-based β schedule. Cumulative example weighting is a different
update.

## Finite prediction and observed counts

The [forecast](forecast.json) and [simulation code](trial.py)
were committed at `398152d` before any registered path draws.
All 14 sample measurements fell within their [bands](INTERVALS.md).
Independent public review reproduced both exact certificates,
checked the finite grid with a different 80,000-cell numerical
recursion, and estimated the six unequal schedules by enumerating
count transitions, giving a mean low-mass reduction of .31405547
within the certified interval. Enumeration with numerical pruning
is a cross-check. The stored interval is the integer certificate.

| Schedule | Order | Measured mean p | Measured fraction p<.05 |
|---|---|---:|---:|
| Equal | Small first | .16698 | .70631 |
| Equal | Large first | .18743 | .61989 |
| Weight | Small first | .18096 | .39842 |
| Weight | Large first | .19176 | .30083 |
| Invert | Small first | .15829 | .79589 |
| Invert | Large first | .17070 | .75598 |
| Spread | Both | .20282 | .35321 |

The [record](trial.json) uses 262,144 independent paths per cell.
The observed difference was .3134765625. The largest distance
from a predicted interval was .001345 or less. Path counts and all
statistics matched a fresh replay. The exact inequalities govern
the expectation. A finite sample can fall outside those intervals.

## Public projection and first position

A reviewer found a positive-probability path ending exactly at .05
and a nearby atom at 1174571/23493888. An error below .00001 in
p can change the threshold decision. Every fitted first-position
row therefore stores all eight integer numerators under a common
denominator given by their sum. The prior is eight ones at visit
one. Subsequently the exact *previous* table is the prior. No
true state is needed to update it. With b slates and c=u/v write
n for the vector, D=Σn and J for the vector of admitted counts.

    n' = tbv n + u D J,        D' = (tbv+uK)D.

Before updating, bound 20D' by 20D(tbv+ub) and check signed
integer capacity. Validate every update with Python integers and
reconstruct the public correct mass independently from all six
count pairs. Use the strict integer inequality 20n_correct<D.
The observed transfer improvement must reach 16 of the 320 focal
rows in addition to the 14 comparison bands. Finite-precision
sampling below the resolution of the generator is not certified.

The direct first-position distribution and the underlying neural
logits serve distinct roles. The projection preserves the conditional
alias law, shifts contextual logits at all novel positions and uses
the normalized integer state directly at novel position one. Alias
probabilities enter the token law only after determining the semantic
residue. The body still uses the old neural KL reference (archive
field `body_prior`) as in Cycle 8. A synthetic counterexample
erased all offsets but retained a perfect first-position table.
The [public probe](audit.py) separately measures the actual model
with and without its first-position override and stores both
40×16 laws for every warm and trained checkpoint. A table win
can demonstrate the count law. It cannot show transfer to a
contextual composition on its own.

## Controls and preflight

A second public implementation review reconciled all 960 synthetic
integer updates, 80 terminal count histories and 5,406 adaptive rate
combinations. The adaptive statistic is the number of slates with
at least one pass, initially 450. The noisy channel uses one binary
verdict per proposed first action. Deployment uses the independent
whole-program panel used in Cycle 8. In particular, a small
deployment gap would say little about the weak training verifier.

All schedules allocate 900 slates per visit. Each focal row gets
80 across six visits and each comparison row gets 190. Projected
training costs 7,200F+(4×1,160+40)S per generation. Gradient-only
and supervised costs are 7,200F+4×1,170S and 3×14,560S. These
and 63×128F each equal 22,140,518,400 dense operations. First-step
probe passes, verification, label acquisition, table arithmetic and
wall time are separate. All ordinary deployments are matched to
seven frozen-model proposals per decision by generation six.

An adversarial scoring review supplied fabricated analytical scores
and bounded flags that a check of integer contrasts alone accepted.
[Additional checks](check.py) now rebuild the generation-wise analytic
means, strict discoveries and the candidate's observed and expected
pressure results from immutable arrays. These also ran on the
retired Cycle 8 data. Restore every checkpoint in preflight, including
supervised controls. The [public tests](../../../tests/test_rsi_cadence_train.py)
include malformed records, a synthetic full 16×97-cell schedule,
control budgets, alias channel checks and a separate sandbox probe.

Use `./run.sh test`, `proof`, `simulate` and
`python -m research.llm_rsi.cadence.finite` in the registered
environment. On a clean checkout run `train` once, commit the
evidence manifest, run `freeze`, commit its lock, then `score`
once. Use `verify` on retired evidence. Local archive directory
`artifacts/c9/` holds the raw paths, training and evaluation files.
