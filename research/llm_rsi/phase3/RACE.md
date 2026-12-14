# 50A · Let the experiment choose its own replacement

[Prediction limits](RACE_LATIN.md) · [rules](race_program.py) ·
[six updates](race_fit.py) · [public development fit](race-fit-9326.json).
One public chain. Training and development scores seen. Transfer plan before
generating 9325 or the factory panels. No sealed data.

## Intervention

Qwen3-4B-Instruct-2507 wrote [192 different programs](race-pool-9320.json)
on the Mac, 16 draws at each of six prompts twice. Each generates a
coloring, then runs four repair sweeps per vertex. The twelve prompts
reuse six instructions, with different sampling keys. The LLM is the
source of executable variations. It does not write the estimator or see
its test results. A preliminary [public screen](race-labels-9321.json)
saw *all* the programs unspliced. The best hit 169/192 versus 178 for
a hand solver. Transfer is fresh in grouping outcomes, cases and draws,
not blind to the menu.

Take consecutive groups of four programs from the first six batches.
[Crossing order, color, repair](race-grid-9322.json) gave repair alone
94.18% of the between-triple sum of squares after subtracting group
means. Instead fix the hand constructor across all programs. Select
the first, middle and final two repair instructions independently
from the four parents. [9324](race-parts-9324.json) gives respective
main-effect shares of 28.83%, 23.61%, 29.79%. Every table cell is a
real bounded repair with independently checked conflict count. A
24-group table with 96 graphs per cell is small enough to replay
thousands of choices without re-running the solver. The original order
of the candidate parts is hidden by independent level permutations.

A rule receives paired performance on a cyclic Latin sample of 16 out of
64 triples. Its three blocks score raw mean reward, within-trial ranks
and shares of ties for best (one point per tied winner). Each channel
gets eight scalar coefficients. They weight the measured score, a
measured flag, the sum of three marginal effects, the measured residual,
the weakest and strongest effects and two measures of dispersion. Scores
add. The rule can assemble an untested triple. G0 chooses the measured
winner on raw mean, with a random order of levels to settle ties.

The very same rule chooses its own edits. Each block offers the old
vector and three random unit-direction changes of size 0.85/√g. At
each of six visits hold 48 elections, each with twelve fresh draws of
a solver-selection problem from the practice table. A proposed rule
tests 16 triples on two paired graphs (reward = minus conflict count),
installs its chosen solver and earns its success fraction on eight other
graphs. The current rule receives the 16 × 12 observed rewards of its
own proposed edits. Average its 48 choices in parameter space and
normalize. No gradient, external judge of the average or keep-if-better
step. Averaging can hurt even when the individual choices help.

Fixed keeps G0 in the outer role, Once keeps G1. Both continue changing
the rule they will ship. Factor and Ordinal run fixed additive selectors
throughout. Full takes the best of all 64 edits on the twelve problems,
a fourfold information control subject to sampling error. All arms get
the same perturbations, tasks, test locations and tie order each visit.
Compute all 64 in one batch and hide 48 for sparse voters. Logical cost
per sparse arm per visit is 48 × 12 × 16 × (16 × 2 + 8) graph solves,
with reuse of the precomputed table. Swap the outer rule also at each
live parent for a one-step counterfactual holding the proposed children
fixed. Development already favors the fixed additive formula. We do
not treat the full-information trajectory as a successful ceiling.

## Public transfer

Freeze 9326. Give every shipping rule the same task of building a solver
from four different Qwen parents from the last six batches. Key 9325
uses new two-community graphs at 56, 72, 88, 104, 120, 136 vertices.
Use the first four blocks of six as the pilot pool. Draw two distinct
pilots and a new level permutation for each of 16 builds per group.
The other twelve blocks measure prediction error on conflicts and
selection with fixed deployment randomness. They also permit a full
table diagnostic after the choices. On **separate** new graphs measure
real pass@1,4,16 with independent compile-and-run attempts, keeping
the graph fixed across retries. D* is the largest size with at least
50% successes. Include the hand solver and plain steepest repair.
No adaptivity across retries. The same immutable edge scan checks all
answers. Measure optimism by projecting pilot success to the selected
cell and subtracting actual success. This is an internal estimate,
not a claim of calibration. Record false accepts at a 50% cutoff too.

Also transfer without retraining to 24 fresh seven-cell tile factories.
Three departments each fill four items of a common twelve-type order.
Each can commission one of four banks of supplier programs. A triple
pays for the union, excluding the order itself. Give the selector only
paired bills from two pilot orders, then score on 72 other orders.
Compare the mean cost, actual best bank combination and the better
informed joint compiler. No credit for beating a contractor that
always ignores sharing if direct coordination is better. Keep the four
methods per department in random order.

Direct controls at both destinations include measured-best, marginal
addition, rank, residual shrinkage and the exact corner estimators from
the proof. Compare cyclic and XOR schedules under the same permutations.
For marginal estimation, record the value of a simple mean even when
the rule selects a corner. I expect least squares to beat short cycles
on average prediction MSE because the pilot is so small. I expect
the six-visit gain over the best static selector to stay below two
percentage points. Any success would still require later record gains,
a larger D*, a better fresh successor and positive replacements against
a frozen voter. This is a diagnostic after a failed development ceiling.
It cannot authorize a sealed exam.
