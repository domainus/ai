# Fixed predictions for private credit

[Plan](CYCLE14.md) · [proof](BOUNDARY.md) · [path simulator](forecast.py) · [numerical record](forecast.json)

The public extrapolation is wrong on 19 of the 20 rows with
176 proposals and 16 of 20 with 184 proposals. For each group
the two entries below are mean correct first-residue probability
and probability of **strictly** overtaking the original favorite
after six visits. Each cell uses 32,768 independent paths under
the ideal random-stream model. The counts and hashes were
reproduced by a second process before neural training.

| Rule | Mass 176 | Lead 176 | Mass 184 | Lead 184 |
|---|---:|---:|---:|---:|
| drop | 0.33049 | 0.31879 | 0.35296 | 0.34613 |
| fresh | 0.25755 | 0.11044 | 0.27668 | 0.14389 |
| fresh_quota | 0.33983 | 0.33813 | 0.35974 | 0.35977 |
| quota75 | 0.65595 | 0.74258 | 0.69141 | 0.76907 |
| quota | 0.33182 | 0.32401 | 0.35523 | 0.34988 |
| shuffle | 0.32162 | 0.29837 | 0.33777 | 0.31726 |
| signed75 | 0.75147 | 0.99619 | 0.80129 | 0.99884 |
| signed | 0.24159 | 0.01648 | 0.25848 | 0.03259 |
| slate | 0.28610 | 0.19315 | 0.30262 | 0.21704 |
| static | 0.18772 | 0.07034 | 0.19336 | 0.07599 |

### Why counts suffice

Given the current scores the semantic proposals are independent
draws before all grading. The body has no effect on this
first-position distribution. The alias coin has no effect on
the first grade. In one slate every copy of a type has identical
rate $a/D$ with $D=32(n+5)$. For $c$ such copies, drawing
$u$ uniformly from $0,\ldots,D-1$ and computing
$\lfloor(ca+u)/D\rfloor$ gives the prescribed count. We sort
the slate and assign passes to the first such copies. This
changes the possible first-pass body target. It preserves the
law of the score update because the allocation is invariant
under permutations within each slate, including for a single
shared slate multiplier. For iid grades the simulator draws
all grade bits separately. The next projected distribution
depends only on weighted counts. Static proposals always use
the initial scores. The archives store both unweighted and
weighted counts by type and sign at each visit. They suffice
to reconstruct each simulated score path. They cannot recover
a sequence of body fits.

All wrong-favorite rows are isomorphic by renaming residues.
The simulator nevertheless draws uniformly from the public
rows in each stratum. The training loop permutes complete
slates before drawing grades and weights. Conditional on this
ordering, the disjoint sets of grade coins, private weights
and first proposal tickets give independent projected rows,
and the law on each row is invariant to this ordering.
This justifies counting $19\cdot16$ and $16\cdot16$ rows for
these predictions. It would not justify those sample sizes for
whole programs or body parameters shared across rows.

### Error budget

For gap $a$ from the largest score the simulator truncates
$2^{56}(64/65)^a$ down to an integer by exact division.
At least one integer weight is $2^{56}$. Their sum fits in
signed 64 bits. Compared to the unrounded distribution, remove
less than eight units of mass then normalize. A coupling
keeps every draw except when it falls in the removed mass,
whose probability is below $8/2^{56}$. Through at most
$6\cdot184$ proposals plus a final probability comparison,
accumulated error is below $1.3\times10^{-13}$ for either
bounded statistic. Proposals, grade counts and permutations
use uniform discrete draws under the specified PCG64 stream
model. The weighted counts are integers at most 1,472, exactly
representable even in the floating-point counting routine.
Scores differ by at most $120+6\cdot184\cdot8=8952$ and
fit in signed 16 bits.

The final binary64 ratio rounds the two integers and a
division, adding less than $10^{-15}$ absolute error.
Even sequential summation of 32,768 nonnegative values adds
less than $4\cdot10^{-12}$ to the mean by bounding the
relative product of rounding factors by
$(1-32768\cdot2^{-53})^{-1}$. Neural training uses exact
integer CDF tickets for these projected proposals and the
public row statistic comes from normalizing exact integers
with a single final rounding. Its mean uses at most 560 terms.
Float32 body projections are separately checked. They never
determine the next projected first ticket. These errors together
are below the reserved $10^{-8}$.

For a [0,1] variable the second derivative of the centered
log moment generating function is a tilted variance at most
1/4. Integration, independence, exponentiation and minimization
give two-sided error probability at most $2e^{-2m x^2}$ for
mean error above $x$ in $m$ draws. The two pieces of the
registered tolerance use this with a union over 40 tests and
separate error budgets .0025 and .0075. The six additional
margin thresholds, the competing loss prediction, and the
Holm family are separate checks.
