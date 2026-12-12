# Six visits at a fixed verification budget

This calculation uses no paths, checkpoints, prompts or exam outcomes.
It tests the short-horizon consequences of the [phase model](BOUNDARY.md).
The public-row threshold p<1/20 is distinct from the OOD program
coverage threshold. Each row receives 80 independent slates in six
visits across all arms. Which observations influence future proposal
probabilities depends on the assignment of those same 80 slates.

## Forecast before path simulation

The intervals below round the [stored bounds](forecast.json)
outwards to four decimal places. “Small first” puts the one-slate
batch first in each consecutive pair.

| Schedule | Order | Expected correct mass | Probability below 5% |
|---|---|---|---|
| Equal pressure | Small first | [.1671, .1673] | [.7062, .7066] |
| Equal pressure | Large first | [.1872, .1874] | [.6198, .6202] |
| Weight large | Small first | [.1804, .1806] | [.3988, .3991] |
| Weight large | Large first | [.1916, .1918] | [.2991, .2995] |
| Invert | Small first | [.1578, .1580] | [.7963, .7965] |
| Invert | Large first | [.1716, .1718] | [.7553, .7556] |
| Spread | Both | [.2025, .2027] | [.3545, .3549] |

On equally many rows of each order, weighting reduces the probability
of falling below 5% by [0.31378, 0.31435] relative to equal pressure.
Spreading gives the largest expected correct mass among these four.
Thus the proposed weighting may protect the lower tail without
maximizing average accuracy.

## One-step law

Given current correct mass p, a candidate passes with probability
z=p/4+(1−p)/5. The first passing index has a geometric prefix of
rejections. Summing over the eight possible positions gives a
probability F=1−(1−z)^8 of admission. Conditional on admission,
the correct probability is w=p/(4z). Thus on B slates,

    K ∼ Binomial(B,F),       U | K ∼ Binomial(K,w),
    p' = (Bt p + cU)/(Bt + cK).

One can order slate outcomes as wrong pass < no pass < correct
pass. The good-pass probability p S(z)/4 is increasing and
(1−p) S(z)/5 is decreasing. For the first, both F and p/z
increase. For the second, 1−p and S decrease. A common uniform
therefore orders outcomes for any two starting probabilities.
In the update, deleting one bad count increases or preserves p',
adding one good count increases or preserves it, and at fixed counts
p' increases with p. The exact expected future success and the
probability of reaching p≥1/20 are increasing functions of the
current state. Each complementary functional is decreasing.

## Integer enclosure

Use grid points j/G including endpoints with G=65,536 and unit
Q=2³⁰. At each grid point, 1−F=[(16G−j)/(20G)]⁸ and
w=5j/(4G+j). [The implementation](finite.py) floors each of the
four coin probabilities independently after multiplication by Q,
using arbitrary-precision integers for the eighth powers. On a
given coin the integer recursion

    m'ₖ = floor((yes mₖ₋₁ + no mₖ)/Q)

starts at m₀=Q, uses zero outside the row and gives lower bounds
on Q times each exact binomial probability by nonnegativity.
Multiply the two tables for K and U given K, divide by Q and floor
again. These branch weights are subprobabilities. Do not renormalize.

Start from the four exact terminal functions p, 1−p, 1[p<1/20]
and 1[p≥1/20]. At a branch, first round Gp' down for increasing
functions and up for decreasing ones, using integer divisions.
Monotonicity of the **exact** remaining value justifies this step.
At the resulting state substitute the computed lower bound, multiply
by the branch weight and sum. Flooring after division by Q again
preserves a lower bound. The stored lower tables need not be monotone.
At the exact start j=G/8, one minus the complementary lower bound
gives the upper bound. The event uses the strict inequality even
in cases of exact equality with 1/20.

A binomial update is at most Q² because the two coin weights sum
to at most Q. Branch probabilities sum to at most Q in their stored
units. Every inner product is nonnegative and ≤Q²=2⁶⁰, within
signed 64-bit range. The grid numerator before division is at
most 43·(2·6+7)G for the registered schedule. Repeating the forecast
at G=8,192 gave intersecting enclosures in all 14 cells. Smaller
public checks enumerate every ordered ternary outcome tree at
all 33 starting points for three two-step schedules.

## Sample checks

[Path simulation](trial.py) uses the two sequential binomial draws.
Starting at numerator 1 and denominator 8, write c=u/v. On each
branch use

    n' = Bt v n + u U d,      d' = (Bt v + u K)d.

The implementation checks the worst-case denominator times 20
against signed 64-bit range before every update. Thus the event
test 20n<d is exact given the sampled counts. NumPy uses binary64
parameters for the binomial draws. The interval prediction concerns
ideal independent draws. No claim is made that deterministic PCG64
or the numerical binomial implementation is an exact probability
space. Count streams, block order and reconstructed statistics
are checked separately.

For the mean and low-probability fraction the observations lie
in [0,1]. [The bounded moment argument](../aliases/MOMENTS.md)
gives a two-sided tail ≤2 exp(−2nt²). Union over 14 statistics
gives the registered band for distance to the predicted interval.
The neural public-row test has a separate family and assumes
independent draws between rows with the first-position law isolated
from the shared body. Neither band covers contextual OOD transfer.
