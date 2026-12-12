# Retry budgets can reverse the ranking twice

This is an exploratory calculation on **retired** [Cycle 6](../hazard/REPORT.md)
evidence. The [executable certificate](retries.py) reads only the
hashed arrays of conditional path probabilities at generation five.
It uses their stored binary64 values as exact dyadic numbers. It
does not reconstruct prompts, resample solutions or invoke the oracle.
The [output](retries6.json) makes no claim about a new ladder.

## The second try matters

Given one success probability p per seed–prompt pair, the probability
all k independent attempts miss is (1−p)^k. Average this over the
1,008 pairs and subtract from one. These analytic values refer to
the same policy as the sampled pass estimates, which remain the
registered statistics. An expectation can resolve behavior at
unmeasured k under the stated sampling model.

| Arm | p below 1% | p above 90% | Mean pass@1 | Mean pass@2 | Mean pass@64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pulse | 34 | 1 | 55.37% | 71.93% | 95.89% |
| Supervised | 249 | 495 | 58.63% | 63.59% | 76.28% |
| Frozen proposer | 87 | 1 | 27.55% | 42.13% | 90.47% |
| Constant β | 16 | 5 | 60.58% | 77.47% | 98.08% |

The supervised distribution has many nearly certain successes and
many near misses with negligible mass. In particular D₂=2E[p]−E[p²].
The second moment subtracts enough to reverse the pass@1 ordering.
Constant β has the largest mean success among these four for **every**
integer k≥1 by the certificates below. Its role as a control stays
fixed. The means here are descriptive, with no inference over new
seeds or new grammars.

## Proving comparisons at unbounded integer budgets

Let x and y be the miss probabilities of two arms sorted separately
from largest to smallest. The signed pass advantage of the first
arm times the number of pairs is Σ(yᵢ^k−xᵢ^k). Sorting does not
preserve the pairing, so this calculation is for pooled means only.

**One change in sorted differences.** Suppose positive differences
yᵢ−xᵢ come first and the negative ones follow, ignoring zeros.
For positive k write each power difference divided by k as the
oriented integral of t^(k−1) from xᵢ to yᵢ. All positive intervals
are above all negative intervals, since the lower endpoint of an
early positive interval is xᵢ and the upper endpoint of a later
negative interval is xⱼ≤xᵢ. Choose any positive separator z between
the groups. Dividing the sum of integrals by z^(k−1) preserves the
sign. On each positive interval (t/z)^(k−1) increases with k except
possibly at the separator. On the negative intervals the integrand
decreases, and the orientation is reversed. The scaled sum strictly
increases. Reversing the two arms gives a strictly decreasing scaled
sum when negative differences come first. This proves at most one
crossing in either case.

- Pulse versus supervised has 418 positive and 590 negative ordered
  differences. The mean advantage is −0.03256037 at k=1 and +0.08339632
  at k=2. It remains positive for every integer k≥2.
- Pulse versus frozen has one negative ordered difference followed
  by 1,007 positive ones. Its worst valid mass is 0.000005565 versus
  0.000010004 for frozen. The exact interval signs for the mean
  advantage are positive at k=69,848 (about 4.72×10⁻⁹) and negative
  at k=69,849 (about −3.63×10⁻⁹). Hence pulse wins through 69,848
  and loses thereafter. This remote crossover is very sensitive to
  the worst pair. It would be impractical to estimate from 128 samples.
  There is no implication that it will recur elsewhere.

**Weak majorization.** Suppose all partial sums of yᵢ^r−xᵢ^r are
nonnegative for some r>0. For any threshold t, the sum of positive
parts Σ(yᵢ^r−t)₊ equals the maximum over prefix lengths j, including
zero, of Σ_{i≤j}yᵢ^r−jt. Hence it dominates the same expression for x.
For b>1 integrate these inequalities against b(b−1)t^(b−2) over
0<t<1. Direct integration gives u^b from (u−t)₊ for any 0≤u≤1.
Take b=k/r to prove the same ordering at all k>r. Strict total
difference at r implies strict inequality on an interval of small
positive thresholds. The exact partial sums at r=1 are all positive
for constant β against pulse and against supervision, and for pulse
against gradient. At r=2 they are also all positive for pulse
against supervision.

To compare constant β with the frozen proposer without a transitive
assumption beyond 69,848 attempts, the script checks their partial
sums directly as well.

## Exact scope of the arithmetic

Convert each stored p to its numerator and power-of-two denominator.
Subtract it from one in integers at the common largest denominator.
Compare sorted differences and cumulative powers at k=1,2 exactly.
For remote integer powers, represent both bounds in units of
2^(−b) with b≥160 large enough for all input denominators. Each
nonnegative multiplication floors the product of the lower integer
bounds and ceilings that of the upper bounds after rescaling.
Monotonicity proves containment by induction through repeated
squaring. Sum both enclosures, then subtract in opposite directions.
The code refuses to announce a bracket if a side's sign is ambiguous.
Floating-point sampling, hidden benchmark variance and a different
decoder are outside this arithmetic certificate.

Run `python -m research.llm_rsi.diagnostics.retries hazard pulse`
with the retained evidence. A clean checkout first needs the
archived evidence or the registered replay process.
