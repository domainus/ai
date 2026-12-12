# Six updates before neural or sampled evidence

[The registration](CYCLE10.md) fixes N=8, c=1, initial correct
probability 1/8 and a constant B of either 22 or 23 per public
row. The forecast is for the fitted semantic mass after six
visits. Entries pool equal numbers of even and odd input IDs
only when explicitly combined. Bounds below round the
[integer evidence](forecast.json) outwards.

| Route | B | Mean correct mass | Chance of mass ≥ 1/8 |
|---|---:|---:|---:|
| Alternate | 22 | [.20171,.20183] | [.85769,.85788] |
| Alternate | 23 | [.20178,.20189] | [.86135,.86214] |
| Fresh | 22 | [.18673,.18684] | [.80976,.81026] |
| Fresh | 23 | [.18679,.18690] | [.82121,.82247] |
| Shared | 22 | [.11305,.11314] | [.35762,.35832] |
| Shared | 23 | [.11305,.11315] | [.35631,.35703] |
| Half shared | 22 | [.15431,.15442] | [.66847,.66912] |
| Half shared | 23 | [.15435,.15445] | [.67417,.67483] |
| Two thirds shared | 22 | [.13984,.13994] | [.57557,.57627] |
| Two thirds shared | 23 | [.13986,.13997] | [.57899,.57971] |

## Why outward rounding is valid even when drift reverses

Take the word probabilities [derived here](BOUNDARY.md). Draw
K∼Bin(B,F) and then U₊|K∼Bin(K,T/F). Every slate is independent
including its setting word. This gives the complete update law.
It depends on p through a correlated first-pass decision.

To compare different *p* at a fixed route, use the same setting
word. At a position in setting i an independent uniform variable
chooses among false pass, no pass and true pass in that order.
The lower interval has length (1−p)fᵢ, the upper interval p aᵢ.
Hence a higher p weakly increases each mark in this coupling.
Changing one mark upwards can only raise the first non-reject mark
(with no pass intermediate). This holds even when δᵢ<0.
Deleting a false admission decreases the update denominator
without decreasing its numerator, while adding a true admission
increases both by the same amount. At fixed counts p' increases
in p. Consequently the exact future probability of reaching
1/8 and the exact future mean are nondecreasing. This argument
does not order different routes at the same p.

At each of G+1 grid points j/G compute F and T as rational
polynomials. [The implementation](finite.py) clears denominators
after substitution of j/G, then evaluates with Python integers.
Floor F, 1−F, T/F and 1−T/F separately in units of 2⁻³⁰. The
[integer kernel](../cadence/finite.py) uses the two subprobability
binomials to lower-bound expectations. For each branch round the
next state down for the mean and retention and up for their
complements. Apply this comparison to the **exact** future
functional first. Then substitute the nonnegative table lower
bound, multiply by the lower branch weight and floor. The
tables themselves need not be monotone. The [overflow and
induction checks](../cadence/INTERVALS.md) apply with smaller B.
The widest interval on the first grid G=32768 was .002588
(rounded up), missing .002. Doubling to G=65536 brings it to
1339533/2³⁰ < .001248. No trajectories were sampled to choose
precision.

## What can be compared

Each projected first-action semantic probability is stored as
the ratio of integer counts. Check retention with 8 times the
numerator against the denominator. No tolerance is applied to
the event. For instance K=16 and U₊=2 in every visit leaves
mass exactly 1/8 and has positive probability. The model's
first semantic proposal uses the ratio itself. The contextual
body is measured separately. A 10⁻⁵ logit-fit check alone could
never justify the threshold forecast.

For the five fixed routes, condition on public prompt order.
Within a route, the random positions assigned to different rows
are disjoint. Their first-action semantic draws do not depend
on any shared body parameter or past alias draws. Independent
settings are drawn for each slate. The 20 rows of either size in
each seed thus give 320 independent trajectories per statistic
under the ideal stream model. Streams can be shared between
arms, not between slates within an arm. With observations in
[0,1], the [bounded moment argument](../aliases/MOMENTS.md)
gives two-sided tail 2 exp(−2nε²) for the mean. Summing over 20
quantities gives the registered band. This analysis concerns
ideal independent coins. Reproducible finite-precision draws
and replay checks do not certify a pseudorandom generator as
a source of mathematical independence.
