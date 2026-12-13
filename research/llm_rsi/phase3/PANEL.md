# 34E · An accurate test panel can hide six directions

Public design check. [Experiments](panel_design.py),
[exact certificate](panel_certificate.py), [noise law](panel_noise.py),
[trial](panel_trial.py). Same SQL jobs as [34D](EFFECT.md). This
is a limit on one family of tests. The designs are fixed controls.

## Which error is small?

A trial calibrates b of n streams. A report needs the right bit
for each of its r unresolved streams among u = n − b. Use a list
of m fallback guesses for the u bits. Measure success by the fraction
of correct rows on that report. The target is the mean under fair
independent fallback, p = 2⁻ʳ. No access to outcomes between guesses.
The losses below are squared deviations from p.

Take a uniform r-set and uniform true word. For a fixed panel let
aᵢⱼ be the number of columns where rows i,j agree. Both rows score
one with probability p C(aᵢⱼ,r)/C(u,r). Summing squared scores,

    risk = p/m² [m + 2 Σᵢ<ⱼ C(aᵢⱼ,r)/C(u,r)] − p².             (1)

For even m, each column adds at least 2 C(m/2,2) agreements, with
equality exactly when balanced. At fixed sum, moving one unit from
a high value to a lower one at least two away cannot increase the
sum in (1). The forward differences C(a,r−1) are nondecreasing for
r ≥ 1. So the integer lower bound takes total 2u C(m/2,2) and
divides it as evenly as possible among the pairs. The constant
r = 0 case costs zero.

When m is a power of two and u a multiple of m−1, index rows by
binary vectors, columns by equal copies of all nonzero binary vectors.
Entries are dot products modulo two. Every column is balanced and
every distinct row pair agrees in (m/2−1)u/(m−1) positions. Scramble
columns uniformly and flip each by a fair independent sign. This
makes risk identical for *every fixed* subset and truth word.
No randomized design can beat the lower bound on average, so this
is minimax for every r simultaneously. No adaptive or outcome-aware
choice of the target. At m=8,u=28, the first three minima are
0, 1/144 and 55/7488. Enumerating 4,096 panels at m=4,u=3 checks
the formula over every r. A panel on 48 streams with six or seven
copies per column also attains the rounded bound, by deleting one
column from the 49 construction.

## The price of sharing the panel

Take m≥4 as above. A single m × n array supplies the columns for
every trial in a schedule. For sign column vᵢ in {−1,1}ᵐ let
P = I − 11ᵀ/m and Zᵢ = vᵢvᵢᵀ − m P/(m−1). Flatten each Zᵢ
into a row of Z. Let X be the M × n binary matrix of unresolved sets.
Assume each used column balanced, required by singleton optimality.
Each ||Zᵢ||² = m²(m−2)/(m−1) by expansion using Pvᵢ=vᵢ.
Unused columns can be chosen balanced without changing any risks.

For a pair i,j of unresolved streams, the centered test response
is the product of the two true signs times vᵢᵀvⱼ/(4m). Expand
each bit match as (1 + true × guess)/2. The two linear terms
cancel by balance. Thus for a row x, averaging squared error over
its pairs amounts to taking the squared norm of Σ xᵢ vᵢvᵢᵀ, removing
u m² for the diagonal terms and dividing by 16 m² u(u−1). Its
projection on P is always u m P/(m−1), attained alone by the above
construction. Hence the **exact excess over the optimum**, averaged
over trials, is

    ||XZ||² / [16 m² u(u−1) M]
       ≥ λmin(XᵀX) n(m−2) / [16 (m−1) u(u−1) M].            (2)

All matrix norms are Frobenius. Apply the least eigenvalue inequality
to every column of Z. The coefficient is sharp. Take n>u both
multiples of m−1, use all u-sets and a tight panel over n. Then
1ᵀZ=0 and XᵀX has a positive constant off-diagonal, constant diagonal
and the least eigenvalue on the whole zero-sum space.

At zero excess, XZ=0. On any one optimal trial the selected vᵢ
span the m−1 dimensional range of P. From them take a basis. Its
outer products are linearly independent by evaluation on the dual
basis. Subtracting one common matrix decreases rank by at most one.
So rank(Z) ≥ m−2, rank(X) ≤ n−m+2. Subtracting the row mean
loses one more dimension since all row sums are u. Thus **at most
n−m+1 independent contrasts** of additive stream effects can be
observed. For general nonlinear effects this is a design restriction,
not a bound on the quality of every estimator.

For n=48,b=20,m=8,M=69 this gives 41 of 47. With each partition
leaving four unresolved per group, [exact minors](panel_certificate.py)
attain 41 with one panel and 47 with two. Both have zero excess.
The two-panel unresolved Gram has least eigenvalue above 2.
One panel serving those same rows must pay positive excess by (2).
Full rank does not guarantee a better conditioned fit. The unpartitioned
exchange schedule has least eigenvalue above 6.

## Prediction before running public 9041

For each report pair of size k sharing z streams, write c for the
number unresolved in common, t for the unresolved in their symmetric
difference. In a random trial of size u=28, its probability is

    C(z,c) C(2k−2z,t) C(48−2k+z,28−c−t) / C(48,28).

Every row of each schedule has this marginal after permutation.
Conditional on membership, let q(c) be the agreement probability
of two uniformly chosen distinct guess rows on all c coordinates.
For iid guesses q = 2⁻ᶜ. For independent balanced columns use
(3/7)ᶜ. Under independent global panel assignment use
[3 C(20,c) + 4 C(21,c)] / [7 C(48,c)]. For fresh or partitioned
28-column panels use C(12,c)/C(28,c). In the partitioned case,
conditional on the single unresolved set, the random permutation
still acts uniformly inside it. No conditioning on the other trials.

Independent sign flips give joint success probability 2⁻⁽ᶜ⁺ᵗ⁾
when the rows agree there and zero otherwise. Counting eight equal
and 56 distinct ordered pairs yields the mean conditional covariance
of the two forecast errors

    2⁻⁽²ᶜ⁺ᵗ⁾ {2ᶜ [1 + 7 q(c)] / 8 − 1}.

Average over (c,t), then all ordered pairs including the diagonal
to predict MSE of the **scalar practice reward** from just its report
overlaps. This law concerns single trials. It permits dependence
between trials and says nothing about post-selection error.

Use 24 installations per size 2–9, 16 restarts, 69 experiments and
one final check, 32 practice and 32 disjoint client reports. Same
fixed ridge fit and fresh final fallback for all arms. Blind gets
eight guesses per trial including the last. Exact gets mean rewards
as a ceiling. Compare independent calibration sets to an exchange
design reducing squared Gram norm by swaps. Within partitioned designs
swaps preserve the number per group. All designs get the same trial
count. Schedule construction and wall time vary. At least one actual
SQLite check per arm per size. No training or access to sealed tasks.

* All eight noisy cells must match predicted pooled MSE within
  15% relative. This is a practical screen, no independence claim.
* Forecast a gain of at least four points in mean client success
  (exact fallback average) from random raw to exchanged shared.
  Expect at least one point from one partition to six, and less
  than one point absolute difference between shared and fresh.
  Record pass@1/4/16 from realized outcomes, D* at half, final
  practice gap and broken certificates separately.
* Choosing predictions used a development check on 9040 with random,
  balanced and four code variations. That check saw 37.33% random raw,
  44.16% exchanged shared and 43.98% fresh. Favoring strong early
  effects in the remaining tests gained under one point with balanced
  errors and did not improve exact feedback. No selection on 9041.
