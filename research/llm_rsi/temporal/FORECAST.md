# Timing forecasts before neural training

[Preregistration](CYCLE13.md) · [proof](TIMING.md) · [exact probabilities](certificate.json) · [path hashes and unrounded estimates](forecast.json)

## A fixed wrong answer

For the six forced grades use independent bit probabilities
$(4,4,13,25,25,25)/32$. Enumerate all 64 words. A word with
bits $z_j$ contributes $\prod_j [z_j m_j+(1-z_j)(32-m_j)]$
units out of $32^6$, where $m_j$ is the corresponding numerator.
Mark a word if any partial sum of $2z_j-1$ is strictly positive.
Count the marks for the word and its reversal.

| Forward ever positive | Reverse never positive | Reverse ever positive |
|---|---:|---:|
| No | 76,014,288 | 569,399,600 |
| Yes | 11,429,936 | 416,898,000 |

The denominator is 1,073,741,824. Both off-diagonal probabilities
are positive. Reversal raises the probability of a lead by exactly
$2179569/4194304=0.519649744\ldots$. It preserves every terminal
score. This is a paired prediction for **fixed invalid programs**
with the preferred first residue, irrespective of the student.
It says nothing about which programs will be generated tomorrow.

## Public students after six updates

The [simulation](forecast.py) draws 32,768 independent paths for
each of 16 cells. Each starts with the wrong additive answer
90 points ahead. Mass is the probability of proposing the true
first action. Lead means its score strictly exceeds the original
favorite's. These are Monte Carlo estimates. Values printed
as 0 or 1 do not imply impossibility or certainty.

| Arm | Mass, 176 | Lead, 176 | Mass, 184 | Lead, 184 |
|---|---:|---:|---:|---:|
| early | 0.952676 | 1.000000 | 0.971418 | 1.000000 |
| late | 0.357379 | 0.824463 | 0.367789 | 0.859314 |
| steady | 0.710829 | 0.968109 | 0.760104 | 0.979431 |
| unshifted | 0.000518 | 0.000000 | 0.000358 | 0.000000 |
| full | 0.974528 | 1.000000 | 0.983826 | 1.000000 |
| shared | 0.893789 | 0.933838 | 0.920679 | 0.951294 |
| moving | 0.978567 | 1.000000 | 0.986382 | 1.000000 |
| static | 0.347058 | 0.182861 | 0.361612 | 0.228790 |

Each batch size has 18 of 20 public rows with a wrong favorite.
Sample these rows uniformly with replacement in the simulation.
The training comparison uses a fixed census, each row once per
seed. The two means have the same expectation under the law,
including the smallest-index tie break in the moving arm.
Conditional on a public prompt schedule, independent first-action
tickets and grade draws on disjoint rows give independent score
paths within each statistic. The projected first residue depends
only on integer scores. Shared Transformer parameters can affect
other positions and alias probabilities. Neither enters the
update of the scores. This reasoning uses ideal independent
stream draws. It cannot certify the random number generator.

For each visit and type, the path archive stores proposal and
pass counts. Subtract the former from twice the latter to get
the score change. In the shared arm also keep both presentation
coins. Else integrate out independent display shifts. Given a
wrong proposal the pass numerator out of 224 is $175-21l$ on
the favorite and $7+3l$ otherwise. The true numerator is 196.
The static teacher resets only its proposal distribution at
each visit. Its student accumulates the signed counts.

### Accuracy of the simulation

Write $w_i=(64/65)^{\max S-S_i}$ and
$u_i=2^{-56}\lfloor 2^{56} w_i\rfloor$. Each change to the
scores increases their range by at most one. The range thus
stays at most $90+6\cdot184=1194$. Integer exponentiation covers
the entire table. Its smallest weight is positive. The integer
sum is at most $2^{59}$, the largest count per type is 184 and
every recorded score has magnitude at most 1194. Signed 64-bit
totals, unsigned 8-bit counts and signed 16-bit scores suffice.

Let $W=\sum w_i\ge1$, $D=\sum(w_i-u_i)<8/2^{56}$.
Since $u_i/(W-D)\ge u_i/W$, the normalized distributions have
common mass at least $(W-D)/W$. Use that common part to couple
each successive proposal while histories agree. The chance of
any mismatch in 1,104 draws is below $1.23\cdot10^{-13}$. A
terminal mass adds at most $8/2^{56}$ to the expectation error.
Conditional on ideal integer draws, these bounds include the
nonlinear response of all later proposals. The strict lead
comparison uses integers. For the reported mass, each binary64
integer conversion and division has relative error at most
$2^{-52}$ and even serial summation of 32,768 nonnegative terms
introduces a factor bounded by $(1-2^{-52})^{-32768}$. The
power-of-two averaging is exact scaling. The combined absolute
error budget $10^{-8}$ is conservative.

For the training comparison, draw each first residue by refining
integer tickets until its exact CDF cell is determined. The
analysis reads each final target from its exact integer numerator
and denominator divided once in binary64. It averages 288 such
targets per statistic, with relative rounding error bounded by
$(1-2^{-52})^{-289}-1$. This and the simulation errors above
together stay below the same $10^{-8}$ budget. The actual batch
allocation alternates 22 and 23 slates from input ID 24 through
63, giving 176 and 184 draws with the same parity split as the
simulation. The audit reconstructs that allocation every visit.

### Tests

For a random variable in $[0,1]$ the second derivative of its
log moment generating function is the variance under exponential
tilting. That variance is at most $1/4$ since squared distance
to $1/2$ is at most $1/4$. Center, integrate twice and multiply
over independent samples. Exponential Markov at tilt $4r$ then
gives either tail of the mean at radius $r$ at most $e^{-2nr^2}$.
Union over 32 statistics with two tails each gives radii .012446
for the simulation and .125359 for the trained rows (rounded up).
The exact registered combined tolerance is about .137804.
Comparisons between arms may share randomness. The test is coarse,
especially for the rare failures in the early arm.

For a Bernoulli count with null probability $p$, optimizing the
one-sided exponential bound at frequency $r$ instead gives
$\exp(-n\,\mathrm{KL}(r\Vert p))$. Indeed the tilted success
probability is $pe^t/(1-p+pe^t)$, so setting it equal to $r$
gives this exponent by substitution, with limits at 0 and 1.
Union over the two tails of 28 paired-program cells gives the
registered $\log(56/.01)$ threshold, conditional on all programs
and the frozen favorite. These use independent diagnostic coins.

Two fresh processes reproduced the [forecast record](forecast.json)
including every file digest. A plain-text comparison of stdout
differed at character 13. The first process prints dictionaries in
construction order. Replay reads sorted JSON keys. A separate
replay parsed all printed numbers and matched the canonical record
exactly. No forecast, seed or threshold changed.
