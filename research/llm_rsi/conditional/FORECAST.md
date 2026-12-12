# Forecasts for sign-dependent credit

[Plan](CYCLE15.md) · [credit law](DESIGN.md) · [computation](forecast.py) · [record](forecast.json)

These are predictions at visit six on public first decisions
where the initial favorite is wrong. The size-176 and size-184
strata have 17 and 18 such inputs, giving 272 and 288 pairs
with the sixteen training seeds. Mass is the probability $P$
of a correct first residue. Lead means that truth strictly
overtakes the initial favorite, regardless of the six remaining
residues. Tail is the fraction with $P<.01$. Hit is the mean
of $1-(1-P)^{64}$. This table makes no measurement of complete
held-out programs.

| Arm | Size | Mass | Lead | Tail | Hit |
|---|---:|---:|---:|---:|---:|
| down90 | 176 | 0.51035 | 0.53464 | 0.00000 | 0.99972 |
| down90 | 184 | 0.53149 | 0.53897 | 0.00000 | 0.99963 |
| down | 176 | 0.16727 | 0.16565 | 0.45776 | 0.68204 |
| down | 184 | 0.18628 | 0.19153 | 0.46277 | 0.66568 |
| quota | 176 | 0.09404 | 0.04492 | 0.13956 | 0.80670 |
| quota | 184 | 0.09899 | 0.05411 | 0.14542 | 0.80177 |
| signed90 | 176 | 0.57499 | 0.86694 | 0.00000 | 1.00000 |
| signed90 | 184 | 0.62462 | 0.91992 | 0.00000 | 1.00000 |
| signed | 176 | 0.04181 | 0.00000 | 0.00000 | 0.92331 |
| signed | 184 | 0.04131 | 0.00000 | 0.00000 | 0.92054 |
| static | 176 | 0.07170 | 0.03503 | 0.10172 | 0.77581 |
| static | 184 | 0.07513 | 0.04935 | 0.16568 | 0.76321 |
| switch90 | 176 | 0.60618 | 0.74774 | 0.00006 | 0.98197 |
| switch90 | 184 | 0.64607 | 0.76575 | 0.00052 | 0.97786 |
| switch | 176 | 0.17901 | 0.20718 | 0.45807 | 0.68047 |
| switch | 184 | 0.20015 | 0.23370 | 0.46143 | 0.66502 |
| symmetric | 176 | 0.14418 | 0.14462 | 0.24066 | 0.77936 |
| symmetric | 184 | 0.15610 | 0.16437 | 0.24744 | 0.76779 |
| up90 | 176 | 0.60331 | 0.70865 | 0.02377 | 0.97803 |
| up90 | 184 | 0.63701 | 0.72769 | 0.02362 | 0.97679 |
| up | 176 | 0.10380 | 0.00012 | 0.15921 | 0.80363 |
| up | 184 | 0.11303 | 0.00052 | 0.15579 | 0.80218 |

### Coupling to the first-decision experiment

The projected score update sees only the first decision,
which precedes the choice of syntax for that residue. It
does not depend on the suffix or the body target. Every
wrong-favorite row reduces by a permutation to one correct
residue, one wrong favorite and six other wrong residues.
The simulator samples the actual public row indices uniformly
within the size stratum. By symmetry the per-row expectation
equals the stratum expectation.

Given the current scores, generate all eight candidates in
each slate independently. The [reused grading function](../parity/forecast.py)
orders the first residues within each slate. On $c$ copies
with per-slot pass probability $a/D$, a uniform integer $u$
from $0$ through $D-1$ gives $\lfloor(ca+u)/D\rfloor$
passes. The placement of these passes among the $c$ copies
does not affect the two group totals. Given these totals the
[integer lottery](credit.py) samples $Y$ independently per
group. In the quota control a uniform subset of all slots is
active, so it too is insensitive in law to rearrangements.
Unit credit is deterministic. In switch, choose the direction
from scores **before** the update. Static uses the same
initial proposal scores on every visit. Store both signed
count tables at every visit. Subtracting negative from positive
weighted counts reconstructs each update exactly. Reordering
slates can change which continuation the Transformer learns.
The forecast does not describe that optimization.

Every reported expectation uses 32,768 paths. The primary
archive and a fresh-process replay must agree byte for byte.
The ideal probability calculations treat the separate seeded
streams as independent uniform draws. Within a seed, condition
on the public row order. The grade and proposal draws and the
private lotteries are then independent across rows. Restrictions
of uniform permutations to disjoint sign groups have independent
relative ranks since each vector of orders has the same number
of interleavings. Any dependence across arms or across the
four outcomes is harmless for the union bound.

### Rounding and statistical budgets

All rules conserve total score weight $b$ per visit. Including
the initial lead, score differences are at most
$180+6\cdot184=1284$. The raw and weighted bin counts are at
most 184, so even a floating-point implementation of counting
integer weights is exact. The [earlier truncation proof](../parity/FORECAST.md)
applies to the reduced score range. At scale $U=2^{56}$
floor each weight $U(64/65)^a$ for distance $a$ below the
leader. At least one weight equals $U$. Each draw can be
coupled to the exact one with mismatch probability below
$8/U$. A union bound over $6\cdot184$ proposals costs less
than $1.3\cdot10^{-13}$ in expectation for each bounded
statistic. This bounds the probability of a differing path. A single
differing path can change a zero-one outcome by one. Training uses exact rational tickets.

For the terminal tail comparison let $w$ be the floored vector.
$100w_T-\sum_i w_i$ fits in signed 64 bits. Restoring the
fractional parts changes the difference by strictly between
$-8$ and $100$. In every ambiguous case recompute it by
clearing all denominators. Equality counts as outside the tail.
The lead test uses integer scores. For mass, the final normalized
ratio has truncation error below $8/U$. Two binary64 conversions
and division add less than $10^{-15}$. In the hit calculation
successive squaring on $[0,1]$ has Lipschitz constant two.
Six squarings amplify the mass error by at most 64. Rounding
the initial subtraction, each product and the final subtraction
adds at most $128\cdot 2^{-52}$. Sequential binary64 summation
of 32,768 bounded nonnegative terms introduces mean error below
$4\cdot10^{-12}$ by the product bound
$(1-32768\cdot2^{-53})^{-1}-1$. The public training statistics
use exact tickets and at most 560 rows. Total allowances are
below the reserved $10^{-8}$.

A variable in $[0,1]$ has variance at most $1/4$ under every
exponential tilt. Integrating this second derivative of the
log moment generating function, centering and multiplying
over independent paths gives the bound $2e^{-2m x^2}$ on
absolute mean error exceeding $x$ for $m$ paths. Apply it
to simulation and to training separately over 88 comparisons,
assigning .0025 and .0075 error probability. Adding the radii
and the numerical budget gives the [registered tolerance](CYCLE15.md).
This simultaneous calibration guarantee does not guarantee
effect signs, a transfer to complete programs or a Holm win.
