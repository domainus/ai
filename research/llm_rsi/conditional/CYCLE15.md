# Cycle 15 · Equal mean and variance, different survival

[Previous private allocation experiment](../parity/CYCLE14.md)

This registration precedes the fourteenth opening and all
fifteenth neural draws. Last time the learner drew private
weights independently of grades. Now allow the learner to
read the signs before choosing a distribution of weights.
Keep each conditional expected weight exactly one. Can changing
the direction of rare updates affect useful coverage if the
mean **and the covariance matrix** of all score updates agree
on every identical graded list?

## The mathematical test

Use the finite-type softmax model in the [preceding proof](../parity/BOUNDARY.md)
with the same conditional grade bounds and deterministic
nonnegative drift cap $d_n$. For proposal list $L$ and raw
grade vector $z$, use integer weights between zero and $h$ with
mean one in every slot conditional on history, $L$ and $z$.
The current private coins remain hidden until all grades are
committed. Previous weights and signs are public.

1. For each wrong type $i$, let $g_i(z)$ be the conditional
   second moment of the weighted sign sum on the homogeneous
   list of $b$ copies of $i$. Assume these functions are fixed.
   On mixed lists allow arbitrary causal rules subject to the
   bounds above. Test the conjecture that the two sharp criteria
   in Cycle 14 persist with

   $$ R=\min_{i\ne T}\min_{\nu:\,E_\nu z=0} E_\nu g_i(z). $$

   The inner minimization ranges over probability laws on sign
   vectors, with a zero vector of marginal means. Address the
   risk that several competing wrong types could maintain a
   high probability of mixed lists indefinitely. Give an
   explicit finite-horizon bound and counterexamples to a
   minimum over individual sign patterns.
2. Maximize $R$ under a cap $v$ on the variance of total
   weight conditional on each list and its grades. Include
   deterministic total weight and unconstrained totals. For
   $h\ge2$ predict the free optimum $h(b^2+b\bmod 2)/2$
   and, with fixed total, the optimum
   $b^2-4\max_{0\le k\le\lfloor b/2\rfloor} k(b-hk)$.
   Check integer rounding at intermediate budgets. Derive
   the minimum added variance needed on reliable sign patterns
   for a prescribed protection level.
3. At cap two, preserve total credit separately within each
   proposed answer. Derive the extreme third moments at fixed
   mean and variance. Determine when they order the expectation
   of the next proposal odds, and give a limit or counterexample
   for generalizing to probabilities. Verify all formulas by
   exact rational arithmetic, including short lists, zero
   variance and ties. A finite simulation cannot verify an
   almost sure limit.

## Allocation and experiment

Use the [Cycle 14 protocol](../parity/CYCLE14.md), with the
following changes. The fresh namespace is `domainus-rsi-c15/j/x`,
seeds 1401…1416. Repeat six visits on 40 public rows with 22
or 23 slates of eight per row. Keep the rounded noisy grader
per slate and residue. Correct first residues pass with
probability $7/8$. If the additive extrapolation is wrong, it
passes at $1/2+1/[4(n+5)]$ on visit $n$. Other wrong residues
pass at $1/32$. Keep the previous body-fitting rule, alias
law, projection, exact tickets, warm deployment, six frozen
search rules and nominal budget of 22,140,518,400 Transformer
operations per update or deployment increment. The training
prior now favors the additive extrapolation by **180** points,
or **90** where indicated. The prior never needs a rule label.

For each input and each residue separately, pool the $c$ grades
on proposals of this residue across all slates in that visit.
Let $p,m$ be pass and reject counts, $s=p-m$ and $r=\min(p,m)$.
Independently draw a signed integer $Y$ for each group subject
to

$$ |Y|\le r,\quad E Y=0,\quad E Y^2=D=(c^2/8-s^2)_+/4. $$

For $Y>0$ give a uniform $Y$-subset of passes weight two and
an independent uniform $Y$-subset of rejections weight zero.
For $Y<0$ exchange the roles, using $|Y|$ slots of each sign.
The remaining slots have weight one. The total signed credit
is $s+2Y$. The mean is $s$ and the second moment is
$\max(s^2,c^2/8)$. For $D=0$ take $Y=0$.

**Down** minimizes the third moment. Put $u=\lfloor D/r\rfloor$
for $D>0$. Use support $-r,u,u+1$ with respective masses

$$ \frac{D+u(u+1)}{(r+u)(r+u+1)},\quad
   \frac{r(u+1)-D}{r+u},\quad
   \frac{D-ru}{r+u+1}. $$

**Up** reflects this law. **Symmetric** gives each of $\pm r$
probability $D/(2r^2)$ and assigns the rest to zero.
**Switch** uses down if the residue's pre-visit score exceeds
or equals the second-largest row score plus 105, up otherwise.
Use integer draws for all these rational masses. The body
target remains the first passing proposal, unaffected by
weights. Conditional covariance equality is a claim about the
score vector for the **same realized list and grades**. The
four recursive generators can produce different future lists.

| Arm | Training intervention |
|---|---|
| down | Rare negative changes, candidate |
| up | Rare positive changes |
| symmetric | Symmetric allocation |
| signed | Unit weights |
| quota | Cycle 14 quota of weight eight, ignoring grades |
| switch | Switch direction by current lead |
| down90 | Down, lead 90 |
| up90 | Up, lead 90 |
| signed90 | Unit weights, lead 90 |
| switch90 | Switch, lead 90 |
| static | Down student, original tilted first proposal law at every visit |
| frozen | Down student, frozen warm Transformer as proposer after visit one |
| perfect | Down with perfect public first-action grading |
| gradient | Initial tilt, then ordinary gradient updates with 270 anchors |
| anchor_sft | 14,560 labeled additive sequences per visit |
| full_sft | 14,560 labeled sequences including novel first inputs per visit |

On the indefinite projected recursion, predict the same
$R=b^2/8$ and eventual true victory almost surely for down,
up, symmetric and switch at either lead. Predict positive
probability of exclusive wrong proposals for the unit rule
on rows with wrong extrapolation. Record static, frozen,
gradient and supervised results as controls outside that claim.

## Quantitative forecasts

Two public pilots informed the design. A first [count
simulation](pilot.py) varied the lead and variance floor.
A second [simulation](switch.py) compared fixed directions
and lead cutoffs. At lead 180 with 176 proposals per visit,
the latter gave mean correct probability about .168 for down
and .104 for up. The fractions below one percent were .462
and .154. At lead 90 the means were about .508 and .606.
These were exploratory model-free calculations. No held-out
programs or neural trial seeds were used.

For the first eleven arms in the table, at each batch size,
forecast four outcomes on the public rows with wrong initial
extrapolation. Use the final student's correct first mass $P$,
the indicator of strictly higher score than the original
favorite, the indicator $P<.01$, and $1-(1-P)^{64}$.
Use 32,768 independent paths per arm and size, fresh domain
`c15-forecast`. Retain sufficient signed counts and score paths.
Before training freeze all 88 forecasts with source and archive
hashes. Require independent process replay, a rounding budget
below $10^{-8}$ per path and nonempty strata. For $m$ seed–row
pairs require each absolute discrepancy at most

$$ \sqrt{\log(176/.0025)/(2\cdot32768)}
   +\sqrt{\log(176/.0075)/(2m)}+10^{-8}. $$

Use exact or outward-rounded comparisons for $P<.01$.
On pooled wrong-extrapolation rows require all six directional
effects below.

| Contrast | Statistic | Minimum gain |
|---|---|---:|
| down minus up | Mean correct mass | .025 |
| down minus up | Strict lead frequency | .10 |
| down minus up | Fraction below .01 | .20 |
| up minus down | Mean first-decision pass@64 | .07 |
| up90 minus down90 | Mean correct mass | .045 |
| up90 minus down90 | Strict lead frequency | .085 |

These include a deliberate prediction of tail damage. Report
the six as a joint finite hypothesis even if some fail. The
two predictions of harm are adverse findings if confirmed.
They cannot be used as requirements for promotion.

## Sealed test and vetoes

Use a new 63-program ladder with 21 programs each at 6, 8 and
10 operations. The commitment is
`26f8a2e7834393ff9af4da2ee5c5a91860c6e1be632304c466bbe643d68c1b62`.
On analytic **whole-program** pass@1 predict down minus up
of at least .003 and up90 minus down90 of at least .03.
On analytic whole-program pass@64 predict up minus down of
at least .03. Each prediction requires the stated mean and at
least 10 strictly positive seed differences out of 16. The
third prediction is a competing loss hypothesis. Keep the
30 adjacent contrasts and all 95 endpoint contrasts against
19 unprivileged peers, one family of 125 one-sided paired sign
tests at Holm .05 with ties as nonwins. Use the four unbiased
pass estimates and coverage. Promotion requires every contrast,
the two positive mass and two strict-lead public gains, both
pass@1 transfer gains, all forecast tolerances and all inherited
vetoes including rank, diversity, calibration and gap. Loss
predictions are separately assessed, never required as wins.

In the examiner alone, keep the Cycle 14 designated error stratum
of invalid saved programs starting at the warm favorite, measured
at all seven candidate checkpoints. At each size 15 and 16
reuse one common balanced grade pattern across down, up and
symmetric. Generate it by rounding at one half in blocks of
eight and the remainder. Use independent private allocations
across the three rules. Record the full weights, signs and
random draws or lossless equivalents. Predict the exact histogram
of $s+2Y$ for each size and rule before training. Require
nonempty strata, impossible outcomes absent, and
$n\,\mathrm{KL}(\hat p\Vert p)\le\log(2\cdot7\cdot2\cdot3\cdot33/.01)$
for every positive-mass cell. Each sum lies between minus
and plus the panel size. Check mean, second moment and exact
third moment order by enumeration. At size 16 require strictly
ordered **observed** third moments on the warm stratum, down
below symmetric below up. These repeated copies cannot select
or alter any deployment decision.

Retain the sealed producer, independent audits, two fresh
training and two scoring replicas, raw evidence checks and
one append-only journal. All test results are final for the
locked ladder. Record every failure and no post-opening retuning.
