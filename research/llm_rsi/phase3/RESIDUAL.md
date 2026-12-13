# 30B · When can a learner run its own calibration?

Public mechanism screen, key 8611. No model, private tasks or promotion.
[30A](REBUILD_RESULT.md) changed who collected the lessons. Here we
intervene directly on how the learner writes its successor and on how
it designs a test. This is a local linear model for learning a reusable
correction, with an intentionally strong direct solution.

## One revision, conditional on all past data

A fresh solver needs a vector $h$ with $Ehh^T=I/d$. Its measurements are
$Ah$ for one fixed, unknown, nonsingular real $d$ by $d$ matrix $A$.
The procedure $B$ maps measurements to a solver. Its conditional mean
squared error on a new solver is $|E|^2$ where $E=I-BA$ and
$|X|^2=\mathrm{tr}(X^TX)/d$. A test suite $T$ specifies $d$ directions
in measurement space and receives their noisy loadings on every latent
coordinate. That is an **adjoint** query. We do not assume those queries
come for free in a real solver. Require $T$ invertible and $|T|^2=1$.
Use fresh errors with independent standard normal entries $W$,

$$Y=TA+\sigma W/\sqrt d,\qquad
 B'=B+(I-BT^{-1}Y)F.$$

The procedure $F$ translates new measurements into trial solutions for
the correction. Both $F,T$ are functions of prior history only. Full
self-application uses $F=B$. Freezing replaces $F$ by an earlier version.
For known $A$ a direct inverse wins immediately. Exact measurements also
reveal $A$ on the first call. The question is what changes under noise.

**Identity.** Put $L=BT^{-1}$, $R=FA$, $C=E(I-R)$. Substitution gives
$I-B'A=C+\sigma LWR/\sqrt d$. The cross term has zero mean, and
$E_W[W^T L^T L W]=\mathrm{tr}(L^TL) I$, by pairing equal indices. Thus

$$\mathcal R=E_W|I-B'A|^2=|C|^2+\sigma^2|L|^2|R|^2. \tag{1}$$

The variance across readings is

$$4\sigma^2\|L^T C R^T\|_F^2/d^3+
  2\sigma^4\|L^TL\|_F^2\|RR^T\|_F^2/d^4.$$

Indeed the linear coefficient of $W$ is $2\sigma L^T C R^T/d^{3/2}$.
Odd moments vanish. Orthogonal changes of coordinates preserve the joint
normal density. In singular coordinates the pure noise part is a sum of
independent squares with weights $\sigma^2 s_i(L)^2s_j(R)^2/d^2$.
Each square has variance two by integrating $x^4$ against the standard
normal density by parts. This variance formula concerns the squared
residual averaged over new signals, with only the test noise left random.

**Best tests for this update.** Suppose $B$ is nonsingular. Write $S=T^TT$
and $H=(B^TB)^{1/2}$. Frobenius Cauchy applied to $HS^{-1/2}$ and
$S^{1/2}$ gives $(\mathrm{tr} H)^2\le d\,\mathrm{tr}(H^2 S^{-1})$.
Equality requires $S=dH/\mathrm{tr} H$. The minimum $|L|^2$ is therefore
the square of the mean singular value of $B$. One feasible $T$ uses the
right singular basis of $B$ with gains proportional to the **square
roots** of its singular values. Both $T=I$ and $T=B/|B|$ instead give
$|L|^2=|B|^2$. The latter equality holds also for the positive polar
factor in place of $B$. Root shaping strictly improves both if the
singular values differ, $\sigma>0$ and $F\ne0$. Scaling the noise with
each test, probing the other side of $A$, reusing readings or clipping
the result can change this ranking. With noise $TW$ the dependence on
$T$ cancels exactly.

**Who should update?** At positive noise and fixed $T$, differentiating
(1) over $R$ gives the positive definite normal equation
$(E^TE+\sigma^2|L|^2I)R=E^TE$. This is only a conditional lower bound for
a rule in this class. It uses the unknown channel. Even the optimal $T$
for (1) need not optimize a fit pooled over several revisions.
With zero noise and $F=B$, $E'=E^2$ by direct multiplication. From $B_0=I$
this gives $E_j=(I-A)^{2^j}$. If the spectral radius of $I-A$ is below
one these powers vanish, since each Jordan block entry is bounded by a
fixed polynomial in the exponent times geometric decay (nilpotent blocks
eventually vanish). At radius one or more an eigenvector over the complex
numbers precludes convergence to zero.

## Quantitative predictions before any new readings

Use $d=36$, 27 unit gains and nine gains $1/16$. For the conditional
test use diagonal $A$ and the exact zero-noise state after $j$ revisions.
The weak-mode residual is $e=(15/16)^{2^j}$ and learner gain $b=16(1-e)$.
The other 27 coordinates have gain one after any revision. A trial map
with unit strong gain and weak gain $16c$ has root-shaped risk

$$e^2(1-c)^2/4+\sigma^2 (3+b)^2(3+c^2)/64.$$

Set $c=1-e$ for Live and $c=1-(15/16)^2$ for First. First has higher
bias and smaller noise penalty for $j\ge2$. Subtract the two lines in
$\sigma^2$. [Exact arithmetic](residual.py) gives the following strict
brackets and the root noise penalty divided by the uniform one.

| Prior revisions | Noise where First overtakes Live | Ratio |
|---|---|---|
| 3 | .42359 to .42360 | .50045 |
| 4 | .13603 to .13604 | .40533 |
| 5 | .03005 to .03006 | .36331 |

At $j=5$, expect Live to win at .012 and lose at .04 and .1. The last
two conditions can penalize **both** updates relative to stopping. At
$j=3,4$ expect Live to win throughout. A useful objection is that the
reversal depends on step size. With $F$ scaled by $a$, risk becomes
$e^2(1-ac)^2/4+a^2\sigma^2 v(3+c^2)/4$, $v=(3+b)^2/16$.
The minimizing $a=e^2 c/(e^2 c^2+\sigma^2 v(3+c^2))$ gives a reduction
$e^4/[4(e^2+\sigma^2 v(1+3/c^2))]$. It strictly increases in positive
$c$ at positive noise. Thus optimal damping removes this crossing within
the stated two-gain family. This does not prescribe a usable damping rule
when the actual residual is unknown.

Use 4,096 fresh Gaussian matrices per state and noise level, paired
across all seven one-step rules. Report all means, variances and maximum
absolute standardized mean discrepancy. Require all nine raw crossover
signs and discrepancies below five for this development check. No
significance or simultaneous coverage claim.

## Six visits with no clean intermediate state

On 256 fresh uniformly rotated channels generated by orthonormalizing
nine Gaussian vectors, use all three noise levels. Start at identity.
Same suite energy $d$, reading count and paired standard errors in every
arm at every visit. Project each incremental update onto symmetric
matrices with eigenvalues in [.5,16]. Compare Live with uniform tests,
full shaping or root shaping. Also use root tests with the initial or
first multiplier fixed. They still redesign tests from their own learners.

Compare with pooling all records by least squares, solving
$(\sum T^T T)\hat A=\sum T^T Y$ and symmetrizing. Either clip to
[1/16,2] then invert, or use the exact two-gain spectrum and recover
the weak eigenspace from the nine smallest eigenvalues. For each try
both uniform and root tests designed from that arm's own latest fit.
No clean teachers enter the six-visit updates. Disclose all risks
including reversals. This is an exploratory comparison with equal
measurements, different matrix work, and a known channel family.
Even beating both frozen multipliers gives no case for a private
exam. A new task family and a reset of the channel itself would be
needed to show the procedure learned how to calibrate unseen systems.
