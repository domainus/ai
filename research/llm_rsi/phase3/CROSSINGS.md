# 27C · A teacher can consistently reward imitation

A single set of scores can teach at its own strength if we account
for how the proposed update reacts to the scores. For a hard rule
the response can come *entirely* from rare changes of mind. Missing
these changes can reverse the ordering with probability tending
to one even as the number of examples grows.

## The two evaluations

Keep the Gaussian setting of [27A](ROTATION.md). Independent
standard normal arrays $Y,U,Z$ give teacher scores $H=cY+sU$,
$s=\sqrt{1-c^2}$ for fixed $0<c<1$. Draw a finite graph $A$ from
$Y$ with independent randomness. The program $f(H,A)$ returns
coefficients for a sum of descriptors. Write $E=(Y-cH)/s$.
Our target is $\mathbb E[f(H,A)\cdot E]$. As before this measures
linear evidence in the residual direction. It does not rank final
solve rates by itself.

Use both signs of the *same* independent dither on the *same*
graph. With $0<\gamma<1$, $\alpha=\sqrt{1-\gamma^2}$, let
$f_\pm=f(\alpha H\pm\gamma Z,A)$. The paired grade is

$$
 R_\gamma= H\cdot(f_++f_-)/2
 -\frac{\alpha}{2\gamma} Z\cdot(f_+-f_-).
$$

It is the average of two [27A](ROTATION.md) grades divided by
$\gamma$. Both inputs have strength $r=\alpha c$. Let $X$ have
that input law and $E_r=(Y-rX)/\sqrt{1-r^2}$. Then

$$
 \mathbb E R_\gamma=
 \frac{c}{\sqrt{1-r^2}}\mathbb E[f(X,A)\cdot E_r].
$$

Indeed the projection of each complementary score onto the
residual is $c\gamma/\sqrt{1-r^2}$. For bounded $f$ continuous
away from a finite collection of hyperplanes, the right side
tends to $(c/s)\mathbb E[f(H,A)\cdot E]$ by dominated convergence.
This need not equal the expected pointwise limit on the left.

## Where a small perturbation loses the signal

Work in fixed dimension. For each graph let $f$ be bounded,
continuously differentiable with bounded derivative in each open
cell of a fixed finite arrangement of distinct affine hyperplanes.
Use the union of the arrangements of the finitely many possible
graphs. Write $J=f_+-f_-$ on a face for its jump in the direction
of the chosen unit normal $n$ (here $+,-$ mean traces from the
two sides). They exist by the derivative bound. Ignore lower
dimensional intersections. With $\phi_d$ the standard normal
density and $p_a(h)=P(A=a\mid H=h)$ use $d\nu_a=\phi_d p_a\,dS$
on each face, with Euclidean surface measure $dS$.
Use the continuous version from $Y=cH+sE$, i.e. integration of a
bounded graph kernel against a translated Gaussian. This is
continuous by dominated convergence on bounded sets of translations.

**The missing term.** Summing over faces and graphs,

$$
 \frac c s\,\mathbb E[f\cdot E]
 =\mathbb E[H\cdot f-\operatorname{div} f]
 -\sum_{a,F}\int_F n\cdot J\,d\nu_a .                         \tag{1}
$$

To derive it, $E=(sH-U)/c$. Conditional on $Y,A$, integrate
$U_i f_i(cY+sU,A)$ against the Gaussian density. Its first factor
times the density is minus the density derivative. Split each
coordinate line at crossings. Boundary terms at infinity vanish.
The ordinary derivative contributes $s\,\partial_i f_i$ inside
cells. The crossing contributes the signed jump times the density.
In $H$ coordinates the factor from scaling is $s$, and projection
from surface to the other coordinates contributes $|n_i|$. The
sign of the crossing restores $n_i$. Average over $Y,A$ and sum
coordinates to get (1).

For smooth programs with no jumps the estimate from one pair has
bounded variance uniformly down to zero noise. Indeed
$\|f_+-f_-\|\le 2L\gamma\|Z\|$ for global Lipschitz constant $L$,
and almost surely the limit is $H\cdot f-Z^\top Df\,Z$. It has
the mean of the first term in (1) by independence of $Z$. The
bound by $C\|H\|+L\|Z\|^2$ gives convergence also in mean square.

**Exact singular variance.** For programs with jumps,

$$
 \lim_{\gamma\downarrow0}\gamma\operatorname{Var}(R_\gamma)
 =\frac1{\sqrt{2\pi}}\sum_{a,F}\int_F
    (\|J\|^2+(n\cdot J)^2)\,d\nu_a .                          \tag{2}
$$

For a plane $n\cdot h=t$, a crossing requires
$|\alpha n\cdot H-t|\le\gamma|n\cdot Z|$. Parameterize
$H=h_\parallel+n(t+\gamma u)/\alpha$, $|u|\le|n\cdot Z|$.
The volume element is $\gamma/\alpha$ times $du$ times tangential
volume. Away from intersections a crossing then contributes
$\operatorname{sign}(n\cdot Z)J$ to $f_+-f_-$ in the limit.
Two intersecting planes both crossed have probability
$O(\gamma^2)$ even weighted by any fixed polynomial in $\|Z\|$,
by the bounded two-dimensional projected Gaussian density and
the two interval widths for fixed $Z$. Parallel distinct planes
require $\|Z\|$ of order $1/\gamma$ and have a smaller tail.
The first term in $R_\gamma$ and the second on no crossing have
bounded second moment. Their contributions to (2) vanish, also
for the mixed product by Cauchy–Schwarz since the crossing term
has second moment $O(1/\gamma)$.

In the crossing integral the tangential Gaussian density times
$C\|Z\|^2$ dominates before integrating $u$. Its interval length
is at most $2\|Z\|$. Thus the limit from that face is
$\tfrac12\mathbb E_Z[|n\cdot Z|(Z\cdot J)^2]$ integrated against
$\nu_a$. Decompose $Z$ into independent normal and tangential
parts. The first and third absolute moments of a standard normal
are $\sqrt{2/\pi}$ and twice that, by substituting $x^2/2$ in
the positive half-integral. This gives (2) since the mean stays
bounded. Even a purely tangential jump adds variance, though its
correction to the mean is zero.

**Sampling boundary.** Take $N$ independent boards, each with its
own dither, and let $\gamma=\gamma_N\downarrow0$. If $N\gamma$
diverges, (2) and Chebyshev give consistency for (1). If $N\gamma$
vanishes, the union bound on crossings makes the entire sample
miss all jumps with probability tending to one. Setting crossing
observations to zero leaves uniformly bounded second moments.
The mean converges to the smooth term alone by dominated convergence.
Therefore any fixed comparison with nonzero means of opposite sign
in (1) and its smooth term is consistently **reversed** in this
regime. For discontinuities no common nonzero gap is assumed over
a growing menu.

At $N\gamma\to\lambda\in(0,\infty)$ one gets a random surface
correction. Sample a Poisson number of points of intensity

$$
 2\lambda |n\cdot z|\,\phi_d(z)\,dz\,d\nu_a
$$

on the disjoint union over faces and graphs. Subtract the sum of
marks $\operatorname{sign}(n\cdot z)z\cdot J/(2\lambda)$ from
the deterministic smooth term. This is the limiting law of the
sample mean. Indeed, ignore multiple crossings by the preceding
bounds. The same change of variables, now with a bounded continuous
test function of a mark, gives $N$ times the crossing law converging
to the stated finite intensity and mark law. For a crossing
probability $q_N$ with $Nq_N\to m$, the binomial probability of
each fixed count $k$ tends to $e^{-m}m^k/k!$ by expanding the
product and using $N\log(1-q_N)\to-m$. The sum of probabilities
of larger counts is bounded by $Nq_N/(k+1)$. Given the count,
marks are independent draws from the conditional law. The smooth
term converges in probability by the same truncation as above.
This proves the limit, including the zero-intensity case.

### A fully calculable wrong choice

One coordinate, graph bit $A=\operatorname{sign}Y$.
Compare copying $f=\operatorname{sign}H$ and reporting $g=A$.
At any input strength $r<1$ the residual utility of the copy
is zero by independence. The graph bit gives
$\sqrt{1-r^2}\mu$, $\mu=\sqrt{2/\pi}$, by conditioning on $Y$.
For the *copy minus graph* paired grade the mean is $-c\mu$ at
every $\gamma$, but the smooth term alone is $(1-c)\mu>0$.

Write $\alpha=\cos\delta,\gamma=\sin\delta$. The joint normal
$(H,Z)$ has uniform angle independent of radius, whose density
is $x\exp(-x^2/2)$ on $x>0$, by polar coordinates.
The copy grade is $|H|$ if $\alpha |H|>\gamma |Z|$, and
$-\alpha|Z|/\gamma$ otherwise. The second event has probability
$2\delta/\pi$. Integrating the squared grade over a quadrant and
using mean squared radius two gives its variance (mean zero)

$$
 \frac4\pi\left[
 \frac\pi4-\frac\delta2+\frac{\sin 2\delta}4
 +\cot^2\delta\left(\frac\delta2+\frac{\sin 2\delta}4\right)
 \right]\sim\frac4{\pi\gamma}.
$$

Without a crossing the average copy grade is at least the graph
grade, so strict correct selection has probability at most
$1-(1-2\delta/\pi)^N$. At the critical scale it tends to

$$
 P\!\left(\sum_{j=1}^K L_j>\lambda(1-c)\mu\right),
 \quad K\sim\operatorname{Poisson}(2\lambda/\pi),                \tag{3}
$$

with independent radii $L_j$ as above. The conditional angle on
a crossing tends to the vertical axis, so the normalized loss per
crossing tends to $L_j/\lambda$. The threshold is positive and the
only atom of the sum is zero.

## A new teaching decision on the network generator

Take a [16-site board](TWINS.md), $m=16$ options per site. For
each site put $v_i=e_i-\mathbf1/m$ and $i=\arg\max H$. Compare
unconditional copying $v_i$ with abstaining (returning zero)
when the chosen option's degree is below a threshold. Use *abstain
minus copy*, $f=-B_i v_i$, with $B_j=1[d_j\le L]$. Average grades
over sites. All options are scored, independent of success. This
tests evidence acquisition. The solver in 26C used soft voting
on timeouts and did not use this veto.

Let $b_1$ and $b_0$ be the probability of a low degree for a
preferred and another option respectively. Given all true and
teacher scores, the degrees have laws
$(k-1)+\operatorname{Bin}((k-1)(m-1),p)$ and
$\operatorname{Bin}((k-1)m,p)$. This follows by counting forced
links. Coupling through the unforced links gives $b_0>b_1$ at
the chosen interior threshold. For any teacher strength $0<c<1$,

$$
 \mathbb E[f\cdot E]=(b_0-b_1)
   \mathbb E\phi\!\left(\frac{\max_{j\ne i}Y_j-cH_i}s\right)>0.
 \tag{4}
$$

Indeed, conditional on $H,Y$, $\mathbb E B_i=b_0-(b_0-b_1)
{\bf1}_{\{i=\arg\max Y\}}$. The constant part has zero residual
mean. The mean residual over options is independent of all
within-site differences and $H$. The remaining term, conditional
on $H$ and $E_{-i}$, integrates a standard normal above the
indicated threshold. Its first moment is the density there.
Yet $\mathbb E[H\cdot f]<0$ since the top exceeds the site mean
and the low-degree probability is positive. $f$ is constant
within each rank cell at fixed graph. The smooth term has the
wrong sign. This argument works at $r=\alpha c$ as well.

**Force the missing comparisons.** For the plane $H_i=H_j$
with both options on top, the unit normal is $(e_i-e_j)/\sqrt2$
and $n\cdot J=-(B_i+B_j)/\sqrt2$. No other tie matters. For a
single pair fixed in advance, conditional on the zero normal
coordinate, its common score $T$ has density $2\sqrt{\pi}\phi^2$.
Its probability of being on top is
$e=2\sqrt{\pi}\int\phi(t)^2\Phi(t)^{m-2}dt$. The mean maximum of
$m$ standard normals is
$\mu_m=m\int t\phi(t)\Phi(t)^{m-1}dt=m(m-1)\int\phi^2\Phi^{m-2}dt$
by integration by parts. Thus
$\binom m2\phi(0)e/\sqrt2=\mu_m/2$.

Draw the two tied scores and the remaining options until the
pair is on top. Draw $Y=cH+sE$ with fresh independent residuals
and construct a new graph. This is a request to the public
generator, not disclosure of $Y$ to either proposal. Equivalent
in descriptor space, set their projection on the known teacher
direction, leaving all orthogonal coordinates fresh. By symmetry
use the same designated pair. Ties on every site of this extra
board at once are valid **for this gate**. Given the preferred
option on one site, the marginal law of each of its degrees is
unchanged by any choice of preferred options elsewhere. From (1)
an unbiased estimator at the original strength uses

$$
 H\cdot f+\tfrac12\mu_m(B_1^{\rm tied}+B_2^{\rm tied}).         \tag{5}
$$

The first term comes from an ordinary board. The second comes
from an independent tied board. This removes the vanishing-width
parameter altogether. Each term has finite variance, bounded
independently of the dither scale.

**Finite upper bound on getting the sign right without forcing.**
Along the arc $H\cos u+Z\sin u$, $-\delta\le u\le\delta$, the
difference of two scores has a uniform phase by rotational
invariance. It crosses zero with probability $2\delta/\pi$.
At the crossing the pair's common score is independent of that
phase and normal of variance $1/2$, by independence of the sum
and the difference processes. All other scores are independent
standard normals there. Thus the expected number of top crossings
per site is $\binom m2(2\delta/\pi)e=2\delta\mu_m/\sqrt{\pi}$.
Without a top change $H\cdot f\le0$ remains the grade. By a
union bound within sites and independence of score arcs across
sites, for $N$ boards the probability of strict agreement with
(4) is at most

$$
 1-(1-\min(1,2\delta\mu_m/\sqrt{\pi}))^{kN}.                    \tag{6}
$$

**A cheaper adversary.** On ordinary boards use the score
$-\sum_j B_j(H_j-\bar H)$ at each site. Conditional expectation
over graphs removes the $b_0$ component exactly. Conditioning on
$Y$ shows the mean is $(b_0-b_1)c\mu_m>0$. In fact it ranks any
two such low-degree gates in population exactly as (4), because
both means are positive factors times $b_0-b_1$. This control
uses no new tasks, no latent scores and no near ties. It does
not estimate the original magnitude without rescaling. A related
static strategy can choose the degree threshold by maximizing
the difference of the two known binomial CDFs. This is why we
test learning dynamics separately from identifiability.

### Forecast on fresh boards

Use $c=.75$, $k=m=16$, $p=1.015m^{-2/(k-1)}$, $L=170$.
For $N\gamma=\lambda$, the limiting Poisson count of top
changes has mean $2\lambda k\mu_m/\sqrt\pi$. This follows
from the intensity above (3), or from the arc calculation
and the negligible probability of crossing two planes at once.
A single jump samples the tie surface. Weighting the normal by
its absolute value makes its absolute size a radius $L_j$
as in (3), independent of the tangential Gaussian $G$.
Let $b=B_1+B_2$ on that tie. From the normal component above,
and $\|J\|^2=b(1-1/m)+2B_1B_2/m$, the *addition* to the
sample mean has law

$$
 \frac{bL_j/\sqrt2+1_{b=1}\sqrt{1/2-1/m}\ G}{2\lambda k}.
$$

At most one of the tied options is preferred. Conditional on the
preferred index at every site, their degrees use disjoint random
edges. Thus count independent Bernoulli draws of rates $b_0,b_0$
unless the preferred option is in the pair, in which case use
$b_1,b_0$. No independence of degrees across sites is needed.
For efficiency generate a tie by taking the maximum of $m-1$
normal draws, duplicating it and accepting the vector with
probability $\exp(-T^2/2)$. The resulting maximum density is
proportional to $\phi^2\Phi^{m-2}$. The other scores retain
their conditional law by exchangeability.

## Locked public diagnostic

Use [forecast](crossings_forecast.json) from key 8221. Only
normal arrays and independent mark distributions were simulated,
no network draws. For (3) truncate the Poisson count at 48.
Round each radius to the two enclosing multiples of threshold
divided by 2048. Convolve the masses for sums below the threshold.
For $k$ radii, floor-index sums at most $2048-k$ imply failure
and at most 2047 include all failures up to null equality sets.
For all four rates the discarded Poisson mass is bounded by
$P(K=49)/(1-32/(50\pi))<10^{-12}$ by successive ratios.
These are numerical approximations with rounding envelopes in
exact arithmetic. Floating-point and quadrature errors are not
certified. Network sign forecasts use 16,384 simulated panels
of the limiting jump law after estimating smooth and conditional
tie means using 262,144 sites each. The rare-cell *sample mean*
of this forecast can be extremely noisy. Use (4) as the reference
for magnitude, never these incidental simulated means.

Run key 8222 once. Treat a full panel, including all sites of a
board, as one observation. Score all settings with common draws.

* Scalar $c=.55$, $N=2048$, 4096 panels. At $N\gamma=$
  .125, 1, 4, 16, predict strict correct selection rates
  .0764, .4498, .7611, .9549 within .035 each.
* Network $N=64$, 512 panels. At $\gamma=2^{-16},2^{-10},
  2^{-6},1/4$ predict .0217, .4619, .6181, .9201 within .08
  each. The last extrapolates outside the small-noise regime.
* Predict smooth, residual, forced and passive means of
  $-.8900,.0760,.0862,.3336$ within .012 each. Predict strict
  agreement over .90 for both forced and passive. The first
  uses 64 ordinary and 64 tie boards. The second uses only
  the same 64 ordinary boards. Charge all rejected Gaussian
  vectors to tie generation. Include raw counts, board-panel
  means and dispersion. No uncertainty claim for a single seed
  across domains. Any miss fails the associated forecast.

The implementation samples ideal normals to machine precision.
The packed network generator uses uniform float32 draws, so the
effective Bernoulli rate can differ from $p$ by up to $2^{-24}$.
This diagnostic uses only public simulations. No model changes,
solver rollouts, or sealed evaluation.
