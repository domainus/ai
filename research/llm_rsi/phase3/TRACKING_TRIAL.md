# 31C · Public checks of the moving-axis boundary

[Tracking](TRACKING.md) · [linked settings](CHAIN.md) ·
[static strategy](STATIC.md) · [finite bounds](SIX.md).
Key 8711, one pass. This tests the finite implications of an idealized
construction. No LLM, optimization over the results, or sealed access.
Run `python -B -m research.llm_rsi.phase3.tracking_trial`.

* **Axis.** At $d=2048,32768$ simulate 16,384 independent scalar
  paths from a uniform direction, $\rho^2=1/2$, $b=a=\sqrt A$.
  Test $A=.5$ at step 128 ($d E R=2.66667$ within .12),
  $A=1$ at $\lceil8\sqrt d\rceil$ ($\sqrt d E R=.47799$ within .04),
  $A=3$ at $\log_2 d$ ($E R=.17111$ within .008), and after 24
  more readings at $b=a(1-r_*)$ ($E R=.27129$ within .008).
  The first two extrapolate stationary laws. The onset mean for
  $A=3$ integrates (10): with $r_0=(L-1)/g$, $z^2=r_0/(2\tau V)$,
  the result is $r_0(1-\sqrt\pi z e^{z^2}\operatorname{erfc}(z))$.
  To see this, represent $1/(1+x)$ by the integral of
  $e^{-u(1+x)}$ over $u\ge0$, integrate the normal, then substitute
  $w=\sqrt{z^2+u}$.
* **Chain.** Use the six-link problem in [the certificate](SIX.md),
  $d=262144$. For $n=3,\ldots,8$ aggregates and four diagnostics
  per link, run 65,536 paths each. Add the 10 + 2 allocation at
  equal cost to 8 + 4. Predict the first-stage probability of signed
  correlation at least .5 within .012 for each. Replace sign fractions
  by their conditional means $\operatorname{erf}(4R\sqrt\ell)$
  and extrapolate (10) at $\tau=(33/2)^n/d$. Inverting at .5 gives
  .05293, .63372, .90662, .97696, .99433, .99860 for four diagnostics.
  For 10 + 2 use the same formula at $\ell=2$. Test that six-link
  absolute success rises from below .50 at 4 + 4 to above .75 at
  6 + 4 and exceeds .96 at 8 + 4 and .99 at 10 + 2. Report all
  intermediate stages, signed and absolute hits separately.
* **Static weighting.** Test 4,096 independent panels each at
  $d=2^{24},2^{40}$ with a budget $\lfloor d^2/96\rfloor$.
  Use $L=d^{7/4}/64$, $q=d^{13/8}/64$, $m=\lfloor d^2/(96L)\rfloor$.
  The constant 1/64 permits multiple worlds at these finite dimensions.
  Test at the larger dimension that the mean squared signal $S^2$
  after pilot weighting exceeds .93 times the known-strength rate
  and 2.75 times equal weighting. Report both dimensions. Equal and
  known use all $L$ diagnostics, weighted uses only $L-q$ for the
  final estimate. This checks sufficient statistics, not trillions
  of actual sign outputs. For the pilot statistic resolve its noise
  along $g_K$ and in its perpendicular complement, returning
  $[W^2+\sqrt{d/q}WZ/4+d(Z^2+\chi^2_{2d-1}-2d)/(64q)]_+^{1/2}$.

The forecast tolerances are exploratory. Record every miss.
The integer bounds, not Monte Carlo error bars, are the evidence
for the finite inequalities. No claim here about a learned procedure.
