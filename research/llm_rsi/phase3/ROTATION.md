# 27A · How far can one set of predictions teach?

[26C](TWIN_RULES_RESULT.md) found a useful program on a fixed
proposal tape. Different programs work at different levels of prior
knowledge. We want a stronger learner to supply examples that let
its successor design a better update at the frontier. Here is an
exact limit on a way to do that, and a test with the four-step
program chosen in 26C.

[Split and independent forecast](rotation.py) · [test](rotation_trial.py)

## One set of scores, two uses

For a new constraint network let $Y$ be the vector of true option
scores and $H$ the available solver scores. Condition on the source,
the world, and the teacher before this question. Each coordinate
of $(Y,H)$ is a centered normal pair with unit variances and
correlation $c$ and the pairs are independent. This follows from
projecting each independent standard Gaussian option descriptor onto
the target and teacher directions. Use $0\le c\le1$ here. Draw
the graph $A$ conditional on $Y$ alone. It can be discrete and
need not reveal which solutions are preferred.

A training query can use scores $X$ with correlation $r$ to $Y$
and the graph. The target is the hidden residual
$E=(Y-rX)/\sqrt{1-r^2}$, for $0\le r<1$. A message program $f(X,A)$
produces coefficients on the option descriptors. Then $f\cdot E$
is exactly the component of that weighted sum along the unit
residual direction before vector normalization. It measures new
information beyond the score. This is a proxy for a useful update.
It omits the norm of the resulting vector, the effect of past
updates and future search.

**Sharp split.** Give a preprocessor only $H$ and independent coins.
It produces two centered unit-variance channels $X,W$ uncorrelated
with each other. Require the indicated input correlation $r$.
If the grading channel $W$ has correlation $b$ with $E$, then

$$
 r^2+(1-r^2)b^2\le c^2.
$$

For each coordinate $i$, $Y_i-cH_i$ is independent of every
observable input. Therefore $r=c\,\mathbb E[H_i X_i]$ and
$\sqrt{1-r^2}\,b=c\,\mathbb E[H_i W_i]$. The squared error of
$H_i$ minus its projections onto the orthonormal random variables
$X_i,W_i$ is nonnegative. Expand it and multiply by $c^2$ to obtain
the bound, even for a nonlinear randomized preprocessor.

For $0\le r\le c$ set $\alpha=r/c$ (one if both vanish),
$\gamma=\sqrt{1-\alpha^2}$, draw an independent standard normal $Z$
and compute

$$
 X=\alpha H+\gamma Z,\qquad W=\gamma H-\alpha Z.
$$

These are independent standard normals by orthogonality. Their
correlations with $Y$ are $r,c\gamma$. Thus equality holds with

$$
 b=\sqrt{(c^2-r^2)/(1-r^2)},\qquad
 W=bE+\sqrt{1-b^2}V .
$$

For $b<1$ the normalized remainder $V$ is Gaussian, has covariance
identity and has zero covariance with both $X$ and $E$. Hence it is
independent of them, of $Y$, and of the graph drawn with independent
coins conditional on $Y$. At $b=1$ the noise term vanishes. Therefore
the same split works for **every** fixed square-integrable program
or pair difference. Conditional on $X,E,A$,

$$
 \mathbb E[f\cdot W]=b f\cdot E,\qquad
 \operatorname{Var}(f\cdot W)=(1-b^2)\|f\|^2 .
$$

No intended assignment or hidden direction is needed to compute
$f\cdot W$. Implementing a split at a *specified* $r$ does require
$c$. With a fixed $\alpha$ the same law holds at $r=\alpha c$.
Pooling different $c$ then weights evidence by different $b$. If
$c$ is negative, the sign also changes for this orientation of $W$.

For $0<c<1$ even the full conditional experiment with fixed
Gaussian input law is bounded. Require $(X,Y)$ to have the stated
joint Gaussian law with independent pairs. For arbitrary real
vectors $u,v$, taking the characteristic function gives

$$
 \mathbb E e^{i(u\cdot X+v\cdot Y)}
 =e^{-(1-c^2)\|v\|^2/2}
 \mathbb E e^{i(u\cdot X+cv\cdot H)} .
$$

Dividing by the positive factor identifies $(X,H)$ as jointly
Gaussian with correlation $r/c$. When $r<c$, $H=\alpha X+\gamma W$
under the split, and $(X,W)$ retains all of $(X,H)$. Any other
output generated with $X$ can be sampled conditional on $(X,H)$
without using $Y$ or $A$, since the preprocessor coins were
independent. Assume ordinary Euclidean or finite outputs. When
$r=c$, unit correlation forces $X=H$ almost surely. There is no
extra score information conditional on $X$.

**Scope.** One may still forecast the residual *from the graph and
input themselves*. For example, at $r=0$ take two options with
$A$ revealing which true score is larger. The signed score
difference in the indicated order has positive mean even at $c=0$.
Giving the preprocessor $A$, fresh descriptors, an oracle or additional
solvers changes the problem. Two scores $H_i=.6Y+.8U_i$ with
independent standard noises have a normalized sum of correlation
$1.2/\sqrt{2+2(.6)^2}>.6$. A known public simulator can generate
examples *at any correlation* using $Y$ directly. Include such
controls before attributing any capability gain to this mechanism.

## Predicting when a ranking becomes reliable

Fix two programs and concatenate their coefficient differences $d$
over a panel of independent boards with one $c,r$. Let
$T=d\cdot E/\|d\|$ and condition on nonzero $d$. Because $d$ is a
function of the presented graphs and scores alone, the conditional
probability that the teacher agrees with this panel's exact ordering
is

$$
 P_c(T)=\Phi\!\left(|T|\sqrt{\frac{c^2-r^2}{1-c^2}}\right).
$$

This follows by standardizing $d\cdot W$ above. $T$ is almost surely
nonzero by absolute continuity conditional on $X$ and a discrete
graph. Use probability one at $c=1$. At target probability $p>1/2$
below one and fixed $T$, writing $z=\Phi^{-1}(p)$ gives the exact
critical $c^2=(z^2+r^2 T^2)/(z^2+T^2)$. With new $X,E,A$ the
population curve $F(c)=\mathbb E P_c(T)$ is continuous and strictly
increasing by bounded convergence and strict pointwise increase.
It predicts agreement with the *finite panel*, not identification
of the population winner.

For a fixed pair and $p$ use $n$ independent pilot panels to invert
the sample mean of $P_c(T)$. If the population value at the chosen
inverse exceeds $p+\epsilon$, the empirical value at the **fixed**
population inverse of $p+\epsilon$ must be below $p$. Use the
opposite tail at $p-\epsilon$. Tails outside the range are
impossible. For a variable on an interval of width $l$, the second
derivative of the centered log moment generating function is the
variance under exponential tilting, at most $l^2/4$ by centering at
the midpoint. Integrate twice from zero. For the sum of independent
centered variables use Markov at $4\epsilon/l^2$ to get one tail
at most $\exp(-2n\epsilon^2/l^2)$. Here $l=1/2$ for the pilot and
$l=1$ for independent agreement indicators conditional on the lock.

## Public forecast and test

Pilot 8201 first. Lock the three teacher strengths per pair, then
run 8202 once. In both, 640 independent panels of 16 fresh 16-site,
16-option graphs per cell, same density as 26B, no timeout
conditioning. Pilot draws independent $X,E$ and forms $Y$. Test
draws $Y,H$ first and performs the split with new coins. Use
the four-step coefficient vector from 26C divided by its norm
(floor at 1e−7). Compare C4 repeated vs Qwen at $r=.20$, Qwen vs
C4 at $.65$, Qwen vs H4 repeated at $.65$, and H4 vs Qwen at $.90$.
The regimes were chosen from a different scratch sample. Expect
a positive exact-panel mean for each left-minus-right difference.
Report those four signs separately.

Predict agreement .625, .80 and .95 for each comparison.
With $m=12,n=640$ and $\delta=.01$ a union bound over all forecast
and test tails gives tolerance
$3\sqrt{\log(4m/\delta)/(8n)}<.123$. Fail if any absolute error
exceeds this tolerance, or any outer pair fails to straddle .80.
Abort on identical coefficient vectors. The ideal bound conditions
on nonzero norms, uses exact inverses and continuous Gaussians.
Code uses 50 bisections, a residual check at 1e−8, float64
rotation and float32 message arithmetic. No distribution-free
claim about numerical error. This test studies the ability to
create training feedback. It cannot qualify an RSI mechanism.
