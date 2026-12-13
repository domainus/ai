# 29B · Can the teacher measure how much a solved exercise teaches?

[29A](WITNESS_RESULT.md) got a fivefold increase in solved
exercises at fixed budget. The useful quantity depends on
both solvability and *new* information. Here the system can
generate its own practice questions. It decides how much of
each exercise reuses a known direction. No private feedback.

## What a successful record can buy

Consider a student whose only vector inputs are $m$ pairs of
unit rows $(x_i,b_i)$ as compressed by [29A](witness.py).
For an orthogonal change of coordinates $R$ require
$C(XR,BR)=R^T C(X,B)R$. Assume that the student's output $C$ is
a skew contraction and any auxiliary scalars are invariant.
With any scalar random tape held fixed, reflect the orthogonal
complement of the span $L$ of the rows. The cross blocks vanish.
Every orthogonal map on the complement fixes all inputs. In
particular single-axis reflections force the remaining block
to be diagonal, hence zero by skew symmetry. For any orthogonal
skew law $J$ and orthonormal column basis $U$ of $L$,

$$
\frac{\langle C,J\rangle}{d}\le
\frac{\|U^T J U\|_*}{d}\le\frac{\dim L}{d}\le
\min(1,2m/d).
$$

For the first inequality, take a singular value decomposition
of the compression. Every left/right singular vector pair has
inner product through the compressed $C$ at most one. The sum
is tight for a skew polar factor on the support of that
compression. One can form it by multiplying the compression
by the inverse square root of its negative square on the range
(zero on its kernel). These matrices commute by orthogonal
block reduction. This choice uses $J$ and gives a pointwise
ceiling. Orthogonal two-planes with $b_i=x_iJ$ attain two
dimensions per record. The 29A readout is covered because on
a skew block of singular value $z$, its multiplier in magnitude
is $z/\sqrt{z^2+.1^2}$. Raw boards, other descriptors, and an
existing matrix are outside this bound.

## Controlled novelty

Add a known orthogonal plane to an unknown even $d$-dimensional
world with the [26A law](FRAME.md), $\rho=1/4$ and
$s^2=1-\rho^2$. For a unit novel row $n$, unknown $h=nJ$, and
known target unit row $e$ in the extra plane, the generated
exercise has target

$$ y=\sqrt{1-a}\,e+\sqrt a\,(\rho n+s h),\qquad 0\le a\le1.$$

The known component of $y$ is $cw=\sqrt{1-a}\,e+\sqrt a\,\rho n$
with $c=\sqrt{1-s^2a}$. Score each Gaussian option by projection
on $w$. Generate $k$ sites with $m$ options, all preferred
pairs connected, other links independent with probability $p$.
Use [minimum-domain search](network.cpp) with a fixed cap. A
preferred option maximizes projection on $y$. Accept **every**
full feasible assignment. A miss gives record $z=0$.
Otherwise sum the chosen descriptors minus their site means.
Project off the extra plane and $n$, then normalize to get $z$.

Write $P=E\|z\|^2$ and $\mu=E[z\cdot h]$ conditional on the
fixed task directions, design and search. Then $P$ is the hit
probability. By reflection in all remaining axes the mean of
$z$ is $\mu h$. This includes viable alternative assignments and
selection on search effort. The projections matter. Keeping a
known direction would let agreement on the familiar component
masquerade as new information.

**Learning objective.** For this compressed observation and
a single scalar weight $t$,

$$E\|h-tz\|^2=1-2t\mu+t^2P.$$

Completing the square gives the attainable reduction
$I=\mu^2/P$ at $t=\mu/P$ when the signed mean is known.
Take $I=0$ for $P=0$. It is bounded by $P$ since $|\mu|\le P$.
Independent repetitions at the same $n$ give
$E[z_1\cdot z_2]=\mu^2$. Thus two trials give a blind signal for
the numerator, while the denominator needs only success flags.
Ratios of sample averages are not unbiased. The signal cannot
distinguish an inverted lesson. A positive-weight trainer also
needs positive orientation. At $a=0$ every ranking is perfect
but the residual features are independent noise, $P=1,\mu=0$.

**Two-dimensional forecast.** Draw $A$ and $B$ independently
standard normal per option. The search order uses $A$ and
planting uses $cA+s\sqrt a\,B$. Condition on these two columns
and the graph. The returned indices are then fixed. Let $D$ be
the sum of their $B$ entries minus the site means. Each remaining
coordinate orthogonal to $n,h$ in the novel block contributes
a centered Gaussian of variance $k(1-1/m)$, independently of
that selection. Hence for successful assignments

$$
 z\cdot h=\frac{D}{\sqrt{D^2+k(1-1/m)\chi^2_{d-2}}}
$$

in conditional distribution with an independent chi-square.
The statement uses exact rotation invariance. Single precision
and deterministic tie-breaking are part of the empirical check.

## Public calibration and locked challenge

Key 8511. Use 4,096 two-column draws per cell at $d=40$,
$k=m=16$, $p=1.015m^{-2/(k-1)}$, caps 16 and 64. Use
$a=0,1/64,1/32,1/16,1/8,1/4,1/2,3/4,1$. Forecast $P,\mu,I$
from the reduced experiment. Pick the maximum predicted $I$
at each cap. Archive before the full draw.

Key 8512. On independent full descriptors run 4,096 pairs per
cell. Repeated puzzles have a common $n$, fresh Gaussian fields
and fresh graphs. Check mean hit and signed innovation over both
draws, and the blind paired dot. Require every absolute difference
against the corresponding calibration prediction below .04,
including the dot against predicted $\mu^2$. Test the blind
selection explicitly. Rank by the ratio of average dot to
average hit with zero when denominator vanishes. Require its
chosen dose to be interior, to recover at least 90% of the
largest measured signed-mean-squared over hit and to beat pure
novelty on that objective by .02. Also check the calibrated
choice against the same 90% threshold. Operational pilot
tolerances only. Report all failures. One public pass.

## Forecast locked from the reduced run

[8511](innovation-8511.json) selects $a=1/8$ at cap 16
($P=.3909$, $\mu=.1341$, $I=.0460$), and $a=1/4$ at
cap 64 ($P=.3562$, $\mu=.1620$, $I=.0737$).
At the latter cap the largest predicted signed mean is
instead at $a=1/8$. We predict $a=1$ yields $I=.0011$
and $.0060$ respectively. These are sample forecasts.
All doses and caps include feasible alternatives.
