# 29C · Cancel the teacher's old error

[29B](INNOVATION_RESULT.md) measured one record without error
in the familiar plane. Its reviewer proposed a counterexample
and a repair. Here is a sharper batch result and a direct test.
The task is to estimate a new unit direction $h$ from solved
exercises. It is not yet to improve the procedure that does so.

## When an apparently good lesson contains no information

Use orthogonal unit rows $u,v,n,h,g$ in 42 dimensions.
A skew orthogonal law takes $u$ to $\lambda v+\sqrt\epsilon g$
and $n$ to $h$, where $\lambda=\sqrt{1-\epsilon}$. It can be
completed by reversing each arrow with a minus sign and pairing
the remaining axes. The teacher has only $\lambda v$ at $u$.
For a chosen sign $\tau=\pm1$ and novelty $a$, the input and
ranking direction before normalization are

$$x=\tau\sqrt{1-a}\,u+\sqrt a\,n,\qquad
 w_0=\rho x+\tau s\sqrt{1-a}\,\lambda v.$$

The true direction is $w_0+s(\sqrt a\,h+
\tau\sqrt{(1-a)\epsilon}\,g)$. Define
$A=a+(1-a)\epsilon$ and $r=a/A$, with $r=0$ when $A=0$.
Then $\|w_0\|^2=1-s^2A$. Project the solved record off $u,v,n$
and normalize as before, using zero for failure. Applying the
[Gaussian reduction](INNOVATION.md) with effective novelty $A$
gives the exact first two moments needed here,

$$
 E z=\mu(A)(\sqrt r\, h+\tau\sqrt{1-r}\,g),\qquad
 E\|z\|^2=P(A).
$$

This uses an orthogonal error and a prediction equal to the
projection onto the known part. Arbitrary prediction errors need
not have the same magnitude for both signs. No such general claim
is needed. At $a=0,\epsilon=1/4$ a fixed sign has the same
success and dot-product law as the best forecast dose at cap 64.
Every record is independent of the choice of $h$ perpendicular
to the other four axes. The best scalar update toward $h$ is zero.

## Sharp bound for fixed linear students

Student $\hat h=\sum_j t_j z_j$ uses $L$ independent searches
at preassigned doses, signs and scalar weights. Put
$H_j=\mu_j\sqrt{r_j}$, $G_j=\tau_j\mu_j\sqrt{1-r_j}$,
$V_j=P_j-\mu_j^2$. The irreducible Gaussian residual ensures
$V_j>0$ whenever $P_j>0$. Ignore sure failures. Expanding gives

$$
 E\|\hat h-h\|^2=(1-t\cdot H)^2+(t\cdot G)^2+\sum_j V_j t_j^2.
$$

Set $B=\sum H_j^2/V_j$. Cauchy applied with factors
$t_j\sqrt{V_j},H_j/\sqrt{V_j}$ makes the last term at least
$(t\cdot H)^2/B$ if $B>0$. Minimize the resulting quadratic in
$t\cdot H$. If $B=0$, all $H_j$ vanish. Thus the minimum risk
is at least

$$
 (1+B)^{-1}\ \ge\ (1+L\max_a R(a))^{-1},
 \qquad R(a)=\frac{rI(A)}{1-I(A)},\quad I=\mu^2/P .
$$

Use zero for $R$ at sure failure. On a finite menu and even $L$,
choose a maximizing dose and exactly $L/2$ of each sign.
The common weight $t=H/(V+LH^2)$ cancels $t\cdot G$ and
attains both bounds. With just one sign and one dose all optimal
weights can still be equal by convexity and permutation symmetry.
The weight becomes $H/(V+L\mu^2)$, so the best improvement
is $LrI/(1+(L-1)I)$. Even infinitely many repetitions at a
fixed dose cannot remove the common bias. These statements
exclude weights chosen after seeing hits, nonlinear students,
adaptive experiments and raw descriptors.

## Blind choice and observable test

For $L$ records of each sign, let $S_\pm$ be their sums and
$F_\pm$ the numbers solved. Compare

$$
 W=\sum_{\pm}\frac{\|S_\pm\|^2-F_\pm}{2L(L-1)},\qquad
 C=\frac{S_+\cdot S_-}{L^2}.
$$

Discarding self-products leaves $EW=\mu^2$ and
$EC=H^2-|G|^2$ by independence. Thus the mean of $(W+C)/2$
identifies $H^2$. One can estimate the old error from the
difference as well. Pool trial statistics over calibration
groups. With observed hit rate $P$ and $V=P-W$ use
$\max(0,(W+C)/2)$ for $H^2$, or $\max(0,W)$ if ignoring
the sign contrast. Choose the largest estimated $H^2/V$.
Try the positive square root for $H$ when fitting the weight.
This is a falsifiable orientation assumption. Return zero
weight and rate if $V\le0$. Ratios and clipping have no
unbiasedness guarantee.

## Registered public challenge

Key 8521. Set $\epsilon=1/4$, $L=32$, cap 64 and
$a\in\{0,1/3,2/3,1\}$. Each group gets fresh axes. Use 128
groups per dose for calibration and 256 fresh groups per dose
for evaluation. Combine two cohorts of 32 originally separate
positive/negative records into two cohorts with 16 of each,
by swapping the last half of each cohort. This pairs the
comparison on exactly the same exercises, solutions and work.
The teacher cannot inspect $g,h$ to fit or choose. The audit
reports the best common coefficients after the fact and the
performance of coefficients locked on the first groups.

From the independent [8511 forecast](innovation-8511.json) the
old criterion chooses $a=0$ and the corrected criterion $1/3$.
At $1/3$ the predicted best error reductions are .44752
(one sign) and .57652 (balanced). At $2/3$ they are .41210
and .43448. These are the four primary numerical predictions.
Require absolute errors below .065 on all four empirical optimal
reductions, both predicted choices, and at $1/3$ require the
blind balanced fit to achieve at least .50 reduction and beat
the empirical best one-sign fit by .08. Report all four doses.
A wrong blind choice or a failure in any threshold rejects this
pilot. No private ladder, recursion claim or model call.
