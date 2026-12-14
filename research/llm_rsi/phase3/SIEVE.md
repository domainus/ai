# 39A · When better search stops improving the learner

A teacher screens pairs of records and keeps the easiest approved
example. It wants pairs that mean the same thing. Each accepted pair
teaches the learner which direction should be invariant. Can widening
the search slow or even stop learning when verification is perfect?

## Model and result

Let $u$ be a fixed unknown unit vector. A positive pair has feature
difference $X\sim N(0,I-\rho uu^\top)$ with $0<\rho<1$. A negative
has $X\sim N(0,I)$. We first consider a population update in dimension
at least two. Each visit has a pool of $m$ independent approvals. Their
positive fraction **in law** is $p>0$. For prior match probability
$\pi$, sensitivity $a$ and false positive rate $f$, the fraction is
$\pi a/[\pi a+(1-\pi)f]$ by the product rule. This reduction requires
approval independent of $X$ given truth, fresh proposals, and no cap
on the number tried to get $m$ approvals. The expected number tried
is $m/[\pi a+(1-\pi)f]$ by summing the waiting-time tails.

Let $v$ be the current unit teacher axis and $\theta$ its acute angle
with $u$. Take the pair with smallest $|v^\top X|$, except with
probability $e$ take a uniformly random pair. Fit the next axis to the
smallest eigenvalue of the selected second moment. This minimizes mean
squared discrepancy at unit norm. Use that new axis to choose the next
examples. Allow $m,p,e$ to change every visit, even as functions of the
past. Keep $\rho$ fixed. We measure skill by a fresh two-choice test,
selecting between one positive and one negative by the same discrepancy.
The two projections have variances $s=1-\rho\cos^2\theta$ and 1.
Dividing by their standard deviations gives two independent standard
normals whose angle is uniform by rotation. The favorable wedges thus
give success $2\arctan(1/\sqrt s)/\pi_{\rm math}$, where $\pi_{\rm math}$
denotes the circle constant. Accuracy increases strictly as the angle
decreases, up to a ceiling below one.

**Interior theorem.** From any $0<\theta_0<\pi_{\rm math}/2$ every
visit improves skill until perfect alignment. A full random refresh
($e=1$ or $m=1$) aligns in one population visit. Absent such a visit,
put $h_t=e_t+(1-e_t)m_t^{-2}$. Then
$$
  \theta_t\longrightarrow 0
  \quad\Longleftrightarrow\quad
  \sum_t \frac{p_t h_t}{1-h_t+p_t h_t}=\infty .
$$
With precision bounded below, this is exactly divergence of
$\sum_t(e_t+m_t^{-2})$. Thus for $m_t\sim c t^b$, $b>0$, greedy
selection stalls at positive angle iff $b>1/2$. An arbitrarily small
nonsummable sequence of refresh probabilities repairs the stall in
this regime. If precision decays one needs the full test. For example,
at $p_t\asymp t^{-a}, e_t=0$, $a\ge0$, the condition is $a+2b\le1$.

**Critical rate.** For fixed $p$, no refresh and $m_t\sim c\sqrt t$
(no finite full refresh), write $r=1-\rho$. Then
$$
 -\frac{\log\theta_t}{\log t}\longrightarrow
 \nu(p)=\frac{\pi_{\rm math}\rho p}
 {c^2[p+(1-p)\sqrt r]^3}.
$$
The test-accuracy deficit from the ceiling has exponent $2\nu$ by
$\cos^2\theta=1-\theta^2+O(\theta^4)$ and the nonzero derivative of
success in $s$ at $r$. Precision can **slow** alignment. Differentiating
$\nu$ gives the sign of $\sqrt r-2p(1-\sqrt r)$. At $\rho=.96,c=4$,
the peak occurs at $p=1/8$, exponent .872665, versus .188496 at $p=1$.
This is conditional on the same number of approvals. It gives no
argument to corrupt a real verifier or to prefer a worse six-step
solver. A low-precision start can spend many steps far from the limit.

## Derivation

Use class $i=0,1$ with mass $w=(1-p,p)$, $\rho_i=i\rho$,
$\Sigma_i=I-\rho_i uu^\top$ and $\sigma_i^2=v^\top\Sigma_i v$.
Let $\phi$ be standard normal density and $F$ the CDF of the absolute
projection among approvals. Thus $F'(x)=\sum_i 2w_i\phi(x/\sigma_i)/\sigma_i$
for $x\ge0$. A particular candidate beats all the others with
probability $(1-F(x))^{m-1}$ given absolute projection $x$. Integrate
over its standardized projection $z$, counting all $m$ positions.
Define
$$
 (I_i,J_i) = e(1,1)+(1-e)2m\int_0^\infty
   (1,z^2)\phi(z)[1-F(\sigma_i z)]^{m-1}\,dz .
$$
Then $\sum w_i I_i=1$. To condition on that projection, subtract
$\Sigma_i v z/\sigma_i$ from $X$ using signed $z=v^\top X/\sigma_i$.
The residual has zero covariance with $z$ and is independent by the
factorized Gaussian characteristic function. Its covariance is
$\Sigma_i-\Sigma_i v v^\top\Sigma_i/\sigma_i^2$. So the exact matrix is
$$
 M=\sum_i w_i\left[I_i\Sigma_i-
    (I_i-J_i)\Sigma_i vv^\top\Sigma_i/\sigma_i^2\right].
$$
For $m\ge2$, integrating $(z\phi(z))'=(1-z^2)\phi(z)$ by parts gives
$$
 I_i-J_i=(1-e)2m(m-1)\sigma_i
 \int_0^\infty z\phi(z) F'(\sigma_i z)
          [1-F(\sigma_i z)]^{m-2}\,dz.
$$
Thus each subtracted term is positive semidefinite. They act only
on the span of $u,v$ after subtracting the identity. A strict
decrease along $u$ places the smallest eigenvalue inside that plane.

Write $a=\cos\theta$. Within the plane,
$a(uv^\top+vu^\top)=uu^\top+vv^\top-(1-a^2)I_2$ by substitution in
an orthonormal basis starting with $u$. Expanding $M$ therefore gives
a scalar times identity minus $Auu^\top+Bvv^\top$ with
$$
 A=p\rho J_1,\qquad
 B=\sum_i w_i(I_i-J_i)(1-\rho_i)/\sigma_i^2.
$$
Maximizing $A\cos^2 x+B\cos^2(\theta-x)$ in the candidate angle $x$
aligns its doubled angle with the complex number $A+B\exp(2i\theta)$.
Its magnitude is the eigenvalue gap in the plane. In the interior
this gives $0<\theta'<\theta$ whenever $B>0$, and $\theta'=0$ otherwise.
Alignment is fixed, also directly from the expression for $M$.

At exact orthogonality let $\mu_m=E\min_{j\le m} Z_j^2$ for independent
standard normals. Then $I_i=1$, $J_i=R=e+(1-e)\mu_m$. The update stays
orthogonal iff $p\rho<1-R$, jumps to $u$ if the inequality reverses,
and has a tie throughout the plane at equality. For $m=2$,
$\mu_2=1-2/\pi_{\rm math}$ since the difference of the squares is
twice the product of independent standard normals after a 45° rotation
and $E|Z|=\sqrt{2/\pi_{\rm math}}$. A strict wrong-axis fixed point
is repelling for this population map. With fixed parameters the small
departure from orthogonality is multiplied to first order by
$B/(B-A)>1$ (take the limit in the doubled-angle formula). An exact
wrong start and an interior stall have distinct causes.

## Variable search widths

Write $q=A/(A+B)$. Differentiating the angle of
$q+(1-q)\exp(2i\theta)$ gives
$$
 \partial_q(\theta-\theta') =
 \frac{\sin(2\theta)}{2[1-4q(1-q)\sin^2\theta]} .
$$
The denominator's bracket lies between $\cos^2\theta$ and 1. Integrate
from zero and use decreasing $\sin x/x$ on $(0,\pi_{\rm math})$ (its
derivative's numerator starts at zero and has derivative $-x\sin x$).
For every $\theta\le\theta_0$,
$$
 \frac{\sin(2\theta_0)}{2\theta_0}q
 \le 1-\theta'/\theta \le q/\cos^2\theta_0 .
$$

Uniformly in angle and precision, $J_i\asymp_\rho h$ and
$I_i-J_i\asymp_\rho 1-h$. Here are details at $e=0,m\ge2$.
All $\sigma_i$ lie in $[\sqrt r,1]$. On $[0,1]$ both $F'$ and
$\phi$ are between strictly positive constants depending only on $r$.
On $[0,c_0/m]$ for a fixed small $c_0>0$,
$F(\sigma_i z)\le 1/(2m)$, so the survival powers are at least
$1/2$ by Bernoulli's inequality. Restrict the integrals to this interval.
This gives lower bounds of order $m\cdot m^{-3}$ for $J_i$ and
$m(m-1)m^{-2}$ for the difference. For the upper bounds the absolute
standard-normal survival divided by its density is
$\int_0^\infty \exp(-xy-y^2/2)dy$, decreasing for $x\ge0$. Integrating
the hazard from zero gives $1-F(x)\le\exp[-\sqrt{2/\pi_{\rm math}}x]$
since even the widest component satisfies it. The $I_i,J_i$ integrals
are therefore at most constants times $m\int_0^\infty(1,z^2)
\exp(-c_1 m z)dz$, of orders $1,m^{-2}$ respectively. The difference
is at most $I_i$. Reinstating $e$ proves both comparisons since
$3/4\le1-m^{-2}<1$.

The factor $(1-\rho_i)/\sigma_i^2$ is between $r$ and 1. Substitution
makes $q$ comparable to the summand in the theorem. A product of factors
$1-x_t$ with $0<x_t<1$ vanishes iff $\sum x_t$ diverges. Indeed
$-\log(1-x)\ge x$, and on a summable tail it is at most $2x$.
Apply this to the successive angle ratios. The power thresholds follow
by integrating $t^{-\gamma}$, including logarithmic divergence at
$\gamma=1$.

For the critical rate, $e=0$, substitute $z=y/m$ and let
$C=\sum_i w_i/\sigma_i$. The survival power differs from
$\exp[-\sqrt{2/\pi_{\rm math}}\, C\sigma_i y]$ by $o(1)$ at each fixed
$y$ by Taylor expansion at zero, uniformly for $\sigma_i$ in the stated
compact range. The previous exponential bound times $1+y^2$ dominates
both rescaled integrands. Integrating the limiting exponential and
twice differentiating its integral with respect to its rate yields
$$
 I_i=1/(\sigma_i C)+o(1),\qquad
 m^2 J_i=\pi_{\rm math}/(\sigma_i^3 C^3)+o(1).
$$
At $m_t\sim c\sqrt t$ we already proved $\theta_t\to0$. Thus $B\to1$,
$tq\to\nu$, and the derivative formula divided by $\theta$ tends to 1
uniformly in $q$. Hence $\log(\theta_t/\theta_{t+1})=(\nu+o(1))/t$.
Sum and divide by $\log t$. The finite prefix vanishes and the tail
error can be bounded by any positive multiple of the harmonic sum.

## Retaining the examples changes the boundary

Suppose the teacher fits the smallest eigenvector of the **sum** of
all its selected population matrices, giving every visit equal weight.
Start with a free axis and empty sum. Only an unbiased first visit
aligns immediately ($e_1=1$ or $m_1=1$). For an interior start with
a selective first visit there is an exact replacement for the series.
Define $a_t=p_t h_t$ and $b_t=1-h_t$. Then
$
 \theta_t\to0 \quad\Longleftrightarrow\quad
 \sum_t\frac{a_t}{\sum_{j\le t}(a_j+b_j)}=\infty.
$

Indeed every matrix difference $I-M_j$ acts in the same initial plane,
is positive semidefinite and strictly positive along $u$. Encode its
two-by-two traceless part by $(D_{11}-D_{22})+2iD_{12}$ for $D=I-M_j$.
A unit projector at angle $x$ becomes $\exp(2ix)$ and scalars vanish.
The complex sum before visit $t$ is $G_{t-1}\exp(2i\theta_{t-1})$
where $G$ is the cumulative plane gap and $G_0=0$. The next sum is
$
 Z_t=A_t+(G_{t-1}+B_t)\exp(2i\theta_{t-1}).
$
Thus the angle still decreases strictly and all summands lie within
angles zero and $2\theta_0$. Projecting on the bisector bounds
$G_t=|Z_t|$ between $\cos\theta_0\sum_{j\le t}(A_j+B_j)$ and the sum
itself. This also ensures the next axis stays in the original plane.
Apply the derivative proof with $q=A_t/(A_t+B_t+G_{t-1})$ and the
same comparisons. Retention now prevents one full refresh at a later
visit from aligning the axis exactly.

For precision bounded below the criterion becomes
$\sum_t(e_t+m_t^{-2})/t=\infty$. Every polynomial growth in greedy
search width stalls. At $m_t\sim c(\log t)^b$, $b>0$, the threshold
is $b=1/2$, equality included on the learning side. At equality with
no refresh and fixed $p$, $A_t\log t\to\nu(p)$, $B_t\to1$ and
$G_t/t\to1$ by averaging the convergent complex increments. The
previous angle calculation with $q\sim\nu/(t\log t)$ gives
$-\log\theta_t/\log\log t\to\nu(p)$.

This also identifies a timing constraint. For polynomial widths and
precision bounded below, replacing the easy choice with a random one
at visits $T_j>1$ repairs retention iff $\sum_j1/T_j=\infty$. One
can use $T_j\sim j\log j$ and have zero asymptotic intervention
fraction. If the cumulative intervention count instead satisfies
$N(t)=O(t/\log^{1+\delta}t)$ for any $\delta>0$, visits in the block
$[2^k,2^{k+1})$ contribute at most $N(2^{k+1})/2^k=O(k^{-1-\delta})$,
which is insufficient. Even identical counts within large blocks
can have different finite effects. This criterion concerns eventual
alignment, with every visit retained once.

## Falsification at finite width

The executable checks compare the integral with direct winning samples,
a full matrix eigensolve and the exact width-two orthogonal transition.
At $\rho=.85,p=.95$ no refresh, the switch is between 3 and 4. From
angle 1.2 radians after six population visits, two-choice success is
about .7518 at width 3 and .5294 at 16. Tests also check the critical
coefficient against quadrature, separately from the series proof.

These statements concern population updates with either full or zero retention. A
finite batch has to resolve a small rotation against estimation noise.
The Gaussian law does not cover repeated aliases, signal in many
directions, or fitting on retained examples. We test search pressure
in that setting separately. No exponent from this page is assigned to
a neural model.
