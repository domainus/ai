# 31C · The threshold for tracking a moving direction

[Stationary target](ROUNDS.md) · [linked applications](CHAIN.md).
The [static bypass](DIRECT_RESULT.md) could take more and more readings
in a single world. How fast must the world change to prevent that?
We allow the solver to change every probe and retain its entire history.
A single scalar information recursion bounds every such algorithm.

## Experiment and results

Start with a uniform unit vector $v_0$ in $d\ge3$ dimensions. Choose
a unit vector $x_t$ from past readings and independent coins, see
$$
 z_t=a_t v_t v_t^\top x_t+\xi_t/\sqrt d,\qquad
 v_{t+1}=\rho v_t+s u_t,\qquad s=\sqrt{1-\rho^2},\quad 0<\rho<1.
$$
Here $\xi$ is standard Gaussian, $u$ uniform on the unit sphere
perpendicular to the current direction. Use fresh independent randomness.
The strength can be any predictable scalar with $a_t^2\le A$.
No additional measurement of this world enters the history.
At time $t$ we estimate $v_t$ **after** the preceding drift and
**before** reading $z_t$. Let $R_t=(x_t^\top v_t)^2$ and set
$\lambda=\rho^2(1+A)$.

**Theorem 1.** For fixed $\rho,A>0$ as above the optimal mean $R_t$
has order, uniformly in deterministic integer $t\ge0$,
$$
\begin{array}{c|c}
 \lambda<1 & d^{-1}\\
 \lambda=1 & \min((1+t)/d,\ d^{-1/2})\\
 \lambda>1 & \min(\lambda^t/d,\ 1).
\end{array}
$$
The upper orders hold also for every fixed $L^k$ norm with integer $k\ge1$,
with constants allowed to depend on $k$. These are bounds on the
instantaneous accuracy. They do not bound the maximum over an unbounded
time window. Below threshold, even choosing a measurement direction
after a very long history gives $E R_t^2=O(d^{-2})$.

Above threshold, if $t-\log_\lambda d\to+\infty$, optimal mean
alignment tends to
$$
 r_*=\frac{1+\rho^2-\sqrt{(1-\rho^2)^2+4(1-\rho^2)/A}}{2}.
$$
Use constant $a_t=\sqrt A$ for attainability. All lower bounds are
attained in order by explicit strategies, uniform over the initial
orientation by randomizing the first direction. The mean upper bound
also bounds any worst-orientation guarantee.

## 1 · Moment information for a spherical posterior

At any time, condition on the transcript. Write $f$ for the density
of the current direction relative to uniform area, $S=\nabla\log f$
for its tangential score and $i_k=(E\|S\|^{2k})^{1/k}/d^2$.
The expectation includes the transcript. Start at $i_k=0$.
Each finite update multiplies a smooth positive density by a Gaussian
likelihood on a compact sphere. The prediction below averages over a
rotated sphere. Smoothness for fixed past follows by differentiating
under that compact integral. All score moments used below stay finite
by induction on the bounds. At fixed transcript the chosen probe is
constant, even for discontinuous policies.

Put $r=(E R^k)^{1/k}$ for any history-based output. Integration by
parts gives
$$
 (d+2k-2)E R^k=(2k-1)E R^{k-1}
  + E[(x^\top v)^{2k-1} x^\top S].
$$
Indeed for $w=x^\top v$, the spherical gradient is $x-wv$, its
squared norm $1-w^2$, and $\Delta w=-(d-1)w$ by summing second
derivatives on orthogonal great circles. Apply the product rule to
$\Delta w^{2k}$ and integrate against $f$. The integral of a tangential
divergence vanishes, also seen by extending the field radially through
a shell and using zero normal flux on both boundary spheres.

Bound $|x^\top S|\le\sqrt{1-R}\|S\|$ and apply Hölder with powers
$2k$ and $2k/(2k-1)$. The remaining moment is
$E[R^k(1-R)^{k/(2k-1)}]$. Under weighting by $R^k$ the mean $R$
is at least $r$ by monotonicity of probability norms. Concavity
therefore bounds that moment by $r^k(1-r)^{k/(2k-1)}$.
After dividing by $d r^{k-1}$ we obtain
$$
 r\le e+\sqrt{i_k r(1-r)},\qquad e=(2k-1)/d,\qquad
 r\le (i_k+2e)/(1+i_k). \tag{1}
$$
The last bound follows by squaring for $r>e$ and is immediate otherwise
(if $2e>1$ use $r\le1$). The case $r=0$ is immediate.

**Measurement.** The score increment at $v$ is centered Gaussian
conditional on $v$ and the past. Differentiating $a v(v^\top x)$
along a unit tangent $h$ gives $a[h(v^\top x)+v(h^\top x)]$.
The covariance in tangent coordinates is therefore
$\Sigma=d a^2[R I+x_\perp x_\perp^\top]$ with
$x_\perp=x-(v^\top x)v$. Its largest eigenvalue is $d a^2$
and its trace $d a^2(1+(d-2)R)$.

For a fixed vector $b$ and centered Gaussian $Z$ of covariance $\Sigma$,
differentiate $F(t)=E\|b+\sqrt t Z\|^{2k}$ for $t>0$. Integrating
each independent standard normal by parts replaces multiplication
by that normal by differentiation, including for singular $\Sigma$.
Writing $w=b+\sqrt t Z$ gives
$$
 F'=kE[\mathrm{tr}(\Sigma)\|w\|^{2k-2}
        +2(k-1)(w^\top\Sigma w)\|w\|^{2k-4}].
$$
Omit the second term at $k=1$. Thus $(F^{1/k})'\le
\mathrm{tr}\Sigma+2(k-1)\|\Sigma\|_{\rm op}$ by Hölder. Integrate
to one with continuity at zero. Apply this conditionally, then use
the triangle inequality in $L^k$ across pasts and true directions.
Immediately after the observation,
$$
 i_k^+\le i_k+A[e+(1-2/d)r]. \tag{2}
$$

## 2 · Transport of the score through a fixed-angle turn

Write $X,Y$ for the old and new directions. Under the uniform prior
their joint law is invariant under exchange, by rotating their
orthonormal frame. The new posterior given the past thus has density
$E[f(\rho Y+sU)\mid Y]$ under this reference law. At fixed $Y$ set
$X=\rho Y+sU$ and $L=\rho U-sY$. Write $\Pi$ for projection
perpendicular to both $U,Y$. Vary $Y$ along any tangent $h$,
transporting its sphere by the infinitesimal rotation $hY^\top-Yh^\top$.
The velocity of $X$ is $\rho\Pi h+(h^\top U)L$.
Differentiating the integral and dividing by its value gives the
new score as a conditional mean under the actual joint posterior.

One can move part of the derivative onto the integration sphere.
On the unit sphere in $Y^\perp$, the gradient of $U^\top h$ is
$\Pi h$ and its Laplacian is $-(d-2)U^\top h$. The gradient of
$f(X)$ in $U$ is $s f(X)\Pi S_X$. Hence for **any** real $b$
the new score equals
$$
 E\left[
 b\Pi S_X+
 U\left(L^\top S_X+\frac{(d-2)(\rho-b)}s\right)\ \bigg|\ Y,\text{past}
 \right]. \tag{3}
$$
This step avoids assigning a Lebesgue density to a singular turn.

At $b=\rho$ the squared norm inside is
$\rho^2\|S_X\|^2+s^2(L^\top S_X)^2$. Given $X$ and the history $L$
is uniform tangent (it is minus the forward innovation), so the
conditional second term averages to $s^2\|S_X\|^2/(d-1)$.
Jensen and the chord bound for $z\mapsto(\rho^2+s^2 z)^k$
on $[0,1]$ yield
$$
 i_{k,\mathrm{next}}\le
 [\rho^{2k}+(1-\rho^{2k})/(d-1)]^{1/k} i_k^+. \tag{4}
$$

For $k=1$ optimize $b$. The cross term in the expected square vanishes
by tangent symmetry. The bound before minimization is
$i_1^+[1+(d-2)b^2]/(d-1)+(d-2)^2(\rho-b)^2/(s^2d^2)$.
Complete the square to obtain
$$
 i_{1,\mathrm{next}}\le \frac{i_1^+}{d-1}
 +\frac{d-2}{d-1}\frac{\rho^2 i_1^+}
 {1+s^2 i_1^+ d^2/((d-1)(d-2))}. \tag{5}
$$

## 3 · Upper bounds

On bounded intervals (1), (2) and (4) give the increasing map
$$
 i_{k,t+1}\le \rho^2 G(i_{k,t})+O_k(1/d),
 \qquad G(u)=u+A u/(1+u).
$$
It suffices to stay on such an interval. Choose a constant $M$ so
large that $\rho^2G(M)<M$ and then take $d$ sufficiently large.
Induction from zero applies since the displayed upper map with
uniform error is increasing. Below threshold sum a geometric series.
At equality use $\rho^2 G(u)=u-\rho^2 A u^2/(1+u)$.
A sufficiently large constant times $d^{-1/2}$ is invariant as an
upper bound. Summing the increments also gives $O(t/d)$. Above
threshold use $\rho^2 G(u)\le\lambda u$. Apply (1) at the end.
In particular a convenient explicit subcritical second-moment
bound uses $B=[\rho^4+(1-\rho^4)/(d-1)]^{1/2}$. If $B(1+A)<1$,
$$
 (E R^2)^{1/2}\le [6+9AB/(1-B(1+A))]/d. \tag{6}
$$
This follows by iterating $i_{2,t+1}\le B[(1+A)i_{2,t}+9A/d]$.

For the limiting optimum, (5) instead gives
$i_{1,t+1}\le F(i_{1,t})+O(1/d)$ where
$F(u)=\rho^2 G(u)/(1+s^2G(u))$. In the coordinate $r=u/(1+u)$
the limiting map is
$$
 r\longmapsto \rho^2\frac{r+A r(1-r)}{1+A r(1-r)}.
$$
A positive fixed point must solve $1-\rho^2=A(1-r)(\rho^2-r)$.
Above threshold there is exactly one root $r_*$ in $(0,\rho^2)$.
The fixed point in the information coordinate is $u_*=r_* /(1-r_*)$.
Since $F$ is increasing and strictly concave with $F(0)=0$,
each $u_*+\epsilon$ is an upper barrier for large $d$. This proves
the desired limiting upper bound using (1).

## 4 · Matching constructive orders

Use $a=\sqrt A$ and $x_{t+1}=\mathrm{unit}(x_t+b z_t)$ for fixed
$b>0$. Put
$$
 h=1+ba,\quad k_0=1+b^2,\quad
 L=\rho^2 h^2/k_0,\quad g=(h^2-1)/k_0,\quad
 \nu=1-\rho^2/k_0 .
$$
Here $L$ denotes a scalar, distinct from the tangent vector of section 2.
Let $U=x^\top v$ and $R=U^2$. Conditional on the current state the
next signed overlap has the exact law
$$
 N=hU+b Z/\sqrt d,\quad
 D^2=N^2+(\sqrt{1-R}+b Z'/\sqrt d)^2+b^2 C/d,\quad
 U'=\rho N/D+s\sqrt{1-N^2/D^2}\ T. \tag{7}
$$
Use independent standard normals $Z,Z'$, chi-square $C$ with $d-2$
degrees of freedom and first coordinate $T$ of a uniform unit vector
in $d-1$ dimensions. Resolve the update along $v$, the perpendicular
component of $x$ and the remaining coordinates before applying the turn.
The zero-noise limit for the signed overlap is
$\psi(U)=\sqrt L\,U/\sqrt{1+gU^2}$.

Here are useful uniform moment estimates for fixed $j\ge1$:
$$
 E[R'^j\mid U]=\left(\frac{LR}{1+gR}\right)^j
                 +O_j(R^{j-1}/d+d^{-j}), \tag{8}
$$
and the one-sided bound for large $d$
$$
 E[R'\mid U]\ge LR-LgR^2+\frac{s^2 b^2}{(h^2+b^2)(d-1)}. \tag{9}
$$
To see (8), $D^2$ has mean $k_0+(h^2-1)R$. All fixed absolute
moments of order $p\ge1$ of its fluctuation are $O_p(d^{-p/2})$.
Expand even moments of the centered sum of independent normal squares.
Every surviving index occurs at least twice, giving $O_j(d^j)$
before division by $d^{2j}$. The extra linear normal terms have
the stated order directly. Use Hölder for intermediate orders.
The same fluctuation bound holds for $N-hU$ and for $T$, by writing
a uniform direction as a normal divided by its length and bounding
the lower half-length tail by arbitrarily high even moments.
Taylor expansion of $N/\sqrt{D^2}$ around the means on the event that
the squared denominator differs by less than $1/2$ gives mean error
$O(1/d)$ and $p$-th absolute error $O_p(d^{-p/2})$. On its complement
use boundedness of the ratio and the same high moments for the linear
terms. The turn adds a centered fluctuation with those absolute bounds.
Expand $(\psi+(U'-\psi))^{2j}$, using the better mean estimate for
the linear term and bounding powers from two onward by the sum of the
two end orders in (8).
For (9), Cauchy gives $E[N^2/D^2]\ge (E N)^2/E D^2$.
The turned expectation is affine in this mean with positive slope
$\rho^2-s^2/(d-1)$. At the Cauchy lower bound, the unused fraction
is at least $b^2/(h^2+b^2)$. Use $1/(1+gR)\ge1-gR$.

Choose $b=a$ so $L=\lambda$. Start $x$ uniform and independent.
Below threshold even a fresh guess attains $1/d$. At equality
or above use the $k=2$ upper orders already proved in (9).
At equality this yields
$E R_t\ge 1/d+c t/d-C t^3/d^2$ for $t\ge1$, and above equality
$E R_t\ge\lambda^t/d-C\lambda^{2t}/d^2$ by the geometric series.
Use these up to a sufficiently small constant times $\sqrt d$ or up
to $\lambda^t/d$ reaching a sufficiently small constant, respectively.
For larger horizons restart at an independent direction that many
steps from the end, ignoring earlier readings. Rounding the second
cutoff to an integer costs at most a constant factor. This proves
all lower orders.

## 5 · Onset and optimal long-run alignment

For any fixed $a,b$ with $L>1$, suppose $L^t/d\to\tau\in(0,\infty)$.
Then
$$
 R_t\ \Rightarrow\ \frac{\tau V Z^2}
  {1+\tau V g Z^2/(L-1)},\quad
 V=1+\nu/(L-1),\quad Z\sim N(0,1). \tag{10}
$$
For each fixed $m$, $\sqrt d U_m$ converges in law to a centered normal
of variance $L^m+\nu(L^m-1)/(L-1)$. At zero use the normalized normal
construction. In (7) the squared denominator tends to $k_0$, and
$\sqrt d T$ tends to a fresh standard normal. This adds variance
$\rho^2 b^2/k_0+s^2=\nu$ at each fixed step. For the remaining
steps $\psi$ is $\sqrt L$-Lipschitz. The uniform first absolute
error bound from (8)'s proof therefore gives
$$
 E|U_t-\psi^{t-m}(U_m)|\le C L^{(t-m)/2}/\sqrt d .
$$
The squared deterministic iterate after $n$ steps is
$L^nR/(1+g R (L^n-1)/(L-1))$, by a geometric sum on reciprocals,
also valid at zero by continuity. Take the dimension limit first and
then $m\to\infty$. This proves (10), for instance on bounded Lipschitz
test functions. The argument holds along converging parameter
sequences whose limit remains in the open supercritical region, using
their own $L$.

For $b=a$ take $t_0=\lfloor\log_\lambda d\rfloor$.
Every subsequence has a further subsequence with $\lambda^{t_0}/d$
converging in $[1/\lambda,1]$. The onset law has no atom at zero.
To reach the optimal plateau switch to $b_* =a(1-r_*)$.
Indeed for $0<r<1$ before a measurement the deterministic odds
before drift become $r(1+ba)^2/(1-r+b^2)$. Cauchy maximizes these
at $b=a(1-r)$ with value $r/(1-r)+Ar$. After multiplying the resulting
**probability** by $\rho^2$ this gives exactly section 3's limiting
map at $r_*$. Thus the second fixed-step recursion has
$L_*=1+g_* r_*>1$ and its deterministic iterates converge uniformly
to $r_*$ on each $[\epsilon,1]$. For any $t-t_0\to\infty$ use only
the last $t_0+M$ readings with
$M=\min(t-t_0,\lfloor\sqrt{\log d}\rfloor)$. Accumulated mean
approximation error in the last $M$ steps is $O(L_*^{M/2}/\sqrt d)=o(1)$.
Use the subsequence argument and let $\epsilon$ decrease to zero.
This proves the remaining assertion of Theorem 1.

We will also use this corollary. With fixed steps throughout, for
$t=O(\log d)$ and $t-\log_L d\to+\infty$ the overlap converges in
probability to $(L-1)/g$. The extra steps after onset can now be
longer than $M$. The first $M$ put the state in any given small
neighborhood of that fixed point with probability tending to one.
The squared deterministic map has derivative $1/L<1$ there. Choose
a closed interval centered there with derivative strictly below one.
It maps a positive distance inside itself. By the first absolute
error bound and a union bound all $O(\log d)$ remaining steps stay
in that interval with probability tending to one. This proof is
uniform along converging parameter sequences as above.

## 6 · Equality has a different scale

For the constant rule in (7), in its invariant distribution at $L=1$,
$$
 \sqrt d\,E R \longrightarrow 2\sqrt{\nu/g}\,
          \Gamma(3/4)/\Gamma(1/4). \tag{11}
$$
For $L<1$, $d E R\to\nu/(1-L)$. These are stationary statements,
not a mixing-time guarantee. At fixed $d$ and $b>0$, the normalized
Gaussian vector before the turn has a direction density bounded
below by a positive constant uniformly over incoming directions.
Integrate its density on radii between one and two and use compactness.
A uniform refresh gives the same law of $U'$ regardless of the start.
Subtract this common part and iterate the remaining kernel to get a
geometric mixture for the unique invariant law and convergence to it.

At equality the stationary version of (8) and
$1-(1+gR)^{-j}\ge c_j R$ on $[0,1]$ imply
$E R^{j+1}\le C_j(E R^{j-1}/d+d^{-j})$. Starting at $j=1$,
Cauchy and induction give $E R^j=O_j(d^{-j/2})$ for every $j$.
Below equality the same argument with $1-L^j>0$ gives $O_j(d^{-j})$.
From (7), for $U\to0$ as $d\to\infty$,
$d\,E[(U'-\psi(U))^2\mid U]\to\nu$. The linearized denominator
fluctuation is multiplied by $hU$, so tends to zero on this scale.
The turn term is centered, with conditional variance
$s^2(1-N^2/D^2)/(d-1)$. The Taylor estimates above bound all remainders.
This gives the subcritical limit by the stationary second-moment balance.

At equality expand $U'^{2j}$ in the same way. In stationary expectation
the deterministic change is $-jg E R^{j+1}+O_j(E R^{j+2})$.
The linear term is $O_j(E R^{j-1/2}/d)$, negligible on multiplying by
$d^{(j+1)/2}$. The quadratic term is
$j(2j-1)\nu E R^{j-1}/d+o_j(d^{-(j+1)/2})$, by the preceding
variance limit and uniform integrability from higher moments.
Terms of degree $l\ge3$ are $O_j(d^{-j/2-l/4})$.
Thus for $B=\sqrt d R$,
$$g E B^{j+1}=(2j-1)\nu E B^{j-1}+o(1).$$
Using odd $j$ determines all limiting moments of $B^2$.
They are those of a gamma variable of shape $1/4$, scale $4\nu/g$,
by integration of its density proportional to
$z^{-3/4}\exp(-g z/(4\nu))$ on the positive half-line.
Bounded higher moments give tightness and convergence of moments
on any weakly convergent subsequence. The limiting moments divided by
factorials define a series of positive radius. Hence every possible
limit has the same finite exponential transform near zero by expanding
the positive series. This determines the law (continue its Laplace
transform on positive arguments, then use density of polynomials in
$e^{-z}$ on $[0,1]$). Taking the square-root moment gives (11).
