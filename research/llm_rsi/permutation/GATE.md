# The extra cost of waiting for complete groups

## Theorem 4 · Joint inference can slow its own acquisition

Use $q\ge4$, $1\le M\le q$ exposed rows of one permutation,
positive fixed group counts $B_i$ there and no observations
on other rows. Assume $S_n\to\infty$ as in [Theorem 3](BOUNDARY.md).
The $s_n$ need not converge. Keep only groups with at least
$q-1$ distinct proposals. On these groups use the full
suggestion. The gate is decided before current grader coins.

Maintain a posterior $P$ with positive prior over permutations
and also a local posterior $Q_i$ for each exposed row
with any positive prior over labels. Both update on the same
retained evidence. $P_i$ denotes the $i$th marginal.
All choices use retained history and independent randomization,
with no skipped evidence fed back. Before visit $n$, let
$L=\log(1+S_{n-1})$, $\gamma=\exp(-aL)$ for $a\ge0$,
or $\gamma=0$ ($a=\infty$). Use independent positions
$N\ge q-1$ with law $\pi_i$ between a fixed positive multiple
of $p_i=(1-\gamma)P_i+\gamma Q_i$ and a constant times
$p_i+n^{-2}$ coordinatewise. Draw all groups independently
given prior history, with favorite the first mode of $\pi_i$.
Use the same channel as before with $r>0$ and deterministic
nonnegative $c_n$. Updates occur after the visit.

Put $k=(M-2)_+$ and

$$x_*=\max\left\{\frac1{q-2+k},\frac{1-ka}{q-2}\right\},$$

omitting the second term at $a=\infty$. The following conclusions hold almost surely.

* Each exposed local error has order $S_n^{-x_*+o(1)}$.
  Each exposed joint marginal error has that same exponent
  if $M<q$ and exponent $2x_*$ if $M=q$.
* With one omitted row its joint error has exponent $x_*$.
  With at least two omitted rows every omitted row retains
  positive error. The posterior tends to the prior conditioned
  on all exposed outputs being right.
* At $q=8,M=7$, drawing from the joint marginals gives
  $x_*=1/11$. Drawing from the local marginals gives $1/6$.
  The **updater** on permutations is identical. The exponent
  changes because the list gate acts on the proposal law.

These are posterior errors before any floor in the readout.
If $S_\infty<\infty$ all likelihood ratios have finite
positive limits by the increment bound in Theorem 3.

### Proof · the predictable information received at each row

Relabel outputs so the true permutation is the identity.
Let $u_{i,n}$ be the predictable chance of a complete list
at row $i$. Define $X_i(0)=0$ and

$$X_i(n)-X_i(n-1)=B_i s_n u_{i,n}
 [F(1+c_n)-G(1)].\tag{1}$$

For unexposed rows define $X_i=0$. The bracket is uniformly
between the positive $r-\log(1+r)$ and $R$.
For a single row $i$ and rival $j\ne i$ write $D_{ij}$
for its accumulated log likelihood of truth versus $j$,
without the prior. It is zero for unexposed rows. On
retention the two suggestions are separated. By the mean,
variance and martingale estimates of Theorem 3,
$D_{ij}$ converges to a finite value if $X_i$ stays bounded,
and lies between two positive multiples of $X_i$ eventually
if $X_i$ diverges. These statements hold simultaneously
over finitely many pairs. No claim of consistency is used
to define this clock.

A permutation $U$ relative to truth has posterior odds

$$\frac{\mu(U)}{\mu(T)}
 \exp\left(-\sum_{i:U_i\ne i}D_{i,U_i}\right). \tag{2}$$

All these odds are bounded along each path. Posterior truth
and each local truth thus stay bounded away from zero.
When $X_i$ is large enough
the local and joint masses on any wrong answer are at most
$C\exp(-cX_i)$ for pathwise constants $C,c>0$. This also
holds if $X_i$ stays bounded, by increasing $C$. For the
joint bound every permutation with $U_i=j$ pays the row's
$D_{ij}$ and the other terms are bounded below. In
particular for divergent rows the favorite is eventually
the true output. Equation (1) is then exactly the predictable
mean increment of each $D_{ij}$. Hence

$$D_{ij}=X_i+o(X_i)\quad\text{on divergent rows}.\tag{3}$$

Here and below finite clocks cost at most a path-dependent
constant. One must allow a priori that some rows receive
only finite total information even with $S_\infty=\infty$.

### First bound on all clocks

In this proof $X_i$ without a time argument refers to just
before visit $n$. Put $d=q-2\ge2$ and
$\Delta L=\log(1+S_n)-L\sim s_n e^{-L}$.
Completeness needs at least $d$ distinct wrong outputs.
A union bound on positions using the preceding coarse
estimate gives
$u_{i,n}\le C(e^{-cdX_i}+n^{-2})$.
Since $S_{n-1}=O(n)$, $n^{-2}=o(e^{-L})$.
Above a line $X_i\ge A L$ for sufficiently large $A$,
the increment in (1) is $o(\Delta L)$ uniformly there.
The excess above the line cannot grow there for late $n$.
A crossing from below adds at most a bounded step by (1).
Thus every $X_i=O(1+L)$.

### The true cost of distinct wrong outputs

Now $D_{ij}=X_i+o(L)$ for all pairs by (3), including finite
clocks. Uniformly over $j\ne i$,

$$Q_i(j)=e^{-X_i+o(L)},\qquad
P_i(j)=e^{-X_i-X_j+o(L)}.\tag{4}$$

The lower bound comes from the transposition $ij$ in (2).
The upper bound holds since a permutation mapping $i$ to $j$
must move both $i$ and $j$. Bounded normalization contributes
only $O(1)$ to the logs. Consequently for a wrong label
$p_i(j)=e^{-X_i-\min(aL,X_j)+o(L)}$. Use $X_j$ for
$a=\infty$ and zero extra cost for $a=0$.

Let $H_i$ be $dX_i$ plus the sum of the $d$ smallest
$\min(aL,X_j)$ over $j\ne i$. A prescribed sequence of
truth followed by these $d$ wrong labels ensures completeness.
Conversely every complete list contains some $d$ distinct
wrong outputs. Use the position union bound and expand the
upper products. Terms containing any floor are $O(n^{-2})$.
Thus with $\Delta X_i=X_i(n)-X_i(n-1)$,

$$e^{-H_i-o(L)}\ \le\ \Delta X_i/s_n\
 \le\ e^{-H_i+o(L)}+O(n^{-2}).\tag{5}$$

The factor $B_i$ and bounded coefficients in (1) are absorbed
in the sublinear errors. All errors can be bounded uniformly
over the finite set of exposed rows on a probability-one
event.

### Equalization without an independence assumption on clocks

For two exposed rows with $X_i\ge X_j$,

$$H_i-H_j\ge(d-1)(X_i-X_j).$$

The sums of smallest elements differ by changing just one
element, with effect at most $X_i-X_j$. This is why the
argument assumes $q\ge4$. Whenever $X_i-X_j\ge\epsilon L$,
(5) implies $\Delta X_i\le o(1)\Delta X_j+o(\Delta L)$.
Above that line the difference minus $\epsilon L$ cannot
increase eventually. An upward crossing overshoots by at
most a constant. Divide by $L\to\infty$ and take a countable
sequence of $\epsilon$ decreasing to zero. Thus all exposed
clocks differ by $o(L)$, also trivially true at $M=1$.

There are $q-M$ unexposed zero clocks to choose from. The
remaining number of selected exposed clocks is $k=(M-2)_+$.
Accordingly

$$H_i=d X_i+k\min(aL,X_i)+o(L).$$

The continuous increasing function $d x+k\min(a,x)$
has unique positive root of the level-one equation at $x_*$.
For every $b>x_*$, above $bL$ equation (5) implies
$\Delta X_i=o(\Delta L)$, so the positive excess is bounded.
For $0<b<x_*$, below $bL$ it gives
$\Delta X_i/\Delta L\to\infty$ along those visits.
The deficit then decreases there and each new downward
crossing adds at most $b\Delta L$. This proves
$X_i/L\to x_*$ without postulating that the clocks diverge.

Finally sum (4) over wrong outputs. At $M=q$ each rival
moves a second exposed row, costing another $x_* L$.
Otherwise a transposition with an unexposed row costs only
$x_* L$. With exactly one missing row each wrong output on
it must move an exposed row and each is possible by a swap.
With two or more missing rows the permutations agreeing on
exposed outputs all have identical likelihood. All others
vanish in posterior probability by (2). The strictly positive
prior gives the claimed residual ambiguity.
