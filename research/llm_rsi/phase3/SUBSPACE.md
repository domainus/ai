# 30C · Why a single pilot can be enough

Public diagnostic 8621. The [first comparison](RESIDUAL_RESULT.md) used
a pooled estimator that loses precision under adaptive testing. The
independent review found the same likelihood correction and ran a
separate low-noise check. Treat the small-noise direction as known.
Here we derive its size, its best possible leading constant for this
estimator, and a prediction for the failure of the pilot approximation.

## Joint likelihood under adaptive measurement

Let $A=I-\delta P$ with $\delta=15/16$ and $P$ an unknown orthogonal
projector of rank $0<q<d/2$. At each of $n$ visits choose a $d$ by $d$
test matrix $T$ of squared Frobenius norm $d$ before observing
$Y=TA+\sigma W/\sqrt d$. Entries of $W$ are fresh independent standard
normals. Start with $T=I$. Later designs may be singular in this analysis.
The conditional law of each design given the observed past and any
external coins is the same under every $P$.

Put $G=\sum T^TT$ and
$K=\sum[T^T(T-Y)+(T-Y)^TT]-\delta G$.
After dropping factors independent of $P$, maximizing likelihood
minimizes $\sum\|Y-T+\delta TP\|_F^2$. Using $P^2=P$ leaves
$-\delta\,\mathrm{tr}(PK)$ plus a constant. In the eigenbasis of
$K$, diagonal entries of a projector are in $[0,1]$ and sum to $q$.
Thus taking the top $q$ eigenvectors gives a maximum likelihood
projector $\hat P$, even with feedback. The deployed learner is
$B=I+15\hat P$. Its exact conditional error on a fresh isotropic
unit signal obeys

$$|I-BA|^2=\frac{225(1+1/256)}{d}\big(q-\mathrm{tr}(\hat P P)\big).$$

Indeed $B-A^{-1}=15(\hat P-P)$, and the two traces of
$(\hat P-P)^2$ against $P$ and $I-P$ are both $q-\mathrm{tr}(\hat P P)$.

## Leading error and optimal design

Couple readings at all noise levels by using the same $W$ matrices.
Assume that conditional on $P$ and external coins each design converges
almost surely at zero noise to a limit independent of all $W$. This
holds for our continuous rules by the eigengap below. Write $G_0$ for
the limiting Gram sum. In the true weak and strong subspaces let the
eigenvalues of its two diagonal blocks be $\lambda_i$ and $\mu_j$.
All are at least one.

For fixed designs or conditional on external coins and $P$ as above,

$$\lim_{\sigma\downarrow0}\frac{\mathbb E|I-BA|^2}{\sigma^2}
=\frac{257}{d^2}\sum_{i=1}^{q}\sum_{j=1}^{d-q}
\frac1{\lambda_i+\mu_j}.\tag{1}$$

**Proof.** In these two subspaces the score splits exactly as
$K=D+\sigma Z$ with
$D=\delta(GP+PG-G)=\delta\,\mathrm{diag}(G_{11},-G_{22})$ and
$Z=-\sum(T^TW+W^TT)/\sqrt d$. The noiseless part has gap at least
$2\delta$ even if the design is changing. By optimality,

$$\delta\|\hat P-P\|_F^2
\le\mathrm{tr}(D(P-\hat P))\le
\sigma\|Z\|_F\|\hat P-P\|_F.$$

The first inequality uses $G_{11},G_{22}\succeq I$ and the two equal
lost traces. Also $\|Z\|_F\le 2\sum\|W\|_F$. This gives integrable
domination for squared errors divided by $\sigma^2$, and convergence
$\hat P\to P$. By idempotence the diagonal blocks of $\hat P-P$ are
$O(\sigma^2)$ pathwise, as seen by taking the diagonal blocks of
$(\hat P-P)^2$. The cross block of $K\hat P=\hat P K$ gives

$$\delta(G_{11}X+X G_{22})=(\hat P Z-Z\hat P)_{12},\qquad
X=\hat P_{12}/\sigma.$$

The linear operator on the left is invertible with inverse norm at most
$1/(2\delta)$ in Frobenius norm by diagonalizing the two blocks. Taking
limits in their limiting eigenbases gives $X_{ij}\to
(Z_0)_{ij}/[\delta(\lambda_i+\mu_j)]$. For two distinct basis vectors
the columns of each rotated $W$ are independent and rotationally
invariant. Each numerator has variance $(\lambda_i+\mu_j)/d$ since the
limiting designs do not depend on these noises. Finally
$q-\mathrm{tr}(\hat P P)=\|\hat P-P\|_F^2/2$, and
$225(1+1/256)/\delta^2=257$. Integrate the limit.

**Consequence.** The mean of the pair sums in (1) is at most
$2+(n-1)d/q$. The first visit contributes two. Each subsequent unit of
energy allocated to the weak block contributes $1/q$ to the mean, and
each unit in the strong block contributes only $1/(d-q)$. Apply convexity
of the reciprocal to obtain a lower bound by using the maximal mean in
every denominator. It is attained by spending all remaining energy
uniformly on the *first* estimated weak subspace at every later visit.
It converges to the true subspace as noise vanishes. This bound is for
the specified maximum likelihood learner and regular designs. It is not
a general Bayes or minimax lower bound.

For the normalized $T=I+(a-1)\hat P$ before rescaling, use any prior
consistent estimate. Every pair sum in (1) becomes
$2+(n-1)d(a^2+1)/(qa^2+d-q)$. Updating the estimate at every visit or
freezing after the first gives the **same leading coefficient**.
This explains why several positive effects against a fixed starting
procedure need not survive comparison with one revision.

## Fresh public test

Use [subspace.py](subspace.py) with 256 rotated channels per rank and
six visits. Treat each uncertainty level as its own panel. Pair errors
across algorithms. Measure the fraction of subspace missed,
$1-\mathrm{tr}(\hat P P)/q$, and convert to signal error by the identity
above. Uniform uses $a=1$. Root and Full use 4 and 16 from 30B. For each
give the continuous rule a rival whose tests freeze after the pilot.
All estimate from the full history.

* At $d=36,q=9$ predict coefficients $257/64$, $4883/2016$,
  $66563/30176$ for Uniform, Root and Full. The lower bound is $771/352$.
  At $\sigma=.012,.04,.1$ require every observed signal error divided
  by $\sigma^2$ within 6% of its prediction and less than 2% relative
  difference between either continuous rule and its pilot. These are
  finite-sample conjectures. The limit alone gives no tolerance.
* For the first high-noise stress at $d=64,q=1$ use
  $\sigma=.75,1.5,3$. The pilot now has to identify one direction
  among 64 from a single noisy matrix. Predict at least one level
  where Full gains .05 in mean recovered fraction over both Full1
  and Uniform. Compare Root against the same controls too. Do not
  infer that these amplitudes are optimal.

An adaptive test here is still a fixed algorithm. Even success would
only locate headroom for learning a better procedure. No private data,
model calls, client solves or confirmation.
