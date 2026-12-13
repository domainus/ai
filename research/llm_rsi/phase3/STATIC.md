# 31C · Sharp static benchmark, including adaptive inner probes

[Model and notation](CHAIN.md) · [posterior estimates](TRACKING.md).
The reviewer suggested estimating the strength of each world from
a small pilot, then weighting the remaining diagnostics by that
strength. Here we prove optimality even allowing aggregate measurements
and arbitrary use of their feedback to adapt the solver.

**Theorem 3.** In the linked experiment with fixed $K\ge2$, one
revision round and at most $C d^2$ readings, $0<C<\infty$, the best
limiting correlation guaranteed with probability tending to one is
$$
 f(\sqrt{96 C}),\qquad
 f(s)=\sqrt{E\tanh^2(s(s+Z))},\quad Z\sim N(0,1).
$$
Specifically some unit estimates have correlation converging in
probability to this value. For every fixed $\epsilon>0$, the probability
of exceeding it by $\epsilon$ even in absolute value stays bounded
away from one, uniformly over all learners. This is a prior upper
bound and hence also one on worst-case guarantees. The construction
works at every sign vector. This is not a bound on rare wins or a
statement about optimal expected correlation.

## 1 · Attainment with diagnostics alone

Take $m=\lfloor C d^2/L\rfloor$ worlds at setting $K$, each of
$L=\lceil d^{7/4}\rceil$ diagnostics and no aggregates. In each
world reserve $q=\lceil d^{13/8}\rceil$ readings as a pilot. Work
at large $d$ so $0<q<L$. Use a fixed probe, let $W=dR$, and set
$$
 \widehat W=\left[\frac{d^2}{64}
   (\|\bar s_{\rm pilot}\|^2-2/q)\right]_+^{1/2}.
$$
The pilot mean has covariance $I/(dq)$ and mean $8R g_K$. The
expected squared length conditional on $R$ is $64R^2+2/q$ and
its variance is $4/(dq^2)+256R^2/(dq)$ by expansion into a
linear and a centered quadratic normal term. Thus
$$
 E(\widehat W-W)^2\le E|\widehat W^2-W^2|
 \le O(d^{3/2}/q+\sqrt{d/q})=o(1).
$$
Here $EW=1$, $EW^2=3d/(d+2)$ and $EW^4\le105$ by (1)'s
preceding identity in the tracking proof at score zero.
The empirical averages of $W^2,\widehat W W,\widehat W^2$ all
tend to three in probability by the variance bound, Markov and
Cauchy. Conditional on pilots and strengths, the weighted signal
in a last-block coordinate, in units of its noise standard deviation, is
$$
 Y_i=\frac{\sqrt{d(L-q)}\sum_j\widehat W_j\bar s_{j,\rm rest,i}}
            {\sqrt{\sum_j\widehat W_j^2}}
     =S\sigma_i+Z_i,\qquad
 S=8\sqrt{(L-q)/2}\frac{\sum_j\widehat W_j R_j}
                              {\sqrt{\sum_j\widehat W_j^2}}
     \ \xrightarrow{P}\ s=\sqrt{96C},
$$
with independent standard normals and $\sigma_i=\sqrt d\,\theta_{K,i}$.
Return the unit normalization of the vector $\tanh(sY_i)$,
breaking any zero-norm exceptions arbitrarily. For the fair sign
problem at signal $s$, the ratio of the two likelihoods is $e^{2sY}$.
The conditional sign mean is $\tanh(sY)$. Hence
$E[\sigma\tanh(sY)]=E[\tanh^2(sY)]=f(s)^2$, also for either
fixed sign by symmetry. Conditional variances of both empirical
averages are at most $1/d$, and expectations vary continuously with
$S$. This proves attainment. Using equal weights gives only
$S\to\sqrt{32C}$. It loses a factor three in squared signal.

## 2 · A weakly observed direction stays close to uniform

Fix the entire schedule and external coins, independent of the signs.
For the upper bound clip all coefficients $8h^\top g_K$ at
$\pm\sqrt A$ with $A=256\log(d)/d$. The probability that anything
changes is at most $2Cd^2 e^{-d A/64}=o(1)$ by the two-block tail
bound in the chain proof. Leave earlier settings alone. We condition
on actual signs and the public past preceding each fresh experiment
at $K$. In that world the tracking information obeys
$$
 i_{1,t+1}\le (1/2+1/(2(d-1))) [(1+A)i_{1,t}+3A/d].
$$
So $i_{1,t}=O(A/d)$ uniformly at every time. In addition,
$E R^k=O_k(d^{-k})$ at every probe for fixed $k$, by dominance
by the fixed bound $A_0=1/4$ for all sufficiently large $d$.

For the current posterior $p$ on directions relative to uniform
area $\mu$, these facts imply
$$
 E\|p\,d\mu-d\mu\|_{\rm TV}^2=O(A). \tag{1}
$$
Here is an elementary proof. For independent standard normal vectors
$X,Y$, write $G(X)=\sqrt{p(X/\|X\|)}$ for fixed posterior.
Along $X(t)=X\cos t+Y\sin t$ the velocity is an independent
standard normal at each time. Integrate the derivative from zero
to $\pi/2$ and apply Cauchy to get
$$
 2\operatorname{Var}(G(X))\le(\pi/2)^2 E\|\nabla G(X)\|^2
 =\frac{(\pi/2)^2}{4(d-2)}\int p\|\nabla_{\rm sph}\log p\|^2 d\mu.
$$
The path almost surely avoids the origin. The final factor uses
$E\|X\|^{-2}=1/(d-2)$ by one integration by parts in the radial
normal density. Cauchy on $(\sqrt p-1)(\sqrt p+1)$ gives
$\|p\,d\mu-d\mu\|_{\rm TV}^2\le1-(\int\sqrt p\,d\mu)^2$.
Average over histories and apply the $i_1$ estimate.

## 3 · Marginalizing the moving axis saves a factor

A comparison that reveals the hidden directions when charging
aggregate measurements is too expensive for a sharp constant.
Instead compare each aggregate returned at setting $K$, conditional
on its public past and signs, to pure noise. In noise units its
mean shift is the random vector $M=\sqrt d\,a v(v^\top x)$.
For $\bar E$ averaging the posterior of $v$ at fixed public past,
$$
 E\|M\|^4=O(A^2),\qquad E\|\bar E M\|^2=O(A/d).
$$
For the second assertion take the top eigenvector of $\bar E vv^\top$,
a permissible probe since here the signs are fixed constants.
Its squared eigenvalue is at most the conditional fourth moment of
its projection by Jensen. Use the $k=2$ bound above. One can choose
ties measurably by projecting coordinate vectors successively on
the top eigenspace and using the first nonzero projection.

Let $Q$ be standard Gaussian, $P$ its mixture shifted by $M$,
and $P_0$ the mixture with $M_0=M\,1_{\{\|M\|\le1\}}$.
Including the latent shift gives $D(P\|P_0)\le\bar E\|M-M_0\|^2/2$.
Also $\log(dP_0/dQ)$ has gradient of norm at most one, a weighted
mean of the bounded shifts. By coupling with the same Gaussian,
$$
 D(P\|Q)\le D(P\|P_0)+D(P_0\|Q)+\bar E\|M-M_0\|.
$$
For an independent conditional copy $\widetilde M_0$, integrating
the product of two normal likelihoods gives
$$
 D(P_0\|Q)\le\int(dP_0/dQ)^2 dQ-1
 =\bar E e^{M_0^\top\widetilde M_0}-1
 \le\|\bar E M_0\|^2+2(\bar E\|M_0\|^2)^2.
$$
Use $\log z\le z-1$ and Taylor on $[-1,1]$.
Both truncation costs are bounded by $\bar E\|M\|^4$. This also
bounds the squared change of conditional mean. Averaging, the per
aggregate cost is $O(A/d+A^2)$ in divergence.

## 4 · Replacing terminal strength without revealing the axis

At the last probe in each setting-$K$ world, couple the actual
posterior direction to a fresh uniform direction so they agree
except with probability equal to their total variation. Draw from
the common density $\min(p,1)$ with its integrated mass and otherwise
from the two normalized remainders. Denote the fresh squared
overlap by $R'$. It has the uniform projection law conditional on
everything preceding this terminal observation, including all
signs. Thus its law does not depend on the probe. The coupling
and (1) give
$$
 E(R-R')^2\le\sqrt{E(R-R')^4\ \Pr(R\ne R')}
             =O(A^{1/4}/d^2).
$$
Use the fourth-moment bound above on both marginals. Adjoin $R'$
to the probability space **only at this point**, hidden from the
agent. Independent worlds make earlier such augmentations irrelevant
to each new posterior given past observations and signs.

Compare the actual augmented law to a reference with pure-noise
aggregates at $K$, fresh independent $R'$ as just described and
terminal means $8R'g_K$ at $K$. Other settings are unchanged.
Conditional on prior history and $R'$, retaining the coupling
variable $R$ in both laws to bound the divergence costs at most
$32d\,\ell E(R-R')^2$ on average for $\ell$ terminal readings.
The chain rule and section 3 give total divergence, including
signs, schedule, all public observations and all $R'$,
$$
 O\big(Cd^2 (A/d+A^2)+Cd A^{1/4}\big)=o(d). \tag{2}
$$
This is a divergence estimate only. It need not give vanishing
total variation for the entire transcript. It transfers events
that are exponentially unlikely in dimension.

## 5 · The reference experiment is a Gaussian bit channel

Reveal the prefix signs and the adjoined strengths for this analysis.
The law of that prefix, plan and strength sequence is the same under
both augmented laws. Condition on them in the reference experiment.
Only terminal last-block observations contain $\theta_K$.
All other observations can be simulated given these values and
independent coins. Adaptive solver probes cannot affect the fresh
strength law. Summing the normal log likelihood ratios for each
bit reduces the data exactly to independent $Y_i=S\sigma_i+Z_i$ with
$$
 S^2=32\sum_j\ell_j(R'_j)^2,\qquad
 E S^2\le 96 C d/(d+2).
$$
When $S=0$ there is no information. By Markov, for any $u>0$
the event $S^2\le96C+u$ has probability bounded below by
$u/(96C+u)$ under **both** laws.

The reference conditional posterior mean vector of $\theta_K$
has coordinates $\tanh(SY_i)/\sqrt d$. Its squared norm is the
mean of independent $[0,1]$ variables with mean $f(S)^2$.
This last quantity is continuous and increasing (weakly):
a lower-signal observation can be made by rescaling a higher one
and adding independent normal noise, so conditional Jensen applies
to the two posterior means. Conditional on the data, the bits
are independent, so projection on any chosen unit estimate differs
from the conditional mean projection by more than $w>0$ with
probability at most $2e^{-dw^2/2}$. The analogous upper tail for
the squared norm has bound $e^{-2dw^2}$. To derive both, tilt each
bounded summand by its exponential. The second derivative of the log
moment is its tilted variance, at most squared range divided by four
by centering at the midpoint. Integrate twice, add and optimize.
The sums of squared ranges are respectively $4/d$ and $1/d$.

Choose $u$ small by continuity. Thus absolute correlation exceeding
$f(\sqrt{96C})+\epsilon$ **and** $S^2\le96C+u$ has reference
probability exponentially small in $d$. By (2) and the binary event
bound in the chain proof its actual probability goes to zero.
The low-strength event still has positive mass. Removing clipping
finishes the proof.

This answers the one-round question. It does not identify the
quadratic leading constant for intermediate numbers of rounds,
or an optimal procedure if an experiment can adapt $h$ during a world.
