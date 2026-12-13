# 31C · Six revisions versus five at a fixed budget

[Model and converse](CHAIN.md) · [tracking law](TRACKING.md) ·
[integer certificate](chain_bound.py).

In dimension 262,144, with six links and 72 total readings, take
success to mean absolute correlation at least 1/2 with the last
hidden sign vector. The following are finite probability inequalities.

| Program | Aggregates and diagnostics per link | Success |
|---|---:|---:|
| At most five revision rounds, arbitrary solver | Any allocation within 72 | $<.007796$ |
| Six revisions, constant step | 8 + 4 | $>.96404$ |
| Six revisions, same step | 10 + 2 | $>.99565$ |

The converse uses the uniform prior. The last two guarantees are
uniform in all sign vectors and imply positive signed correlation.
The two allocations have the same number of readings. The latter
also returns fewer coordinates. The bounds do not by themselves
rank their true success probabilities. These are oracle costs,
not estimates of running time for a language model.

## Proof of the two constructive bounds

Use the algorithm in section 4 of the chain proof with the specified
counts. Let the maximum acceptable fraction of wrong incoming signs
be $p=.01$ for 8 + 4 and $.04$ for 10 + 2. In (7) of the tracking
proof, $b=\sqrt{32}$ and $h\ge h_0=1+32(1-2p)$. Both the actual
incoming fraction and the sign vector may be fixed arbitrarily
subject to this restriction. The scalar law is exact for a newly
randomized initial probe.

We will bound the probability that the outgoing signed solver
overlap $u$ has $|u|\le1/2$. On the complement $R>1/4$.
With $\ell$ diagnostics the Gaussian signal per sign in units of
the standard deviation is $8\sqrt{\ell/2}\,R$, respectively above
$\sqrt8$ or 2. Integrating the normal density on $[x,\infty)$
with multiplier $z/x\ge1$ bounds the tail by
$e^{-x^2/2}/(x\sqrt{2\pi})$. The bit error probabilities are thus
below .003 and .03 respectively. Conditional on the terminal state
the indicators are independent. The exponential bound in section 5
of [the static proof](STATIC.md) gives probability at most
$\exp(-2d(.007)^2)<e^{-18}$ of exceeding $p$ in either case.

### Inverting a noisy update

Realize the scalar chain using independent noises in (7), common
to all hypothetical starting overlaps. Write $T$ for the scalar
turn noise, $C$ for the chi-square variable. Outside a set of
probability at most $7e^{-18}$ per step, simultaneously
$$
 |Z|,|Z'|\le6,\quad |T|\le t=.012,\quad C\le1.02d.
$$
For the two normal tails use the exponential moment. The same
bound with variance proxy $1/(d-1)$ applies to $T$, since its odd
moments vanish and its $2j$th moment is at most
$(2j-1)!!/(d-1)^j$ by the spherical identity at zero score.
For the chi-square tail integrate squared-normal exponentials to get
$E e^{z C}=(1-2z)^{-(d-2)/2}$. Substitute $z=.02/(2\cdot1.02)$
and use $x-\log(1+x)\ge x^2/(2(1+x))$ by integration.

Fix a good noise tape with $C>0$ (a null event is omitted). Put
$$
 N=h u+bZ/\sqrt d,\quad
 B=\sqrt{(\sqrt{1-u^2}+bZ'/\sqrt d)^2+b^2 C/d},\quad
 z=N/\sqrt{N^2+B^2}.
$$
The next overlap is $F(u)=(z+T\sqrt{1-z^2})/\sqrt2$.
We have $B<5.82$, $|B'|\le |u|/\sqrt{1-u^2}$ in the interior
and $|bZ/\sqrt d|<.067$. If $|F(u)|\le y$ then
$$
 |z|\le r=1.415 y+t,\quad
 |N|/B\le c=r/\sqrt{1-r^2},\quad
 |u|\le w=(5.82 c+.067)/h_0 .
$$
We only use $0<y\le1/2$ where $w<.21$.
Differentiate $z$ to get
$(1-z^2)^{3/2}(h-(N/B)B')/B$. Thus on this inverse image
$$
 F'(u)\ge m(y)=
 \frac{.707(1-tc)(1-r^2)^{3/2}}{5.82}
 \left(h_0-\frac{cw}{\sqrt{1-w^2}}\right)>0 .
$$
Each value in $[-y,y]$ has at most one preimage. Indeed every
crossing is strictly upwards and is away from the endpoints.
Two such crossings would require a return through the same level
with nonpositive derivative. Equivalently, apply this fact to
each value in the interval to see that the inverse image is an
interval or empty. Its inverse length per unit output is bounded by
$1/m(y)$ by the mean value theorem.

### Probability accounting

For $i=1,\ldots,16$, take the two terminal intervals with absolute
values between $(i-1)/32$ and $i/32$. Starting at $y=i/32$,
multiply inverse length bounds backwards through all steps, updating
$y\gets w$ each time. The resulting product times $1/16$ bounds the
combined initial length for this pair. The uniform starting
direction has scalar density proportional to
$(1-u^2)^{(d-3)/2}$. Its peak at zero is
$E\sqrt{\chi^2_{d-1}}/\sqrt{2\pi}<210$, by conditioning a normalized
Gaussian on the perpendicular squared length, changing variables and
using Cauchy. Thus the sum of lengths times 210 bounds the probability
of a small terminal value on any fixed good tape.

The code rounds the radii, ratios and inverse lengths upwards to a
grid of $10^{-10}$, and square roots in lower bounds downwards by
integer square root. It uses positive exponential series for all tail
bounds. Add $(7n+1)e^{-18}$ per stage for $n$ aggregates. Sum these
bounds over the six possible first failed stages. On no failure
the final correlation is at least $1-2p$. This proves the table.
The argument covers noise cancellations and either sign of the
initial projection, without assuming a lower bound on its magnitude.
