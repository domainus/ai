# 45A · How much can a proof sampler change at once?

A solver rarely finds a proof. Its teacher needs examples of success
to estimate what helped. Can the teacher use the successes it found
to improve **how it samples the next batch**? Here is an exact limit
for one rule that uses the estimator's own second moment. In the
worst case a sampler that forgets all earlier decisions needs a
step $H$ times smaller than one with full memory. The sharp answer
for every pattern of recall is a weighted antichain bound.

This is a population result. It assumes exact expectations, which
can be harder to obtain than finding one proof. It gives a falsifier
for an update and a design for a cheap control. It supplies no
empirical evidence of recursive transfer.

## Experiment and update

Take finite action strings $x$ of length $H$ and fixed masses
$a(x)\ge 0$ with $A=\sum a>0$. For example, use a solver's rollout
probability times the indicator that independent replay accepts.
Sampling from $q$ and returning $a(x)/q(x)$ estimates $A$ without bias.
Require positive probability on the target support. We minimize

$$
 C(q)=\sum_x a(x)^2/q(x), \qquad
 b(x)=a(x)^2/[q(x) C(q)] .
$$

Variance is $C-A^2$. Think of $b$ as the fraction of the second
moment due to each path. On a sample **from q** its unnormalized
weight is $(a/q)^2$. It changes after every update.

At decision $i$, observe $x_{P_i}$ for a fixed subset of earlier
positions. Use a separate probability table $q_i$ per time and
context. The path probability is their product. Write $r_i$ for
the conditional distribution of action $i$ given that context
under $b$. Simultaneously replace each row by

$$
 q'_i=\frac{q_i^{1-\alpha_i} r_i^{\alpha_i}}{Z_i},
 \qquad Z_i=\sum_j q_{ij}^{1-\alpha_i}r_{ij}^{\alpha_i}. \tag{1}
$$

Exponents lie in $[0,1]$. At zero keep the row, at one take $r_i$.
Ignore unvisited contexts. Zero probabilities in $r_i$ cannot
remove a positive target in the population. A missing observation
in a finite sample is different.

Holding all other tables fixed, the exact best response is (1)
at $1/2$. Indeed the row's contribution is $\sum c_j/q_{ij}$
where $c_j$ is independent of this row and proportional to
$q_{ij} r_{ij}$. Cauchy–Schwarz gives the minimizing square root.
Doing this in parallel can make variance arbitrarily worse.

## Theorem 1 · Sharp global steps

Order decisions by $i\prec j$ when $P_i\cup\{i\}\subseteq P_j$.
This is a strict partial order. Call a set of pairwise incomparable
decisions an antichain. Then $C(q')\le C(q)$ for every choice of
masses and tables **if and only if**

$$
                 \max_{B\text{ antichain}}\ \sum_{i\in B}\alpha_i\le1. \tag{2}
$$

Necessity already holds with binary actions. Violations permit
unbounded $C(q')/C(q)$. Thus the largest common safe step is $1/w$
for width $w$ (maximum antichain size). At full recall $w=1$.
With just the last $d$ decisions retained, $0\le d<H$, width is
$H-d$. The first $d+1$ positions form a chain, and positions
$d+1,\ldots,H$ form an antichain using one-based indices.

**Chain decomposition.** Under (2) there is a random chain with
inclusion probabilities $\alpha_i$, allowing the empty chain.
Here is a finite proof. For integers $N$, replace $i$ by
$\lfloor N\alpha_i\rfloor$ incomparable copies, keeping all
comparabilities between distinct originals. Any antichain has size
at most $N$. To see why $N$ chains suffice, make two copies of the
resulting set of $m$ elements. Match as many left to right vertices
as possible along strict order edges. The links form disjoint
chains, numbering $m-$ (matching size). From unmatched left
vertices follow unmatched edges rightwards and matched edges
leftwards. No unmatched right vertex is reached, since the path
would increase the matching. Non-reached left and reached right
vertices cover all edges and include exactly one endpoint of every
matched edge and no unmatched vertices. Elements with **neither**
copy in this cover form an antichain of size at least the chain
count. This proves the assertion. Pad with empty chains and sample
one uniformly. Project to the originals and pass to a convergent
subsequence of distributions on finitely many chains.

**Sufficiency.** For positive $\alpha_i$ put
$D_i=(q_i(x_i)/q'_i(x_i))^{1/\alpha_i}$ on the target support. Then

$$
 E_b[D_i\mid x_{P_i}]
 =Z_i^{1/\alpha_i}\sum_{j:r_{ij}>0}q_{ij}\le1
$$

by the weighted arithmetic-geometric mean inequality. Earlier
factors on a chain are measurable in each later context. Remove
its last factor repeatedly to get $E_b\prod_{i\in L}D_i\le1$
for every chain $L$. With the above random chain independent of $x$,

$$
 C(q')/C(q)=E_b\exp E_L \sum_{i\in L}\log D_i
 \le E_L E_b\prod_{i\in L}D_i\le1.
$$

**Necessity.** Given a violating $B$, take uniform binary tables.
Put mass proportional to $\delta$ on the all-zero string under $b$.
For each $i\in B$ put unit mass on the string zero exactly on $P_i$
and one elsewhere, adding masses for coincident strings. Any such
string avoids being zero throughout $P_j\cup\{j\}$ for **every**
$j\in B$, by incomparability or $j=i$. Thus on the rare path every
$i\in B$ has $r_i(0\mid0)\le\delta$. Each such new probability
is $O(\delta^{\alpha_i})$. All other ratios $q_i/q'_i$ are at
least $1/2$. This one path contributes at least a constant times
$\delta^{1-\sum_{i\in B}\alpha_i}$ to the ratio of moments. Realize
this $b$ by $a\propto\sqrt{bq}$. Positive full support, if desired,
follows by adding $o(\delta)$ total mass to the other paths.

**Convergence.** For constant steps strictly between zero and one
satisfying (2), every nonstationary update gives strict descent.
A changed row has strict conditional inequality on a context of
positive $b$ mass. A chain containing it has positive probability,
and earlier factors are positive. After the first step ignore
irrelevant actions and contexts. On this support sublevels are
compact away from zero, since each needed action lies on a path
with $q_i(x_i)\ge a(x)^2/C(q)$. The map is continuous there, so
every limit point is stationary. The row conditions are exactly
$q_i=r_i$ by constrained differentiation. Each path term has
strictly positive second derivative in any direction changing a
used entry, since the second derivative divided by the term is
$(\sum dq_i/q_i)^2+\sum(dq_i/q_i)^2$ on that path. Strict convexity
gives a unique optimum on the relevant rows.

Full memory gives more. The last decision reaches the conditional
target in one half-step. Once all descendants are exact, their
conditional second moment is the square of their target mass, so
the parent's half-step is exact too. At most $H$ rounds suffice.
This same induction works on a state graph if the next state is
a function of current state and action, and the target's continuation
law depends only on that state. With the
entire tree available, plain backward summation or one conditional
fit with **first** powers of $a/q$ solves the full-memory problem
directly. Repeated exact fitting is not a computational advantage.

## Theorem 2 · Sharp local steps

At a fixed point use only relevant rows and actions. Let all steps
be positive. Every eigenvalue of the linearized update lies in
$(-1,1)$ for every instance if

$$
 \max_{B\text{ antichain}} \sum_{i\in B}\frac{\alpha_i}{2-\alpha_i}<1 .
 \tag{3}
$$

If the maximum exceeds one there is a finite example with an
eigenvalue below $-1$. At equality $-1$ is attainable. This concerns
linear stability. For common $\alpha$, the strict threshold is
$2/(w+1)$, larger than the global limit when $w>1$.

**Proof.** Represent a small logit change by scores $s_i(x_{P_i},x_i)$
centered in each row under $q_i$. Use the direct-sum inner product
$\sum E_b s_i t_i$, positive on the relevant rows. Set $Ts=\sum s_i$
as a function on paths with inner product under $b$. Varying
$\log b$ gives $-Ts$ at stationarity since $E_b s_i=0$. Varying
$\log r_i$ then gives the negative conditional difference

$$
 -E_b[Ts\mid x_{P_i},x_i]+E_b[Ts\mid x_{P_i}]=-(T^*Ts)_i .
$$

The last equality follows by testing against each centered score.
Thus for diagonal steps $D$ the derivative is $I-D(I+T^*T)$.
It is similar to $I-D^{1/2}(I+T^*T)D^{1/2}$. Its top eigenvalue
is below one. Its bottom exceeds $-1$ exactly when
$\|T\,\mathrm{diag}(\sqrt{\alpha_i/(2-\alpha_i)})\|<1$ by
congruence with $(2I-D)^{-1/2}$.

For arbitrary positive $u_i$, $\|T\,\mathrm{diag}(\sqrt{u_i})\|^2$
is at most $m=\max_B\sum_{i\in B}u_i$. Take a random chain with
marginals $p_i=u_i/m$. By Jensen,

$$
 \Big\|\sum_i\sqrt{p_i}s_i\Big\|_{L^2(b)}^2
 \le E_L\Big\|\sum_{i\in L}s_i/\sqrt{p_i}\Big\|_{L^2(b)}^2
 =\sum_i E_b s_i^2.
$$

The cross terms vanish because each later score has zero
conditional mean under $b$ at the fixed point.

**Attainment.** For a maximizing antichain $B$ let a fair bit $U$
be common. At decision $k$ emit a fresh independent fair bit
$K_{ki}$ for each $i\in B$ with $k\in P_i$. In addition each
$i\in B$ emits $U$ XOR the bits $K_{ki}$ for $k\in P_i$.
Use this joint law as $b$. Every earlier encoded bit visible in
$P_i$ has a private missing key by incomparability. Those keys
are distinct and used only for their respective encodings. Thus
$U$ is independent of $x_{P_i}$, although it is determined by
$x_{P_i},x_i$. Use $q_i=r_i$ and $a\propto\sqrt{bq}$. The scores
$\sqrt{u_i}(-1)^U$ on $B$ and zero elsewhere attain $m$ in the
squared norm. This construction permits finite vector actions.

In particular for common $\alpha$ the worst local factor for $w\ge2$
is $\max(|1-\alpha|,|1-(w+1)\alpha|)$. The same example has a
kernel direction by subtracting two copies of the recovered sign.
The best common **local** step is $2/(w+2)$, globally unsafe when
$w>2$. For $w=1$ the scores are orthogonal and the factor is
$|1-2\alpha|$.

## An actual circuit that alternates between two proofs

On $2h$ wires let $G_i$ add wire $2i$ to $2i+1$.
The target performs all $h\ge2$ disjoint additions. At time $i$
choose either $G_i$ or $G_{i+1\bmod h}$. The target has
[lower bound](XOR.md) $h$ by additivity across blocks.
Every required gate must occur once. Equality of consecutive bits
around the ring leaves just two words. This is a **restricted**
proposal menu. The unrestricted synthesis problem is easy.

Take equal target masses normalized to sum one, and independent
decisions with the same log odds $x$ favoring zero. Each row sees
a second-moment log odds of $-h x$, hence exactly

$$
 x'=[1-(h+1)\alpha]x,\qquad
 C(x)=((1+e^{-x})^h+(1+e^x)^h)/4 .
$$

An optimizer of variance here tends to $x=0$. That **minimizes**
the chance of finding either word among this family, at $2^{1-h}$.
Uniformly estimating both words and trying to find just one are
different tasks. Retaining the previous action makes all but the
first choice deterministic in the conditioned distribution.
Two half-steps suffice, with $C=1$ and success certain. A fixed
rule that samples once and repeats the bit is already optimal.
For initially uniform rows and target log odds $t$, one update
has $x'=2\alpha t$. The rare word's contribution then grows as
$\exp(2(h\alpha-1)t)$ as $t\to\infty$, witnessing the smaller
global threshold with actual gates.

[Log-space code](tilt.py) and
[tests](../../../tests/test_rsi_phase3_tilt.py) cover all 64
four-decision patterns, nonuniform steps, violating antichains,
full-prefix recovery, ring replay through $h=9$ and extreme odds.
For $h=8,x=1,\alpha=1/2$ the first three log moments are
9.120, 26.852, 96.614 without recall and 9.120, 2.173, 0 with
one-bit recall. In a real proof search neither memory width alone
nor the local criterion decides whether a new architecture improves
a future learner. It must do so on new tasks against equal work.

### Review

Independent Gemini 4 Neon checks at `93bbbc2a` upheld the two
bounds. That version assumed positive-target paths and compact
tables. The code now also filters zero masses, keeps unused rows
intact and checks probability normalization. Full recall with
positive target everywhere and all steps one is an involution.
The first replacement is $b$ and the second is $q$. The strict
descent test now stays inside the interval, with a separate ternary
test of that equality case and a direct lower-bound check for the
ring. The ring with $h=8$, target log odds 20 and step .2 also
shows that local stability permits a large temporary increase.
