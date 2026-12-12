# How to ask about a label the verifier cannot grade

[Protocol](CYCLE17.md) · [Signal and feedback limits](BOUNDARY.md)
· [Completeness gate](GATE.md)

Consider one operator, a permutation $T$ of $q\ge3$ labels.
Input 0 is never graded. At input $i\ne0$ each group sees
one suggestion drawn with probabilities

$$P_T(z)=s(1+c1_{z=h}+r1_{z=T_i}),\qquad s=(q+r+c)^{-1}.$$

Here $r>0,c\ge0$ are known. The verifier favors the mode $h$
of the proposal **marginal** before the list is realized.
This is a controlled model of dependence on the generator.
An external verifier with its own fixed preference need not
permit this intervention.

The learner observes $N$ proposals and their equality bits
with the same suggestion. Condition on the history before
the group. The law of the list is chosen without knowledge of
truth or current grader randomness. List probabilities cancel
in every conditional likelihood ratio. A pass identifies one
label. A universal rejection identifies the set of labels
absent from the list. For a nonempty observed cell $C$ the
row likelihood at possible output $j$ is

$$s(|C|+c1_{h\in C}+r1_{j\in C}).$$

Retain one factor per group, independent of the number of
passes. If $N\ge q-1$, lists containing at least $q-1$
distinct labels identify every suggestion. Call them complete.

## Theorem 1 · Least change for a given chance of identification

Let $\pi$ be a starting marginal on labels. All positions
must have the same new marginal $\nu$, with arbitrary
dependence inside a list. For $0\le t\le1$, $N\ge q-1$ the
least total variation distance from $\pi$ to a law permitting
completeness with probability at least $t$ is

$$\frac1N\left[\sum_j(t-N\pi_j)_+-t\right]_+.\tag{1}$$

Write $a_j=N\nu_j$. On an event of probability $t$ made
of complete lists, select $q-1$ distinct represented labels
per list. One may thin by an independent coin. Their
unconditional inclusion probabilities $w_j$ satisfy
$0\le w_j\le\min(a_j,t)$ and $\sum w_j=(q-1)t$. Conversely
these inequalities suffice. With probability $t$ include all
but one label, omitting $j$ with conditional probability
$1-w_j/t$. Fill remaining positions in proportion to
$a_j-w_j$, including all positions outside that branch.
Uniformly permute. Skip any zero-mass branch or empty fill.
This has expected counts $a$ and the required marginals.

Thus the deficit $D(a)=\sum(t-a_j)_+$ must be at most $t$,
and this suffices by filling $w$ up to its caps. Apply this test to the starting counts $a=N\pi$. One unit
of transferred count reduces $D$ by at most one. If $D>t$,
there is enough excess above $t$ to transfer $D-t$ units
into the deficits, since $\sum(a_j-t)_+=N-qt+D\ge D-t$.
This gives (1), including zero masses and $N=q-1$.

At $N=q,t=1$ this is
$(\operatorname{TV}(\pi,\mathrm{uniform})-1/q)_+$.
For eight labels the registered cover rule scales each
side of the uniform ticket count down to one step if the
excess exceeds one step. Largest-remainder rounding preserves
both totals and never exceeds an original integer deviation.
Larger positive deviations cannot round below smaller
ones. If their integer parts are equal, the larger remainder
is served first. Distinct maxima can **tie after rounding**.
Use the first mode of the corrected marginal. This attains
(1) even on the integer grid. For example an eight-way
row with counts 133431275 and 133431276 at positions 3
and 4, 262185 at 0 and 262144 elsewhere has its two leaders
tied at 50331648 after correction. The favorite changes from
4 to 3. This example arises in one synthetic visit with
positive probability, as tested in the forecast suite.

For $N=q$ the sorted systematic rule also realizes the required
completeness whenever the deficit is at most one. In units
where every position spans one, put the intervals of length
at least one first. Each is hit by a point of the shifted
unit lattice. The remaining short intervals form one segment.
Each contains at most one point and their union contains at
least the floor of its length, using half-open intervals.
At most the ceiling of the deficit is missing. Randomly
permuting positions gives identical marginals. The integer
version uses a uniform offset in a step. In particular any $h$
can be made the unique mode while retaining complete lists,
using weights $(2q-1)/q^2$ on $h$ and $(q-1)/q^2$ elsewhere.
For $N=q-1$ one can mix lists omitting a uniform non-$h$
label and permute them. For larger $N$ one may add copies
of $h$ before permutation. The cost claim (1) imposes no
additional mode constraint.

## Theorem 2 · Information about the missing assignment

For the current row $i$ compare $T$ with the alternative
swapping outputs at $i$ and 0. Only groups at $i$ can
distinguish them. Write $u=T_i$, $w=T_0$, $R=r\log(1+r)$,
and

$$F(x)=(x+r)\log(1+r/x),\quad G(x)=x\log(1+r/x).$$

For a complete list the conditional KL divergence in the
direction from truth to the swap divided by $s$ is
$F(1+c1_{h=u})-G(1+c1_{h=w})$. This follows by summing
the two nonzero log increments at $u,w$. Equivalently it is

$$R-L_T1_{h=u}-L_J1_{h=w},\qquad
L_T=F(1)-F(1+c),\quad L_J=G(1+c)-G(1). \tag{2}$$

Both losses are positive for $c>0$ since
$F'(x)=\log(1+r/x)-r/x<0$ and
$G'(x)=\log(1+r/x)-r/(x+r)>0$ by integration.
Also $F\downarrow r$ and $G\uparrow r$ at infinity.

For a belief on permutations let $p_i,p_0$ be its marginals.
The mean **directed** divergence is largest by minimizing
$L_T p_i(h)+L_J p_0(h)$. For the sum of the two directions
the loss is instead proportional to $p_i(h)+p_0(h)$.
The same unweighted rule maximizes mean squared Hellinger
distance in the convention $1-\sum_z\sqrt{P(z)Q(z)}$.
In fact the distance is

$$\tfrac{s}{2}\{\psi(1+c1_{h=u})+\psi(1+c1_{h=w})\},
\qquad\psi(x)=(\sqrt{x+r}-\sqrt x)^2,$$

and $\psi$ is strictly decreasing. Censoring cannot increase
these full-signal values. In each cell apply Jensen to
$z\log z$ for the likelihood ratio under its denominator,
or Cauchy–Schwarz for affinity. The complete constructions above attain the optima.
These objectives discriminate a swap drawn from the current
belief. They need not maximize entropy reduction about the
entire permutation. Shield uses the symmetric criterion.
Replacing exact probabilities by tickets approximates its
objective and can change the minimizing label.

For example assign weights $3,13,1,1,3,19$ to the ordered
pairs $(u,w)=AB,AC,BA,BC,CA,CB$ at $q=3$, respectively.
The other row is determined. With $r=2,c=4$, the summed
mass at $A,B,C$ is $20/40,24/40,36/40$. The symmetric
minimum is $A$, while the directed losses divided by $s$
are $(16L_T+4L_J)/40$, $(2L_T+22L_J)/40$ and
$(22L_T+14L_J)/40$. Their minimum is $B$.

### Exact belief and implementation boundary

Given edge weights $W_{ij}$, the prior or posterior probability
of $T$ is proportional to $\prod_i W_{i,T_i}$. Multiply
the relevant row by its cell factors, dropping the common
$s$ and any common row divisor. For a subset $A$ of columns
let $D_m(A)$ sum products over bijections of rows $0,\dots,m-1$
to $A$, $|A|=m$. With $D_0(\varnothing)=1$,

$$D_{m+1}(A)=\sum_{j\in A} W_{mj} D_m(A\setminus\{j\}).$$

Conditioning on the column of the last row proves this
recurrence. Form the reverse table $E$ from the last rows
in reverse order. The mass of edge $ij$ before normalization is

$$W_{ij}\sum_{|A|=i,\ j\notin A}
 D_i(A)E_{q-i-1}((A\cup\{j\})^c).$$

Every assignment using the edge has exactly one prefix set
in this sum. Every row and column sums to the same permanent.
Zero and one also encode disallowed and allowed edges
of a Boolean adjacency matrix. The two tables and all
edge sums use three passes of
$q2^{q-1}$ arcs per matrix, one per column and complementary
subset. These are arbitrary-precision products and sums,
separate from neural work. Exact marginalization is practical
here because $q=8$. It is exponential in $q$.

A structural win would depend on knowing the permutation
constraint. With unconstrained independent rows, observations
on other inputs cannot change the omitted row's posterior.
The supervised matching control tests the same structural
advantage with visible labels and no recursive acquisition.
