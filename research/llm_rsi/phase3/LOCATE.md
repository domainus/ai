# 42D · How many failures can a verifier turn into exact lessons?

A solver can fail many steps after it makes the error that matters.
A verifier with a small search budget has to choose which prefixes to
check. We can put an exact price on feedback in this choice. This gives
a fixed policy that a learned verifier has to beat on real failures.

## What constitutes a label

Start at a certified [tight XOR target](XOR.md). Follow drops until
stuck above the identity. At a state with bound $H$, ask whether there
is an $H$-gate completion. The answers along the path are a prefix of
yeses and a suffix of nos. Prepending one drop to a successful child
proves the parent tight. The root is tight by construction and the stuck
state admits no optimal first move. Thus there is exactly one transition
from yes to no. Call its position $E$. A proven error yields a negative
example at a state that still had a solution. All earlier moves were
viable. This says nothing about the quality of the later moves.

Before testing, remove moves proved safe conditional on a tight parent
(e.g. [singleton mandatory choices](FENCE.md)), and truncate at the first
certified impossible state. This retains $E$. Enumerate the remaining
positions $1,\ldots,L$ in order. A cut $i$ asks whether $E\le i$.
Both ends, 0 and $L$, are known. To certify $E=j$ from this interface
one needs cuts $j-1$ and $j$. A localization guess, even at posterior
probability 1 under an estimated prior, earns zero without proof.

## Capacity of an ordered binary test

Suppose the verifier answers every cut exactly, the only information
from an answer is its bit, and each batch of $b_i$ cuts can depend on
earlier batches. Write

$$
K=\min\{L,\prod_i(1+b_i)\}-1.
$$

**Partition lemma.** A deterministic policy is equivalent to at most
$K$ interior cuts as far as its final certificates are concerned.
The leaves partition the positions into intervals. Each batch splits
its input interval into at most $1+b_i$ subintervals. Conversely any
such final partition fits. Group consecutive leaves into at most
$1+b_1$ blocks each within the remaining leaf capacity and recurse.
At a singleton leaf both separating cuts have actually been tested or
are endpoints. Private randomization gives mixtures of these partitions.

**Known prior.** Give edge $(j-1,j)$ weight $p_j$. Select $K$ of the
interior vertices and both endpoints. The value is the sum of weights
with both endpoints selected. This also works for arbitrary nonnegative
benefits. Sweep left to right, retaining the best value for each
number of vertices spent and whether the last vertex was selected.
A selection adds $p_j$ only after another selection. This takes
$O(L(K+1))$ time, including backtracking. With a uniform prior and
$K<L-1$ the maximum is $K/L$ since at least one leaf must be a gap.
Taking the first $K$ positions attains it. Selecting the most probable
$K$ positions independently can demand too many cuts.

## Sharp distribution-free value

Fix the location before drawing the verifier's private randomness.
Let $v$ be the largest worst-location probability of an exact label.
If $K=L-1$, $v=1$. Otherwise $K<2$ gives zero since some position
needs two unknown cuts. In the remaining cases put $n=L-1$ and
$w=K-1$. Then

$$
\boxed{\displaystyle
 v^{-1}=V=\min_{1\le q\le w}
 \frac{\lceil(qn-1)/w\rceil}{q}.}
$$

For instance, five simultaneous questions among 32 possibilities have
value $3/23$. Even the seemingly attainable interior-edge counting
bound $4/30$ is too large. Releasing the answers one by one permits
exact localization in all 32 cases.

| Possible positions | Two at once | Two sequential | Three at once | Three sequential | Five at once | Two then three | Five sequential |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1/14 | 1/7 | 1/7 | 2/5 | 3/11 | 2/3 | 1 |
| 24 | 1/22 | 1/11 | 1/11 | 5/19 | 3/17 | 7/16 | 1 |
| 32 | 1/30 | 1/15 | 1/15 | 1/5 | 3/23 | 1/3 | 1 |
| 48 | 1/46 | 1/23 | 1/23 | 5/39 | 3/35 | 3/14 | 23/36 |
| 64 | 1/62 | 1/31 | 1/31 | 2/21 | 3/47 | 7/44 | 10/21 |

**Policy.** Place the $n$ interior vertices around a circle. Add a dummy
edge from $n$ to 1. Walk from 1 for $qn-1$ edges with $q$ minimizing
the formula. Every real interior edge occurs $q$ times. Split the walk
into consecutive arcs of $w$ edges and extend the last to full length.
Draw one arc uniformly and use its $w+1$ vertices, sorted, as the cuts.
Each interior edge is isolated with probability at least $1/V$ since
an arc never repeats an edge. The first and last exterior positions
are covered whenever the adjacent interior edge is. This proves the
lower bound, including $w=1$, when a uniform interior edge is optimal
by counting.

**Adversary.** For $w\ge2$ construct a function $g$ on the integers with

$$
g(0)=g(1)=0,\quad g(x+w)=g(x)+1,\quad g(n)=V,
$$
$$
g(x+y)\ge g(x)+g(y),\qquad g(x)+g(1-x)=0.
$$

Then $g$ is nondecreasing. Give interior edge $(i,i+1)$ weight
$g(i+1)-g(i)$, $1\le i<n$, and give the two exterior edges zero.
The total weight is $V$. A run of $a$ consecutive selected vertices
starting at $i$ covers weight $g(i+a-1)-g(i)\le g(a)$, by applying
superadditivity to $i+a-1$ and $1-i$. Summing over runs gives at most
$g(K)=g(w+1)=1$ for **any** selection, including disconnected ones.
Normalize the weights by $V$. No randomized verifier can beat $1/V$
against this distribution.

**Construction of $g$.** Start with $g(x)=\lfloor x/w\rfloor$.
Preserve all conditions except the target value and symmetry at first.
To saturate a residue $j$, set

$$
c=\min_{1\le h\le w}\frac{-g(1-hj)}{h},\qquad
g'(x)=\max_{0\le h<w}\{g(x-hj)+hc\}.
$$

We have $g(j)\le c$ by superadditivity and $c\le j/w$ by taking $h=w$.
So the maximum is unchanged if extended to all nonnegative integers,
by reducing $h$ modulo $w$. This proves superadditivity of the new
function by adding maximizing indices. Periodicity with drift is
preserved. We have $g'\ge g$, $g'(1)=0$ by the minimum defining $c$,
and $0\le g'(0)\le0$ by superadditivity. Also $g'(j)\ge c$. If $h$
attains the minimum, using $h-1$ copies yields $g'(1-j)\ge-c$.
Their sum is at most zero. Thus both are equalities and neither value
can change in a later extension.

Saturate $n$ first. The floor gives exactly the displayed $V$.
Saturating each remaining residue gives symmetry everywhere. This
finishes the upper bound without assuming a single run or an integral
least-favorable distribution.

## Scope and check

For a shared budget across failures use the [pooled optimum](POOLED.md).
The weighted implementation now clears rational denominators before
dynamic programming. A review found overflow and absorption errors in
the previous float implementation. The adaptive partition walk is also
executable via `ask`.

For a fixed number of questions and batches, the most even batch sizes
maximize capacity by the product formula. A model with informative
features can beat the distribution-free guarantee. It cannot beat the
known-prior optimum on average against that same prior. Neither bound
prices variable search time or failed proof attempts. A timeout gives
no certificate. Returning a witness, a dependency mask, or a proof
cost as additional observation can also change the game.

[Exact construction and weighted policy](locate.py) ·
[exhaustive tests](../../../tests/test_rsi_phase3_locate.py). For every
$L\le12$ and every cut count, check the rational prior against every
vertex subset and the policy against every location. Larger tests
compare the prior with the optimal dynamic program. This is a result
about feedback budgets. No model has passed a growth gate here.
