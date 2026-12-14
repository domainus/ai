# 46E · Checking the method that makes the labels

Public experiment. Can a compiler locate **its own** bad advice
from a shorter solution? We want a new test writer to have
correctable mistakes to work on. A scalar reward only counts them.

## From four readings to a global guarantee

Use the [pair cover](FACTOR_FORK.md). On each residual job $R$,
the unknown bit $d_R(p)=\tau(R)-\tau(R-p)$ marks an optimal first
choice. Write $v_R(p)\in[0,1]$ for any advice, zero on inactive
pairs. It must depend only on the residual and the pair. For
example, a recurrent solver needs a fresh start on each residual
for this argument. For $p,q$ define the signed error

$$
 c(R,p,q)=v_R(p)+v_{R-p}(q)-v_R(q)-v_{R-q}(p).
$$

**Theorem 1.** Suppose some active pair scores at least $1-a$
in every nonempty residual and $|c|\le b$ everywhere, with
$a,b\ge0$. Let $k=\tau(R)>0$. The greedy length $m$ satisfies
$m(1-a-kb)\le k$. If $a+kb<1/(k+1)$ it is optimal.
Every pair at the root satisfies

$$
 |v_R(p)-d_R(p)|\le ka+k(k+1)b .
$$

In particular, with $a=b=0$ the only possible advice is the
true bit at every residual. The global maximum condition suffices.
There is no boundary condition on a table of optimal costs.

*Proof.* Write $A,B$ for two covers of lengths $m,n$, respectively.
Keep entries even if they become redundant. At the grid vertex
$(i,j)$ delete the first $i$ pairs of $A$ and the first $j$ of $B$.
The two outgoing readings are for $A_i,B_j$ (zero-based). On any
rectangle the sum of $c$ over its cells equals the score along
the top and right sides minus the score along the left and bottom
sides. Interior edges cancel. At the far sides all readings are
zero. The whole sum is therefore $s(A)-s(B)$, the difference of
scores along the two words. Take $A$ greedy and $B$ any optimum.
Then $m(1-a)\le s(A)\le s(B)+mkb\le k+mkb$. This proves both
length claims by integrality.

We also have $s(B)\ge k(1-a-kb)$ since $m\ge k$ if the bracket
is positive, and scores are nonnegative otherwise. If $d_R(p)=1$
choose $B$ starting with $p$ to get $1-v_R(p)\le k(a+kb)$.
If $d_R(p)=0$, prepend $p$ to $B$. Moving it back across the $k$
letters costs at most $kb$ in score, and it scores zero at the
end. The suffix after prepending is an optimum of $R-p$, still
of length $k$. Its score there is at least $k(1-a-kb)$. This gives
$v_R(p)\le k+kb-k(1-a-kb)$ as claimed. Conversely $d$ has zero
error by double deletion and a one in every unfinished row.

## Finding an error without solving the job

**Theorem 2.** Given $A$ with every choice rated one and any
shorter cover $B$, there is a cell with
$c\ge(m-n)/(mn)>0$. [Bisection](factor_square.py) returns such
a cell using at most $3(m+n-2)+1$ individual readings, even if
the scores on $B$ are unknown. For a measured positive score
difference $\Delta$ instead, use $m+n$ initial readings and get
$c\ge\Delta/(mn)$. The method works on arbitrary rectangular
arrays of scores with zero far edges. On that broader problem
a deterministic method may need $\Omega(n)$ readings for an
$n$ by $n$ array, even with a known boundary and a unique defect.

*Proof.* For the shorter cover case replace all unknown readings
along the left side by one. This only lowers each adjacent cell's
defect. The sum is now $m-n$. Bisect the longer side, measure
the dividing line, and keep the half with greater signed average,
including negative contributions. A cut costs the shorter length
$s$. It shortens the sum of dimensions by at least
$\lfloor\text{longer}/2\rfloor\ge s/3$. At the last cell restore
its left edge if needed. For the measured case use the actual
boundary. This counts score calls. Their work can vary greatly.
One defect proves at least one of its four readings differs from
$d$ by at least $c/4$. It does **not** identify which.

For the lower bound take the gradient (decrease) of the potential
$(n-i)(n-j)/(2n)$ as the edge array. Increase one top edge by
$1/(4n)$. Route this excess from the adjacent cell to any sink
cell along a simple path of cells. On each crossed grid edge
perturb the reading by the same magnitude, with the sign that
moves the defect to the next cell. Every interior edge has slack
and all other defects vanish.

Maintain one connected component of cells linked by **unassigned**
interior edges. Keep one unit of imbalance (in units of $1/(4n)$)
at a cell there. Outside that component all edges have been
assigned, even if the algorithm has not asked for them. Initially
only the entrance cell has an imbalance.

On an already assigned edge give its value. On an internal edge
whose removal preserves connectivity give the unperturbed value.
On a bridge keep the larger side (break ties arbitrarily). If
the imbalance is on the discarded side, **commit an entire path**
from its cell to the bridge in the discarded side and across the
bridge, using only previously unassigned edges. This leaves the
imbalance at the bridge endpoint on the kept side. Otherwise
leave the bridge unchanged. Assign every remaining edge of the
discarded side its original value. This step matters. Perturbing
the bridge alone can leave two uncompensated cells behind.
Now any cell on the kept side can be the sink by a simple path
through unassigned links. With fewer than $n/2$
queries, more than half the rows still have every horizontal link
and one intact vertical column connects them. A component larger
than half the grid persists in the graph of unread links. It
cannot be in a discarded side, so the imbalance stays inside it.
For $n\ge2$ a unique location cannot yet be named. This bound
allows fractional readings and arbitrary arrays. It says nothing
about the best method for a structured compiler or binary advice.

## A different test when completions are cheap

Only ask about prefixes of $A$. Set $u_0=n$, $u_m=m$, and
$u_i=i+V(R_i)$ at each interior query, where $V$ is the length
of a feasible suffix. Keep a half with strictly increasing
endpoints. After at most $\lceil\log_2 m\rceil$ suffix calls,
we have an edge $i$ with $u_i<u_{i+1}$. This is a genuine bad
step if the right cost is exact, even if the left cost is only
an upper bound. Indeed $\tau(R_i)\le u_i-i\le\tau(R_{i+1})$
and deletion cannot raise cost. Thus every false accusation
requires an overestimate on the right. A small marginal error
rate for $V$ does not bound this adaptive error rate.

## 9255 · prospective public diagnostic

[Run](factor_square_trial.py) 256 jobs each at 8, 9 and 10 inputs,
density 1.2. Use the [Qwen initial, G6 and Blend Early](factor-credit-9250.json)
local tables and [BP](factor_bp.py) restarted for eight rounds.
Recompute from scratch at each residual. Mark every pair leading
any unresolved row, ties included. Greedy takes the global leader
with smaller pair ID first. The first challenger is exact.
The second uses the best of eight ordinary stochastic compiles
by that same policy (including peeling and BP memory if applicable).
Only score cases with a strict improvement. Report incidence.

Development on 9254 included 512 nine-input jobs and a 48-job
implementation check. In edge order $p,q|p,q,p|q$ (first path's
two edges then the other two), the observed patterns 1101 and
1000 often indicated a missed $q$ at the parent. For these
accuse edge 3, otherwise the first positive edge among 1 and 2
(one-based). Compare to a uniform choice among the active edges
whose correction could decrease the defect. Also check a random
cell and count actual mistakes per face.

Separately, identify a wrong move on the original greedy path.
Compare first choice absent from $B$, prefix bisection using
only $B$ restricted by skipping redundant entries, the same
taking the better of that and one fresh BP completion at each
midpoint, and the exact suffix ceiling. Labels come from exact
residual costs after selection. The two diagnostics have different
targets and costs. Do not rank them as interchangeable learners.

**Forecast.** For the initial Qwen table and G6 separately under
the eight-compile challenger, expect at least 75% pattern accuracy
and 25 points over the active-edge control. Expect the BP prefix
test to exceed 80% and beat restriction alone by eight points.
Use the latter to teach if both prefix checks hold. This screens
for a useful label source. It cannot establish successor gains,
multi-generation growth or a sealed result.
