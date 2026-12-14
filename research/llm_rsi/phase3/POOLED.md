# 42E · The price of a certified mistake in a queue

With three sequential tests on every 32-position failure, the best
[distribution-free recovery rate](LOCATE.md) is 20%. With the same
budget across many failures we can guarantee 60%. Spend five tests on
a random three fifths of the queue. An independent reviewer suggested this
control. Is it optimal if the system can decide which searches to abandon
as the replies come in?

## Exact answer, including odd lengths

Use only the ordered binary replies from 42D. The location in each case
can be arbitrary but is fixed before the private coins. A certificate
must determine the location among **all** positions, including those
having zero prior mass. Charge one per test. A singleton is free.
For $L\ge2$ put $m=\lfloor L/2\rfloor$, $h=\lceil\log_2 L\rceil$ and

$$
D_L=h-1+\frac{L-2^{h-1}}{m}.
$$

**Theorem.** With worst-case expected total cost at most $B$ across
$N$ cases of length $L$, the maximal guaranteed expected number of
certificates is $\min(N,B/D_L)$. Interleaving, changing targets and
abandoning a case after any reply are all allowed. For mixed lengths
the exact optimum is fractional knapsack with prices $D_{L_i}$.
A fixed-cost run can be worse by a boundary effect addressed below.

| Positions | Tests per case | Fixed sequential quota | Pooled expected budget |
|---:|---:|---:|---:|
| 5 | 2 | 1/2 | 4/5 |
| 32 | 3 | 1/5 | 3/5 |
| 64 | 2 | 1/31 | 1/3 |

**Construction.** Start with a perfect depth $h-1$ tree. Group the
desired output positions in adjacent pairs, leaving a last singleton
if odd. Select $L-2^{h-1}$ of the $m$ pairs by a uniform circular
rotation. Each selected pair occupies a single depth-$(h-1)$ leaf split
into its two children. Each other position gets one shallow leaf. This
uses exactly $2^{h-1}$ shallow slots, in order, so each internal branch
is a legal threshold question. Every position costs $D_L$ in expectation,
except the last unpaired position which always costs $h-1$. Randomly
include cases to attain the desired fractions and finish each one.

**Lower bound.** Put unit mass on each even position (numbering from 1),
zero on odd ones. We prove that for every decision tree the sum of test
counts on these $m$ locations plus $D_L$ for each unresolved mass is
at least $mD_L$. We can delete useless tests. The proof then applies to
a single tree inside any pooled policy by fixing its coins and all other
locations. Independent draws from these priors give
$\sum_i D_{L_i}\Pr(\text{case } i\text{ solved})\le B$. Hence even
favorable outcomes on some inputs cannot improve the worst-case guarantee.

For $a\ge1$ write $k=\lceil\log_2 a\rceil$ and
$F(a)=(k+2)a-2^k$. This is $a$ plus the minimum sum of leaf depths
for a binary tree with $a$ equiprobable leaves. Indeed any leaf at
integer depth $z$ has $z\ge k+1-2^{k-z}$, and the Kraft sum is one.
Splitting $a-2^{k-1}$ leaves in a depth $k-1$ tree attains it for
$a>1$. In particular $F(a)\le a+F(i)+F(a-i)$ for $0<i<a$.
Also $mD_L=F(m)+(L\bmod2)$, including powers of two.

Induct on a remaining interval with $a>0$ masses and $u\in\{0,1,2\}$
zero-mass ends. Its length is $2a+u-1$. The lower bound for its
remaining charge (tests plus unresolved penalties) is $F(a)+u-1$.

* An isolated mass has $F(1)-1=0$. If stopping unresolved at $a=m$,
  then $u-1\le L\bmod2$. For $1\le a<m$,
  $F(a+1)/(a+1)-F(a)/a=2^{\lceil\log_2(a+1)\rceil}/[a(a+1)]\ge1/a$.
  Thus $aD_L\ge F(a)+1$ even when both ends have zero mass.
* A cut costs $a$. If both children have mass, their zero-end counts
  sum to $u+1$ by alternation. Apply induction and the inequality for
  $F$ above. If one child has no mass it is a single zero endpoint.
  The other loses one zero end, paid for by the cut since $a\ge1$.

Apply the bound to the root. In particular a policy that always finishes
a case cannot improve this worst-case average either.

**Hard cap.** For equal lengths, try the first $M=\min(N,\lfloor B/D_L\rfloor)$ cases using independent rotations. Stop before exceeding $B$.
If their hypothetical full cost is $C$, at most $(C-B)_+$ integer cases
are lost for integer $B$, since each costs at least one. Relative to M, the expected shortfall is
at most $\sqrt M/4$ since $\mathbb E C\le B$,
$\operatorname{Var} C\le M/4$ and
$\mathbb E(C-B)_+\le \tfrac12 \mathbb E|C-\mathbb E C|$.
Relative to the fractional relaxation $\min(N,B/D_L)$ add its
fractional part. This is a guarantee for this simple policy. For
$L=5,B=2$ and one case, $M=0$ while the [fixed schedule](LOCATE.md)
with two adaptive questions already guarantees $1/2$. For powers of two $C$ is deterministic.
One test on a 3-position case illustrates the distinction. The expected
budget value is $1/2$ by mixing skip and finish. A strict single-case
cap of one guarantees zero.

## What a learned selector must earn

For estimated location probabilities $p$, use the minimum-cost complete
ordered code on a fresh case. For interval $[i,j)$ its cost in units of
original mass satisfies
$C_{ij}=p[i:j]+\min_{i<k<j}(C_{ik}+C_{kj})$ with singleton cost zero.
If unresolved mass costs $\lambda$ per unit, take the minimum also
with $\lambda p[i:j]$. This is exact under that prior. The
[implementation](pooled.py) provides a rational stopping calculation
and a batched floating-point full-code optimizer. [Tests](../../../tests/test_rsi_phase3_pooled.py)
compare the two and check the lower bound including early exits.

To show a learned improvement, measure actual complete lengths on a common
queue and charge all queries. Concentrating on cheap cases can increase
yield while reducing what the solver learns. Compare with fixed selection
and students that learn directly from partial intervals. Passing a trained
locator to a fresh learner should improve that learner's own future tests
and its search on larger circuits.

Nothing here counts a proof's expanded nodes as a constant or exploits
[which gates the proof read](FENCE.md). For example a refutation supported
on one block may certify a long series of earlier states in one call.
Such reuse, timeouts and different frontier sizes require separate controls.
