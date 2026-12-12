# When three neural judges see the same mistake

These are conditional search laws. No claim here equates a
filtered gradient step to a posterior or a table update.
[Executable formulas](search.py) · [small-state checks](../../../tests/test_rsi_phase2_search.py).

## What pair data identify

Fix a model, input, presentation policy, grader weights and
truth class. A randomized proposal and its displays produce
three pass bits. Write $m_i=E V_i$, $b_{ij}=E V_i V_j$,
$B=\sum_{i<j} b_{ij}$, $M=\sum_i m_i$ and $t=P(111)$.
The seven remaining atom probabilities are $b_{ij}-t$
for exactly pair $ij$, $m_i-b_{ij}-b_{ik}+t$ for only $i$,
and $1-M+B-t$ for no votes. Nonnegativity gives the **exact**
interval

$$
\max(0,\max_i (b_{ij}+b_{ik}-m_i))
\le t\le \min(1-M+B,\min_{i<j} b_{ij}).
$$

Here $i,j,k$ are distinct. Substitution returns the given
moments and total probability one, so both endpoints are
attainable. The pair terms are joint probabilities that both
pass, not total agreements including joint rejections.

Suppose a rule rejects unless at least two judges pass.
It accepts exactly two with probability $w$ and three with
probability $u$ independently of identity. Its admission
probability is

$$w B+(u-3w)t.$$

For a nondegenerate interval it is identified by these
moments precisely when $u=3w$. Among such monotone rules,
$u=1,w=1/3$ has largest admission for every law. This is
equivalent in admission probability, conditional on the bits,
to requiring two uniformly chosen distinct judges to pass.
We evaluate all three to log the joint errors. At the same
individual threshold this rule admits at least as many errors
as unanimity. Identification alone offers no accuracy guarantee.

**Witness.** Give each even-parity word mass 1/4, or do
the same for odd parity. Both laws have fair, pairwise
independent bits. Unanimous acceptance is zero versus 1/4,
two-or-more acceptance 3/4 versus 1/4, and the randomized
rule gives 1/4 in both cases. For all-wrong independent
slates of width $N$, unanimity admits an error with
probability zero versus $1-(3/4)^N$. Estimates on pooled
correct and wrong classes describe those populations only.
A prompt-specific guarantee needs prompt-specific moments.

## First acceptance, abstention and score inflation

At one prompt draw iid tuples of solution, truth and all
grading randomness. Let $p$ be validity. Let $a,f$ be
admission given validity and error, and $z=pa+(1-p)f$.
Use the first admitted program. For **training**, no pass
means abstain. For **search**, no pass returns the first
program and records rejection. Write $r=1-z$ and
$H_N=\sum_{j=0}^{N-1}r^j$. A candidate at position $j+1$
is reached with probability $r^j$. Summing disjoint cases,

$$
A_N=1-r^N,\qquad
Q_N=paH_N+p(1-a)r^{N-1},\qquad
W_N=(1-p)fH_N.
$$

These are acceptance, returned validity and wrong admitted
winner probability. $A_N-Q_N=W_N-p(1-a)r^{N-1}$.
Training precision conditional on teaching is $pa/z$ when
$z>0$. The expected number of wrong targets from one group
is $W_N$. Increasing width raises that number even when
precision stays fixed, provided $0<z<1$ and $(1-p)f>0$.

Subtract successive validities to obtain
$Q_{N+1}-Q_N=p(1-p)(a-f)r^{N-1}$. If $0<p<1$ and
$0<z<1$, accepted fraction rises with width and validity
strictly falls exactly when $a<f$. A mixture of inputs
requires averaging **after** applying the powers. At $p=0$,
an admission-gap cap $\delta$ through width $N$ is equivalent
to $f\le1-(1-\delta)^{1/N}$. This extremal test differs
from a pooled gap. At $p=0$ the gap equals the probability
of *any* false admission in a slate. In general that event
has probability $1-[1-(1-p)f]^N$, including cases with
a true winner.
None of these powers applies to a slate sharing current
randomness. Repeating the same graded proposal $N$ times
leaves $Q_N=p$.

## Ranking and finite observations

For a finite-valued score $S$ with cumulative distribution
$F$, the mass of winning score $s$ is $F(s)^N-F(s^-)^N$.
Given any score vector, validity of the first maximum has
mean $\Pr(\text{valid}\mid S=s)$ by the iid assumption.
The score can increase while the accuracy of the winning
tail decreases. A binary fallback law cannot be substituted
for this ranking law.

Given $m\ge N$ iid candidates, sort by decreasing score,
breaking ties by original order. The chance that zero-based
rank $j$ wins a uniform size-$N$ subset is
$\binom{m-1-j}{N-1}/\binom mN$ by counting subsets. Averaging
any winning statistic with these weights is unbiased for a
fresh group with the same tie convention. For first-accept
selection, average also over uniform subset order. With
$C$ valid, $D$ admitted and $T$ both, put
$h=1-\binom{m-D}N/\binom mN$. Symmetry among admitted and
among rejected draws gives estimates $h$,
$hT/D+(1-h)(C-T)/(m-D)$ and $h(1-T/D)$ for $A_N,Q_N,W_N$.
An empty class has zero weight, including $D=0$ or $m$.
Taking $D=C$ for a hit event gives the usual unbiased pass@N.
Reusing draws across widths does not create new independent
replicates. A held-out empirical decline and an inference
about other task populations are distinct claims.

## What changes under a real weight update

Let $q_\theta(y|x)$ be a policy over finite programs with
fixed grammatical support and $s_\theta=\nabla\log q_\theta$.
For each candidate use an admission kernel $a_x(y)$, conditional
on the **pre-update** history and program. Do not differentiate
through selection. One group's expected unnormalized ascent
direction from a first-admitted demonstration, zero on abstention,
is exactly

$$H_N(z_x)\sum_y q_\theta(y|x)a_x(y)s_\theta(y|x).$$

This follows by multiplying the candidate gradient by its
probability of being reached and admitted. Normalizing over
random numbers of successful groups, averaging over variable
token counts, clipping or adaptive optimizer state can change
the law. For any actual differentiable parameter displacement
direction $d$, the directional derivative of pass@k at a
different problem $x'$ is

$$
k(1-p_{x'})^{k-1}
\sum_{y\ {\rm valid\ at}\ x'} q_\theta(y|x')
\langle s_\theta(y|x'),d\rangle .
$$

Differentiate the finite sum for $p_{x'}$ and the retry
probability. A good selection guarantee supplies no lower
bound on these cross-input inner products. Even with perfect
grading take one Bernoulli decoder with logit $\theta$ on a
training input and $-\theta$ on a test input, success defined
as output one on each. Any successful demonstration gives
positive log-likelihood gradient on the first and decreases
the second input's probability for every positive finite
step. The neural experiment must measure transfer directly.
