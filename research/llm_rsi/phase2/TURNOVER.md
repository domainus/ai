# What an unchanged model would forget

[Estimator](turnover.py) · [invented hit-pattern tests](../../../tests/test_rsi_phase2_turnover.py)
· [Trial 1](TRIAL1.md). Supplement specified during GPU fitting and
before the only challenge. No new generation, grading, model selection
or promotion test.

## Counterfactual retests

An unchanged solver with success probability .5 loses a quarter of
all tasks on an independent retest and gains a quarter. Giving two
models the same random digits can also conceal changes. Here we can
estimate the two effects separately.

Condition on the trained checkpoints and the 96 fixed prompts. At
a seed-prompt cell write $X_i^a$ for the success of model $a$ on
draw $i$. The vectors across models can have arbitrary dependence
within $i$. Assume iid draws across $i$ and independence across
cells. This models the deployment RNG as independent continuous
uniforms and assumes a candidate does not depend on other batch
rows. A reproducible GPU repeat checks determinism, not independence. For $m=128$, $k=1,4,16,64$, let $F_a=1-(1-p_a)^k$, where
$p_a$ is the model's raw success probability at this cell. The
subscript 0 denotes the initial model. Bars average the 1,536 cells.

Given $a,b$ hits and $c$ joint hits, write
$H(a)=\binom{m-a}{k}/\binom mk$. On a uniform $k$-subset the
chance of missing both models is $H(a+b-c)$. Using the same subset
twice measures the common-randomness coupling. For independent
retests, draw two **disjoint** sets of $k$ indices. Assign the first
to model A and the second to B. The chance both miss is exactly

$$J(a,b,c)=\frac{\sum_{j=0}^k\binom{b-c}{j}
 \binom{m-a-b+c}{k-j}\binom{m-b-k+j}{k}}
 {\binom mk\binom{m-k}k}.$$

Count first sets that miss A but include exactly $j$ successes of B.
The $k-j$ other choices miss both. Among the remaining indices
$m-b-k+j$ miss B. Impossible binomials contribute zero. Every fixed
split samples independent draws for the two models, so the expectation
of $J$ is $(1-F_A)(1-F_B)$. The two hit events have expected product

$$T(A,B)=1-H(a)-H(b)+J(a,b,c)$$

conditional on the data, averaging over splits. This is unbiased for
$F_A F_B$. It handles the diagonal $J(a,a,a)=
\binom{m-a}{2k}/\binom m{2k}$. Simply multiplying two empirical
pass estimates can be biased when their draw indices overlap.

For the transition $A\to B$ expected losses and gains on independent
retests are $F_A(1-F_B)$ and $(1-F_A)F_B$. Estimate each by
subtracting $T$ from the appropriate marginal. Report the common
index version too. Subtracting the two self-retest losses from the
sum of independent gains and losses estimates

$$\overline{(F_A-F_B)^2}=\overline{F_A^2+F_B^2-2F_A F_B}.$$

Leave negative estimates visible. Sampling noise can push an
unbiased estimate of a nonnegative quantity below zero.

## Retention and new solves

For final early versus each of initial, recent, late and fresh SFT,
write $\Delta=F_{\rm early}-F_{\rm other}$. Split the mean into

$$\overline\Delta =
  \underbrace{\overline{F_0\Delta}}_{\text{retained}}
  +\underbrace{\overline{(1-F_0)\Delta}}_{\text{new}}.$$

These are contributions to probability, without division by a random
eligible count. Equivalently, classify on an independent initial
$k$-try screen, then retest on fresh paired indices. A positive
retained contribution favors early on tasks more often solved by
the original model. It can arise even if some tasks are forgotten.
A positive new contribution favors early where an independent
initial attempt set tends to fail. This cannot identify new
mathematical support. Use the [order bound](ORDER.md) separately.

## A simultaneous conditional interval using actual disagreements

In one random permutation of the $m$ indices, form
$l=\lfloor m/(2k)\rfloor$ disjoint left-right blocks of size $2k$.
Let $A$ denote an initial-model hit on the left, $B,C$ the early
and comparison hits on the right. Use $Z=A(B-C)$ for retained and
$Z=(1-A)(B-C)$ for new. For the overall difference use $Z=B-C$
on $l=\lfloor m/k\rfloor$ disjoint right blocks. Thus $Z$ is in
$\{-1,0,1\}$. Its mean is the desired cell estimand.

Average over partitions without enumerating them. The conditional
mean of retained is $T(0,B)-T(0,C)$. Its conditional second moment
is $2T(0,B\cup C)-T(0,B)-T(0,C)$ because
$(B-C)^2=2(B\lor C)-B-C$. Use the draw-wise union for the right
side. For the overall second moment replace $T(0,\cdot)$ by the
ordinary pass estimator. The new moments are the overall moments
minus the retained ones. If $d,s$ are these first and second
moments averaged over cells, $(s+d)/2$ and $(s-d)/2$ are the
conditional fractions $u,v$ of positive and negative blocks.

For $0<\lambda<1$, $E(1+\lambda Z)=1+\lambda E Z\le
e^{\lambda E Z}$. Multiply over the $M=1536l$ independent blocks
of a fixed partition. The exponential of the mean log product
over random partitions is at most the mean product by convexity.
Thus for the true cell-averaged effect $\mu$,

$$E\exp\{M[u\log(1+\lambda)+v\log(1-\lambda)-\lambda\mu]\}\le1.$$

By Markov, subtract $14\log(2)/M$ from the observed weighted
logarithms and divide by $\lambda$ for a lower endpoint with
failure probability at most $2^{-14}$. For the upper endpoint
swap $u,v$ and negate. Take the tightest endpoints over
$\lambda\in\{1/64,1/32,1/16,1/8,1/4,1/2,3/4,7/8\}$.
A union bound covers all 48 contrasts (four controls, four retry
budgets, three contributions), eight prices and both directions
with error at most $768/16384=.046875$. Independence between
contrasts or partitions is unnecessary. Since $\log(1+x)\le x$,
every lower endpoint is at most the observed $d$ and every upper
endpoint is at least $d$. An empty interval would be an implementation
error. Compare endpoints exactly before rounding out to binary64.
Bound the logarithms with the integrated geometric series in
[gates.py](gates.py).

Even the favorable case $s=d$ needs a minimum signal. At $k=64$
the retention and new contributions each have $M=1536$. With
no negative discrepancies, a positive lower endpoint requires
$d>14\log 2/(1536\log(15/8))\approx .01005037$ since $7/8$ is
the largest available rate. Smaller effects can go unresolved.

**Secondary prediction.** At $k=64$, early minus recent will have a
positive retained contribution, and early minus initial a positive
new contribution. Support requires both simultaneous lower endpoints
above zero. A nonpositive upper endpoint contradicts that direction.
Otherwise record insufficient resolution. Neither this family nor
the two separate families in the original protocol give an error
guarantee for arbitrary claims across all analyses.
