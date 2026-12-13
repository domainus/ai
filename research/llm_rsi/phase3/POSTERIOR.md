# 25E · The best selector that cannot see the errors

[25D failed](REACH_RESULT.md). It let a planner see the answer
key for every possible link. This is a different, weaker benchmark,
with a different public draw. Retain the forecast miss. Test the
effect of **changing a training experiment** against every change
to **which experiments to request** within the actual protocol.

## 1 · An unobserved benchmark

Use [25A](NETWORK.md). Index at 256 branches returns a masked
XOR difference or timeout. Reveal the topology, density classes
and even **all** return flags in advance. For each target separately,
grant a different simple path of at most ten valid links from the
reference. Choose one maximizing the probability that the XOR of
its residual errors is zero using the **true** conditional laws.
Break ties by a fixed ordering of paths. Let Y count how many of
these chosen paths actually have zero residual, with disconnected
targets contributing zero. Y is defined before sampling even
though we do not compute the maximizing paths.

**Claim.** The population expected number of correct reported
words under any outward-only Index policy of [25C](ACQUIRE.md)
is at most E Y. The policy may know the response distribution and
adapt to its own past. It may not change a probe, read work counts,
reuse a link, see the hidden word or mask, close a cycle or replace
a path word by a guess. Use a new lab independent of history.

Indeed conditional on the topology and all flags, each valid edge
error has its own density-specific conditional law. Errors are
independent because each board uses independently masked preferred
indices and fresh edge noise. Each as-yet-unseen vertex has an
independent uniform word. Conditional even on the entire error array,
a reply extending to this vertex is uniform given all previous
replies and the policy's coins. By induction the policy's realized
paths are independent of that array under this conditioning on
topology and flags. Each target's success probability is a mixture
over paths covered by the maximum. Sum without assuming independence
between the six successes. This is an expectation bound. It need
not hold pointwise, unlike [the all-walk ceiling](REACH.md).

## 2 · Bound that benchmark without fitting the error law

Use independent labs. On each topology also run Degree with Share
as in 25D but with **independent** probe randomness. Call its
exact-word count A. For Index, generate all potential replies.
Condition on the following information F across the whole sample.

* Every topology and density class, every Index return flag.
* For each density separately the unordered histogram of Index
  errors among **valid** replies, pooled over labs.
* All Degree outcomes. Independent boards matter here. If the
  two services use the same board, its second answer can disclose
  information about the first error, invalidating this proof.

The Y paths remain fixed given F. The Index errors in each group
are exchangeable before observing their positions, hence assigned
uniformly without replacement given F. Each assignment has the same
product of error probabilities. We only need three histogram counts
per density. Let n be its valid count, z its zero count and b the
largest count for a particular nonzero error, zero if absent.

Consider the next edge after t steps of a fixed simple path. If
the prefix XOR is zero we need a zero. Otherwise we need one
specific nonzero value. At most t draws of this class have been
used. For n>t put $a=\min(1,z/(n-t))$ and $h=\min(1,b/(n-t))$.
For n≤t use a=h=1. For the first step take h=0 because the
prefix XOR is certainly zero. These bounds hold after every
possible prefix, regardless of dependence from sampling without
replacement. With p the probability of zero so far, the new
probability is at most

$$
ap+h(1-p)\ \le\ h+(\max(a,h)-h)p .
$$

The right side is increasing in the weak sense. Starting with
one at the root and no entry elsewhere, maximize this expression
from reachable neighbors on valid edges, retaining old bounds, for
ten simultaneous rounds. Use zero for remaining unreachable targets.
Induction dominates every simple path of each allowed length, since
the round t bound also covers all t-edge prefixes. Repetition in
the maximization may loosen this result. We do **not** apply
sampling without replacement to a path reusing an edge.
[Code](posterior.py) rounds up in units of $10^{-7}$ after each
step. Products are at most the number of edges in the entire run
times ten million, below signed 64-bit range even at the input
guard of one billion edges.

This gives six bounds $u_j$ per lab on the **conditional**
probabilities of the indicators in Y. We need neither confidence
intervals for the error rates nor a union bound over planners.

## 3 · A test that survives conditioning across labs

Test the population null $E(A-Y)\le0$. For fixed $0<\beta<1$,
the ideal factor $1+\beta(A-Y)/6$ is strictly positive with mean
at most one under that null. The product over **independent labs
before conditioning** has mean at most one. Conditional on F, the
Y counts can be dependent. To avoid multiplying conditional means,
lower bound the conditional expectation of the product by the
exponential of its conditional expected log, by convexity.

Within each lab sort $u_1\ge\cdots\ge u_6$, reordering the
indicators $I_j$ accordingly. Define $f(l)=\log(1+\beta(A-l)/6)$
and $d_j=f(j)-f(j-1)$. The function is decreasing and concave by
differentiation, so the differences are negative and decreasing.
Pointwise $f(Y)\ge f(0)+\sum_j d_j I_j$, since choosing the first
Y differences gives the largest sum over subsets of that size.
Consequently the conditional expected log is at least

$$
L=f(0)+\sum_j d_j u_j .
$$

This bound is attainable given only the six marginal upper bounds.
Take one uniform random number U per lab and $I_j=1_{U\le u_j}$.
All marginals attain their upper bounds and every realized success
set is a prefix. This does not claim attainability by a network.

Thus $\exp(\sum_i L_i)$ has expectation at most one under the
null by the tower property. Average over β in .05, .1, .2, .35,
.5, .75, .95. Reject only when the log of that average reaches
log 100. By Markov the one-sided error is at most .01 in the
independent-draw model. The same derivation with $A-Y-m$ and
denominator $6+m$ works for a fixed nonnegative mean margin m.
Only zero is tested here. The reported conditional upper average
is random. It is not a confidence endpoint on E Y.

## 4 · Locked prediction

[Driver](posterior_trial.py). One public pass, 6,144 new lab
networks, key 8151. Keep Share with frozen Blind rates from 8131
and the original 256-branch cap in both services. Generate all
potential Index replies and a separate stream for Degree. Treat
pseudorandom simulation as independent draws. Predict the actual
Degree count exceeds the sum of conditional upper bounds and
the log mixture reaches log 100. A miss remains a failed prediction.
The .01 threshold is specific to this public test. It is not a
series-wide error rate for the exploratory program.

Passing would locate leverage inside the training-data generator.
It cannot establish a client gain, wall-time parity, a model
contribution or recursion. The upper bound excludes algorithms
with extra information, such as repeated noisy measurements on
the same pair. No private access, model training or promotion.
