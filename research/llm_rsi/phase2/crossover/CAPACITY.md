# Can vote counts recover a quarter of the available solutions?

**Secondary public prediction, registered during ungraded generation.**
The [crossover](PLAN.md) already fixes the models, prompts and vote
threshold. This analysis sees no new draws. It changes no training,
deployment, primary decision or exam. It asks how much correct
teaching any selector could obtain from these recorded votes.

With eight public proposals the earlier guard taught 2,355 correct
programs on 8,387 groups containing a correct proposal at four cards.
At eight cards it taught six on 1,917 such groups
([Trial 1](../REPORT.md#how-a-majority-correct-teacher-failed-the-hard-cases)).
This suggests a bottleneck well before the gradient. Better use of
the votes might repair it. Here is a way to test that possibility.

## A quantitative prediction before public grading

Use the new terminal trajectories A and B in equal proportion. In
each arity define $H$ as the probability a group contains at least
one correct proposal. For a rule choosing at most one index let
$S,F$ be the probabilities of selecting a correct and a wrong index
respectively. Abstention contributes zero to both. Count all groups.
A rule meets the precision requirement if $F\le S$. Let

$$
R_*=\max_{F\le S} S/H
$$

with value zero when $H=0$. Precision and recovery apply to pooled
probabilities, without averaging individual ratios. The class below
can use **both** panels on every group. This grants extra judge
computation. It is a ceiling on an observation model, not a new
compute-matched training mechanism.

**Predict a separation at one quarter.** At four cards the existing
single teaching panel and randomized guard meet the precision
requirement and recover at least one quarter. At eight cards even
$R_*$ falls strictly below one quarter. Require both statements
to clear the simultaneous bounds below. Also require a strict
majority tendency in the following independent eight-block check.

* Within each [pair](PLAN.md#variables-held-fixed), combine both
  directions and both students. Use empirical counts, with no
  confidence slack. A win requires a positive hit count on both
  arities, $F\le S$ and $4S\ge H$ for the registered teacher at
  four, and $4S_*<H$ for the empirical optimum at eight.
* Use a single one-sided sign test at .05 with nonwins for missing
  denominators. Under independent blocks each winning with
  probability at most half, seven or eight wins are necessary and
  sufficient for rejection. This is a separate **secondary** family.
  It tests the observed finite procedure. The simultaneous bounds
  concern the fixed networks. No joint .05 claim across families.
* Report a missed point forecast when the empirical conjunction
  fails in the pooled data, and unresolved if it holds but a gate
  fails. Failure to establish the ceiling leaves open whether a
  good rule exists. Only the four/eight comparison is predicted.
  Show all five arities for the initial policy and P as controls
  and A/B as the main comparison. For 0 and P use the average
  over the two panel choices as the single-panel witness.

## The observation restriction

For a group a selector may see the generator seed, which policy
made the proposals, arity, number of large cards, and every
candidate's two counts of votes at .70. It may choose a vote pair
using **the entire histogram** of the eight pairs. Within a pair
it must sample a uniform index. Arbitrary randomized rules and
abstention are allowed. Independent random order before applying
the existing rule makes it an eligible witness. Any positional rule
on exchangeable draws has a symmetrization with the same expected
masses, by averaging over permutations. The bound itself uses only
the stated randomized class. A rule using candidate text, exact
prompts, individual judge identities within panels, continuous
scores or other groups' outcomes is outside this class.

## Sharp frontier in a known law

Within a stratum $c$ of observables, let $p_{cv}$ be the conditional
expected fraction correct among candidates in a present vote pair
$v$. Put $p_c=\max_v p_{cv}$ and let $m_c$ be the mass of stratum
$c$. This finite observation model admits an optimum since the
product of finitely many action simplexes is compact and the
constraints are closed.

For any $\gamma\ge0$, $d\ge0$, maximize $S$ subject to
$F-\gamma S\le d$. Holding fixed the probability of choosing any
index in a stratum, always choosing the best pair weakly raises $S$
and lowers $F$. It remains to choose masses $x_c$ in $[0,m_c]$.

$$
\max \sum_c p_c x_c,\qquad
\sum_c [1-(1+\gamma)p_c]x_c \le d .
$$

Take every stratum of nonpositive cost. For positive cost the
benefit per unit of cost is $p/[1-(1+\gamma)p]$. For $p'>p$ the
difference has numerator $p'-p$ and positive denominator. Transferring
budget from a lower ratio to a higher one improves the objective
until a bound is met. Thus descending order of $p_c$ is exact, with
at most one fractional stratum. Zero benefit can be skipped.
At $\gamma=1,d=0$ this gives the numerator of $R_*$. Multiplying
the masses and the budget by the same constant scales the optimum
by that constant. The same proof applies to an empirical law.
No rule learned from the observed outcomes is deployed.

## Certification without an observation-count penalty

An empirical optimizer can exploit rare strata. Its performance is
optimistic. For an upper bound, keep a **population optimizer** fixed
before evaluation. It is unknown but depends only on the fitted
networks and the sampling law, and is one of the feasible decision
functions on the sample when evaluated with appropriate slack.
There is no union over histograms or selectable rules in this argument.

Condition on the weights and public stratum interleaving under the
independence assumptions of the [primary analysis](PLAN.md#exact-count-and-uncertainty-calculations).
Per arity there are $n=16\cdot1536=24576$ independent groups.
In A/B average the two students' contributions **inside** each group.
Use the same convention for a random choice of panel for 0 and P.
Average over any decision coins. Each group gives values $s_i,f_i,h_i$
in $[0,1]$, with $s_i+f_i\le1$ and $s_i\le h_i$. Write $s,f,h$ for
their **sums**, and $S,F,H$ for averages of expectations.

For fixed $r=S/H$ the sum of $s_i-rh_i$ has mean zero and each
summand lies in $[-r,1-r]$. For a variable in an interval of width
$w$, the centered log moment generating function has second
derivative equal to variance under exponential weighting. Variance
is at most the mean square about the midpoint, at most $w^2/4$.
Integrate twice, sum by independence and minimize the exponential
tail bound $\exp(nu^2w^2/8-ut)$ at $u=4t/(nw^2)$. Either single
tail at $t=wE$, $E=314\ge2\sqrt n$, costs at most $e^{-8}$.

* For the witness, use the upper tail of $s-f$ with width two and
  of $s-rh$ with width one. When $h>0$ and $s-f\ge2E$, the witness
  certifies $R_*\ge\max(0,(s-E)/h)$. Otherwise report zero.
* For the fixed optimizer, the lower tail of $s-R_* h$ gives
  $R_*\le(s+E)/h$ when $h>0$. If $h=0$ use upper bound one.

To bound this unobserved optimizer's $s$, let $X_i=s_i-f_i$.
Then $\sum_i E[X_i]\ge0$ and $X_i^2\le s_i+f_i$. Independence and
$1-t\le e^{-t}$ give $E[\prod_i(1-\lambda X_i)]\le1$.
The [log bound](PLAN.md#exact-count-and-uncertainty-calculations)
and Markov's inequality give, except on probability $e^{-8}$,

$$
-\lambda(s-f)-\frac{\lambda^2(s+f)}{2(1-\lambda)}\le8 .
$$

Set $\lambda=1/k$ for $k=4,8,16,32$ and $a=1/[2(k-1)]$.
Rearranging gives $f\le\gamma s+d$ with
$\gamma=(1+a)/(1-a)$ and $d=8k/(1-a)$. Thus the fixed optimizer's
empirical correct mass is at most the empirical optimum $M_k$
in **sum units** at this relaxed budget. Use

$$
U=\min(1,(\min_k M_k+E)/h).
$$

The two witness tails, one recovery tail and four price bounds
cost at most $7\cdot5\cdot3e^{-8}<.042$ simultaneously across
all arities and cohorts. The exponential series through degree
12 exceeds 2500. All comparisons use rational arithmetic. An
empirical point estimate uses no $E$, $d$ or price relaxation.
These bounds concern voting on fresh public groups **conditional**
on the fitted models. They do not cover new model fits, a change
of search width, other task populations or later gradient effects.
