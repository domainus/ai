# Six visits and a physical pairing

[Pre-registration](CYCLE11.md) · [state dynamics](FOLD.md) · [exact integer bounds](forecast.json)

## Mean and threshold forecasts

Use the full conditional kernel of the projection. Given $B$ slates,
$K\sim\operatorname{Bin}(B,F)$ and $U\mid K\sim\operatorname{Bin}(K,T/F)$.
Apply $(Bt p+U)/(Bt+K)$ including $K=0$. Start at $p_1=1/8$ and
stop at $p_7$. The numerical intervals here round outward to five
decimals. The experiment uses the stored integer endpoints divided
by $2^{30}$.

| Order | B | $E[p_7]$ | $P(p_7\ge 1/8)$ |
|---|---:|---:|---:|
| block | 22 | [0.09969, 0.09978] | [0.24437, 0.24523] |
| block | 23 | [0.09970, 0.09980] | [0.24641, 0.24752] |
| fold | 22 | [0.13101, 0.13111] | [0.50452, 0.50556] |
| fold | 23 | [0.13102, 0.13112] | [0.51338, 0.51475] |
| prefix | 22 | [0.14831, 0.14842] | [0.62259, 0.62356] |
| prefix | 23 | [0.14833, 0.14843] | [0.63352, 0.63478] |
| priority | 22 | [0.18679, 0.18690] | [0.81205, 0.81270] |
| priority | 23 | [0.18684, 0.18695] | [0.82316, 0.82398] |
| shuffle | 22 | [0.12259, 0.12269] | [0.43860, 0.43964] |
| shuffle | 23 | [0.12260, 0.12270] | [0.44591, 0.44727] |

[finite.py](finite.py) evaluates $F,T$ on the $2^{16}$ grid as
integer ratios. It reuses the [previous recursion](../conflict/finite.py).
For clarity, the true backward expectations of $p$ and the
inclusive retention event increase weakly in the state by the
ordered mark coupling in [ORDER.md](ORDER.md). Their complements
decrease weakly. Bound these four functions below, starting from
their exact grid values. For every outcome $(K,U)$, round the next
state down for increasing functions and up for decreasing ones.
Apply this inequality to the **true function** before replacing
its grid value by the nonnegative stored lower bound. Expand both
binomials as Bernoulli steps, flooring each success and failure
weight separately to multiples of $2^{-30}$, flooring nonnegative
weighted sums after scaling. Every replacement preserves the lower
bound. The rounded tables themselves need not be monotone.
Complementary lower bounds yield upper bounds. Two-term weighted
sums before downscaling cannot exceed $2^{60}$ since each pair
is a subprobability. The largest unscaled next-state numerator is
at most $23\cdot7\cdot65536$. The maximum enclosure width is
$1459097/2^{30}<.00136$. The [tests](../../../tests/test_rsi_ordering_law.py)
include independent exact small trees, ties and probability checks.

These are predictions for six visits to each public row. For each
of 20 bounded averages the paired trial gives 320 row realizations
in its batch stratum. Within an average these projections use
independent draws, under the ideal random-stream model. The log
moment bound in [FOLD.md](FOLD.md) with range one gives a two-sided
tail $2\exp(-2n r^2)$. A union bound gives the registered radius.
The Transformer fit and its transfer across program positions
require separate checks.

## What changes on literally the same slate?

Use one physical slate with the minority pair at the end for
block. Move that pair ahead of all but $i$ majority pairs for prefix,
$i=0,1$ equiprobable. Record the indicator of a correct first pass,
zero on abstention. Let $x=3(1-p)/8$, $y=(3+p)/4$. A gain requires
the minority to be H, its proposal true, all first $i$ L grades
to reject and at least one later L pass. All L passes are false.
Conditional on $i$, the probability is $p(y^i-y^7)/2$. A loss
requires a minority L false pass, the first $i$ H grades to reject
and a later first H pass to be true. Its probability is
$(1-p)p\sum_{j=i}^6 x^j/8$. Thus, with $h(z)=2\sum_{j=0}^6 z^j-1$,

$$ G=\frac{p(1-p)}{16}h(y),\qquad
   J=\frac{p(1-p)}{16}h(x),\qquad
   G-J=T_{\rm prefix}-T_{\rm block}. $$

Both are positive for every interior $p$. The conditional gain
share $G/(G+J)$ increases strictly because $h(y)$ increases and
$h(x)$ decreases. Its sharp infimum as $p\downarrow0$ is
$777536/1065457=.729767602\ldots$. At either endpoint the share
is undefined. The ratio of sums for any panel with a positive
discordance probability obeys the same lower bound. A sample
share need not obey it. There is no pointwise improvement claim.
Even the floor depends on preserving the majority order. Reversing
the seven majority candidates in prefix at $p=.01$ leaves the
marginal gain difference unchanged but lowers the conditional
win share to about .56569 by creating more discordances. The
physical enumeration test checks this counterexample.

## What can the held-out test reject?

Freeze all weights first. Across 16 seeds and 63 prompts, each
checkpoint supplies $16\cdot63\cdot16=16128$ disjoint slates. Use
the saved path probabilities $p_i$ of whole programs. For any of
the six registered indicators, let $s_i$ be its corresponding
predicted probability. Conditional on the checkpoints and prompts,
given independent draws within this statistic, its sum $X$ satisfies

$$ E[e^{uX}]=\prod_i(1-s_i+s_i e^u)\le
 (1-\bar s+\bar s e^u)^n $$

by the arithmetic–geometric mean inequality. Optimize Markov's
bound for a tail at rate $r$ with
$e^u=r(1-\bar s)/(\bar s(1-r))$ to obtain
$\exp[-n\,{\rm KL}(r\Vert\bar s)]$ on the appropriate side.
Use limits at 0 and 1. A union bound over both tails of all 42
comparisons gives the threshold $\log(84/.01)$. It allows reuse
across generations and across metrics. At visit six, conditional on
the set of discordant independent slates, a null of gain probability
at most half for each discordance is bounded above by the fair-coin
tail via common uniforms. This test of a paired effect is separate
from the calibration and minimum-count gates.

For a panel, sum $D_{\rm prefix}$ and $D_{\rm block}$ to get $d_+,d_-$.
The mixture threshold $d_+/(d_+-d_-)$ is a weighted average of
the row thresholds with weights $p(1-p)(a-b)$.
We test its registered interval on the final hidden candidate.
Do not substitute the average of $p$ for the panel. Even the
common acceptance $F$ has a minimum near $.4997084$. The separate
public reversal check compares mean $F(p_7)$ against $F(1/8)$
and mean $p_7$ against $1/8$ on the same rows. Acceptance can
rise as accuracy falls, even though **reordering itself changes
no slate's acceptance** at a fixed state.
