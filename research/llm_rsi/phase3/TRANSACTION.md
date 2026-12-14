# 37C · When are two SQL tests worth one reply?

One public Tier 1 experiment. A transaction contains up to two
two-insert checks against separate schemas. Set columns outside S
equal and columns inside S different, keeping the identifier equal.
The second insert **succeeds** iff the hidden scope is in S. Use fresh
state for each check. Run both even if one fails. Expose just the AND
of the two success bits, flipped once with known probability ε. No
side channel reveals order or a failed insert. A full S always passes.
This is a proposed feedback interface. We use [the SQL simulator
and in-memory SQLite witness](scope_task.py) for public exploration.

## Exact local comparison

Fix the history and two proposed binary tests. Assume independent
binary outcomes **through a neighborhood of the current parameters**.
Use their working softmax probabilities, not a claim of calibration.
Write x and y for the two success probabilities in (0,1), D and E for
their log gradients, a=ε(1−ε)/(1−2ε)² with 0≤ε<1/2. Set

    H(x) = x²/[x(1−x)+a].

For a success event of probability p, the reported probability is
q=ε+(1−2ε)p. The log likelihood gradient is
(Z−q)∇q/[q(1−q)] for a bit Z. Since E(Z−q)²=q(1−q), its expected
squared length (Fisher trace) is H(p)‖∇ log p‖². Thus the pair
beats both singletons exactly when

    2 D·E > max{H(x)‖D‖²,H(y)‖E‖²}/H(xy) − ‖D‖² − ‖E‖².

Apply this again after complementing either event, replacing D with
−xD/(1−x) for a flip of the first. For independent events with masses
x_i and pairwise nonpositive log-gradient products, the joint AND has
trace at most

    max_i B_i × H(∏x_i) Σ 1/H(x_i),      B_i=H(x_i)‖D_i‖².

Expand the squared sum and bound each norm by max B_i divided by its H.
Equality is possible with orthogonal gradients and all B_i equal.
With clean bits, 1/H(∏x_i)=∏(1+r_i)−1 where r_i=(1−x_i)/x_i.
The product expansion contains every r_i and only nonnegative extras.
The AND cannot help. With arbitrary orientations the sharp upper factor
is H(∏x_i)(Σ 1/√H(x_i))² by the triangle inequality, attained for
parallel gradients of equal B. Such derivatives can be realized locally
by independent Bernoulli logits with slopes D_i/(1−x_i).

**A reversal from noise on the final reply.** With two orthogonal
gradients, identical probability x and equal positive B, the ratio
to a single is 2H(x²)/H(x). It exceeds 1 exactly when

    a(2x²−1) > x²(1−x)².

For ε>0 this switches once above 1/√2, since the left side increases
there from zero and the right side decreases to zero. At ε=.04
the crossing is .83823430. The ratio tends to 2 as x approaches 1,
while both absolute values vanish. Noise on each component separately
would be a different model.

### No extra value from XOR or randomized reporting

For **fixed** binary questions under the independence assumption, the
best of either singleton and the four oriented ANDs attains the maximum
over all rules reporting one bit from those two outcomes. Include any
parameter-independent reporting randomness before the final flip.
To see this, take any rule with nonzero gradient and project onto its
unit gradient direction. Preserving or increasing its projected value
suffices, since the full trace dominates the projected one.

For cell masses w_j and directional log derivatives u_j, fix the
reported pre-flip mass m. Selecting the cells in decreasing u_j order,
fractionally filling the last, maximizes Σ w_j f_j u_j by exchange
from lower to higher u_j. The original projected derivative is positive,
so the sorted derivative is at least as good. It is linear between
prefix masses. The denominator's square root √(m(1−m)+a) is concave,
so the ratio on each interval is bounded by its best endpoint (zero
at empty and full by limits). Cell scores are sums of one number per
bit by independence. Break ties by a tiny additive perturbation that
respects strict inequalities. The top two cells share a coordinate,
since from the best cell changing both bits costs at least as much as
changing one. A prefix of size two is a single-bit test. A prefix of
size one or three is a single cell or its complement. Complementing
the output preserves information. For all-zero gradients any rule ties.

Independence only at the current point is insufficient. At z=0 take
P(00)=P(11)=1/4+z and P(01)=P(10)=1/4−z. The marginal derivatives
vanish. Parity has value 4/(1/4+a), above any cell's 1/(3/16+a).

### Whole batch

Price the six alternatives on each edge of two pools of b vendors.
The trace of a fixed disjoint batch adds because the working scores
are independent and mean zero. Use a maximum-weight assignment with
b−B extra vertices per side, zero weight against reals and forbidden
dummy-to-dummy edges. Every solution uses exactly B real edges. Any
B disjoint real edges extend to a full assignment by dummy matches.
Even unused singleton partners can be assigned freely since B≤b.
This proves the batch optimum with one fixed cut per vendor and
cross-pool pairs. It says nothing about the cut optimizer, same-pool
pairs, within-batch adaptation or the utility of a future update.
[Code](transaction.py) · [checks](../../../tests/test_rsi_phase3_transaction.py).

## Public test locked before keys 9121–23

Use [37B's notation, role split and costs](SCOPE_UPDATE.md).
On reused development keys 9111–12, greedy Live chose pairs in
3.4% of clean and 4.7% of noisy transactions. The summed model
gain was about half a percent. Scalar pricing on a single direction
chose pairs much more often, but a writer frozen at its initial state
won there. The direct-metric comparison below follows the
[37B critique](SCOPE_UPDATE_REVIEW.md). On those development cases a
direct correction to the base scored .581 clean and .502 noisy vs
.460 and .384 for Live with singleton tests. These motivated the
forecasts. No new benchmark roles, no new model inference, no seal.

Run [the trial](transaction_trial.py) on one new public training
draw 9121, four disjoint-from-training public transfer books sampled
under 9122 and 960 new trial vendors under 9123. The four books may
overlap with each other. Strong ε=0 first, then Blind ε=.04. Each of
six visits buys 128 example pairs at four bits per pair plus 64
transactions on 256 practice vendors split in half. No within-batch
feedback. Each active vendor's split is the 37B principal-prefix
plus singleton search. All pool arms take four half-unit normalized
steps on the full accumulated negative log likelihood per visit.
Use deterministic per-visit noise by transaction index across arms.
Charge at most 640 two-insert challenges, 576 replies, 24 optimizer
steps and 84 visit-equivalents of gradients. An ignored partner's
outcome is the constant true. Its gradients are zero. We count it in
the 64-transaction cap and in the dense arithmetic. Twice has 128
unary tests without ignored SQL partners, the same 640-challenge cap
but 640 replies and double the padded gradient rows. This is an
upper-budget comparison. Logical caps do not imply FLOP equivalence.
Keep training times, hashes, binary transcripts and outcome bitsets.

* Live, Fixed and One price the above market with the current matrix,
  its initial value or its value after one visit, respectively. All
  update the same example-writing rule. Single only permits individual
  questions. Pairs requires two active tests. Twice buys the best 128
  individual questions. Compare writer swaps at updates 3, 5 and 6
  with the same parent and replay. Only the last batch changes.
* Direct adds X(x)ᵀ sym(W) X(r) to the same example-based score.
  It receives the matrix directly and picks tests adaptively. Direct0
  prices using W=0 while still fitting W. Scaled uses Y on both sides.
  Metric uses K as its base, ignoring the book. All buys 144 four-bit
  labels instead and fits a direct metric on K using all 144 rows.
  All requires 12.5% more rows per gradient but fewer SQL challenges.
  Reuse is 37B's full-label writer. Half and Identity set W to .5I
  or I at no learning cost. These cheap checks are lower-cost controls.
* Freeze before applying fresh books. Evaluate both native and
  G0 assignment-scale-matched scores for **every** method. Keep
  pass@1/4/16, greedy, D* (largest rung with @1≥.5), acceptance
  minus truth and false approvals for 16 tries on 192 vendors per
  rung (4,6,8,12,16). This is public transfer inside the same vocabulary.

For each noise level predict fewer than .10 paired transactions on
Live and a summed model information ratio to its best 64 singles
in [1,1.02]. On fixed-scale @1 predict Live and Single differ by at
most 2.5 points, Twice beats Live, and Direct beats Live by over
four points. Each comparison is a separate descriptive forecast.

A positive teaching screen requires both scales and both noise levels
to pass every condition. Require ≥4 increments in @1 of ≥.2 points,
none below −.5, and ≥.5 net over the last two. Demand a higher D*,
two points more than G0 at every k, a point over every ordinary
control (excluding Pairs and Twice) at @1 and @4, and at least a tie
at @16 and greedy. At ≥2 fork visits demand a half point over all
older writers and no visit worse by over half a point. Require ≤5%
false approvals among all attempts. No promotion from this single
public draw even if positive.
