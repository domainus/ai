# 37B · Can a pupil improve the rule that writes its lessons?

Public Tier 1. One run. This tests two different claims. An update
learned on one set of SQL migrations can help new pupils learn from
unrelated examples. The stronger claim is that letting the current
pupil write the tests for the **next** update adds value at fixed cost.
The second needs intervention on test choice with the same parent,
optimiser and data so far. [37A](SCOPE_RESULT.md) failed this test
for a writer of training pairs.

## What travels to the next generation

Keep [37A's domain and public Qwen descriptor cache](SCOPE.md). Each
practice vendor has 16 reference tables with known key columns and
a table to migrate. Two inserts with equal code and equal values
exactly on columns S report a collision iff its true scope column is
in S. At deployment solve a simultaneous permutation for all tables.
The public roles describe synthetic business records. Vocabulary and
the Qwen feature extractor are shared across the role splits.

Let K denote the layer-12 similarity after source-only centering and
shrinkage whitening. Project onto its 128 leading directions on the
unlabelled aliases of source folds 0–3 and unit-normalize, giving X.
For a book of pairs (a,b) compute

    m(x)² = 1 + 2 Σ [K(x,a)² + K(x,b)²]
    Y(x)  = X(x) / m(x)
    L(x)  = Σ [K(x,a) X(b) + K(x,b) X(a)] / m(x)
    base(x,r) = {K(x,r)+2 Σ[K(x,a)K(r,b)+K(x,b)K(r,a)]} / [m(x)m(r)]
    s_W(x,r) = base(x,r) + Y(x)ᵀ W L(r) + Y(r)ᵀ W L(x).

W starts at zero. It is a program for updating the pupil's memory.
When a new example arrives, store its endpoint IDs and W X(a), W X(b).
The reader only uses these records and the fixed basis. Expanding the
two cross sums proves the formula. W never sees deployment rows during
writing. With no examples every W gives exactly K. A broad improvement
in similarity could still be encoded through unlabeled vectors.
Evaluate with both shuffled pairs and self-pairs. The Qwen model is
frozen throughout. This is a restricted learned update, with no change
to Transformer weights. [Implementation](lesson_rule.py).

## The best one-bit question for a local update

Use one row and write z_j = 12 s_W(x,r_j), p = softmax(z), with
positive entries. In the equations here take g_j = ∇z_j. Diagnostics
divide all inner products by 12². For each j the derivative divided
by 12 is the sum of two outer products Y(x)L(r_j)ᵀ + Y(r_j)L(x)ᵀ.
Expanding pairwise products gives the Gram matrix in the code.

Assume the answer index J has probabilities p, with independent bit
error ε in [0,1/2). For S define

    q = p(S), c = 1−2ε, a = ε(1−ε)/c², r = ε+cq
    ḡ = Σ p_j g_j, D_S = Σ_{j∈S} p_j(g_j−ḡ).

Differentiate p_j to obtain p_j(g_j−ḡ). The answer A is Bernoulli(r),
so its log gradient is c D_S (A−r)/[r(1−r)]. Its expected squared norm
equals the trace of its Fisher information,

    F(S) = ||D_S||² / [q(1−q)+a].                                      (1)

This is also the expected inner product with the full-label log
gradient. Conditional on A, averaging g_J−ḡ gives the bit gradient
by differentiating the marginal. The identity need not hold for
actual labels. Use the measured alignment on public tasks to test it.

**Scalar optimum.** For a unit direction u put t_j = uᵀ(g_j−ḡ).
For fixed q allow a fractional inclusion of each label. The maximum
and minimum of the signed projected sum are obtained by filling from
the two ends of sorted t. Otherwise move mass between an out-of-order
pair. Complementing the set reverses the sign and preserves the ratio.
On each segment between cumulative masses the sum is affine in q.
Its square is convex and the denominator concave. If the ratio is
bounded by M at both endpoints, convexity gives the same bound inside.
At 0 and 1 take zero by continuity. One of the n−1 prefix questions
therefore maximizes the projected ratio. Applying this to u parallel
to an optimal nonzero D_S also gives **some** optimal vector cut
thresholded along that direction. Finding that direction is separate.

**Sharp comparison to full information.** Let λ be the largest
eigenvalue of Cov(g_J). Take a corresponding unit direction and sort
its projections t in increasing order. Write p_i in that order,
q_i = Σ_{j≤i}p_j, w_i = √[q_i(1−q_i)+a] for 0<i<n, and w_0=w_n=0.
Let h_i = (w_{i−1}−w_i)/p_i and B=Σp_i h_i². Let Fast be the best
vector value amongst those prefixes and all singletons. Then

    λ/B ≤ Fast ≤ max_S F(S) ≤ λ/(1+4a).                                 (2)

For the upper bound project along D_S. Cauchy–Schwarz applied to the
centered event indicator and score gives numerator ≤ λ q(1−q).
For the lower bound use M, the best projected prefix value. Each
negative prefix sum b_i = −Σ_{j≤i} p_j t_j lies in [0,√M w_i].
Summation by parts twice gives

    λ = Σ p_i t_i² = Σ_{i<n} b_i (t_{i+1}−t_i)
      ≤ √M Σ_{i<n} w_i (t_{i+1}−t_i)
      = √M Σ p_i h_i t_i ≤ √(M B λ).

The zero case is immediate. Concavity of the interior weight curve,
preserved on the discrete grid by lowering the two endpoints to zero,
makes h nondecreasing. With scalar scores h all interior prefixes
have value one, the mean is zero and the variance is B. The scalar
optimum makes the lower bound sharp for each given ordered mass
vector. Two equal masses with different scores attain the upper bound.
For uniform n=16 the worst ratios to λ are .42609 clean and .27339
at ε=.04. The inequalities concern a local model. They give no bound
on vendor accuracy or the usefulness of the next learned W.

The leading eigenvector of the centered Gram scaled by √p on both
sides is proportional to √p times t when λ>0. Divide by √p to sort.
For a cut vector v, (1)'s numerator is vᵀTGTv where G is the Gram
and T=diag(p)−ppᵀ. Score 16 singletons and 15 prefixes per vendor.
For diagnostics enumerate all 32,767 nontrivial splits modulo
complement. The search uses floating point. [Bit kernels](lesson_bit.py)
and [exhaustive small checks](../../../tests/test_rsi_phase3_scope_update.py).

## Locked public test, keys 9118–9120

Start with 9118, Strong then Blind. Each visit g=0…5 uses folds
g,g+1 modulo four for a new 128-pair book. Spend four SQL replies
per pair on the ordinary binary code for the column. Use decoded
columns even if erroneous. On the two other folds create 256
different practice rows. Live scores each with the current W and
the new book, proposes its Fast question and asks those with the
64 highest values. Strong replies are exact. In Blind every bit,
including book bits, flips independently with probability .04.
Coin tapes are shared by row and depth between policies. Folds
rotate across visits. Every practice test row is outside the folds
that supplied that pupil's lesson book.

Given bit replies let l_j be the product of bit probabilities under
column j. The negative log likelihood is −log Σp_j l_j. Its derivative
in the logits is p−p l/(pᵀl), by the softmax derivative. Use four
full replay gradient steps of length .5 in Frobenius norm per visit
on the accumulated row losses. Keep each row's historical book
fixed when replaying. No early stopping or jury. This makes the
next rule W and thereby changes the next test distribution.
[Training](lesson_train.py).

* Frozen and First use the same operations and 256 candidates with
  W0 or W1 for choosing tests, and exactly the same optimiser budget.
  First uses W0 on the first visit. Half and Half0 ask about the
  top label nearest probability .5 across rows with current or
  initial W. Top asks about the top label on the first 64. Random
  asks a random nontrivial split on each of the first 64.
* Full buys 16 complete four-bit labels instead. Reuse spends all
  bits on 144 complete labels from the book folds, uses the first
  80 as a book and trains on the remaining 64. Each visit costs
  576 SQL replies per arm. Reuse and Full offer cheaper computation.
* Offline fits Frozen's final data in one batch from zero for 14
  steps of length 12/14. This matches Live's 5,376 row gradients
  (4 × 64 × 21) and total path length 12. Long gives that fixed
  dataset 24 steps of .5, or 9,216 row gradients. G0 and .5 times
  identity are cheap reference rules. All arms use identical Qwen
  cache policy. Report actual CPU times. No wall-time equivalence
  or additional LM calls. The source inputs, fitting work and
  interventional branches are separate from the deployment budget.
* At G3, G5 and G6 rerun just the final visit of Live, swapping in
  W0, W1 or the predecessor of its current writer solely when
  choosing the 64 questions. At G3 the latter two coincide. Hold
  its parent, book, replay and optimiser fixed.

After source training, compare Fast to enumeration on all 1,536
practice rows. Independently, average the bit log gradient over
both noise outcomes at the actual public label j. In the gradient
formula replace A by ε+c 1[j∈S]. Take its inner product with
g_j−ḡ and average across the selected rows. This is the **alignment**
diagnostic, with no return path into learning. Compare to mean F
and to mean squared full-label gradient on the same rows.
[Diagnostics](lesson_diagnostic.py).

Freeze rule hashes. Four new books of 128 pairs, key 9119 on folds
5 and 6, use the same fixed four-bit code. Give every pupil exactly
the same examples and discard source records. Compile its vectors
before deploying. On key 9120 use 37A's public fold 7 vendor protocol
with 192 vendors per rung, 48 per reset, sizes 4,6,8,12,16. Use 16
paired independent Gumbel perturbations of scale .01 per vendor.
Compute the whole-permutation @1/4/16 estimator, D*, unperturbed MAP,
acceptance gap and false acceptance as in [37A](SCOPE.md). For a scale
check match each vendor to G0's Frobenius norm after centering both
rows and columns. Additive row and column terms sum to a constant in
every permutation. Only the stochastic choice is scale sensitive.
[Trial](lesson_trial.py). The vocabulary and splits have been used
before. This is fresh public sampling with one source seed.

## Decisions before those draws

Development used 9111–13. A small feature mixer improved from 35.9%
to 43.6% after one update and finished at 43.4% on one development
panel. The higher-dimensional rule with a clean book and 64 bits
improved greedy deployment from 37.19% to 49.06%, tied with Frozen.
With noise on the books it reached 39.69% versus 41.56% Frozen.
These guided choices. They have no evidential weight in the screen.

* In both modes predict mean Fast/exhaustive ≥.98 across all rows,
  actual mean alignment ≥1.15 times its model prediction, ≥30% of
  mean full-label energy and more than twice the mean alignment of
  Random on its own rows, using the same Live parent. Model
  miscalibration is an explicit prediction.
* Predict G6 exceeds G0 by two points on all three pass rates,
  but fails to beat Frozen by one point on both @1 and @4.
* Proceed to replication only if **both** modes reach the two-point
  gains, a higher D*, at least four @1 gains ≥.002, none below
  −.005, G6−G4 ≥.005, and G6 @1 and @4 at least .01 above **every**
  control. Require no @16, MAP or matched-scale @1 deficit, false
  acceptance mass ≤.05, and ≥.02 @1 over both shuffled and self
  pairing at G6. At least two of the three interventions must favor
  Live by .005 @1 over their strongest swap, none worse than −.005.
  These are screening margins without inferential significance.
  No sealed use or promotion.
