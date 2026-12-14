# 38C · A fitted model can certify arbitrary matches

Public mechanism test on the [two-release SQL task](CARRY.md).
The [previous reset](REPEAT_RESULT.md) transmitted useful directions,
but ordinary fits matched them. Here every new learner uses only
its own examples. All operations commute with orthogonal changes
of feature coordinates. Ask what a learner can trust when it uses
its own fitted rule to change those examples.

## The hidden choice

A practice company supplies eight linked pairs of old names and two
permuted lists of new names. Three SQL replies per table identify
its new partner in the clean channel. In the noisy channel take
the maximum bit-likelihood assignment with feature evidence only
to break ties. Even perfect SQL answers leave **8!** ways to assign
the eight new pairs to the old ones. They all induce the same SQL
answers. Guess this permutation by maximizing the sum of the two
name similarities. Each company makes an independent guess.

Stack the new feature rows in X, their guessed old partners in Y.
There are two rows per pair, one per view, N=16b rows for b companies.
Rows are 128-dimensional unit vectors from Qwen. Use

    S=(X+Y)/√2, D=(X−Y)/√2,
    A=SᵀS+λI, B=DᵀD+λI, P=B⁻¹−A⁻¹.

This is a fitted similarity metric in the scoring sense. It need
not be positive semidefinite. The learner scores x,y by xᵀ P y.
One derivation fits separate centered Gaussian precisions to the
sums and differences. For each scatter A, minimize tr(W A)−log det W
over positive W. Setting J=A^(1/2) W A^(1/2), this is
Σ (j_i−log j_i)+log det A, minimized at all eigenvalues j_i=1.
Scale factors common to both terms have been absorbed into W.
With W fixed, only the two cross terms depend on the proposed
matching. Their sum is −tr(X P Yᵀ). After refitting both precisions
the cost, up to a constant, is L=log det A+log det B.

## Two tests of a change

For proposed order Y' write m=tr(X P (Y−Y')ᵀ) and c=L'−L.
Negative means accept. For M running over A and B let z range
over the eigenvalues of M^(−1/2) M' M^(−1/2). Direct expansion gives

    m = Σ (z−1),    c = Σ log z,    m−c = Σ (z−1−log z) ≥ 0.

Equality needs both scatters unchanged. The old model can veto a
genuine decrease in the refitted cost. For swaps, rotate the two
rows of each view to their normalized mean and contrast. Exchanging
old labels swaps only the contrasts of S and D. Stack the two S
contrasts over the two D contrasts in U. With J=diag(−1,−1,1,1)
the changes are UᵀJU and its negative. Thus the A contribution to c
is log det(I + U A⁻¹ Uᵀ J), a four by four determinant. Eliminate
the off-diagonal blocks of [I, U; −A⁻¹UᵀJ, I] in either order to
obtain this identity. The trace gives the corresponding part of m.
[Kernel](refit.py) and [independent full refits](../../../tests/test_rsi_phase3_refit.py)
test these identities. This is exact for one change holding the rest
fixed. Simultaneous edits need not lower joint L. Even lower joint L
need not improve generalization.

## When the old test locks in any proposed order

As λ tends to zero, λB⁻¹ tends to the projector onto ker D by
diagonalization. Similarly λA⁻¹ tends to the projector onto ker S.
Since D kills the first projector and S the second,

    λ X P Yᵀ → (S Πker D Sᵀ + D Πker S Dᵀ)/2.

This is a Gram matrix. Sum its two view contributions by concatenating
the projected features for each pair. Denote these vectors z_i.
For any rival σ the limiting scaled margin is
Σ ‖z_i−z_{σ(i)}‖²/2 by expanding the squares. Distinct z within each
company suffice for strict preference for the incumbent at all
sufficiently small positive ridges. There are finitely many rivals.
With a joint density on all entries of X,Y and N<d, conditional on D
each S contrast almost surely has nonzero projection. This holds
simultaneously for every proposed order by a finite union. Real
unit embeddings with repeated aliases need not meet that assumption.
At finite ridge we also check a sufficient certificate on each
company's fitted table M, namely 2 M_ij < M_ii+M_jj for all i≠j.
Summing proves strict optimality. An independent assignment call
measures incumbent retention even when the certificate is inconclusive.

At N=d the guarantee can fail. For three unit pairs in three
dimensions, take X=s+t, Y=s−t with rows

    s₁,₂=(2,0,±1)/√14,  t₁,₂=(∓1,2,2)/√14,
    s₃=(0,1,0)/√2,      t₃=(0,0,1)/√2.

Both scatters are invertible. At zero ridge the 1,2 swap has
m=(4/7+1/2−4)/2=−41/28. Continuity keeps the sign for small positive
ridge. This is a counterexample for the general one-view criterion,
not a prediction of the number of locks in the SQL experiment.

## Exactly how much information does refitting recover?

Assume a **true** pairing with independent S and D, each with iid
zero-mean Gaussian rows of covariances A₀ and B₀. Test a fixed
transposition with r contrasts (two for the SQL experiment), without
choosing it by its score. Take the limit λ↓0. For a rectangular
N by d sample Z, log det(ZᵀZ+λI) equals
(d−N)₊ log λ plus the log product of its nonzero squared singular
values plus o(1), almost surely. The divergent terms cancel. All
following expectations are of the limiting swap cost. They are
finite. For example the determinant of a square Gaussian minor
factors by orthogonalization into successive squared residual lengths.
Conditional on earlier rows each has a density bounded near zero
in at least one remaining direction and Gaussian tails, so its log
has finite absolute mean. A fixed full-size minor bounds the volume
below, and the product of row or column lengths bounds it above.

### Matching shapes

Let A₀=(1+ρ)Σ, B₀=(1−ρ)Σ for positive definite Σ and |ρ|<1.
An orthogonal rotation of rows isolates the contrasts without changing
their independent Gaussian laws. If N≤d the product of nonzero
squared singular values is det(ZZᵀ). Rescaling a row multiplies this
by the squared scale. The scale factors cancel **pathwise** between
the two determinants even after exchanging contrasts. The limiting
cost therefore has exactly the law at ρ=0. Exchanging the r contrasts
preserves this null law and reverses c. For 0<r<min(N,d) ties have
probability zero. Clearing determinants gives a polynomial equality
and the polynomial is nontrivial, e.g. swap the first basis row of
one orthonormal frame with a row of the other lying arbitrarily close
to a retained row of the first. Thus the decision is at chance.
This applies to one prespecified comparison. It does not establish
independence of an entire menu or of a chosen winner.

For N>d the column shape cancels by right multiplication. Let
Z be an N by d standard normal matrix, R its r contrast rows and
h_i the eigenvalues of H=R(ZᵀZ)⁻¹Rᵀ. Replacing those rows by
independent standard rows times √t has the same **marginal**
log-volume expectation as scaling them by √t. The determinant
ratio for scaling is det(I+(t−1)H). The two directions have
t=(1+ρ)/(1−ρ) and 1/t. Linearity of expectation gives

    E c = E Σ log(1+g h_i(1−h_i)),  g=4ρ²/(1−ρ²).

H is a corner of a uniform random rank-d projector. For a uniform
unit vector the fourth moment of one coordinate equals three times
the mixed square moment of different coordinates by rotating two
axes through 45 degrees. Squaring the unit norm gives mixed moment
1/[N(N+2)]. Hence a projector diagonal has second moment
d(d+2)/[N(N+2)] and mean d/N. Idempotence implies that each off-diagonal
entry has second moment d(N−d)/[N(N−1)(N+2)]. Summing the r(N−r)
squared entries outside that corner in those rows gives

    q = E tr(H−H²) = r(N−r)d(N−d)/[N(N−1)(N+2)].
    4 log(1+g/4) q ≤ E c ≤ g q.

Use the chord and tangent of log(1+g x) on [0,1/4]. This gives
a strictly positive **mean** for ρ≠0. No corresponding sign error
bound is asserted.

### Different shapes at N=d

Whiten A₀ and diagonalize B₀ in that basis, obtaining I and Λ.
For N=d the transformation multiplies all volumes by the same
factor. Write Q and W for independent orthonormal bases of the
r-dimensional null spaces of the retained standard rows in the
two samples, and U,V for independent r by d standard contrasts.
Factor each determinant into the retained volume and the volume
of the contrasts projected onto that null space. Pull the full
second sample's column scales out before taking its ratio. Thus

    c = 2 log |det(V Λ^(1/2) Q) det(U Λ^(−1/2) W)
               / [det(U Q) det(V W)]|.

Conditionally each projected Gaussian determinant has expected log
equal to a shared constant plus half the log determinant of its row
covariance. Since W and Q have identically distributed subspaces,

    E c = E [log det(Qᵀ Λ Q) + log det(Qᵀ Λ⁻¹ Q)] ≥ 0.

Expand each determinant over r-row subsets. The squared minors of Q
are weights summing to one. The weighted mean of the corresponding
products of λ_i times the weighted mean of their reciprocals is at
least one by Cauchy–Schwarz. Almost surely all weights are positive.
Equality needs equal products for all subsets, hence Λ scalar.
Directional reliability can preserve information at the square
boundary. This claim concerns the mean. [Reduced simulator](refit_law.py)
retains dependence between the four determinants to predict signs.

## Locked public forecast

* 9136. Estimate A₀ and B₀ by the exact uncentered second moments of
  all distinct ordered alias pairs on source roles 0–3. For the
  cross moment subtract the sum of self outer products from each
  role sum's outer product and divide by its count of ordered pairs.
  This is a diagnostic fit for synthetic Gaussian draws only.
  Test matched shapes (Λ=.12 I) and estimated different shapes in
  d=N=128, r=2. Predict 16,384 reduced draws yield .50±.02 and
  (.58,.65) swap win rates. Check the means and rates against 1,024
  direct full draws per model to four combined estimated standard
  errors. Use the compression estimate for the reduced mean.
* 9137. Public folds 5–6, 24 panels per b=4,7,8,9,12,16,24,
  shared across clean and .04 noisy replies. λ=.0001. Score all
  28 swaps per company. In evaluator-only clean checks, expect >99%
  retention of uniform random orders at b=4,7 under the old rule.
  Starting at truth expect refit to favor truth in (.63,.95) at
  b=8 and >.985 at 16. The empirical statistic counts ties as stays.
  Alias reuse, non-Gaussianity, the finite ridge and directional
  covariance differences all limit the analogy to the Gaussian law.
* In each channel expect old-model whole-order retention >.97
  at 7,8,16 from the initial feature guess. Apply the single best
  strictly cost-lowering swap per company in parallel, or keep the
  order. Predict refit changes fraction of correct latent links
  across both views by <−.06 at 8, >+.035 at 16 vs initial. This
  is a mechanism forecast about erroneous matches. A correctly
  decoded SQL word alone reveals neither of its two latent orders.
  As a fixed stability control use the same refit with λ=.5 to
  choose swaps. Predict it beats the tiny ridge by >.05 at 8.
* 9138. At 8 and 16, fit each final order's P at common ridge .01 N/d
  for deployment. Give each panel eight new public fold-7 companies
  per [38A](CARRY.md) rung, same 16 trials, scale normalization and
  gap. Predict refit's pass@1 exceeds fixed at 16 in both channels.
  No benefit required at 8. These are static controls with different
  linear algebra costs. No recursive or sealed claim.

Development on public 9111 with source roles showed that fixed
probabilistic matching and inverse scatters can approach a privileged
fit. Hard assignments often failed to correct even a single swap.
The sign reversal and Gaussian ranges above are informed by these
observations. Run `research.llm_rsi.phase3.refit_trial` with the
38A environment. Store all candidate orders, compressed bit replies,
swap summaries, model checks and packed public deployment outcomes.
