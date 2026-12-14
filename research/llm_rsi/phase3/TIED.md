# 38D · What information survives when a learner fits its own verifier?

**Public only.** [38C](REFIT_RESULT.md) exposed two problems.
An unregularized model trained on its own guesses can endorse
arbitrary pairings. Even if we score edits by refitting, eight
companies gave very poor edits. Here we separate a symmetry of the
observation model from errors made by a particular test. The proposed
fix shares the shape of the two scatters. This adds an assumption
and gives a sharper, smaller threshold. Finally we test whether
re-estimating a hyperparameter from one's own corrected examples
actually helps.

## Scope correction from independent review

The [38C theorem](REFIT.md) at N=d assumes centered Gaussian rows.
The Qwen statistic used there was explicitly an uncentered
second-moment surrogate. The reviewer is right that a common mean μ
contributes 2μμᵀ to the sum moment and **zero** to a swap contrast.
For instance, independently drawn Gaussian S and D with proportional
covariances can have a large common shift in the S rows. After a
contrast rotation the swapped rows still have zero mean. Conditional
on the retained rows, the scale cancellation still works at N≤d.
An uncentered Gaussian substitute can instead predict a positive mean.

The actual source ‖μ‖² is .000064979. Removing the rank-one term
and reusing 9136's 16,384 integration draws changes the expected
cost from 1.38040 to 1.38053 and leaves the aggregate win rate
.609924 unchanged. Neither version identifies the distribution of
Qwen swaps. 9136 checks numerical integration on a distribution
already used in development. 9137 and 9138 used fresh public panels.
The null-space proof stops strictly below N=d. Above it, the
observed retention still holds but needs a different explanation.
The determinant update loses precision as the ridge approaches
machine accuracy. We keep the smallest tested decision ridge .0001,
and add the reviewer's missing fixed-at-.5 comparison. In the SQL
decoder the absolute tie bonus is ≤.5 per permutation, so the
difference is ≤1, still below one noisy bit's log odds.

The review also confirmed the [signed correction](REPEAT.md).
The step-two inverse derivative makes Identity a different control
from Raw. Relative to Raw, 38B's clean 29.68% vs 21.09% gain was
8.59 points. The alignment operation changes nothing at the first
step. No independence or transferable subspace claim follows.

## 1 · Different shapes on either side of the square

Keep the two separately fitted scatters of 38C. S,D have N iid
rows each, independent of each other, with nonsingular centered
Gaussian covariances A and B. Exchange the first r rows after an
orthogonal contrast rotation, 0<r<min(N,d). Write c for the limiting
change in total log volume (log squared volume, as in 38C). For an
N-vector of positive numbers λ define

    J(λ) = E log[det(Qᵀ diag(λ) Q) det(Qᵀ diag(1/λ) Q)],

where Q is a uniform orthonormal N by r frame. By the squared-minor
argument in 38C this is nonnegative, and zero exactly at constant λ.
We get the following **mean** formula in all rectangular regimes.

* N<d. Draw an independent d by N standard normal matrix G. Use
  the generalized eigenvalues of GᵀBG against GᵀAG. Then E c = E_G J(λ).
  In fact, for any full-row-rank Y, the columns of YG conditionally
  have covariance YYᵀ, so E_G log det[(YG)(YG)ᵀ] is log det(YYᵀ)
  plus the same finite Gaussian constant. The four constants cancel.
  Condition on G instead and apply the square formula. For
  nonproportional A,B the compressions are almost surely
  nonproportional. Proportionality requires vanishing two-by-two
  minors of the vectorized pair. Some such polynomial is nonzero
  by taking two columns along unequal generalized directions.
* N≥d. Use the eigenvalues of B against A, padded with N−d ones.
  Then E c = J(λ). To see this, whiten A and diagonalize B. In
  the first scatter the unaltered N−r rows are now standard normal.
  Condition on the replacement r by d block U. Rotate columns so
  U=[V,0], with V square and invertible. Split retained columns
  into r and d−r. The lower block of the scatter is a full-rank
  Gaussian Gram. Its expected log determinant cancels against the
  corresponding original term. The Schur complement above it is
  VᵀV plus the Gram of the first r retained columns residualized
  on the last d−r. By conditional rotational invariance this extra
  term is WᵀW for a standard (N−d) by r matrix W. Only the eigenvalues
  of VᵀV matter in expectation over W, so replace it by VVᵀ=UUᵀ.
  For the changed rows this yields a determinant of the form
  det(Hᵀ diag(λ) H) for a standard N by r Gaussian H. For original rows
  it gives the same expression with all ones. Reversing the roles
  gives reciprocal eigenvalues. Use the same H in these expectations
  and orthogonalize its columns. The radial factors cancel.
  The volume bounds in 38C ensure integrability throughout.

Thus separate fitting has a positive mean against a specified
swap at **every** N in range when shapes differ. For proportional
but unequal shapes it needs N>d. Mean separation alone says nothing
about the best of many wrong swaps or a finite-ridge decision.

## 2 · A sharp alternative when the shapes agree

Assume N true pairs X,Y, with unit marginal covariance in row units,
cross correlation 0<ρ<1, and unknown common positive definite
feature shape Σ. That is, stack the two arrays into Z of size
m=2N by d. For a hypothesized pairing Π, the covariance between
row i and row j is R_ij Σ, with

    R = [I, ρΠ; ρΠᵀ, I].

Here Π is a permutation matrix acting on old rows. Require decisions
to be unchanged under Z→ZH for every invertible d by d H. All
information then reduces to the column space. Two matrices with
identical column space differ by such a transformation on their
full-rank locus, by choosing bases of the kernel and its complement.
For d≥m this leaves only one orbit with probability one. No invariant
test beats the largest prior mass. Unit-vector normalization or a
fixed positive ridge can break this symmetry.

For d<m write Z=[I;B]H on the chart of nonsingular top d rows H.
The Jacobian for B is |det H|^(m−d), one factor for each lower row.
The Gaussian density before integration is proportional to

    det(R)^(−d/2) det(Σ)^(−m/2)
       exp(−tr(Σ⁻¹ Hᵀ [I;B]ᵀ R⁻¹ [I;B] H)/2).

Put M=[I;B]ᵀ R⁻¹ [I;B] and substitute H=M^(−1/2) W Σ^(1/2).
The d rows and d columns contribute det(Σ)^(d/2) det(M)^(−d/2).
The remaining Jacobian supplies the missing m−d powers. Integrating
W leaves a common finite constant times

    det(R)^(−d/2) det(M)^(−m/2).

Any basis of the observed column space may replace [I;B] in ratios.
This proves finite-sample Bayes optimality among the specified
invariant decisions for any finite prior with zero-one loss.
With known ρ, each matched order Y has weight proportional to

    det(T−ρ C)^(−m/2),
    T=(XᵀX+YᵀY)/2,   C=(XᵀY+YᵀX)/2.

This follows by taking det R=(1−ρ²)^N and inverting its two blocks.
Different pairings give different laws. For a transposition of r
contrasts, a subspace containing a changed positive direction but
omitting its negative partner has unequal compression determinants
(complete with other eigenvectors). A neighborhood has positive
probability. Thus for two equally likely hypotheses the invariant
accuracy is strictly above chance iff **2N>d**, even where separate
refits are at chance for a prespecified swap.

If ρ itself is fitted, put z=atanh ρ and let h_i be the eigenvalues
of C against T. The negative log likelihood up to scale and additive
constants is Σ log(cosh z − h_i sinh z). The omitted ρ-dependent
factor in the known-ρ weights is (1−ρ²)^(Nd/2). Differentiate to get
Σ (ρ−h_i)/(1−ρ h_i) with respect to z. Each second derivative
(1−h_i²)(1−ρ²)/(1−ρ h_i)² is nonnegative since T±C are Gram matrices.
This justifies bisection. We use a ridge on T, making the plug-in
rule a heuristic. Fitting from a presented order also assumes it
is correct. These posterior scores are not calibrated by the theorem.

## 3 · How much of the signal survives?

Let H be a 2r by 2r corner of a uniform rank-d projector in m
coordinates. For the true and swapped hypotheses the affected
contrasts have variance ratios exp(±k) where k=2 atanh ρ. In truth's
whitened coordinates the observed column basis is a uniform frame.
The log likelihood ratio favoring truth is

    Z₀=(m/2) log det(I + H diag(exp(k s)−1))

where s has r plus ones and r minus ones. This uses the low-rank
determinant identity in 38C. Compute the corner using the first d
rows of a uniform m by 2r frame by transposing the ambient Haar
rotation. The equal-prior error is half the integral of the lesser
density, hence E[min(1,exp(−Z₀))]/2 under truth. By the exchange
symmetry it also equals the probability of a negative ratio with
half credit on ties.

For a small-signal check, extend s by zeros to length m and let
P be that full projector. Differentiating the log determinant twice
at zero gives first derivative tr(P diag s), of mean zero, then

    V = tr(P diag(s²)) − tr(P diag(s) P diag(s)).

Using [38C's projector moments](REFIT.md) and Σs_i=0 gives
E V=2r d(m−d)/[(m−1)(m+2)]. The Taylor expansion is uniform near
zero by compactness. Odd terms vanish in expectation by symmetry.
The invariant KL is therefore m k² E V/4 + O(k⁴). With known Σ
the full log density ratio has mean rd(exp k+exp(−k)−2)/2 by
taking expectations of the affected standardized squares. Hence the
retained fraction as ρ→0 is m(m−d)/[(m−1)(m+2)] at d<m and zero
otherwise.

For 29 hypotheses use the same projector construction on all 32
rows of one company. With X=W, Y=ρW+√(1−ρ²)U at truth, the pooled
scatter is (1−ρ²)(WᵀW+UᵀU)/2. Its inverse inner products on the
chosen rows are thus a transformed projector corner. For a swap
stack the two sum and two difference contrasts into V as in 38C.
The new pooled scatter is M+VᵀJV, J=ρ diag(1,1,−1,−1).
Multiplication verifies its inverse is
M⁻¹−M⁻¹Vᵀ(J⁻¹+VM⁻¹Vᵀ)⁻¹VM⁻¹. Apply this once to move to the
presented permutation, then score all 29 options by four-dimensional
determinants. [Tests](../../../tests/test_rsi_phase3_tied.py)
compare every posterior entry against full Gram determinants.

## Public lock

* 9139. Source folds 0–3 give centered A,B and a privileged diagnostic
  ρ=tr(A−B)/tr(A+B)≈.16503. In a 16-dimensional block compare
  the mean formula to direct independent Gaussian QR at N=9,16,32.
  Require positive predicted means and differences below four
  combined Monte Carlo standard errors. For 128 dimensions, r=2,
  b=5,6,8,16 companies of eight pairs times two views, check the
  binary risk identity within .02 and local information fraction
  within .01. Compare 29-choice posterior confidence and accuracy
  within four paired standard errors. Predict Gaussian confidence
  (.51,.60) at five and (.85,.91) at eight. These are numerical
  checks, not new evidence for transfer.
* 9140. Check **only** verifier calibration. Construct 256 clean
  Qwen panels with eight companies each on public 5–6. Privileged
  organizer supplies correct paired background and presents the first
  company after a uniform choice from identity and 28 swaps.
  The candidate checker sees the features in presented order alone.
  Predict Trace confidence minus accuracy >.035. Expect High (.96)
  beats both Trace and Fit (constrained estimate ≤.99) by >.06 in
  accuracy. Ridge .0001. These tasks never supply lessons or models.
* 9141. Separate actual SQL practice, 24 new panels for each b=8,16
  and both channels. No true background, start with the 38C guess.
  Six rounds, each company takes its best strictly favored swap,
  with ties favoring the incumbent, all in parallel. Fit updates
  correlation before every round. Frozen uses its first estimate
  throughout. Also run High, privileged Trace, Regular (.96 with
  .25 ridge), and separate scatters with .5 ridge under both
  fixed and refitted tests. Count 28 candidates per company per
  round. Predict final Fit and Frozen link accuracy within .01
  and Regular >Fit by .025 in all four cells.
* 9142. Fresh fold-7 companies as in 38C. For every arm the same
  new readout uses only inverse difference scatter with ridge .10,
  chosen in development because subtracting two precision estimates
  at b=8 was unstable. Predict Regular beats the old fixed test
  on pass@1 in each cell. Record @4, @16, highest rung and gaps.
  This screens one potential feedback mechanism. It cannot certify
  recursion. Algebra work differs across rules and the starting
  order costs less. Source 9111 informed all choices and forecasts.

Run `research.llm_rsi.phase3.tied_trial` in the 38A environment.
