# 19A · bootstrap a transferable learning problem

**Public mechanism check.** The binary choice in [18D](BLOCKER_RESULT.md)
nearly saturates after four small solutions. Here every new school
has a different, continuous relation between two types of problems.
First measure how much improving a solver helps it collect the next
batch of evidence **under a fixed learning algorithm**. A frozen
rule can bootstrap. This is a control for testing revisions to the
algorithm itself.

## Two profile systems

Each job has to be covered once by a selected worker. Use the same
[exact checker and search](CREW_SCREEN.md) with uniform distractors
(f=0), no specialties or exchange. In addition to the incidence
matrix X with mb rows and br columns each worker has a d-dimensional
profile. These synthetic attributes deliberately correlate with the
constructed assignment. They do not change which covers count. The
profile relation is what has to be learned.

Let y be the binary indicator of the construction. Shuffle job and
worker IDs as before. Let P project orthogonally onto null(Xᵀ).
Given a new market vector t with independent normal coordinates of
variance s²/d, generate independent standard normal entries E and
show only

    Z = P(E + y tᵀ).

In the second problem of a pair, independently generate X, y and
E, and replace t by Ut. The unknown orthogonal U is fixed within
the school. Draw it by orthonormalizing independent standard normal
columns and fixing positive diagonal in QR. The distribution of
the columns is invariant under orthogonal change of coordinates.
Fresh schools redraw U. A target is always a new market with its
own small source problem and a separate larger destination problem.
Profile generation is controlled side information, not evidence of
transfer to real staffing.

## Exact information available in this model

Condition on X before profiles. Each complete assignment of indices
has the same construction probability. Given those indices the
ordered partition of jobs is uniform, all other workers are iid
uniform r-subsets, and the constructed indices are a uniform subset.
The argument counts duplicate rows by index. Every cover z satisfies
Xᵀz = 1 and zᵀz = b. The component (I−P)z is identical for every
cover, the shortest real solution v to Xᵀv = 1. In fact any other
solution differs from v by a vector in the orthogonal null space.
Thus zᵀPz = b−||v||² = ρ. The projection stops the row sum from
giving away t since X1 = r1. Code uses floating linear algebra
with a rank cutoff. The claims concern the mathematical projection.

Write a = Zᵀz. In an orthonormal basis of range(P), Gaussian noise
still has identity covariance. The likelihood relative to t=0 for
proposing z as the construction is

    exp(aᵀt − ρ ||t||²/2).

Indeed expand the squared distance from Pz tᵀ, using PZ = Z.
Given the true construction, a is ρt plus independent centered
normal noise with covariance ρI, where independence refers to
t conditional on X,y. Completing the square with the prior gives
source posterior mean a/(d/s²+ρ). When ρ is zero, a is zero
and there is no information in this statistic.

With constructed source and destination summaries a and c and
D=d/s²+ρ_source+ρ_destination, the exponent including the prior is

    −D ||t−(a+Uᵀc)/D||²/2 + ||a+Uᵀc||²/(2D).

Integrating t leaves log likelihood cᵀUa/D plus terms independent
of U. For independent, unselected pairs the objective is therefore
tr(UᵀM) with M the sum of c aᵀ/D. If M=L diag(σ) Rᵀ, this trace
is Σ σᵢ lᵢᵀ U rᵢ ≤ Σ σᵢ. A maximizing orthogonal map must send rᵢ
to lᵢ on every positive singular direction. The reverse implication
also holds. Take either sign for all remaining directions in a
pair of orthogonal completions and average. The resulting partial
isometry L₊R₊ᵀ abstains off the identified input space. Its mean
squared error under a centered isotropic **fresh** unit-variance
input on the unused subspace is exactly one per dimension.
Averaging over the two possible opposite true completions forces
any guess B there to have worst-case squared error at least
dim + ||B||²_F by cancellation of the cross term. Returning zero
minimizes this worst case. This concerns squared prediction error
over maximizers. It gives no claim about search probabilities.

Construction labels are privileged. An observed solution could be
a different cover. Even correct labels taken only on successful
runs are selected by the current policy. The fitted M is then a
heuristic. A timeout has no ground-truth worker label. Without
any labeled pair even the single-school, unpaired matrix marginal
in one profile system cannot identify U, by rotational symmetry.
This does not exclude using unlabeled **paired** inputs.

## One public comparison before policy learning

Key 7501. Use 24 independent schools at d=12, s=2. Six blocks of
six fresh pairs per school. All sources (12,4,6), destinations
(12,4,10). Look at one four-sweep search of 2b selections per
source, always with no field. Store zero if it fails. Same cap
and one start for each training destination. Static always uses
zero field. First freezes the collector after the initial six.
Self uses the current partial map after each block. All three
refit the map after every block from all solved pairs. Its
destination field is Z times the partial map times the source
posterior mean. Charge no fictitious computations to misses.

* Norm collects with the same standardized squared-profile score
  (||Zᵢ||²−d)/sqrt(d/2) on every worker every round. Still refit.
  Hybrid uses Norm until the first block of data then switches
  to the current partial map. Trace uses Self but on a destination
  miss gives one quarter weight to b times the mean profile of
  all selected workers including repeated choices. Success uses
  unit weight. No claim that this is a true witness.
* Constructed uses both actual constructions on all training
  pairs in the fit. At deployment it must infer the source in
  the usual way. Further controls use the exact U, rotate the
  trained Self maps among schools, use the squared norm alone,
  or give the zero-field solver 3b selections throughout testing.
  Include collecting with a constant zero field on easier m=7
  destinations as a separate curriculum comparison. It changes
  the data, so always report it separately.

Commit all fitted maps before testing on six fresh pairs per
school at b=28, r=5, m=10,12,…,20. Pair starts across rules.
Measure pass@1/4/16, largest m at 50% pass@1, checker gap,
selections, active rows and forks. Compare final against initial
and all six Self steps. Forecast at least three increasing steps
and ten percentage points at pass@1 over Static, two points over
First, all without a decreased pass@16 vs initial. A weaker
showing against Norm, Trace or easier public work would identify
a stronger fixed learning algorithm. No LLM or claim of loop
self-modification at this stage.

Tuning only, excluded from comparisons. Key 750090 varied b,r,m
with privileged and blank directions. Keys 750100–7 explored
training multiplicity and dimension. The latter sketch allowed
a missing source to index the last row and completed orthogonal
maps arbitrarily at low rank. The committed experiment rejects
non-solutions and abstains on the null space. No results from
that sketch count as measurements.
