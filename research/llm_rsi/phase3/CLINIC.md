# 24B · Reset the lab before learning the tests

Public development 8001. [Counts](clinic-8001.json) ·
[generator and checker](clinic.py) · [fitting](clinic_step.py) ·
[screen](clinic_screen.py). **No loop modification in this screen.**
A fixed update applied six times already passed the last rung. This
rules out a strict depth win over the best control on this ladder.

## Diagnostic networks

Each site offers m alternative instruments. Choose one at each of k
sites, subject to an explicit matrix of pairwise compatibility.
This is a k-partite version of the [clique witness](DIAGNOSIS.md).
The chosen sites must support every edge of the complete diagnostic
network. The checker tests all k(k−1)/2 links, accepting **any**
feasible placement. It never uses the generator's preferred answer.
We measure synthesis of the diagnostic set itself. No earlier
questions, old language, or scores are needed to inspect the witness.

Each new lab has an independent unit preference vector u in 24
dimensions. For each site draw fresh independent standard normal
descriptors x for each option. The highest dot product with u
selects one option per site. Guarantee all their mutual edges,
otherwise sample independent Bernoulli(p) links between sites.
Draw normals, comparisons and edges on the implemented finite
NumPy grid. The hidden preference is a generator convenience.
No solving procedure gets it except the labelled reference.

For each of 96 labs, show the procedure three boards with 12
sites, 16 options and p=.5, **without solutions**. Its only output
is a newly fitted vector w. Each fresh client has 14 sites and
6, 9, 14, 22, 32 or 48 options, one board per lab and width.
Take p=.82 m^(−2/13) so a null graph without a planting has
expected clique count m^14 p^91 = .82^91 under ideal independent
sampling. This follows by summing over the m^14 placements.
It does not count alternatives that overlap the planted clique.
An earlier scratch check with fixed width and increasing k made
even a degree heuristic improve on larger tasks. Width here is a
cost parameter. Empirical solve rates can still be nonmonotone.

Start w at zero. One update puts softmax weights q on the options
from b times their current dot products. For each option, add the
q-mass of its compatible neighbors. Subtract the site mean and
divide by the board standard deviation of the centered sums.
Call the result z. Teach with target softmax(a z + l x·w). The new
w is the unit vector along the mean across sites of the sum across
options of x times (target − s q − (1−s)/m), plus t w **before**
normalization. Zero stays zero. Apply the following fixed recipes.

* Once uses (b,a,l,s,t) = (0,1,0,0,0).
* Soft uses (.75,1,0,0,0) six times. Residual uses
  (1.5,2,2,1,.5) six times. These settings came from development.
* Cooling uses b = .1,.75,1.5,2.5,4,6 with a=b+1, l=b, s=1 if
  b>1 else 0, t=1.

Every client attempt adds independent Gaussian noise of standard
deviation .15 to its dot products. Pick the site with the largest
gap between its best two still available options, prioritizing
singletons. Take its highest-ranked option that leaves at least
one choice at each remaining site. Intersect with its neighbors
and repeat. No backtracking. Graph only picks a most constrained
site and maximizes the product of remaining domain sizes.
Use the same 16 start keys for each comparison. Any disagreement
between internal feasibility and the independent edge check aborts.

## Results

| Fixed method | Hits of 9,216 | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|
| Graph only | 1,089 | 11.82% | 29.65% | 46.70% | 0 |
| Once | 1,416 | 15.36% | 24.50% | 32.47% | 0 |
| Soft | 5,148 | 55.86% | 69.19% | 76.56% | 22 |
| Cooling | 6,862 | 74.46% | 81.13% | 84.20% | 48 |
| Residual | 7,356 | 79.82% | 86.13% | 88.37% | 48 |
| Residual from another lab | 208 | 2.26% | 4.35% | 6.60% | 0 |
| Preferred direction supplied | 9,213 | 99.97% | 100% | 100% | 48 |

For h hits in a board's 16 attempts, average
1 − C(16−h,j)/C(16,j) over boards at j=1,4,16. D* is the
largest width averaging at least 50% at j=1. All 64,512
attempts agreed with the checker. The supplied direction would
be perfect without the noise, since each remaining preferred
option is compatible with every earlier preferred choice.
Rotating trained directions by one lab removes the advantage.
The unweighted graph baseline is a cheap heuristic, not an upper
bound on graph search. No claim of lifetime compute equality.
The screen took 12.9 s. To reproduce on a clean copy without
the output, run `python -m research.llm_rsi.phase3.clinic_screen`.
The four tests in [test_rsi_phase3_clinic.py](../../../tests/test_rsi_phase3_clinic.py)
also recalculate every aggregate rate from stored counts.

Next reduce public calibration data and use new laboratories.
Require gains **after** fitting on those labs with a rewritten
rule. Hold the incumbent fixed while replacing only the procedure
that assesses an alternative next update. Retain the fixed
Residual comparison even though it set a high bar. No sealed access.
