# 14A · apply the learning algorithm to itself

Public 7001, one pass. Can a learned way to convert noisy evidence
into a change improve the next change, after erasing its output?

## One update, three uses

Each school provides features X for actions and an integer cost for
each action on each paired attempt. Count a miss as 53 and a solved
task by assignments up to 52. For each action compute five means.
Use success, negative cost, signed pairwise rank including ties as
zero, a win tied or alone at minimum cost, and success divided by
the number of winners on that attempt (at least one in denominator).
Standardize each feature and response across actions in each school
with population SD plus 1e-6. Divide both matrices by the square
root of the number of actions before stacking.

Form ten unit vectors from columns of X'Y and
(X'X + 0.6 I)^(-1) X'Y. Stack as rows of M. Let u normalize each
row to length one, taking lengths at most 1e-10 to zero. The code
of a teacher is a ten-vector t. Its update is

    U(t, w, M) = u(w + 0.55 u(t M)).

1. Teach a student from zero. X has 32 columns for each possible
   first type in a typed embedding problem. The student uses the
   resulting weighted sum of standardized features on another graph.
2. Teach a teacher. X has ten columns, the parameters of each
   candidate teacher. Y comes from running the students they taught
   on other schools. Update a nonzero starting teacher w.
3. Self applies its own current update with t=w at step 2.
   Static always uses the original t=e1, raw correlation with wins,
   to update the evolving w. Before the first divergence both
   consume identical evidence. Check this directly. A second saved
   trajectory holds t=e6 (ridge on wins). Flat always measures
   variants of e1 and pools its records for a single fixed update
   from e1. Rotated uses Self with action labels shifted by one row.

X and Y refer to the standardized matrices in the formulas. With
zero evidence the update holds a unit incumbent. No choice of a
winning teacher from a fixed list is required. A new update can
produce a vector outside the offered set.

## Explanations for failed searches

Keep the [13B typed host](ASSAY.md). Pick a root, then fewest
remaining choices, higher residual degree and the shared first
connected order. When a branch fails, return a box of values on
the assigned types with no completion on the remaining types.
This statement concerns edges incident to at least one remaining
type. It requires no hypothesis on other edges among assigned types.

* For an empty type j, all its values are excluded by earlier
  assignments. Drop redundant restrictions newest first. Partition
  the excluded values among the surviving neighbors by first
  exclusion. If neighbor i excludes set B, it may vary over every
  value outside the union of the inverse rows of B. Every tuple in
  the product still excludes all of B. The original i is included.
* At a split i, a failed child box excludes its entire i-coordinate
  for every earlier assignment in its other coordinates. Skip these
  i-values. If it excludes all, return that reason directly. Otherwise
  intersect the projections of all such boxes on earlier types.
  Cover the remaining i-values by earlier assignments as above and
  intersect again. This accounts for every value. No reason from a
  truncated search is used to skip a branch.
* By induction every skipped child is impossible at the actual
  earlier assignment. The first feasible witness in this order is
  unchanged by the skips with sufficient budget. The host checker
  still checks each witness independently. This is fixed in all arms.

Each schema supplies one H and one P example (d,q)=(2,6),(3,7).
Spend 56 assignments each from the same degree-based starting plan.
Use per-type counts of immediate conflicts, participation in covers,
covered failures, visits, empty domains, entire-domain jumps, returned
restrictions and values ruled out by those restrictions. Combine with
16 structural features from row equality, neighbor and triangle counts.
No proposal receives task labels or block numbers.

## Six revisions and the reset

A frozen Qwen batch proposes six directions (three signed terms
each). Probe both signs with u(w ± 0.85 direction). For each of two
fresh development panels, fit each variant's blank student on eight
schemas, then measure on twelve different schemas. Use the two
resulting slates in the common update. Six rounds. Development size
parameter 21 and q=6,10,14, d=4. Full uses four random orderings
on each host. One uses only the first. Cache all first-type outcomes
once, including for static controls. Same logical actions, search
limits and model draws. Report wall time. Arithmetic for statistics
and upper assignment limits do not imply equal FLOPs or equal runtime.

Freeze trajectories. Six fresh cohorts have new Qwen perturbations
and two new development panels each. In **Double** only, use each
saved teacher as t to update the *same blank* w=e1 from the same
record of fresh trials. Erase t. In **Direct** keep t unchanged.
Now use each resulting teacher on eight further schools to fit a
fresh student from zero. Freeze those students. Apply them to sixteen
new size-23 schemas per cohort. No teacher, lesson or ranking menu
enters the target. Compute all first-type costs after freezing choices
for the six rungs and sixteen starts of 13B. Share no data between
practice, selection and transfer. This is an exploratory public split.
No private graphs or grading.

Also use t=e1,e6,e7 directly in each reset. Simple selects the first
type with no two-sided singleton edge (or the first type if none).
Extra gives Simple two additional assignments on *every* transfer
start, rounding the saved 112/96 up in its favor. The diagnostic
optimum uses one root per schema with hindsight. Primary comparisons
are within the same history and deployment budgets, with no claim
about arbitrary amortization.

Forecast first divergence from Static on revision 2 in both regimes
and positive pass@1 differences against Static on both Full resets.
Advancement requires the same-input intervention, three increasing
pass@1 transitions, retained initial pass@16, zero invalid acceptances,
two points on both pass@1 and pass@4 and a strict D* win over every
listed control in all four settings. Use [the same pass estimates
and D*](DESIGN.md). No automatic promotion.
