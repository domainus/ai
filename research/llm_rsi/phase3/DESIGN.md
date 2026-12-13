# Phase III · can a system improve how it chooses its next solver?

## Cycle 0 · public pilot · fixed before the first model-driven run

Each task asks for a proper 3-coloring of an undirected graph. A candidate
is an assignment, so an independent checker needs one vertex and edge scan.
Our search must choose among interacting repairs without seeing a planting.
Graph size, density and community structure can scale independently. This
tests bounded algorithm design. It makes no hardness claim for the sampled
distribution.

Start with steepest conflict reduction and seeded random ties. At each
step score every alternative color of every conflicting vertex. Keep the
best witness over exactly 6n state scans, even after finding a solution.
A frozen Qwen3-4B-Instruct-2507 (MLX 4-bit, M5 Max) writes bounded programs
in two languages. Generated strings can neither execute system code nor
request extra evaluations.

* **Solver S** adds six signed feature × condition terms to eight times
  immediate conflict reduction. Features include tabu history, reversal,
  move counts and accumulated edge conflicts. Later programs can reuse
  earlier terms. The move interpreter, random source and budget are fixed.
* **Test policy V** ranks public graphs with three signed feature terms.
  It can prioritize frontier cases, disagreement, size, density and
  lingering errors. Its selected half of the scout suite governs the next
  diagnostic prompt and, in the adaptive arm, the next solver promotion.
  Judge a proposed V by how often its pairwise ordering of the seven
  solvers agrees with a separate public jury. Keep the incumbent on ties.
  A newly written V cannot select its own generation's winner.

The loop can improve its test policy even if the solver stays unchanged.
Record which tests it selects, every proposal, the predictions and actual
jury margins. The exact coloring checker is immutable. The noisy
verification problem is deciding whether an upgrade generalizes.

## Public comparison

Use seed 5101, five updates, six paired model draws per update. Draw six
scout and six jury graphs at each of 12, 20, 32, 48, 72 and 96 vertices.
Use three paired restarts per graph. Reuse these public suites across
updates. Rank solvers by number of valid witnesses then fewer total
conflicts, with strict improvement required. The initial test selector
takes a balanced half. Later recursive draws replace one through six
randomly chosen slots of the incumbent, one offspring at each edit size.
Start with full proposals. Evaluate the incumbent and all six candidates
on both public suites in every arm. Evaluate all V proposals even where
their output has no effect.

1. **Strong** uses the full jury to promote S and evolves V for feedback.
   This is a stronger public signal, with no guarantee of optimality.
2. **Flat G0** draws complete programs from the same starting prompt
   throughout. It keeps the best by full jury over all draws so far.
   No winning program or trial result enters a later proposal.
3. **Static** uses a fixed balanced scout half and the same recursive
   solver edits. Its improvement procedure never changes.
4. **Adaptive** evolves both rules. The incumbent V chooses the scout
   half used to promote S. The jury only teaches V.

Equalize logical model sequence lengths, batch size, samples, graph
data, restarts, state scans and interpreter slots. Fresh KV cache within
each call, no prefix sharing between rows, calls or arms. Count all
logical tokens and record elapsed time. This matches work units, not
wall time or instruction counts. No training speedup enters this budget.

After freezing all histories, score each snapshot on a public transfer
monitor of 12 fresh, denser, two-community graphs per size with 16
independent restarts. No monitor result enters these histories.
Report mean 1 − C(16−hits,k)/C(16,k) for k = 1, 4, 16 and the largest
size averaging at least 50% for each k (zero if none). D* uses k = 1.
Measure internal success minus checker success and the selected-test
improvement minus the realized jury and monitor improvements. Count
previously solved graphs lost. Report saturation and reversals.

**Advance only if** both strong and adaptive improve pooled pass@1 on
at least three of five transitions, finish at least two percentage
points above both controls on each of pass@1 and pass@4, strictly beat
both on D*, retain at least their initial pass@16 and show zero invalid
acceptances. Require an actual change in adaptive test selection.
A miss closes this pilot as exploratory. Any redesign needs a new
public comparison. No significance claim from one seed.

## Sealed boundary

Cycle 0 contains only public generators. No private graphs, secret
seed or sealed-oracle queries exist here. Before any confirmation,
require a fresh public replication of a passing design and independent
adversarial review. Lock the generator, rung sizes, mixture and scoring
code in a separate evaluator. Reserve unseen sizes and graph structures
(e.g. graph modules linked by independently permuted color constraints).
Commit to a fresh hidden key outside the producer. Freeze all systems
and baselines before issuing any instance. Run the bounded interpreter
without feedback inside the evaluator. Append every construction and
grading access to a journal. Release aggregates only after all arms
finish, then retire the ladder. No policy, model or tuning process may
read the test fixtures, checker outputs or interim scores.

Pre-register a paired multi-seed family of at most five primary
endpoints covering trajectory, retries and D* against both controls
with Holm correction. Preserve all validity, retention and cost vetoes.
Tier 1 cannot establish sealed transfer or qualify a mechanism as VERIFIED.
