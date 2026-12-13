# 34C · Can the new optimizer improve another optimizer?

Tier 1. The [counterexample](WORKLOAD.md) motivates two resets.
First clear all solver state. Then also replace the search program
under training with a separately initialized one, parameterized by
different Qwen code. Give every editor the same recipient. A useful
learned test planner can fail this second check. Even a win would
describe a bounded optimizer family.

## Public materials known at design time

Keep 34B's binary SQL service. Each stream has two fixture choices
with opposite NULL policy. One paid test resolves it. An untested
stream uses one fair fallback per attempt. We can therefore evaluate
queries in bulk as bit masks. With calibrated set S, the exact chance
that an all-stream report e fires is 2^(−|e minus S|). One report
uses its own set of streams and a single shared fixture per stream.
Conditional on a campaign, check claimed certificates (e subset S),
and compare mean predicted and realized success. Verify representative
mask decisions against actual SQLite execution. The compact simulator
makes no claim about the cost of arbitrary database queries.

[Qwen3-4B-Instruct-2507](breed-menu-9021.json) wrote two independent
draw panels from the same prompt before fitting. Sixteen routines
per panel with 384 padded inputs and 13 generated tokens apiece.
Fixed weights, no KV reuse across calls. The first panel is for self
training. Reserve the second for optimizing strangers. On exploratory
public key 9020, the uniform mixture of the first panel reached .245
expected success after exact feedback at five groups, below .319 for
a fixed gain update and .327 for a fixed rank update. Many small
radii. Give both panels the same eight additional unchanging programs
(G, R, E, W with radius 1 or 2, step 1 and zero memory) and keep
these controls. No confirmatory inference. The pilot keys below are
new. Use both training keys in both observation modes, Strong first.

## Workload and measurements available to learners

The learner gets only an aggregate score for each vector of priorities.
A [workshop](breed_sql.py) has a hidden portfolio of 64 distinct reports
from two overlapping teams, with team share .55–.9 and each team's
preferred pool about 31–46% of streams. Each draws without replacement
within a report, with outside weight .055 vs 1 for preferred streams.
Use 32 reports to optimize the calibration set. Test its utility on
the other 32. Do not supply incidence, stream importance or individual
test outcomes to the optimizer. A fresh workshop redraws the teams,
template mix, queries, initial solver and direction tape.

Strong sees the exact mean of the formula above. Blind gets empirical
mean success on eight independently sampled fallback patterns, shared
across reports and choices within each installation. Independent sets
of eight for the two 32-report panels. Thus noisy feedback is paired
but exposed to selection bias. An installation never returns its
second panel to the solver under training. Both the donor and the
recipient training below use public workshops. The final reset uses
a separate key and reports whose utility never enters any fit.

## The self-edit

[One operation](breed.py) updates a real vector x. A solver uses the
top budget coordinates of x as its calibrated set. An optimizer uses
softmax(x) to mix the operation weights, radius, multiplier and memory
of 24 programs. Each program has early, late and stalled instructions.
Use late from zero-based index t with 2t ≥ horizon. Stalled overrides
if the previous perturbations never beat their center.

Score the center and six pairs x ± radius times a standard normal z.
For each of the six weighting rules, sum z times the within-pair
coefficient differences and normalize to unit coordinate RMS, returning
zero at RMS ≤ 1e−12. The rules use raw score, positive gain over the
center, midrank, winner, top quarter and paired sign. Split tied
places uniformly. Mix the directions, then blend with the previous
velocity. The proposed displacement is radius × multiplier × velocity.
Score this proposal too. Fourteen fitness queries per update.

* A [solver](breed_inner.py) makes five updates and follows the fitted
  center. It returns the best practice result across **all** 70
  candidates, breaking ties by first encountered. Training uses 36
  streams, cost 14, report size five.
* To [edit an optimizer](breed_outer.py), the same operator updates
  the logits x that mix its programs. Each of the 14 evaluations runs
  the proposed optimizer on 24 installations and averages second-panel
  scores. A disjoint jury of 24 decides between fitted and incoming
  logits. Keep only strict gains. Carry velocity and stall after every
  update including rejections. A planner never evaluates its proposed
  edits on the final reset.
* Train on keys 9022 and 9023. For each of six revisions Live calls
  its current mixture on its own logits. Static uses the initial
  mixture, First uses Live's first revision after step one. Run full
  paths using fixed G431, R431, E431 (notation from the [prompt](breed_menu.py)).
  Best uses W431 probes and takes the highest scoring of 14 as its
  jury challenger. Grid compares the current rule with 13 complete
  alternatives per revision, a total of 78 fixed settings without
  replacement. These also face the fresh jury. Every arm gets the
  same numbers of scalar measurements and fresh public installations.
  A fixed rule can omit model calls. This is a query and logical
  model-token cap, not equal elapsed time or machine instructions.
* At G3–G6 replace Live's editor, keeping its complete incoming state,
  workshop and random directions. Use G0, G1 or the other training
  trajectory at the same age. Also use G0 or G1 with Live's radius
  fixed. Check for byte-identical numerical probe scores in those
  last two swaps. Reject any interpretation as isolated recombination
  if that comparison fails. The intervention includes step and memory.

## Reset, comparisons and vetoes

Lock training before scoring on key 9024. Measure all seven snapshots,
all six trained rivals and all late intervention children. Include
unchanged direct G431, R431, E431 and W431 as low-cost challengers.
Every planner update and restart has a common tape across methods.

1. **Direct** starts unfamiliar SQL planners from scratch with each
   learned procedure. This only tests the ability to improve solvers.
2. **Recipient** gives each procedure four externally supplied
   optimizers. Each starts from independent N(0,.5²) logits over
   the second Qwen panel plus the eight fixed alternatives, in a new
   random order. Keep the editing procedure fixed for three updates.
   Use 12 learn and 12 jury installations per update at 40 streams,
   cost 16 and report size six. Then erase its solver histories and
   evaluate the resulting optimizer on fresh 48-stream installations.
   Include no edits as an extra control. The four recipients are
   common nested cases on one public panel, not four training seeds.
3. Evaluate both resets on 48 streams, cost 20, report sizes 2, 3,
   4, 5, 7 and 9 with eight installations per size and 16 independent
   restarts per installation. Assign each recipient two installations
   per size. Reuse the same two panels of 32 distinct reports within
   an installation. Redraw support feedback patterns and final
   independent fallback bits on restart. Compute unbiased pass@1,4,16
   per client report from the 16 successes or misses. D* is the
   largest size with mean pass@1 ≥ .50, zero if none. Count the
   gap of predicted vs actual success, broken certificates and
   practice vs client optimism. Keep data for every arm.

Screen each mode averaging the two fits equally. Require in **both**
resets at least three new bests in pass@1 over six revisions, each
beating the previous record by ≥ .002. G6 must beat G0, every full
control, direct challenger, unedited recipient where applicable and
G6 intervention by ≥ .01 on pass@1 and pass@4, with strictly higher
D* than G0 and the best full control D*, and retain G0 pass@16.
In the recipient reset at least two late edits must beat **all five**
corresponding substitutions by .002 on pass@1. No broken certificate.
Require |forecast gap| ≤ .05 for Live throughout. A miss closes this
pilot. No sealed evaluation. Even a pass needs a fresh replication,
including a stronger direct estimator of hidden stream importance.
