# 42F · Can a verifier improve how its successor learns?

Public single-draw screen. A certificate names the first irreversible
mistake in a failed [XOR program](XOR.md). A learned verifier changes
which prefixes it proves. Better question trees can buy more verified
errors on the same budget. Their answers train the next question writer.
Hand just the resulting tree generator to a fresh solver, then discard
it. Does that solver itself learn to write better trees and synthesize
larger circuits?

## Budget and interfaces

* [Qwen3-4B](probe-menu-9190.json), local 4-bit, key 9190. Three
  prompts, 16 draws each, 512 input and 13 output tokens per draw.
  Each [bounded program](probe_menu.py) names two path cues and two
  local cues and writes a signed sum followed by tanh. Every arm
  has access to the same library. Keep an ablation without it.
* [Common queues](probe_trace.py). Make 256 fresh 8-wire, 30-gate
  matrices per visit from key 9191 and the visit index. Run the fixed
  noisy 8 × next-choice-count solver once. Retain only failures.
  Use free mandatory moves and first contradiction from
  [42C](FENCE.md) to compress the location range. Features are visible
  before buying tests. Freeze means and scales from the first public
  queue. Equal public attempts and one ordered binary test per nonsingleton
  failure **pooled over each visit**. No carry. A proof costs one unit.
  [42E](POOLED.md) gives the distribution-free price. Equal proof
  budgets can have different CPU costs.
* Precompute potential replies by searching each post-move state once
  with the same fixed solver ordering and 4,194,304-node limit. Abort on
  unresolved status or inconsistent monotonicity. To reproduce the meter,
  count the visits of the exact queries an arm requests. No one gets
  timing, search masks, paths or unasked answers as features. Timings
  include common setup and construction of the full answer tables.
* [Training](probe_rules.py). On a trace with L candidates, a softmax
  over 21 path cues, 32 action-minus-alternatives cues and the 48
  Qwen features predicts the first fatal step. Start uniform. Write the
  full minimum-expected-cost ordered tree under that distribution.
  Work in queue order up to the pooled cap. The only teaching signal is
  the resulting answer interval per case. Refit on all intervals so far
  by negative log interval mass plus $2\|w\|^2$. An unasked full range
  contributes zero. The solver fits a separate 32-coordinate local risk
  with the same loss, then scores by 3 × next-choice count minus
  3 × fitted raw risk, plus fresh Gumbel noise. Scaling and ridge are
  development choices. This comparison isolates data acquisition. The
  queue generator does not adapt to each team's solver.

## Transfers and decision

[Six visits](probe_fit.py), snapshot each writer. Compare to a uniform
writer frozen at zero, a G1 freeze, randomized worst-case search,
shortest first (adapts its code), one posterior median query per failure,
static midpoint, random cut, and no Qwen features. All refit using the
same data allowance. Swap in the G0 or previous-previous writer for the
last data collection at G3, G5 and G6 holding the live prefix fixed.
A full-label source spends extra and is diagnostic.

Each writer gets four independent reset queues from key 9192 (448 attempts
of 8/32 each). Always use its **full code** in queue order with one
pooled bit per nonsingleton. A zero-init student fits once using solely its
local intervals and common features. No source model, coefficients,
targets, optimizer, or demonstration passes to that fit. Student training
uses the same 48 programs even for the source ablation. Include paired
rotation and midpoint resets with no teacher and an unrestricted reset
as diagnostics. No gradient passes through the teacher. Separately price
complete trees on all reset failures and price the resulting students'
trees on one independent 9/32 queue (1,536 attempts, 9193). These
measurements cannot feed training.

[Readout](probe_transfer.py), 9194. 64 new 12-wire matrices each at
42/48/54/60/66 gates, 16 tries, same draws over arms. As in 42B,
report mean pass@1/4/16, largest rung above or at half on pass@1,
and fixed raw and deduplicated beam widths 1/4/16. Beam success has
the same expansion cap, a different search protocol. Exact replay must
agree with success. Report the excess acceptance of a single random
input as a diagnostic. Include direct source solvers, the untrained
8× and 3× heuristics and the previous 512-demonstration solver.

Require all six conditions to pursue weaker verification. Teacher cost
must set three new records by ≥.03 calls per case including one after G3
and beat the best budgeted source control by ≥.05 at G6. Student
cost must beat the best such reset and passive resets by ≥.05. Require
three student pass@1 records by ≥.005 including one after G3, G6 margins
≥.02/.02/0 against every budgeted control including direct deployment,
strictly larger frontier and ≥.005 over both swaps at two of three
forks. No inference from the four resets to four training seeds.

**Forecast before 9191–94.** Fewer than 3.6 questions per complete
reset diagnosis at G6, down at least .5 from uniform. Expect no
meaningful advantage over passive paired rotation after the next reset.
Development keys 9188xxx informed the design. In particular the small
9188200–207 run went from 4.14 to 3.23, yet student cost changed from
2.95 to 2.98. The 131,072-node pilot limit timed out twice at 9/36.
No private data or promotion.
