# 25A · Choosing what to calibrate

**Public development.** A fixed planner that replans after each attempted
measurement got 57.60% on new clients. Selecting the easiest available test
of an uncalibrated target got 41.59%. This sets a baseline for a learned
improvement procedure. No model or sealed trial in this screen.

[Search](network.cpp) · [checks](network.py) · [routes](relations.py) ·
[clients](network_client.py) · [driver](network_screen.py) ·
[raw results](network-8111.json)

## What the solver learns in a new lab

Each of 128 public labs has 18 instruments with independent uniform
48-bit words (12 groups of four bits). Fix the reference at zero and
use six other instruments for clients. Sample 44 unordered pairs
without replacement. Each pair offers a single calibration experiment
with one of eight equiprobable densities. A verified experiment can
extend the existing calibration from a known instrument to an unknown
one. Use ten attempts per lab, paying even for timeouts. On a failure,
remove that edge. On a success, add the reported relation by bitwise
XOR to the known endpoint's word. The solver sees the chosen reply
and the topology. It never sees the target words.

An experiment has 12 sites with 16 options each. The preferred option
at site j encodes the corresponding group in the XOR of the two words,
hidden by a fresh uniform four-bit mask. All 66 links among preferred
options are present. Other links between sites are independent with
probability p. Run the [static bypass](ROLLOUT_RESULT.md) in C++,
choosing the smallest remaining domain, breaking ties by site then
option index. Cap each attempt at 256 branches. Check all 66 links
before returning the first valid assignment, unmasked, or give an
erasure for timeout. This simulator samples the uniform preferred
indices first. XOR with the true relation gives the same random mask.
A competing valid solution can return an incorrect word. The table
uses separate public calibration key 8101, 1,024 experiments per row.

| Density | Any valid | Correct entire word | Mean signed bit agreement given valid |
|---:|---:|---:|---:|
| .42 | 1024 | 1019 | 1.000 |
| .46 | 1021 | 999 | .998 |
| .50 | 757 | 728 | .996 |
| .53 | 505 | 458 | .991 |
| .56 | 310 | 250 | .971 |
| .59 | 190 | 111 | .805 |
| .62 | 317 | 39 | .288 |
| .65 | 808 | 6 | .043 |

Use the success fraction s and the empirical signed agreement r
(rightmost column). The planner's reliability for a calibrated
instrument is the product of r on its successful path, initially
one for the reference. This is a heuristic scalar summary. Bit
errors can depend on position, several bits can be wrong together,
and paths can share errors.

* Easy first favors any edge to a target, then larger s. Greedy
  keeps the first criterion and breaks ties by reliability of the
  known endpoint times s r.
* Path instead takes the largest predicted contribution to an
  unreached target. Start with that same product, multiply by
  .75 s r for each extra edge through unknowns, and take the
  maximum over paths that fit in the remaining budget.
* Share takes the sum of those maxima over targets. Both recompute
  the routes after the new observation. On ties prefer the larger
  one-edge product, then the first offered edge.

The .75 discount was a design choice. Shared suffixes can cause the
sum to overstate what fits in the budget. No future probe outcome
is used. We generated the full reply arrays to pair the methods
across choices. The extra unqueried boards are simulation overhead.

## Reset scores

Each of seven clients per lab has 14 sites, with m alternatives per
site, m = 6, 9, 14, 22, 32, 48, 64. Each option has six independent
48-dimensional standard normal descriptor blocks. Use the highest dot
product with the unit vector along all six signed words as the preferred
option. Use the [24B link law](CLINIC.md) for fresh non-required links.
A client needs any feasible solution. Use the acquired words and zeros
for unseen roles. Normalize the concatenation, retaining zero when
nothing is known. Each of 16 starts ranks options by dot product plus
independent normal noise with standard deviation .15 + .6 sqrt(fraction
unknown). Backtrack with smallest domains first and this value order,
64 branches per start. A separate all-pairs check vetoes any invalid
positive. Report the same retry estimators and D* as 24B.

| 8111 | Exact roles / 768 | Hits / 14,336 | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 0 | 4487 | 31.30% | 41.67% | 55.02% | 9 |
| Easy | 271 | 5963 | 41.59% | 51.08% | 57.92% | 9 |
| Greedy | 318 | 6366 | 44.41% | 55.78% | 64.96% | 9 |
| Path | 458 | 8247 | 57.53% | 71.40% | 80.13% | 14 |
| Share | 458 | 8257 | 57.60% | 71.58% | 80.58% | 14 |

Direct reallocates all ten experiments to search. Its 87 branches
per start give 9,744 per lab versus 9,728 for each acquisition method.
Caps are close. Physical calls, scoring arithmetic, time and actual
branch consumption differ. All four acquisition rules made 1,235
queries. Share used 172,515 calibration and 572,370 client branches.
Direct used 1,034,975. Share reported 555 target words, of which 97
were wrong. The final search and independent feasibility checker
agreed everywhere. Neither exact roles nor the bit score count as
client solves.

With 0, 3 and 6 correct words supplied on 8110, @1 was 26.9%, 46.5%
and 90.2%. In earlier scratch development a single known word could
already give D* 64 when clients used just one word per site. We chose
the joint descriptors and uncertainty noise after that and a separate
mixed-score screen. We also inspected a relaxed post hoc connectivity
estimate on 8111. Perfectly supplying every role reachable within
ten hops through fully correct links, ignoring total cost, gave
65.51% @1. This uses hindsight and is no upper bound for client solves.

Recreate in a clean output location with
`python -m research.llm_rsi.phase3.network_screen` (19.5 s here).
[Tests](../../../tests/test_rsi_phase3_network.py) cross-check DFS
against Python through width 64 and recount all scores. Treat the
planner results as development data. No gate decision or promotion.
