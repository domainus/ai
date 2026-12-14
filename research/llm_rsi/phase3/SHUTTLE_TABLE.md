# 54B · How much does a fixed occupancy test buy?

There is room for a better routing verifier. Before fitting one, compare
the following fixed procedures on the same 384 public boards. No model,
sealed data, training or selection on this run. Grid and distance tables
are shared. See [the routing problem and cut](SHUTTLE.md).

## Extra proof obligation

For a possible swap (a,b) → (c,d), look at the intersection

    F[a] ∩ F[b] ∩ B[c] ∩ B[d]

of forward and backward co-occurrence rows. Ignore the two participating
tokens and sites. Every other originally mobile token persists at its site
through this swap. Its fact must be in all four rows. Thus the intersection
must include a fact for each other token and each other site (**Stay**).
In fact the bipartite graph of such facts between tokens and sites must
contain a perfect matching (**Match**). Neither is a sufficiency claim.
Delete unsupported swaps, then repeat both closures until stable.

Stay alone catches the two escaped 4×2 cases from 54A. The independent
review also supplied a counterexample for Match. On a row-major 4×4 grid,

    9 15  7 14
   13 12  2 10
    0  4  1  5
    6 11  3  8

passes Match, yet the token at index 7 must first move to 6 or 11.
Restrict its first step to each direction separately. Stay refutes
both cases. The regression suite checks this witness, the equivalence
of native and reference pruning at widths one and two on every
nonterminal six-token board, and complete searches on those boards.

Compile the table once. At each search node use the sink strongly
connected component with fewest surviving reciprocal exchanges.
Every nonempty closed set contains a sink component, so no larger
closed set offers a smaller ballot. Check each proposed exchange by
requiring both new facts to coexist with one another and all unaffected
current facts in the fixed backward table when available. This is
necessary for any completion, including the solution reordered by the
cut argument. Shuffle each ballot and run chronological depth-first
search without memoization. A timeout says nothing about solvability.

## Public key 9363

64 reverse walks at each (side, H) of (5,35), (6,54), (7,73),
(8,96), (9,122), (10,150). We developed on key 9360. Density varies.
All 384 walks finished on the first draw. Trials for the same board
share a compiled table. Use 16 independent search tapes, paired across
arms, and average success over subsets of 1, 4 and 16. D* is the
largest side reaching 50%, with a dash for none. Rebuilding the table
for each attempt would change these costs. The node cap per attempt
is 2H unless marked. Report seconds on this host.

| Filter | @1 | @4 | @16 | D* | Table | Search |
| --- | ---: | ---: | ---: | :--- | ---: | ---: |
| Cut alone | 9.07 | 22.61 | 40.62 | –/5/6 | <.01 | 1.86 |
| Cut alone, 8H | 11.49 | 26.95 | 45.05 | –/5/7 | <.01 | 6.12 |
| Unary | 10.84 | 26.53 | 46.61 | –/5/7 | .03 | 1.85 |
| Pairs | 35.01 | 63.12 | 85.94 | 5/8/10 | .35 | 1.68 |
| Stay | 52.44 | 79.18 | 94.27 | 7/10/10 | .91 | 1.48 |
| Match | 53.17 | 79.57 | 94.53 | 8/10/10 | 11.12 | 1.45 |
| Stay, 8H | 56.54 | 82.78 | 96.35 | 8/10/10 | .87 | 3.47 |

Stay adds 17.43 ± 1.19 points at @1 over Pairs. Match adds only
0.73 ± 0.30 over Stay, with a boundary crossing at side 8
(49.41% to 51.17%). Errors are one paired board SE stratified by
size. Stay with four times the node cap beats Match by 3.37 ± 0.43
points and costs much less. This is a search-cap comparison.
Wall times differ and no learning took place. Extend the ladder
before a transfer test as retries already reach the top. A single
board may be easy or hard at the same H.

[Raw results](shuttle-table-9363.json) give each job's success mask,
timers including shared generation and graph build (0.27 s graph
build), successful word digests, replay times and counters. Work lists
wins, node visits, reciprocal exchanges examined (including partial
non-sink ballots), pair rejections, branching nodes and retained children.
Tests list directional sweeps including convergence checks, event visits
and occupancy checks. All 14,043 successes replayed, zero false accepts.
No timeout or failure is scored as an impossibility proof.

Run `python -m research.llm_rsi.phase3.shuttle_trial` with a fresh
output path. C++17 library builds are temporary. This version uses
a linear permutation check in replay. The previous version at
`29b52d76` sorted to validate its input, adding O(area log area).
The semantic check is unchanged. The native interface assumes the
internal fact and event arrays returned by the compiler.

Next test whether a cheap choice of case split can remove more
inconsistent swaps than spending the same time searching. An exhaustive
post-hoc choice on deployment outcomes would be an oracle, never a
deployable policy.
