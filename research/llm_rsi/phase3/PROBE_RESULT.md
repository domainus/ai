# A transferable feedback rule gained 221 starts. The frontier gate failed.

[10B plan](PROBE.md) at `d71c27e` · [public 6602](probe-6602.json) ·
[recount](probe_review.py). One public discovery run. **Scout passed
every registered check. Full missed D*.** No private confirmation.

| Rule | Hits of 1,792 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| G0, discourage exact repeats | 990 | 55.25 | 63.96 | 73.21 | 5 |
| G0 with all practice rounds reallocated | 1,102 | 61.50 | 72.77 | 84.82 | 5 |
| Hand, discourage failed shapes | 1,095 | 61.10 | 74.10 | 86.61 | 5 |
| Shape, discourage every tried shape | 1,071 | 59.77 | 72.72 | 85.71 | 5 |
| Bank, review each change at G0 | 1,108 | 61.83 | 76.64 | 85.71 | 5 |
| Flat, best prewritten alternative | 922 | 51.45 | 68.40 | 79.46 | 4 |
| Full, report only attempts to final learner | 1,104 | 61.61 | 74.45 | 81.25 | 5 |
| Full, reassign outcomes | 1,086 | 60.60 | 75.29 | 84.82 | 4 |
| **Full G6** | **1,211** | **67.58** | **81.72** | **89.29** | **5** |
| Scout, report only attempts | 1,159 | 64.68 | 79.32 | 88.39 | 6 |
| Scout, reassign outcomes | 1,142 | 63.73 | 77.82 | 85.71 | 5 |
| **Scout G6** | **1,209** | **67.47** | **82.11** | **91.07** | **6** |

Full had 990, 1,064, 1,130, 1,143, 1,201, 1,192 and 1,211 hits.
At rung six its last three scores were 134, 130 and **127 of 256**.
The cutoff is 128. The last edit increased pooled success by 19 and
reduced D* from six to five. Selecting an earlier snapshot after seeing
these numbers would invalidate the test. Scout followed the same path
through G3, then reached 1,209 with 144 at rung six and made no
further edits. Both views selected identical Bank and Flat recipes.

Full gained 268 and lost 47 starts versus G0. It improved 52 graphs
and worsened six, losing one graph completely across 16 tries.
Against reallocated search, 198 gains and 89 losses. Scout gained
260 and lost 41 against G0, improving 50 graphs and worsening two.
The 16 starts per graph are not 16 independent tasks.

## What changed after the first edit?

G1 penalized each endpoint of a failed probe by one. In the next
practice contest, both views preferred penalizing common neighbors
of a productive open probe by four over penalizing endpoints of
probes that shrank both children by one. In Full the score increments
were +6 vs +5 with G1, but +26 vs +37 at G0. Identical offers,
opposite choice. The third review repeated the common-neighbor
penalty despite an increment of just one. Full and Bank differed on
all five later choices, Scout and Bank on four. This forecast held.
The final changes bought 103 and 101 starts over Bank respectively.

Full's six terms after G0 were `-1FV -3SK -3SK -3SV -3SV -1PV`.
F and P partition all distinct attempts. In exact integer arithmetic
these six terms are therefore equivalent to **three**.

1. Subtract one per endpoint of every probe.
2. When both forks stay open and prove a common new relation, subtract
   eight from each common neighbor.
3. On that same event subtract eight from each endpoint as well.

The next menu uses the accumulated biases. No prior proof, score or
vertex identity travels to the new graph. This is evidence of a
learned search update. The proposal model and outer tournament have
not improved themselves. The update still runs during inference.

Full beat G0 by 12.33 points as forecast. Its lead over Blind was
5.97 points (173 wins, 66 losses), exceeding the forecast of less
than two. In Full, Blind is exactly rule 1 plus G0. Scout's real
outcomes added 50 starts over its Blind version. The independent
GPT-6.3-Astra reviewer identified a limit. Complementary triggers
can encode an unconditional instruction, as Full actually did.
Disabling feedback at deployment leaves the choice of instruction
optimized for the true outcomes. The next control must independently
select instructions using attempts alone.

## Accounting

One pass, 39.33 s including setup, 14.49 s through model draws,
1.83 s practice and 22.94 s transfer. The [charges](PROBE.md) match
the source. Physical execution after pooling identical jobs within
batches used 1,722 practice and 30,464 transfer starts. Independent
Python replay checked 992 and 13,308 distinct successes within
batches respectively. No rejected certificate. The zero release gap
is enforced by abort on disagreement. Neither coalescing nor omitted
model calls on the pooled search imply equal elapsed compute.

Run `python -m research.llm_rsi.phase3.probe_review` to reconstruct
the tournaments, locks, thresholds and paired comparisons from the
receipt tables. This recount does not reproduce the original proof
traces or run the model.
