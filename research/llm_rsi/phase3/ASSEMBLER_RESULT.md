# 27B · A transferable compiler, two fragile teacher gains, no budget win

**All three public screens failed.** The peer-taught compiler gained
606 of 7,168 starts over its initial version when both received
new Qwen menus. Relative to the first revision it gained just 66.
Spending one quarter of the offline branch allowance on extra
client search already sufficed to match or beat it at all k.

[Design](ASSEMBLER.md) 7f69351 · [revisions](assembler-8211.json)
a26e77e · [reset](assembly-reset-8212.json) ·
[recount](../../../tests/test_rsi_phase3_assembler.py).

| After reset | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|
| G0 | 39.98 | 56.44 | 66.52 | 12 |
| G0 without projection | 32.39 | 43.35 | 51.56 | 12 |
| 26C sequence, no projection | 41.28 | 55.84 | 66.29 | 16 |
| 26C sequence, projected | 40.79 | 55.49 | 64.96 | 16 |
| Switch among three fixed rules | 45.83 | 63.62 | 75.22 | 20 |
| Tuned fixed rules | 48.02 | 65.78 | 77.90 | 24 |
| Simulator | 46.83 | 61.98 | 71.88 | 24 |
| Direct | 12.42 | 15.04 | 16.29 | 12 |
| G0 plus all offline search caps | 62.12 | 73.87 | 79.46 | 24 |
| Exact G6 | 47.67 | 64.87 | 75.00 | 24 |
| Split G6 | 44.28 | 61.84 | 72.32 | 16 |
| Peer G6 | 48.44 | 65.40 | 74.55 | 20 |
| Peer with teaching fixed at G0 | 46.93 | 63.32 | 72.99 | 20 |
| Peer with teaching fixed at G1 | 46.90 | 62.89 | 73.88 | 24 |
| Peer with uniform offers | 41.62 | 56.30 | 66.74 | 12 |

Projection helped G0 and hurt the 26C program. Even Exact's first
revision had higher @1 than its last. All 81 result rows passed
independent feasibility checks. For Peer G6, 13 accepted starts
had a feasible solution other than the planted one. Thus the
acceptance gap is zero for feasibility and 13/7,168 against planting.
Relative to Peer G1, G6 both gained and lost 21 world–width pairs
at @16. Relative to Tuned, it gained 25 and lost 40.

## Switching only the teacher

| Grading | G0 | G1 | G2 | G3 | G4 | G5 | G6 | Joint gains | Productive |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Exact | 2866 | 3445 | 3292 | 3403 | 3284 | 3273 | 3417 | 1,3,6 | 3 |
| Split | 2866 | 3101 | 3411 | 3411 | 3310 | 2832 | 3174 | 1,2,6 | none |
| Peer | 2866 | 3406 | 3249 | 3437 | 3165 | 3390 | 3472 | 1,3,5,6 | 3,6 |

At G3 the peer-taught revision beat returning to the first teacher
for that same update by 26 starts and 5,263 passing four-subsets
out of 815,360. At G6 the margins were 26 and 2,094. Remove only
the third of the eight new menus and its eight worlds, and those
26-start gains become −14 and −30. This is post-hoc sensitivity,
with no way to separate world and menu effects in those totals.
Both G3 and G6 had lower D* than the first-teacher intervention.
Neither teacher gain is evidence for compounding expansion.

## Cost test

On the M5 Max training took 113.88 s, including 8.63 s for the
proposal tape. Reset took 189.28 s for all 79 distinct programs,
two extra searches and a new tape (11.50 s). Each model lineage
is charged 36 + 48 proposals, 43,008 padded input and 840 generated
tokens including terminators. Peer Self spent 3,824,054 of
4,718,592 offline branches, 2,525,526 in the new worlds and 319,745
on clients. Long spent 2,611,485 + 2,462,696. Message and gradient
work are extra. No equal-time or FLOP claim.

After the failure [reconstruct](assembly_cost.py) only the original
G0 search paths on these same worlds and [count](assembly-cost-8212.json)
the smallest common branch caps that reach each endpoint. Holding
the same order and graph, DFS at a smaller cap follows the same
prefix until a certificate or the cap. All 448 cells agree with
both recorded G0 and Long at their original caps.

| Reference at cap 64 | Match @1 | Match @4 | Match @16 |
|---|---:|---:|---:|
| Peer G6 | 157 | 211 | 227 |
| Exact G6 | 147 | 192 | 237 |
| Split G6 | 107 | 120 | 144 |
| Tuned | 155 | 219 | 380 |

At 227 G0 reached 51.13 / 66.14 / 74.55 and D* 24. Reserving
163 additional branches on all starts costs 1,168,384, or 24.76%
of the full offline allowance. The thresholds are specific to this
number of clients and this panel.

## Audit

A read-only gpt-6.3-astra skeptic found a real defect. Injecting
a partial path such as [0, −1] passed the old wrapper and counted
as a hit. The [native code](network.cpp) writes choices only on
success while unwinding the full recursion and fills the entire
row with −1 on failure. No such native failure observed. The fit
was already in progress. In a26e77e, after fit and before reset,
we changed only the [output check](network.py) among the hashed
sources. It now requires a valid witness or exactly all −1.
Three of four injection tests failed before the fix. All four pass.

Peer grades from one stream can depend on the other stream's
final matrix. Its subsequent Adam step cannot be treated as
independent. Even two positive teachers can disagree with the
residual. For actual producer and peer cosines .8 and .6 with
mutual cosine .95, the joint Gram determinant is .0095, and the
residual slope after attenuation is about −.382. Selection worlds
are separate. The proof in 27A applies to fixed comparisons under
its hypotheses, with no unbiased guarantee for selected updates.

The compiler only needs the histogram of Qwen pairs. Multiplying
every multiplicity equally cancels in the weighted average.
The uniform replacement changes both training and deployment.
A gain over it does not show that fresh LLM calls were essential.
One public exploratory trajectory. No promotion or sealed access.
