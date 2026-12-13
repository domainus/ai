# A changed learning rule can still encode a familiar preference

Phase III · Cycle 3A · public exploration · **both gates failed**.
[Plan](LESSONS.md) · [replication](LESSONS_REPEAT.md) ·
[5601](lessons-5601.json) · [5602](lessons-5602.json).

The system rewrote twelve comparisons between candidate repair moves.
It kept versions whose newly trained students won on other public
practice blocks. After six visits we discarded all fitted weights,
actual solvers and trials. Every version then learned from scratch
on the same fresh exercises. Only the comparisons and the common
experimental setup survived, including a shared starter template.

**The first gain reversed.** On 5601, changing the comparisons after
the first adoption added 863 hits on new problems. Four menus supplied
880. On 5602 it lost 887 hits, and every student lost. Both runs had
at least three upward steps. Counting these alone was misleading.

| Rule | 5601 pass@1 / 4 / 16 (%) | 5602 pass@1 / 4 / 16 (%) |
|---|---:|---:|
| Initial Q0 | 20.33 / 38.04 / 53.14 | 21.68 / 41.24 / 57.25 |
| First adoption Q1 | 20.53 / 38.67 / 52.93 | 23.33 / 43.80 / 59.77 |
| Q2 | 21.38 / 39.52 / 53.45 | 22.88 / 43.87 / 61.63 |
| Q3 | 22.15 / 40.77 / 54.42 | 23.79 / 45.29 / 62.65 |
| Q4 | 23.14 / 43.66 / 58.49 | 22.24 / 43.16 / 61.11 |
| Q5 | 23.14 / 43.66 / 58.49 | 20.21 / 39.81 / 58.02 |
| Q6 | 23.30 / 43.71 / 57.77 | 20.48 / 40.32 / 58.69 |
| Fresh recipe search | 19.30 / 35.28 / 47.63 | 21.82 / 42.57 / 60.34 |
| Fixed vocabulary, fresh fit | 22.27 / 41.03 / 54.94 | 21.11 / 39.41 / 54.37 |
| Zero feedback | 20.42 / 37.32 / 49.23 | 17.81 / 35.75 / 51.54 |
| Reversed feedback | 2.09 / 5.35 / 9.83 | 0.99 / 3.21 / 7.87 |

On 5601 Q6 missed the two-point pass@1 margin over the vocabulary.
On 5602 it missed **all six** margins against Q0, Q1 and vocabulary,
also losing to fresh search and failing the student majority criterion.
D* was zero throughout. Even choosing after seeing the shifted scores
could earn at most 2,846 and 2,920 hits out of 10,368 per student.
Allow a different retrospective winner per menu **and rung** and
the 64-vertex bests are 927 and 939 of 1,728. For every larger rung
even that relaxation stays below 50% (maxima 692 and 732).

## Three different questions

1. **Did the rule change?** Yes. The [credit sensitivity](INFLUENCE.md)
   changed direction or zero status for 861 and 1,011 of 1,134 pair
   comparisons. Both runs changed 30 of 54 decisions. The changed
   decisions produced 16 gains and 6 losses, then 9 gains and 18 losses.
   The count protected against any one altered start per support
   program went from 39 to 38 and 43 to 45.
2. **Did it use feedback?** Yes. Real credit beat the [5,040 common
   slot permutations](SHUFFLE.md) by 9.08 → 11.56 points from Q1 to Q6,
   then 11.62 → 10.54. The increase failed to replicate. An exploratory
   control keeping the parent and edit sizes fixed (eight permutations)
   shrinks these advantages to 2.46 → 3.36 and 1.90 → 1.33 points.
   Slot labels are nonexchangeable. Neither comparison is a p-value.
3. **Did fresh feedback give an advantage?** No observed advantage
   over two simple fixed preferences below. A [practice fit](ORIENTATION.md)
   with no student feedback reproduced 50 and 49 of 54 choices, within
   two points both times as predicted for 5602. Allowing one bit to
   reverse its direction changed nothing. An independent reviewer also
   proposed ranking by agreement with the hand-written START solver.
   This needs only its answers to the learned questions. Both controls
   were added after the first design, and apply to these menus only.

| Final questions | 5601 pass@1 / 4 / 16 (%) | 5602 pass@1 / 4 / 16 (%) |
|---|---:|---:|
| Fixed practice fit | 23.53 / 44.03 / 57.72 | 22.18 / 43.32 / 62.19 |
| Similarity to START | 23.58 / 44.76 / 61.11 | 22.94 / 44.83 / 63.89 |

The fits are different. Similar performance allows an explanation
by a common preference. It does not identify the actual strategy.
Next, [make the feedback vary while holding code fixed](MODULES.md).

## Evidence

Each seed used one pass with 252 Qwen3-4B samples in discovery and
252 in the reset, 123,480 model positions per phase. Graph starts
were 9,072 in discovery, 4,536 for the new students and 72,576 to
score all seven query options. Three students shared 18 new query
menus and their panels. The selected 31,104 starts per rule include
repeated outcomes, not independent replications. Wall times were
341.9 and 341.7 seconds. No invalid certificate, private task or
sealed run. This test compares a fixed deployment budget.

From the repository root use `python -B -m research.llm_rsi.phase3.recount_lessons`,
then the sibling modules `orientation` and `shuffle`. The latter also
provides `analyze(record, by_width=True)`. An independent GPT-6.3-astra
reviewer reconstructed all 780 contest scores, choices and controls
on 5601 from public records and checked the sensitivity argument.
The second seed has local replay checks. Neither check repeats model
generation or graph search. No claim of verification.
