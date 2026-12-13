# The solver improved slightly. Its teaching advantage did not survive controls.

**Cycle 7A failed all three forecasts** · [public plan](CONTINUATIONS.md)
at `dfa47b9` · [one seed](continuations-6301.json) · [recount](switches.py).
No sealed use. Each column of measurements uses the same 112 transfer graphs.

| Direct solver | Hits / 1,792 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Initial G0 | 982 | 54.80 | 59.23 | 61.61 | 4 |
| Fixed closure heuristic | 1,053 | 58.76 | 65.35 | 72.32 | 5 |
| Strong Self G6 | 1,014 | 56.58 | 62.77 | 71.43 | 4 |
| Strong Static | 1,000 | 55.80 | 61.05 | 67.86 | 4 |
| Strong First | 1,006 | 56.14 | 61.85 | 68.75 | 4 |
| Strong Pool G0, 48 splits | 1,344 | 75.00 | 78.53 | 79.46 | 7 |
| Short Self G6 | 995 | 55.52 | 60.95 | 65.18 | 4 |
| Short Static | 986 | 55.02 | 60.49 | 65.18 | 4 |
| Short First | 988 | 55.13 | 60.68 | 64.29 | 4 |
| Short Pool G0, 33 splits | 1,177 | 65.68 | 72.62 | 75.89 | 5 |

On rounds 2–6 Short provided 320 strict pairs on rungs 5–8,
against Static's 325. The 58 new labels came with 63 losses and
five strict reversals. Strong gained 134, lost 112 and reversed 64.
An example with one completion and seven failures can supply seven
pairs by itself. The pairs are dependent.

Strong direct starts rose on five of six transitions, Short on three.
Against Static the final gain was only 14 and nine starts, respectively.
Strong Self reached 12 problems G0 missed and lost one. Short gained
eight and lost four. The heuristic beat both final systems directly.

## Can the updated solver teach a fresh student?

Erase the fitted policy and training set. Change only the teacher that
makes the 56 fresh lessons. The *Static graduate* here is the final
student taught for six rounds by G0, now allowed to teach once itself.
This isolates the extra value of updating earlier teachers.

| Teacher | Strong student hits | @4 % | Short student hits | @4 % |
|---|---:|---:|---:|---:|
| G0 | 1,004 | 61.23 | 1,050 | 65.94 |
| Fixed heuristic | 1,032 | 64.45 | 1,009 | 62.93 |
| Self G1 | 1,006 | 63.54 | 1,059 | 66.15 |
| Self G6 | 1,048 | 66.44 | 1,051 | 66.25 |
| Static graduate | 1,055 | 67.69 | 1,028 | 64.99 |
| First graduate | 1,061 | 67.43 | 1,039 | 66.03 |

Strong Self G6 gained 44 over G0, yet lost seven to the Static
graduate and 13 to First. Short gained only one over G0 and lost
eight to G1. Every reset D* was 4. These are paired results with one
menu and batch, with no estimate of seed-to-seed variation.

An independent GPT-6.3-Astra reviewer suggested switching only the
first move using the saved counterfactual costs. On the 56 reset
lessons, G0 and G6 first moves with G0 continuation solved 46 and
44 under Strong, or 27 and 27 under Short. With G6 continuation
the two first moves solved 45 and 46, or 30 and 30. First-move
and downstream effects can cancel. The review found no flaw in the
proof identity. A positive decision would also need direct wins
over First and the expert-trained learner. The formal gate leaves
those comparisons diagnostic. No decision here turns on this gap.

## An exact limit for choosing one full policy

At each graph and start, take the union of the successes of **all 40**
24-split policies, including both budgets, all reset students and
the heuristic. Any selector returning one of those policies on that
same paired start is bounded by this indicator, even if it knows every
outcome. All three pass estimates are monotone in hits. The resulting
ceilings are 1,173 starts, 65.46%, 73.34%, 78.57% and D* 5. This
falls four starts below even Short Pool. It is a finite observation,
not a population or arbitrary-program bound. It does not constrain
policies that switch tactics within the proof.

The one pass took 33.9 seconds on M5 Max. Independent replay checked
7,013 distinct accepted transfer proofs counted separately by graph,
with zero discrepancies. There were 75,264 monitor searches and
1,181,740 split expansions. Different policies have different early
exit costs. `python -m research.llm_rsi.phase3.switches` rechecks
the frozen history digest, all fits, hit counts, derived metrics,
the crossed decisions and the union. No additional model call.
