# 42F · Cheap diagnoses, unchanged students

**Stop before weaker verification.** The [specified](PROBE_TRANSFER.md)
teacher compressed its questions. Most of the gain also appeared when
the source collected data with a fixed writer. The student learned almost
nothing extra from the changing teacher.

[One public run](probe-reset-9194.json), 75 s plus the shared
[48 Qwen programs](probe-menu-9190.json). Four fresh learners within
one training draw. Each encounters a new 8-wire queue and is assessed on
the same 498 failed 9-wire traces and 320 twelve-wire synthesis tasks.
Costs below are questions per complete diagnosis on the respective
queues. Exact counts measure the smaller paid budget of 697 questions
in total. D* uses pass@1. Rates are percentages.

| Source | Teacher cost | Exact | Student cost | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 4.119 | 166 | 3.358 | 43.18 | 67.57 | 83.20 | 48 |
| G1 | 3.683 | 186 | 3.359 | 42.44 | 66.94 | 82.11 | 48 |
| G3 | 3.349 | 207 | 3.323 | 43.46 | 68.48 | 83.67 | 48 |
| G6 | 3.290 | 210 | 3.345 | 43.09 | 68.00 | 83.59 | 48 |
| Fixed uniform collection | 3.294 | 209 | 3.344 | 42.90 | 67.52 | 82.34 | 48 |
| Freeze collection at G1 | 3.294 | 208 | 3.343 | 43.48 | 68.68 | 83.44 | 48 |
| Paired rotation | 3.307 | 209 | 3.346 | 42.83 | 68.10 | 83.67 | 48 |
| No Qwen in source | 3.286 | 209 | 3.336 | 43.44 | 68.14 | 82.89 | 48 |
| Every reset label¹ | — | 697 | 2.993 | 50.96 | 75.95 | 88.05 | 48 |
| Deploy source G6 directly | — | — | — | 52.36 | 74.85 | 87.81 | 54 |
| Direct without Qwen | — | — | — | 52.58 | 74.90 | 87.19 | 54 |
| Demonstrations | — | — | — | 48.71 | 74.38 | 88.75 | 48 |
| Original 8× solver | — | — | — | 40.64 | 69.41 | 84.38 | 42 |
| Fixed beam, raw | — | — | — | 40.00 | 62.50 | 82.81 | 48 |

¹ 2,815 questions, above budget. Direct deployment uses the solver
trained on the six source visits, with zero reset work. Neither it nor
the unrestricted reset estimates a budget-matched causal effect.
Beam reports success at matched state caps. Full table, per-rung counts,
turnover, proof work and coefficients are in the run file.

Both teacher cost forecasts held. G6 students saved 25 of 6,689 questions
against G0 students, 2 of 6,666 against paired students, and lost 2 against
uniform students. The practical savings are smaller still. To deliver
the 697 paid replies at reset took 138,755 expanded nodes for G6,
108,499 for G0 and 132,838 for fixed uniform collection. During source
training 470 questions took 50,139 nodes for Live and 39,973 for
Uniform. Shortest-first
collected 161 exact source examples against Live's 138.
No timeout occurred. All programs marked solved agreed with independent
symbolic replay. The exact internal acceptance gap was zero. A single
random-input check would have overaccepted G6 by 15.75 percentage points.

## Why the improvement did not compound

Fix the reset queue, all its true first mistakes and the budget.
Except for cases with only one candidate, for any two complete-code
teachers walking this queue in order, the shorter completed prefix
contains exactly the same targets in both books. The only changes
possible are additional examples at the end and at most one unfinished
interval per book. Conditioned on the full task and answer tapes, a
teacher with N traces of maximum length L can produce at most
$1+N L(L+1)/2$ different books by choosing binary cuts alone. Count the
first unfinished index and its remaining interval, or all finished.
This is a bound on teacher-dependent variation, not on information about
the hidden labels.

G6 completed 44, 59, 55 and 52 cases. Uniform completed 44, 60, 52
and 53. They shared at least **207** completed cases. Replacing the
last collection by G4 gave bit-identical G6 writer coefficients. At
G3, G5 and G6 the student @1 advantage over the stronger one-visit
swap was −0.45, +0.10 and −0.21 points. No student record cleared
half a point. The forecast and all six failed gates were recomputed
from the stored records. The result provides no evidence that the
Qwen features or recursive collection were necessary.

The useful target now is a change in the *set of learnable examples*.
A teacher that can synthesize a new certified continuation at a failure
can provide different actions or different training problems to the next
solver, even after matching the number of lessons.

## Follow-up after independent review

The table above is the original run at `29f9d37d`. A reviewer found that
[subtracting cumulative masses](pooled.py) can erase a rare suffix.
With one dominant location and 19 others at logit −38 the deepest
leaf took 19 questions instead of six. The updated code sums within
each interval. A regression test covers that case. This change can
also break ties differently even for uniform codes.

[Same public tasks](probe_sensitivity.py), [updated results](probe-sensitivity-9194.json).
Rebuilt all teachers and recipients and rescored only changed solver
coefficients and three extra static controls. Stored outputs of unchanged
solvers and the original beam scores were reused. This is a sensitivity
check, with no new independent draw. G6 is unchanged. G0 now diagnoses
167 cases and gives 41.95/66.66/81.88. Uniform gives 208 and
42.95/67.89/82.73. All six original gates still fail. In particular
the apparent G6 advantage over G0 is sensitive to which boundary
examples enter a book. We have no evidence the severe rare-tail case
itself occurred in the original trial.

| Additional fixed rule at reset | Exact | Proof nodes | @1 | @4 | @16 |
|---|---:|---:|---:|---:|---:|
| Test last cut once per failure | 61 | 11,553 | 30.64 | 51.99 | 69.22 |
| Prior from proof support, distance and suffix length | 173 | 101,213 | 42.06 | 66.57 | 81.64 |
| Shortest first, rotating pairs | 194 | 140,645 | **48.58** | **73.93** | **88.20** |
| G6 | 210 | 138,755 | 43.09 | 68.00 | 83.59 |

The third rule changes which cases are taught. It gives the learner
16 fewer exact errors and 5.49 points more pass@1 with 1.36% more
proof nodes. It still has D* 48 and does less well at teaching
diagnosis (3.370 questions per new error). The pooled theorem concerns
unit-priced complete diagnoses. It makes no prediction for learning
from incomplete intervals or varying proof cost.
