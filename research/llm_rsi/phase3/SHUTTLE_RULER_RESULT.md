# 54J · The last grader taught a worse solver

**Stop this design.** Teaching with the same seven numbers that grade
the next teacher failed every public growth test. At the final step
we held the starting rule and all 16 proposed solvers and their results
fixed. Replacing the live grader with verified wins produced a better
new solver in **all eight** reset blocks at one attempt. Nothing here
qualifies for a Blind run or sealed evaluation.

[Protocol frozen at 2754b74f](SHUTTLE_RULER.md) · [public record](shuttle-ruler-9378.json)
· [independent recount](shuttle_ruler_check.py) · [follow-up](shuttle-ruler-diagnostic-9378.json).
One source chain per procedure. Each reset started from its own 48
practice boards and faced 48 larger boards. One attempt means a single
cover search with a cap of 2H assignments, except Extra, which gets four.
Rates are percentages. D* gives the largest H reaching 50% at each
retry count. A value of 164 is right-censored.

| Procedure | @1 | @4 | @16 | D* | Wins / 6,144 |
|---|---:|---:|---:|---|---:|
| G0 | 31.67 | 52.45 | 71.61 | 140/148/156 | 1,946 |
| G1 | 32.49 | 53.33 | 71.09 | 140/152/152 | 1,996 |
| G2 | 32.62 | 54.89 | 74.22 | 140/152/156 | 2,004 |
| G3 | 32.15 | 53.70 | 70.83 | 140/152/152 | 1,975 |
| G4 | 31.49 | 53.51 | 72.40 | 140/152/156 | 1,935 |
| G5 | 31.35 | 53.08 | 74.48 | 140/152/156 | 1,926 |
| G6 | 30.71 | 51.27 | 70.83 | 140/148/156 | 1,887 |
| Wins | 33.46 | 55.50 | 75.26 | 140/152/156 | 2,056 |
| Early | 31.51 | 52.87 | 72.14 | 140/148/156 | 1,936 |
| Anchor | 32.15 | 54.00 | 72.92 | 140/152/156 | 1,975 |
| Flat | 33.37 | 54.43 | 75.00 | 140/152/160 | 2,050 |
| Left | 37.76 | 60.90 | 80.47 | 144/152/160 | 2,320 |
| Numeric | 34.00 | 55.84 | 75.26 | 140/152/160 | 2,089 |
| Direct | 37.06 | 61.47 | 84.11 | 144/152/164 | 2,277 |
| Proof | 33.94 | 56.13 | 76.56 | 140/152/160 | 2,085 |
| Fast | 27.69 | 46.08 | 63.80 | 140/148/152 | 1,701 |
| Blend | 32.39 | 54.05 | 74.74 | 140/152/156 | 1,990 |
| Tuned | 31.87 | 54.35 | 75.00 | 140/152/160 | 1,958 |
| Deep | 46.68 | 71.50 | 89.58 | 148/156/164 | 2,868 |
| Raw | 49.50 | 73.23 | 88.80 | 148/160/164 | 3,041 |
| Raw at SD 10 | 50.70 | 73.23 | 89.32 | 148/160/164 | 3,115 |
| Skip | 29.12 | 48.22 | 64.84 | 140/148/152 | 1,789 |
| Extra | 48.52 | 66.06 | 79.17 | 148/152/160 | 2,981 |

Only G1 set a record by at least half a point. Relative to G0,
G6 gained 483 starts and lost 542. In 16 tries it gained 28 boards
and lost 31. Relative to Wins it lost 2.75 ± 0.47, 4.23 ± 0.57 and
4.43 ± 1.91 points. Uncertainty throughout is one standard error of
the paired block differences, conditional on this source history.
The three G6 logit scales gave 30.09, 30.71 and 30.91% at one attempt.
The recount prints all 46 arms. Deep and Raw used the same supplied
routes. Neither required a single paired continuation.

## Did this particular revision help?

The table gives Live minus the alternative in percentage points at
one attempt. Stay keeps the last rule. Lag and External take a new
step on the exact same measurements as Live, grading them with the
older rule and verified wins respectively. These isolate one change.
Wins above follows its own entire history.

| Visit | Stay | Lag | External |
|---|---:|---:|---:|
| 3 | −0.47 ± 0.52 | 0.00 ± 0.14 | +0.34 ± 0.12 |
| 5 | −0.15 ± 0.26 | 0.00 ± 0.17 | −0.36 ± 0.23 |
| 6 | −0.63 ± 0.29 | −0.16 ± 0.12 | −0.94 ± 0.27 |

Across 48 outer comparisons, verified wins tied five times. On four
of the 43 remaining pairs the rule preferred fewer wins, three of
them at the final visit. At that visit the mean preferred **utility**
gap was 0.1034. The preferred option gained 2.97 verified percentage
points on average versus 5.16 available by taking the larger win
count. Utility and probability have different units. All proposed
solvers faced solvable boards, so a branch refutation never appeared
in these outer observations. The proof coefficient can change through
its effect on how a pupil learns.

## Which labels hurt?

Gemini 4 Neon High pointed out that a fast impossibility proof can
outscore a real solution under the spare-budget term. Both complete
routes require at least half the cap, while an impossible move may
fail at once. In the 17,129 reset pairs, Fast preferred an impossible
rival to a successful reference 716 times out of 761. G6 did this
twice. But when the search following the supplied move timed out,
G6 preferred a refuted rival 116 times out of 122. The original
complete witness certifies that the supplied branch is feasible.
The G6 spare-budget coefficient was negative. Several other terms
rewarded short work, including the penalty on forks.

The [post-hoc interventions](shuttle_ruler_diagnostic.py) reproduced
the original eight practice digests and all 80 checked pupil digests.
Refit the same linear model with the indicated labels changed,
or rescale the original G6 pupil. Reuse the same public boards and
tapes. These overlapping effects cannot be added.

| Change to G6 | @1 | @4 | @16 | Δ @1, points |
|---|---:|---:|---:|---:|
| Give the 116 reversed timeout/proof labels +1 | 31.14 | 52.58 | 73.44 | +0.42 ± 0.54 |
| Give all 883 rival refutations +1 | 31.79 | 53.77 | 73.70 | +1.07 ± 0.34 |
| Set all 12,762 double wins to a tie | 31.17 | 52.65 | 72.14 | +0.46 ± 0.31 |
| Remove the cycle penalty | 30.94 | 52.00 | 73.18 | +0.23 ± 0.27 |
| Remove the fork penalty | 32.75 | 54.79 | 74.22 | +2.03 ± 0.46 |
| Match G0 competing-pair spread | 30.81 | 51.42 | 70.31 | +0.10 ± 0.10 |

The last check addresses an independent GPT-6.3 Astra objection.
The board SD includes choices that cannot compete. Adding any
constant to an event alone in both of its rank menus never changes a
within-menu difference. Yet it can change the board SD arbitrarily.
Instead count every unordered pair in each original rank menu.
For a menu of m logits, expanding squares gives
Σᵢ<ⱼ (zᵢ−zⱼ)² = m Σᵢ (zᵢ−mean z)². Sum, divide by the total
pair count and take the square root. At board SD 5 this averaged
6.31 for G0 and 6.08 for G6. Matching it per board did little.
This controls one scale statistic. Actual menus shrink along a search.

The study has no fixed dense **outer** grader or sweep over gradient
estimators. Flat samples at G0 but projects at its evolving rule.
The step size ignores gradient magnitude. The comparisons measure
these particular algorithms. They cannot exclude better static or
adaptive grading. The stronger direct neural controls make the much
larger opportunity clear. Learn from the entire solution structure.

## Accounting and recovery

The restored checkout held the protocol and no result or activation
cache. Recovered the unfinished checker from session history. Rebuilt
the pinned Qwen dictionary on the M5 Max. All input, source, weight
and activation hashes matched 54F. Re-executed the frozen protocol
once. The earlier invocation was interrupted in the session record.
Its outcome and cost are unknown. This is a recovery on the same
keys, with no claim of an independent replication.

* Each source procedure used 96 solvers and 7,680 outer starts,
  each capped at 232 assignments. Identical starts were shared across
  procedures. The 26,880 executed starts used 5,365,777 assignments
  with 10,436 verified wins. Live used 1,523,351 assignments,
  Wins 1,520,388. Source and reset lessons used 9,265 and 17,129
  paired contests, 1,024,502 and 2,126,342 assignments. All
  13,960 and 28,448 successful continuations passed literal replay.
* The 46 test arms used 301,056 starts and 78,694,883 assignments.
  All 102,182 successful searches passed the route check, counting
  repeated calls. G6 used 1,631,957 assignments, Raw 1,470,932,
  Extra 6,587,969. A failure of the independent check aborts before
  saving. Saved masks and digests support recounts. Checking individual
  routes again requires execution.
* Extraction took 26.72 s for 104,976 frozen positions, charged once
  per logical Qwen user. The protocol took 189.91 s including 3.34 s
  compilation, 0.13 s feature preparation, 11.62 s source training,
  89.62 s resets and 85.19 s tests. Deep and Raw fits took 42.99 and
  39.29 s respectively across all resets. Test setup shared 9.59 s,
  plus 1.37 s for linear Qwen features. G6 scoring/search/replay took
  0.01/1.34/0.04 s, Raw 1.47/1.45/0.06 s, Extra 0/5.41/0.14 s.
  The additional diagnostic used 36,864 starts outside the lock.
  No equal-time or equal-FLOP claim.

From the repository root run
`python -m research.llm_rsi.phase3.shuttle_ruler_check` with NumPy.
For a new execution use a copy without either 9378 JSON, the [model
setup](CYCLE0.md), Python 3.12, MLX 0.32.5, mlx-lm 0.32.2, NumPy
2.5.5 and Torch 2.15.0. Use one CPU thread and run
`research.llm_rsi.phase3.shuttle_model`, then `shuttle_ruler_trial`
and `shuttle_ruler_diagnostic` in that package. The diagnostic reads
its saved result when present.
