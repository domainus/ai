# 46E · A reliable accusation on selected jobs

[Forecast and proof](FACTOR_SQUARE.md) · [9255 readings](factor-square-9255.json).
The midpoint test is accurate enough to try as a teacher. It
gets a chance to speak only when the compiler finds a shorter
alternative. This test measures precision on that subset.

Of 768 jobs, initial Qwen lost to an exact solution 348 times.
Eight ordinary tries found a strict improvement on 246. Of the
246 accusations, 234 pinpointed a wasted addition on the greedy
path. The test thus found 234 of 281 wasted additions on those
jobs and 234 of 383 overall. Each job could produce only one
accusation. Qwen G6 had 208 correct out of 216. Both forecasts
held. BP itself produced far fewer failures to study.

## Which greedy choice cost an addition?

Counts of correct diagnoses on the *same* strict losses per row.
Missing takes the first choice absent from the cheaper program.
Skip drops redundant additions from that program on each suffix.
BP also tries one new completion per midpoint. Exact got every
case right. Calls counts only BP midpoint recomputations. Seconds
include all diagnoses, computing challengers, exact checks and
startup including any lazy compilation.

| Challenger | Greedy policy | Losses | Missing | Skip | BP | Calls | s |
|---|---|---:|---:|---:|---:|---:|---:|
| Eight tries | Qwen initial | 246 | 161 | 168 | 234 | 3.83 | 2.39 |
| Eight tries | Qwen G6 | 216 | 149 | 156 | 208 | 3.79 | 1.48 |
| Eight tries | Blend Early | 168 | 122 | 127 | 164 | 3.85 | 1.52 |
| Eight tries | BP | 34 | 24 | 25 | 26 | 3.71 | 1.48 |
| Exact | Qwen initial | 348 | 230 | 235 | 321 | 3.76 | 3.05 |
| Exact | Qwen G6 | 343 | 223 | 231 | 317 | 3.75 | 1.64 |
| Exact | Blend Early | 241 | 175 | 181 | 222 | 3.80 | 1.48 |
| Exact | BP | 65 | 51 | 51 | 53 | 3.74 | 1.54 |

## Which of four predictions was wrong?

The square test has a different target. A wrong prediction
may be on a residual neither program ever visited. Every
identified square contained at least one mistake. Single counts
ones with exactly one. Random counts **all wrong readings** in
one ordinary random square per case. Pattern counts successful
attributions with the rule fixed on 9254. Active is the expected
hit percentage for uniform guessing among active edges that
could lower the defect. Reads counts edge queries in bisection,
excluding the independent replay and calls to build the greedy
path. State caching reduces new work further.

| Challenger | Greedy policy | Single | Random | Pattern | Active | Reads |
|---|---|---:|---:|---:|---:|---:|
| Eight tries | Qwen initial | 241/246 | 26 | 215 | 33.9% | 38.17 |
| Eight tries | Qwen G6 | 215/216 | 21 | 189 | 33.5% | 37.98 |
| Eight tries | Blend Early | 166/168 | 15 | 152 | 33.7% | 37.90 |
| Eight tries | BP | 32/34 | 5 | 34 | 35.3% | 37.65 |
| Exact | Qwen initial | 331/348 | 72 | 294 | 34.9% | 37.22 |
| Exact | Qwen G6 | 326/343 | 77 | 299 | 34.9% | 37.24 |
| Exact | Blend Early | 227/241 | 41 | 208 | 35.2% | 37.62 |
| Exact | BP | 55/65 | 21 | 60 | 37.9% | 37.83 |

The initial eight-try group needed 12.73 new scoring states per
search on average. Its 246 rectangles contained 48,232 cells.
Even a correct attribution in one of them does not indicate the
size or sign of a useful parameter update. The comparison with
Skip also gives BP extra work. Keep a matched fixed test writer
and direct BP as controls when training a successor. Public
development and diagnostic keys 9254 and 9255 are retired.

## Review correction · separate assistance from self-diagnosis

The independent Gemini 4 Neon reviewer identified a genuine
proof gap in the lower bound of Theorem 2. Crossing a bridge
without routing to its endpoint can leave a pair of errors on
the discarded side. The revised proof commits that whole path.
A regression test shows three defects before this step and
one after. The quantitative part of Theorem 1 is useful only
at small uniform errors. For binary readings a single nonzero
defect makes those numerical bounds trivial.

The original eight-try experiment tests a deterministic greedy
path against the policy's ordinary stochastic implementation
with peeling. BP also keeps message state in ordinary runs.
And **all** BP prefix estimates there use an external fixed
algorithm, even on Qwen traces. No hidden oracle is used for
selection, but this is assisted diagnosis.

[Post-review check](factor_matched.py) on the same public tasks,
[fresh tapes](factor-matched-9255.json). Compare one ordinary
compile to eight others with identical settings. Estimate each
midpoint using Skip or the cheaper of Skip and a fresh compile.
Use the same tape for the two suffix solvers at the same midpoint.

| Policy | Opportunities | First absent | Skip | Same compiler | BP |
|---|---:|---:|---:|---:|---:|
| Qwen initial | 155 | 109 | 116 | 126 | 142 |
| Qwen G6 | 64 | 45 | 45 | 46 | 59 |
| Blend Early | 79 | 59 | 61 | 66 | 72 |
| BP | 51 | 42 | 43 | 46 | 46 |

The matched Qwen G6 procedure got 71.9%, just one more hit than
Skip. The proposed test for assisted diagnosis would fail on
unaided G6. Neither the frequency of opportunities nor the
size of the gain survives unchanged. Measure suffix solver work
separately from replay, since 46D's doubled comparator replayed
the chosen answers again. Its wall time is no proof of faster
inference. That study's conditional wrong-choice rate among
decisive rows was 3.94% for BP versus 2.21% overall.
