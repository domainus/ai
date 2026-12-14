# 46D · A fixed compiler clears the old frontier

[Method and forecast](FACTOR_FORK.md) · [public results](factor-fork-9253.json)
· [run](factor_fork_trial.py).

**Stronger control, no RSI claim.** On 144 new jobs the fixed
solver used 3.61 s for 2,304 programs including symbolic replay.
It met the 96-try reference in 2,149 attempts. The best doubled
control did so in 1,163, a gap of 42.80 points against a 15-point
forecast. It took 5.25 s for 4,608 programs with an extra replay
of the 2,304 retained ones. Wall times varied across runs and do
not measure equal FLOPs. BP used 90,226,665 message updates and
25,706,596 free candidate evaluations. All emitted programs passed
symbolic replay. Internal and checked budget hits agree exactly.
The reference is a feasible program, **not** a certified optimum.

## 9253 · larger jobs

Percent success at each attempt budget. D* is the largest input
count meeting 50%, separately at each k. Excess is mean number of
additions above budget. Negative is better than the reference.

| Policy | @1 | @4 | @16 | D* | Excess | s |
|---|---:|---:|---:|---|---:|---:|
| Qwen G0 | 17.49 | 29.59 | 40.97 | 12/12/16 | 1.888 | 2.18 |
| Long reward | 36.37 | 50.53 | 64.58 | 12/20/28 | 1.007 | 1.94 |
| 46C G6 | 25.91 | 38.08 | 49.31 | 12/20/20 | 1.392 | 2.30 |
| Average 96 | 33.03 | 45.53 | 56.25 | 12/20/24 | 1.060 | 2.17 |
| Scarce 24 | 31.51 | 55.04 | 75.00 | 12/24/28 | 1.101 | 2.11 |
| Blend Early | 36.76 | 61.36 | 79.17 | 12/24/32 | 0.990 | 2.32 |
| BP | 93.27 | 96.76 | 98.61 | 32/32/32 | -0.359 | 3.61 |
| Initial only | 40.15 | 53.80 | 63.89 | 16/24/24 | 0.823 | 2.14 |
| One initial | 89.97 | 95.02 | 97.92 | 32/32/32 | -0.262 | 3.52 |
| Three later | 93.10 | 96.68 | 97.92 | 32/32/32 | -0.407 | 6.68 |
| Scarce ×2 | 43.36 | 66.77 | 83.33 | 16/28/32 | 0.776 | 5.68 |
| Blend Early ×2 | 50.48 | 72.64 | 86.81 | 24/24/32 | 0.665 | 5.25 |

One later update retained most of the gains of three. Initial BP
alone froze the surviving messages after the first free choice.
Recomputing them mattered more than a longer initial pass. This
is an *inference* loop. We designed it. It never learned a rule
for improving itself. The ladder ends at 32, so it cannot
distinguish the three continuing policies on D*.

## 9252 · smaller jobs with exact answers

We tested 1,024 rows. On 448, all three first choices attained
the same minimum. On each row we finished all three options four
times. Exact gives the percentage of those 12,288 completions
that were optimal conditional on their first choice. The next
three columns give the percentage of **wrong first choices** after
scoring by one completion, the best of four, or mean length.
Break ties uniformly in expectation. Set misses count rows where
one completion failed to recover the entire set of optimal choices.
Extra is mean number of unnecessary additions per first completion.

| Policy | Exact | One | Best | Mean | Set misses | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Qwen G0 | 70.08 | 8.30 | 4.52 | 3.53 | 521 | 0.312 |
| Long reward | 82.93 | 4.69 | 3.58 | 3.63 | 332 | 0.174 |
| 46C G6 | 78.31 | 6.04 | 4.43 | 4.31 | 412 | 0.220 |
| Average 96 | 83.28 | 4.98 | 4.20 | 4.17 | 351 | 0.169 |
| Scarce 24 | 78.15 | 6.27 | 3.86 | 3.53 | 418 | 0.222 |
| Blend Early | 83.64 | 4.52 | 3.03 | 3.03 | 327 | 0.159 |
| BP | 91.71 | 2.21 | 1.53 | 1.42 | 187 | 0.081 |
| Initial only | 85.95 | 4.43 | 3.45 | 3.29 | 284 | 0.144 |
| One initial | 87.26 | 3.71 | 2.75 | 2.56 | 257 | 0.124 |
| Three later | 94.40 | 2.02 | 1.27 | 1.24 | 142 | 0.058 |

The second forecast held too. BP cut excess below Scarce and
Blend Early. But averaging four answers lowered the wrong-choice
rate while **raising** set misses from 187 to 247. If the task is
to teach all acceptable choices, use a different metric.

## What changed since 46C

The independent Gemini 4 Neon review of 46C correctly points out
that even the first rule, near the peak of fidelity, performed
about like a comparison that ignored cost. A fall in fidelity
alone cannot explain that. The reviewer also found a 0.941
correlation between the Blend G6 change and Qwen's original
scores. A shift toward the pretrained preferences can explain
more than a scalar sharpening. Neither the fixed-policy bound
nor training one trajectory identifies the cause.

The public 9251 experiments included an unsuccessful alternative.
We trained a linear readout on counts of the 288 local contexts,
including an option using the kernel of Qwen's frozen last-layer
features. Even using exact first choices on 4,096 jobs, a
pairwise fit reached about 40% at one attempt but only 52% at
16 on a 48-job 9250 development slice at scale 30. Picking among
three alternatives of a **random** row differs from finding the
best pair in a large active set. These scratch fits and the early
recursive checks were development, outside the scored run.

A meaningful next test must beat the fixed message algorithm
on a harder, independent budget. It should ask whether the
system can identify errors in the **method that produces its
next lessons**, then improve that method on new learners. All
keys here are public and retired. No study opens on this result.
