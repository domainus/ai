# 38E · Excluding the company helped. Rewriting the verifier stalled.

[Prediction](CROSSFIT.md) at `f93347be`, ledger 313. [Public receipt](crossfit-9144.json).
**10/11 forecasts held. Neither mode passed any of the seven advancement
checks.** One training draw, twelve fresh learner resets, 84.2 seconds.
All results are descriptive. No sealed data.

## A strong fixed alternative

At ridge .00001 the learner retained every random link on 16 panels
of three companies. Only 6.51% were correct. The potential ascent
inequality held for every hard step. With eight companies the same
hard rule at .2 also kept every original link. Here the dimension
is *below* the number of pairs, so this is outside the small-sample
sufficient condition.

| Data used to score each company | Start | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All, hard | 45.24 | 45.24 | 45.24 | 45.24 | 45.24 | 45.24 | 45.24 |
| All, soft | 45.24 | 48.85 | 50.32 | 51.22 | 51.81 | 52.22 | 52.47 |
| Other seven, hard | 45.24 | 52.49 | 60.11 | 64.94 | 69.56 | 74.61 | 76.73 |
| Other seven, soft | 45.24 | 57.96 | 65.97 | 71.17 | 74.22 | 77.44 | 78.39 |

Individual links correct in percent, public 9143. Exclusion explains
31.49 points at fixed hard assignment. The further soft gain with
exclusion is 1.66 points. A fixed algorithm can show six rising steps.

## Did the questions train a better updater?

Exact whole migrations on public 9146, after disjoint 9145 practice.
Entries give pass@1 / 4 / 16 in percent, highest rung at 50% pass@1
and acceptance minus success in points. Extra gives pass@4 / 16 / 64.
Its gap and rung use ordinary pass@1. All original masks, answers,
weight histories, packed attempts and heads' hashes are in the receipt.

| Policy | Strong | D* | Gap | Blind | D* | Gap |
|---|---:|---:|---:|---:|---:|---:|
| g0 | 29.84 / 36.54 / 41.29 | 6 | -25.47 | 29.84 / 36.54 / 41.29 | 6 | -25.47 |
| g1 | 30.18 / 36.06 / 39.96 | 6 | -24.64 | 31.86 / 37.82 / 42.04 | 8 | -25.32 |
| g2 | 32.91 / 39.81 / 44.35 | 8 | -27.33 | 32.52 / 39.53 / 44.35 | 8 | -26.96 |
| g3 | 32.81 / 39.86 / 44.57 | 8 | -27.27 | 32.75 / 39.96 / 44.94 | 8 | -27.11 |
| g4 | 32.86 / 39.79 / 44.49 | 8 | -27.47 | 32.68 / 39.67 / 44.42 | 8 | -26.88 |
| g5 | 32.94 / 39.90 / 44.72 | 8 | -27.24 | 32.83 / 39.78 / 44.57 | 8 | -27.26 |
| g6 | 32.78 / 39.74 / 44.79 | 8 | -26.99 | 32.65 / 39.69 / 44.64 | 8 | -26.77 |
| passive | 32.24 / 37.89 / 42.04 | 8 | -25.86 | 31.95 / 37.32 / 41.22 | 8 | -25.72 |
| probe | 32.95 / 39.86 / 44.79 | 8 | -27.20 | 32.99 / 39.93 / 45.24 | 8 | -27.13 |
| path | 31.21 / 36.70 / 40.92 | 6 | -25.28 | 32.06 / 37.72 / 41.96 | 8 | -26.21 |
| early | 32.78 / 39.80 / 44.87 | 8 | -27.03 | 32.65 / 39.77 / 44.87 | 8 | -26.70 |
| coldpassive | 25.21 / 30.42 / 34.45 | 6 | -20.55 | 25.37 / 30.57 / 34.52 | 6 | -20.24 |
| hard | 31.73 / 38.63 / 42.86 | 8 | -25.88 | 31.73 / 38.63 / 42.86 | 8 | -25.88 |
| cold | 29.87 / 36.24 / 40.48 | 6 | -25.09 | 29.87 / 36.24 / 40.48 | 6 | -25.09 |
| warm | 18.28 / 23.91 / 28.05 | 4 | -16.37 | 18.28 / 23.91 / 28.05 | 4 | -16.37 |
| extra | 36.41 / 41.35 / 45.46 | 8 | -25.36 | 36.41 / 41.35 / 45.46 | 8 | -25.36 |
| direct | 64.53 / 76.90 / 84.15 | 16 | -48.47 | 64.53 / 76.69 / 83.41 | 16 | -48.48 |

The forecast missed clean G1. Its gain was .34 points, below one point.
Both G6 rules reached 87.08% on individual reset links, below the
G2 rates of 87.40 / 87.21%. Probe, which keeps the G0 trajectory
and changes only the choice of questions, beat Live at @1 in both
modes and equaled or beat it on @4/16. Training on Live trajectories
with the original question rule (Path) did worse than Passive.
Live exceeded Passive by .54 / .70 points on @1 and 2.75 / 3.42
on @16. The G2 freeze matched G6 within .01 points at @1.

| Live @1 minus the strongest single-visit substitute, points | 3 | 5 | 6 |
|---|---:|---:|---:|
| strong | -0.15 | -0.06 | -0.12 |
| blind | -0.05 | -0.09 | -0.17 |

Interventions change only one new batch, with earlier data held fixed.
The experiment gives no evidence of a continuing advantage from a
more recent teacher. It cannot distinguish equality from small effects.
The gap veto failed through rejecting correct answers. Joint false
acceptance at G6 was .07% in each mode. Direct showed why the reset
alone is inadequate. An ordinary retained metric from the same
fixed-policy queries solved almost twice as many fresh migrations at
@1. The new rule must improve how that evidence is used to compete.

Run `python -B -m research.llm_rsi.phase3.crossfit_check` with NumPy,
SciPy and the project runtime to check all SQL replies against their
recorded questions and recompute rates and gates from stored bits.
It does not refit models or regenerate the questions. Exact FLOPs
and independent training-seed variance were not measured.
