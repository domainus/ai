# 52B · A better trainer after two visits, then a plateau

[Protocol and development choices](DOCK.md) · [9343–45](dock-9345.json) ·
[operator](dock_train.py) · [reset and screen](dock_trial.py).
One public training seed, 16 fresh pupil starts, 480 transfer jobs.
No sealed access. Both modes failed all four gates.

## Which rule changed the next trainer?

Replace only the rule assigning credit in the outer batch. The inner
rule keeps learning in all the trained Qwen comparisons. If the outer
rule stops changing after visit two, the first three updates are
byte-identical to Live. The remaining three differ. At the end,
**Early beats Live by 10 successful attempts in Strong and 17 in
Blind**, out of 7,680 attempts in each mode. Neither small difference
supports a claim of harm. A much larger loss is visible against a
fixed alarm signal. In Blind that rule leads by 12.02 points at @1.
The direct Alarm heuristic by itself was far weaker there.

All cells are pass@1 / @4 / @16 in percent, followed by D* in loads.
A zero means that no tested rung passed 50%. Each row starts from
the same pupil draws. The last three rows use independent fixed search.

| Teaching rule | Strong | Blind |
|---|---|---|
| No training | 21.85 / 46.22 / 70.83 · 0/16/18 | 21.85 / 46.22 / 70.83 · 0/16/18 |
| G0 terminal reward | 18.37 / 32.98 / 48.54 · 0/14/16 | 18.37 / 32.98 / 48.54 · 0/14/16 |
| Raw Qwen | 9.87 / 15.42 / 21.46 · 0/0/0 | 9.00 / 14.68 / 21.25 · 0/0/0 |
| Live 1 | 13.98 / 25.48 / 37.71 · 0/14/16 | 14.57 / 26.28 / 38.33 · 0/14/16 |
| Live 2 | 31.15 / 51.00 / 66.46 · 14/18/20 | 29.79 / 47.80 / 62.71 · 14/16/18 |
| Live 3 | 30.86 / 50.65 / 65.83 · 14/18/20 | 29.60 / 48.17 / 63.75 · 14/18/20 |
| Live 4 | 31.08 / 50.33 / 65.83 · 14/18/20 | 30.00 / 48.71 / 64.17 · 14/18/20 |
| Live 5 | 31.43 / 51.13 / 67.29 · 14/18/20 | 30.61 / 49.61 / 65.83 · 14/18/20 |
| Live 6 | 31.63 / 51.44 / 66.88 · 14/18/20 | 30.55 / 49.68 / 64.38 · 14/18/20 |
| Early | 31.76 / 51.61 / 66.46 · 14/18/20 | 30.77 / 49.65 / 63.96 · 14/18/18 |
| Outer terminal reward | 29.87 / 48.82 / 63.54 · 14/18/20 | 30.92 / 49.79 / 63.75 · 14/18/18 |
| Outer alarm | 38.93 / 60.85 / 74.58 · 14/18/22 | 42.57 / 64.18 / 77.08 · 16/18/22 |
| Outer area | 32.93 / 54.05 / 70.63 · 14/18/20 | 31.58 / 52.54 / 68.33 · 14/18/20 |
| Self-applied table | 10.18 / 18.23 / 26.25 · 0/0/14 | 10.08 / 18.03 / 25.83 · 0/0/14 |
| Self-applied additive | 16.72 / 28.96 / 41.88 · 0/14/16 | 13.49 / 23.77 / 33.54 · 0/14/14 |
| Direct alarm | 40.44 / 60.92 / 73.96 · 14/18/22 | 25.30 / 42.24 / 57.71 · 0/16/18 |
| Direct area | 34.58 / 56.99 / 73.96 · 14/18/22 | 34.64 / 57.21 / 74.58 · 14/18/22 |
| Direct combined | 41.32 / 64.74 / 79.79 · 16/18/22 | 34.99 / 57.94 / 74.58 · 14/18/22 |
| Air | 55.53 / 72.37 / 81.46 · 18/22/22 | 55.53 / 72.37 / 81.46 · 18/22/22 |
| Wind | 62.07 / 76.92 / 84.17 · 18/22/22 | 62.07 / 76.92 / 84.17 · 18/22/22 |
| Full | 73.44 / 84.46 / 89.17 · 22/22/22 | 73.44 / 84.46 / 89.17 · 22/22/22 |

## What the experiment established

The directed update in [the trainer](dock_train.py) can align a pupil
step with feedback from a fresh trajectory. In Blind, mean alignment
with Live's own outer direction rose from .030 on visit one to .780 on
visit six. This target changes with the writer and with its pupil.
Greater agreement can reinforce a shared mistake. A visit-six promotion
needs evidence from an independent measure of solver improvement.

The public floor shift and novel solver starts test reuse within the same
warehouse generator. The split, number of walls and load counts change.
The board size, track vocabulary and scheduler do not. At the last two
rungs an average 16.48 and 17.03 loads actually moved. The fixed controls
are close between those rungs. More loads alone need not give much
extra difficulty. Full still reaches the ceiling. The control comparison
already fails among the same-budget Qwen teachers. The much lower Table
and Linear scores at their chosen learning rates do not isolate the
pretrained model's contribution.

## Work and checks

* The model cache uses 124,416 logical prompt tokens and took 49.01 s
  once. Its MLX check had zero discrepancy. The FP32 Yes minus No
  conversion differed by up to .240 logits. All trained Qwen rules
  subtract their FP32 starting logits. The frozen arrays stay local.
* Per training arm the 3,072 common inner attempts cost .294 s Strong
  or .179 s Blind. Live's 3,072 outer attempts and updates took .413
  and .263 s respectively. The direct controls need no outer training.
  Reset observations cost .097 and .058 s for 1,024 attempts per mode.
* The 7,680 test attempts cost .212 s Strong Live and .211 s Blind Live,
  versus 3.30, 5.74 and 30.73 s for Air, Wind and Full. These are solver
  calls on this implementation. Timings exclude physical replay and
  generation. Fixed search pays for full prefix propagation or stronger
  checks. It also uses a different tie law. Equal attempt counts give
  unequal work. The experiment took 88.63 s after native builds and
  feature extraction.
* Across 39 rows counting both modes and the three shared controls,
  **88,831** complete schedules reduced to 59,784 distinct job–order
  pairs. All passed independent physical replay. The signed completion
  gap and false approvals are zero. Partial paths are abstentions,
  never evidence that a job is unsolvable. A separate read of the hit
  masks reproduced all histograms, means and D* values. The public
  evidence does not measure training-seed variance.
