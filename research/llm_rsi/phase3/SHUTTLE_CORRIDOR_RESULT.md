# 54K · Better first attempts at a high cost

One public training school, two fixed networks, 192 fresh boards.
The [plan and proof](SHUTTLE_CORRIDOR.md) preceded the run at
`e0e808a9`. [Measurements](shuttle-corridor-9381.json) ·
[independent recount from masks](shuttle_corridor_result.py).

With Qwen inputs, requiring each token to have one coherent path
raised first-attempt success from 51.30% to 60.12%. Four cheap
attempts reached 75.39% and took about a quarter of the time.
Even one path sweep cost more than those four attempts in this run.

| Ranking | Test | @1 | @4 | @16 | D* at 1 | Seconds |
|---|---|---:|---:|---:|---:|---:|
| Uniform | Links | 29.13 | 51.58 | 66.67 | 140 | 6.63 |
| | One sweep | 31.84 | 53.38 | 67.71 | 140 | 12.18 |
| | Delete | 37.60 | 57.20 | 75.52 | 140 | 39.33 |
| | Rank + axis | 39.62 | 59.68 | 74.48 | 148 | 112.66 |
| | Path | 45.02 | 63.38 | 80.21 | 148 | 39.36 |
| | Links ×4 | 51.27 | 68.07 | 80.21 | 148 | 9.72 |
| Qwen | Links | 51.30 | 74.53 | 89.58 | 148 | 7.95 |
| | One sweep | 52.34 | 75.16 | 92.71 | 148 | 13.43 |
| | Delete | 55.37 | 76.89 | 91.15 | 148 | 40.54 |
| | Rank + axis | 56.48 | 77.28 | 90.62 | 148 | 113.89 |
| | Path | 60.12 | 80.07 | 94.79 | 152 | 40.57 |
| | Links ×4 | 75.39 | 90.12 | 97.40 | 156 | 11.02 |
| Numeric | Links | 51.27 | 73.60 | 88.54 | 148 | 7.90 |
| | One sweep | 53.29 | 75.50 | 89.58 | 148 | 13.41 |
| | Delete | 57.36 | 79.20 | 94.27 | 148 | 40.52 |
| | Rank + axis | 59.02 | 80.95 | 95.83 | 148 | 113.84 |
| | Path | 62.08 | 82.99 | 95.31 | 152 | 40.56 |
| | Links ×4 | 75.00 | 88.84 | 96.35 | 156 | 10.87 |

Rates are percentages. Each attempt gets 2H assignments. Links ×4
unions four attempts, each with its own cap, so its @16 uses 64
searches per board. Seconds charge preparation per board once,
including the neural pass when used, and all searches. Shared work
is charged to each arm. They exclude compilation, training, board
generation and independent replay. Timings are single observations.
The two fits used 628,951 event scores each and took 9.75 and 6.39 s
respectively. Qwen also uses a frozen 104,976-position dictionary.

## What improved

* Path removed 11,769 of the 207,858 events left by Links. All boards
  reached closure, with a median of 22 sweeps and maximum of 62.
  Inference used only whether a pair could coexist in **either**
  order. The proof checked both orders separately.
* Path and Delete used identical remaining swaps and neural inputs.
  Remembering incompatible pairs contributed 7.42 ± 0.96 points
  @1 with uniform ranking, 4.75 ± 0.95 with Qwen and 4.72 ± 0.83
  with numeric inputs. The rest of the effect includes rescoring on
  the smaller graph. The full gains over Links were 15.89 ± 1.38,
  8.82 ± 1.40 and 10.81 ± 1.29 points.
* Qwen Path solved 14 boards in 16 attempts where Qwen Links had
  no success and lost four. Against four restarts the same counts
  were two gained and seven lost. At H=164, Qwen Path reached
  only 13.54% @1 against 14.32% for Links. Numeric Path led Qwen
  Path by 1.95 ± 1.20 points overall. No positive attribution to
  the pretrained features follows.

Errors are paired standard errors over boards within the eight
equally weighted levels, conditional on the trained networks.
This gives no uncertainty across training seeds. All 39,216
successful searches passed literal replay at runtime. There were
82,944 searches and 20,076,122 assignments of 24,883,200 allowed.
The compact record preserves masks and witness digests. The recount
can check rates, budgets, repeated trials, summaries and sources.
It cannot replay a word from a digest.

This is a fixed verifier and a poor trade for restarts on this panel.
The next question is whether its proofs can teach a cheaper rule
to obtain new evidence during improvement. No sealed exam.
