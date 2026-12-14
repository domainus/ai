# 46A · Weight updates improve Qwen's compiler, a fixed recipe still wins

[Public design](FACTORS.md) · [data and messages](factor-trial-9238.json)
· [training](factor_trial.py). One trajectory. No updater changed.

Training Qwen from its own verified program lengths raised pass@1
by **12.04 points**. Both forecasts held. On the five widths above
the training range it went from 7.50 to 19.49%. Yet its 50%
frontier remained 12 inputs. At four tries the frontier advanced to
16, with just 50.24% at that width. The simple alternative of training
a 288-entry table starting from a hand policy reached 39.03% overall
and 31.17% above the training widths at one try. Retain it as a control.

| Policy | @1 | @4 | @16 | Frontier 1/4/16 | Extra adds | Candidates | Seconds |
|---|---:|---:|---:|---|---:|---:|---:|
| start | 15.89 | 28.46 | 43.75 | 12 / 12 / 20 | 2.013 | 28,427,206 | 2.50 |
| scale | 18.62 | 29.05 | 35.94 | 12 / 12 / 16 | 1.801 | 28,581,693 | 2.49 |
| both24 | 33.79 | 54.29 | 73.96 | 12 / 20 / 32 | 1.031 | 28,873,151 | 2.57 |
| both96 | 36.20 | 48.49 | 58.33 | 16 / 20 / 28 | 0.983 | 28,832,262 | 2.56 |
| scarce24 | 31.97 | 56.12 | 80.21 | 12 / 20 / 32 | 1.087 | 27,619,204 | 2.57 |
| scarce96 | 31.51 | 45.93 | 59.38 | 16 / 16 / 24 | 1.044 | 27,513,389 | 2.55 |
| average24 | 34.21 | 57.01 | 77.08 | 12 / 20 / 32 | 0.995 | 28,508,708 | 2.59 |
| average96 | 37.73 | 51.71 | 62.50 | 16 / 20 / 28 | 0.938 | 28,490,820 | 2.67 |
| mass24 | 22.27 | 29.91 | 35.94 | 12 / 12 / 16 | 1.421 | 27,683,151 | 2.72 |
| mass96 | 22.72 | 25.37 | 27.08 | 12 / 12 / 12 | 1.409 | 27,634,892 | 2.87 |
| dual24 | 21.88 | 32.99 | 43.75 | 12 / 12 / 16 | 1.485 | 27,897,980 | 2.76 |
| dual96 | 24.02 | 28.72 | 30.73 | 12 / 12 / 12 | 1.409 | 27,933,371 | 2.72 |
| count8 | 14.32 | 26.84 | 42.19 | 12 / 12 / 20 | 2.227 | 28,265,957 | 2.68 |
| qwen | 27.93 | 38.32 | 47.40 | 12 / 16 / 20 | 1.230 | 28,197,770 | 2.64 |
| step16 | 22.36 | 34.56 | 44.79 | 12 / 12 / 16 | 1.536 | 28,027,547 | 2.85 |
| step32 | 25.42 | 35.67 | 44.27 | 12 / 12 / 20 | 1.364 | 28,108,887 | 2.54 |
| step48 | 28.42 | 40.46 | 48.96 | 12 / 20 / 20 | 1.281 | 28,422,418 | 2.58 |
| step64 | 28.97 | 41.07 | 49.48 | 12 / 20 / 20 | 1.243 | 28,442,189 | 2.57 |
| step80 | 29.17 | 41.29 | 48.44 | 12 / 20 / 20 | 1.227 | 28,317,636 | 2.52 |
| free | 21.68 | 30.92 | 39.58 | 12 / 12 / 16 | 1.533 | 28,029,187 | 2.61 |
| table | 25.26 | 41.86 | 57.81 | 12 / 16 / 20 | 1.299 | 28,123,480 | 2.55 |
| blend | 35.16 | 57.06 | 77.60 | 16 / 20 / 32 | 0.985 | 29,079,806 | 2.66 |
| direct | 39.03 | 61.60 | 79.69 | 16 / 24 / 32 | 0.909 | 28,925,275 | 2.58 |
| random | 23.01 | 37.22 | 52.08 | 12 / 16 / 20 | 1.557 | 27,628,935 | 2.54 |

Each line includes 3,072 attempts. Pass rates are percentages.
Extra adds is mean length minus the feasible reference. Candidates
counts choices scored in stochastic steps, excluding forced steps
and the scans to detect them. Seconds cover deployment with replay,
including the shared task generation repeated for each arm.
All 73,728 programs replayed. All 20,015 programs within budget
were valid. The internal acceptance gap is zero. Recomputed all
rates and excesses from individual lengths and replayed all 192
reference programs. Budgets may be beaten. Variance in the reference
builder can move whole rungs, including the rise from 24 to 28 for
Qwen. No inference about globally shortest programs.

### What changed

Start and Scale use Qwen's initial answers. Training the table
from the same answers gives Table. Random permutes only the adapter
changes. Qwen outscored Random at one attempt and lost at 16.
Free uses ordinary unprojected LoRA with its own rate. The table
started at Both24 (Direct) outscored the LoRA residual on the same
start (Blend) at all three retry budgets. Direct lost by half a
point at 16 to Scarce24. None of these small single-chain contrasts
establishes a reliable ordering.

In [the fixed rules](factor_search.py), Both, Average and Scarce
use reciprocal geometric mean, arithmetic mean and maximum of
the two other counts. For focal count $d$ and alternatives $a,b$,
Mass uses $d^2/(d^2+a^2+b^2)$ and Dual uses $d/(d+a+b)$.
Count uses unit credit. The suffix is the score scale. The
reference uses three of these rules at another scale. They
can benefit from the choice of budget. Compare raw length too.

### Compute

Qwen3-4B on the M5 Max took 13.02 s for the frozen extraction,
including load and one direct validation batch. MLX produced
identical Yes and No logits by both paths for the 16 checked
prompts. The FP32 readout's largest absolute Yes–No difference
from BF16 across 288 prompts was .2372 logit. All trained and
starting arms use the FP32 readout where applicable. Reusing
frozen inputs avoids reprocessing 26,496 tokens on every update.
It is specific to this last-layer adaptation. No tensor is public.

Each fit used 36,864 replays from 4,608 training jobs and
20.61–21.40 million candidate evaluations. Fit wall times in
order Qwen, Free, Table, Blend, Direct, Random were
10.61, 6.44, 6.54, 6.64, 6.03 and 5.31 seconds. Order and warmup
affect these times. Including reference generation and deployment,
the trial took 112.06 s after model extraction and native build.
The controls match samples and steps, not FLOPs. Six focused
tests include exact small optima, whole-path gradient differences
and the dense weight-update identity.

This shows ordinary learning with exact feedback. The next test
will erase the solver and ask whether a better way of using its
mistakes survives the reset. No sealed access.
