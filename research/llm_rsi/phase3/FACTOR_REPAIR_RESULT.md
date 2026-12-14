# 46F · A correct diagnosis rarely changed what the student did

[Design](FACTOR_REPAIR.md) · [public training and readout](factor-repair-9258.json)
· code and forecast at `6dd32140`. One training trajectory. No
sealed experiment. **Stop this branch before self-training.**

In training, 130 of 384 programs lost to eight independent tries.
Vetoing the estimated mistake shortened 99 of them. Testing every
eligible veto found 996 improvements among 12,481 attempts, across
203 programs. The successor trained on those 99 selected
examples did much better at fixed search work than the one
trained on every winning index. But dropping the verification
step left almost the same student performance. A fixed rule
using the original compiler's own beliefs did better still.

## What a fresh compiler gained

Each row covers 768 starts on 48 jobs. One counts improvements
from a single proposed edit with no work limit. The remaining
columns apply one extra original-search allowance. Trials is
the mean number completed. Shorter counts improvements over
the starting program. Saved counts removed additions. Pass is
the percentage meeting the independent budget. Every D* at
4 and 16 was 28, the top width.

| Rule | One | Trials | Shorter | Saved | Pass@1 / 4 / 16 | D* at 1 |
|---|---:|---:|---:|---:|---:|---:|
| oracle | — | 81.3 | 490 | 685 | 91.80 / 98.72 / 100.00 | 28 |
| cheap_belief | 9 | 18.1 | 285 | 319 | 64.84 / 80.73 / 89.58 | 28 |
| cheap_locate | 13 | 15.8 | 268 | 299 | 63.15 / 80.62 / 89.58 | 28 |
| cheap_verify | 12 | 16.8 | 267 | 297 | 63.15 / 80.21 / 89.58 | 28 |
| late | 3 | 22.8 | 261 | 287 | 62.63 / 79.34 / 87.50 | 28 |
| cheap_ratio | 3 | 21.8 | 260 | 282 | 61.98 / 78.92 / 89.58 | 28 |
| cheap_direct | 21 | 13.4 | 258 | 286 | 60.16 / 77.56 / 85.42 | 28 |
| cheap_g0 | 5 | 19.7 | 242 | 263 | 60.16 / 76.66 / 83.33 | 24 |
| alternate | 37 | 8.3 | 237 | 257 | 57.94 / 75.39 / 85.42 | 24 |
| belief | 36 | 9.2 | 237 | 271 | 60.29 / 77.56 / 89.58 | 28 |
| cheap_discount | 6 | 17.2 | 231 | 250 | 58.59 / 76.33 / 85.42 | 24 |
| verify | 79 | 5.4 | 209 | 234 | 56.51 / 76.72 / 85.42 | 24 |
| g0 | 27 | 11.8 | 206 | 227 | 56.90 / 74.74 / 81.25 | 24 |
| locate | 77 | 4.4 | 196 | 217 | 55.60 / 77.59 / 91.67 | 24 |
| direct | 80 | 4.1 | 187 | 218 | 55.73 / 76.23 / 89.58 | 24 |
| cheap_all | 5 | 9.5 | 184 | 205 | 53.91 / 76.01 / 91.67 | 24 |
| ratio | 126 | 1.6 | 164 | 192 | 52.86 / 72.98 / 87.50 | 24 |
| restart | 174 | 0.5 | 95 | 110 | 48.70 / 67.76 / 79.17 | 16 |
| all | 66 | 1.0 | 65 | 76 | 45.05 / 66.31 / 81.25 | 16 |
| discount | 63 | 1.0 | 65 | 77 | 45.05 / 66.82 / 83.33 | 16 |
| original | 0 | 0.0 | 0 | 0 | 42.06 / 63.33 / 77.08 | 16 |

* The unlimited oracle uses every veto on its particular tape.
  It is a diagnostic. Its 13,893,037,467 counters are 34.0 times
  the 408,479,950 total allowance. Restart ran to completion
  for One. Under the hard limit only 371/768 restarts finished,
  even though total unrestricted demand was just 0.11% higher.
* Against cheap Belief, cheap Verify shortened more programs
  on eight jobs and fewer on 17. The mean difference was
  −2.34 percentage points, descriptive paired SE 1.11 points
  across jobs. Against cheap Locate it won three jobs and
  lost four. Both reached 485/768 first-attempt hits. The
  one-edit margin missed even the free table, 79 versus 80.
* Cheap Verify beat cheap All by 83 starts, as forecast. Using
  every success changes which jobs count, as well as the
  distribution within each job. The discount in training
  did not fully recover the loss. This comparison does not
  identify a causal benefit of verification.

## Cost and limits

All 65,484 readout programs passed independent symbolic replay,
including 1,536 reference witnesses, 768 starts, 768 restarts
and 62,412 interventions. Zero invalid acceptances. The hidden
quality of a repair still requires running it. No claim of
predicting optimality. The reference is a feasible length,
and 16-input jobs overlap training in width only.

Cached 880 frozen prompts, 100,320 logical tokens per full
prompt set. Extraction took 35.08 s, school 9.82 s, all fits
together 4.62 s, common readout 129.13 s including verification.
These are physical shared times on M5 Max. The first direct
MLX check matched. Recomputing the two-logit difference with
FP32 readout changed it by up to 0.2464. All adapter comparisons
use that same readout. The charge model is for compiler search.
The strongest fixed comparator needs no language model.
