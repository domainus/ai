# Phase II · Trial 1 · What the judges taught

**Negative.** Five rounds of filtered gradient training raised the
one-draw success estimate from 3.12% to 3.34%. With 64 attempts it
went from 54.19% to 53.14%. We found no sustained expansion of the
held-out frontier. The 64-attempt estimate is too imprecise to
establish a decline. No mechanism qualifies as VERIFIED.

The clearest failure happened in the teaching data. Across 61,440
public queries, the updating proposer supplied **420 more accepted
programs** than the frozen proposer. It supplied **422 more wrong
answers and two fewer correct answers**. Both used the same query
schedule, judges, exploration and replay. This is a comparison
of realized counts, with no test of the cause.

[Registration](TRIAL1.md) · [pre-fit vetoes](PREFIT.md) ·
[decisions](trial1/results/decisions.json) ·
[independent audit](trial1/review.md) · [reproduce](EVIDENCE.md)

## What ran

Each of 16 paired seeds started with a separate 56,790,528-parameter
causal Transformer and three separately trained neural judges on one
RTX 5080. The model generated postfix arithmetic programs. Syntax
constrained the available tokens. A separate deterministic executor
checked the intermediate integers and final answer. The 96 sealed
problems used two large cards each, with 24 problems at each arity
from five through eight. Public data used at most one large card.
[Exact solution density](EXAM.md) ranged from 0.000866% to 0.4083%
of syntax-valid programs.

Each recursive update generated eight proposals per public query.
The guard kept the first program with three positive judges or
two positives and a successful one-in-three coin. Each update took
16 full-gradient AdamW steps on 4,096 rows of filtered programs and
worked examples. From round two, 256 slots replayed past worked
examples. All nine arms shared the starting weights within a seed.
The panel stayed frozen. Only public oracle selection had access
to exact answers when choosing which proposals to teach.

## A · Shared errors predicted risk, with a miss near the limit

The three judges' pairwise false-positive correlations on 190,465
initial wrong attempts at the original .50 cutoff were .603, .610
and .639. Averaging the three correlations within seed then across
seeds gave .622. All three dependence tests passed in 16/16 seeds
(Holm-adjusted $p=.00121$ each). On a given task, a pair passed
the same wrong draw **2.99 percentage points** more often than two
distinct wrong draws. The pooled triple multiplier is sensitive
to task mix. The [within-task check](trial1/review.md#what-the-numerical-audits-changed-in-interpretation)
found a 3.50-fold ratio using distinct indices.

The guard's false-positive and false-negative rates below condition
on one wrong or correct draw respectively. $W_N$ is the probability
of admitting a wrong winner per search. $A_N$ counts any admission.
$Q_N$ counts correct returns including the first-draw fallback.
The cliff is the first **tested** width with $W_N>10\%$.

| Initial guard | FP | FN | $W_8$ | $W_{64}$ | $A_{64}$ | $Q_{64}$ | Cliff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original .50 | 5.73% | 80.81% | 20.70% | 37.42% | 41.78% | 5.01% | 4 |
| Rotated .50 | 5.71% | 80.24% | 20.87% | 37.80% | 42.15% | 4.98% | 4 |
| Original .70 | 1.15% | 96.03% | 4.49% | 9.83% | 11.29% | 3.57% | >64 |
| Rotated .70 | 1.15% | 95.00% | 4.60% | 10.23% | 11.70% | 3.57% | 64 |

* **Prediction from new draws.** The [pair-intersection law](SEARCH.md)
  estimates admission from the sum of pairwise pass probabilities
  divided by three. On the original .50 panel, fitting on draws
  1–64 predicted a cliff at 4 and $W_{64}=35.26\%$. Conditional
  independence predicted 8 and 23.69%. Draws 65–128 gave **4 and
  37.01%**. At rotated .70, both forecasts missed the crossing.
  They predicted 9.34% and 5.79% against 10.38% observed. These are
  held-out draws on the same tasks. Full-pool numbers above use all
  128, so the two estimates need not coincide.
* **Attribution.** The strict rotated rule missed the safety limit
  and failed to demonstrate an accuracy lift. Three of five shift
  tests passed. Rotation alone won 6/16 seeds. Averaging over new
  admission coins on the same votes attributed +26.98 points of
  risk reduction to the cutoff and −0.19 to presentation. With
  individual error counts fixed, initial rotated .70 risk at width
  64 could range from 1.32% to 11.96% across arrangements. Only
  **5/16** seeds met all five [coupling predictions](COUPLING.md),
  below 12 required. Failures in order were 0, 0, 7, 4, 0.
  [All six sets of bounds](trial1/coupling.json) are conditional,
  with no access to the extremal arrangements in deployment.
* **Goodhart test.** In native ranked search the first measured
  decline in validity with rising confidence was from 32 to 64.
  Confidence rose from .5104 to .5249. Validity moved from 5.016%
  to 4.981%. The decline had 9/16 wins and adjusted $p=1$.
  We cannot claim a statistically established reversal.

## B · Front-loading did not win

Early used 768, 768, 384, 0 and 0 hot queries per round. Late
reversed that schedule. Each spent 15,360 high-temperature
proposals and 30,720 changed presentations per seed. Timing tests
the joint change in temperature and judge input order.

| Early round | pass@1 | pass@4 | pass@16 | pass@64 | Two-hit coverage | Greedy |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 3.12% | 10.53% | 28.46% | 54.19% | 49.61% | 6.84% |
| 1 | 3.27% | 10.83% | 28.57% | 54.16% | 48.18% | 6.25% |
| 2 | 3.35% | 10.96% | 28.84% | 54.20% | 48.76% | 5.79% |
| 3 | 3.26% | 10.80% | 28.28% | 52.79% | 47.07% | 6.18% |
| 4 | 3.39% | 10.98% | 28.57% | 53.73% | 47.72% | 6.58% |
| 5 | 3.34% | 10.82% | 28.21% | 53.14% | 47.20% | 6.25% |

At round five early minus late was −0.10, −0.27, −0.58 and
−0.61 percentage points for the four retry budgets. Early won
5, 6, 6 and 7 of 16 pairs. All four adjusted $p$ values were 1.
These directional tests cannot establish that late is better.

## C · Only the search comparisons produced wins

| Other policy at round five | pass@1 | pass@4 | pass@16 | pass@64 | Two-hit coverage |
|---|---:|---:|---:|---:|---:|
| Late | 3.44% | 11.10% | 28.79% | 53.75% | 48.50% |
| Fresh supervised | 3.04% | 10.26% | 27.60% | 52.79% | 47.53% |
| Repeated supervised | 3.35% | 11.06% | 28.83% | 53.86% | 48.63% |
| Frozen proposer, trained student | 3.41% | 11.07% | 28.89% | 54.02% | 48.76% |
| Frozen ranked search | 5.11% | 10.13% | 22.59% | 48.58% | — |
| Frozen guarded search | 3.96% | 9.44% | 25.53% | 52.24% | — |
| No replay | 3.46% | 11.15% | 28.64% | 53.17% | 47.07% |
| Original displays | 3.42% | 11.07% | 28.62% | 52.95% | 48.05% |
| Always teach top rank | 3.57% | 11.25% | 28.66% | 53.21% | 48.18% |
| Public oracle selector | 3.40% | 11.10% | 29.00% | 53.90% | 49.87% |

Each training arm spent 78,185,785,982,976 nominal causal GEMM FLOPs
per update. Amortizing over one 96-task service with panel scores
buys frozen search widths 641, 161, 41 and 11 respectively at
round five. The [contract](TRIAL1.md#matched-service-budget) matches
dense computation. It excludes runtime, labels and optimizer work.
Search uses more than 128 raw draws so two-hit coverage does not apply.
The oracle selects the first correct public proposal where possible.
This bounds available correct teaching on its own slates only.

* **0/26** growth and greedy tests passed. Early beat fresh supervision
  at 64 attempts by 0.35 points, short of the 0.50-point margin. It
  trailed repeated supervision and the frozen-proposer student.
  **0/15** ablation comparisons passed.
* **3/23** matched comparisons passed. Early beat ranked search at
  16 and 64 attempts (both 15/16, adjusted $p=.01842$) and guarded
  search at 16 (16/16, $p=.00121$). Only the first of these cleared
  the [20 one-sided sampling bounds](PREFIT.md), by 0.67 points.
  None of the 68 separate two-sided bands excluded zero in the
  favorable direction. Sampled wins do not establish mean gains.
* **Post hoc, identical frozen pools.** Keeping the first scored
  candidate of every group would give 28.32% at 16 attempts.
  It beat both selectors on every seed when averaging over all
  partitions. At 64 attempts the first draw gave 53.57%, above
  ranked selection in 15 seeds and guarded selection in 16.
  At one attempt both selectors improved the mean. This separates
  the cost of selection from the effect of learning.
  [Counts](trial1/contrast_audit.json) · [derivation](trial1/review.md).
* The [prespecified shuffle check](SHUFFLE.md) passed. Replacing
  the 32 permutations with their exact conditional average moved
  a mean by at most 0.0881 points, below 0.9. Two individual
  guarded comparisons changed sign. [All eight](trial1/shuffle.json)
  retain their original decisions in the primary table.

## How a majority-correct teacher failed the hard cases

Early taught 6,202 generated programs in 327,680 training rows
(1.89%). The rest were worked anchors including replay. It taught
3,358 correct and 2,844 wrong, compared with 3,360 correct and
2,422 wrong for the frozen proposer. Candidate-level guard false
positives totaled 6,154 versus 4,737. These counts include every
proposal, whereas only the first admission can enter a gradient.

| Cards on public queries | Groups with a correct proposal | Taught | Correct | Precision |
|---|---:|---:|---:|---:|
| 4 | 8,387 | 3,720 | 2,355 | 63.31% |
| 5 | 5,449 | 1,587 | 745 | 46.94% |
| 6 | 3,681 | 634 | 198 | 31.23% |
| 7 | 2,650 | 212 | 54 | 25.47% |
| 8 | 1,917 | 49 | 6 | 12.24% |

Pooled precision cleared 50% in each round, falling from 58.19%
to 52.51%. Four-card tasks supplied 60% of admissions. Restricting
the public data to the arities in the exam gives **40.41%**.
At eight cards only six of 1,917 groups containing a valid program
taught one. [Arity and visit counts](trial1/contrast_audit.json)
identify a loss of useful training signal before backpropagation.
Even the public oracle arm failed to expand its final pass@64
relative to the initial estimate. Better selection alone has no
demonstrated guarantee of downstream growth.

## Retention and collapse

**19 of 279 veto checks failed.** In every round the rotated .70
guard exceeded 10% wrong admissions at width 64 (10.62–10.89%).
The mean absolute acceptance–accuracy gap stayed below 8.76 points.
Correct fallback answers reduce the gap without removing a wrong
admission. Early's last two training visits used original displays.
Both .70 services crossed at 64 in all five post-update evaluations.

The table uses the rotated .70 service at width 64. Fallback counts
toward accuracy and contributes zero admissions. FP and
FN use single draws. Entropy and KL are nats per live token. Unique
is the percentage of draws yielding a distinct valid program.

| Round | FP | FN | Admit | Accuracy | Wrong admission | Entropy | KL | Unique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 1.15% | 95.00% | 11.70% | 3.57% | 10.23% | 1.211 | .000 | 3.08% |
| 1 | 1.45% | 93.24% | 12.53% | 3.77% | 10.89% | 1.191 | .034 | 3.21% |
| 2 | 1.42% | 93.66% | 12.31% | 3.86% | 10.63% | 1.188 | .038 | 3.29% |
| 3 | 1.45% | 93.12% | 12.46% | 3.72% | 10.86% | 1.187 | .040 | 3.20% |
| 4 | 1.37% | 92.22% | 12.30% | 3.85% | 10.62% | 1.191 | .043 | 3.33% |
| 5 | 1.49% | 92.07% | 12.42% | 3.77% | 10.76% | 1.193 | .043 | 3.28% |

All ten retention checks failed. At 128 attempts, 762 seed-task
cells initially had at least two hits. Early lost 131 and gained
94 by round five. Coverage fell by 1.56, 1.56, 2.08 and 4.43
points on arities five through eight, failing the four rung vetoes.
Greedy solves went from 105 to 96. Among the 12 sparser problems
per arity, pass@64 went from 27.23% to 25.94%. The denser half
went from 81.15% to 80.33%.

Threshold crossings can reflect retest noise. In the separate
[48 simultaneous retest intervals](TURNOVER.md), conditional on
the trained models and tasks, the final one-draw change was
+0.219 points [+0.041, +0.398]. At 64 draws it was −1.053
[−4.880, +2.762]. The retained contribution against no replay
was −0.269 [−3.499, +2.907] and the new contribution against
initial was −0.010 [−3.960, +3.940]. **Insufficient resolution**
for either predicted benefit. [Retest evidence](trial1/turnover.json).

The diversity, entropy, KL and rank checks passed. Lowest mean
ratios to the start across visits were .980 for entropy, 1.048
for unique valid programs per draw, .998 for conditional diversity,
.9994 for any weight and .9904 for any activation. Mean forward KL
peaked at .0429 nats per live token. These measurements do not
exclude subtler changes in which problems are solved.

**Token order is unresolved.** No row cleared the availability
check. Greedy and sampled decoding disagreed on legal logits at
shared prefixes. On public programs changing batch size reproduced
the discrepancy. The [audit](trial1/review.md#secondary-calculations-and-batch-sensitivity)
keeps the failed diagnostic separate from retry performance.
The grammar and finite softmax already give every legal string
positive probability. These results measure finite-budget success.

## Scope and reproducibility

The 16 training seeds are the paired units. The 79 one-sided sign
tests use one Holm family at .05 with ties as nonwins. Ten passed.
The initial policy and 45 updates per seed each have 128 draws per
problem. Given $c$ hits in $m$ attempts, estimate pass@k by
$1-\binom{m-c}{k}/\binom{m}{k}$, then average over tasks and seeds.
For search apply it to disjoint winners within each permutation of
a 1,408-draw pool. No shuffles, tasks or repeated fits count as
extra seeds. The uncertainty statements condition on this ladder.

Two clean training and inference passes per seed matched. Two
local interpreters agreed on 11,080,704 outcomes each. Two
analyses and the release replay matched. The [transport record](trial1/TRANSPORT.md)
documents two SSH interruptions and one recovered receipt.
The [journal](trial1/access.jsonl) permanently retires this ladder.
Check the [freeze](trial1/freeze.json), [count manifest](trial1/results/manifest.json),
[review](trial1/review.md) and [ledger](../ledger.jsonl#L163-L174).
The public checkout verifies counts, decisions and provenance
without the private seed. Large training and rollout archives
remain outside Git.
