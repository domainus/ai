# Search helped until the sixth draw

**Cycle 1 · negative for sustained expansion.** The search reversal
survived a blind test. Replacing the highest grade by a simple pass flag
made recursive training substantially better than training on a frozen
teacher's selected outputs. The same neural compute spent on fresh
supervised labels did much better. The initial model had already solved
most items under greedy decoding or a budget of 64 independent draws.

## Predictions versus observations

One fixed stochastic judge sometimes gave its top grade to errors.
On independent proposals from 16 initial models, ranked selection first
fell below a single draw at **six** candidates. The registered interval
was four to six. The table pools equally across 63 private prompts and
the 16 seeds. Predictions condition on the model's exact legal path
probability. The crossover interval and orderings were recorded before
training or generating the ladder.

| Search width | Ranked prediction | Ranked observed | Capped observed | Any accepted |
|---:|---:|---:|---:|---:|
| 1 | 13.01% | 13.00% | 13.00% | 44.82% |
| 2 | 16.72% | 16.77% | 19.16% | 69.46% |
| 3 | 16.80% | 16.94% | 22.37% | 83.05% |
| 5 | 13.42% | 13.52% | 25.54% | 94.58% |
| 6 | 11.45% | 11.37% | 25.48% | 96.93% |
| 8 | 8.16% | 8.29% | 26.29% | 99.09% |
| 64 | 1.90% | 2.13% | 27.13% | 100.00% |

At width eight, 10,093 of 16,128 groups contained at least one valid
program. Ranking chose only 1,337 valid programs. Capping chose 4,240.
Both accepted 15,981 winners. Of the 28,607 individual top grades, 28,057
were wrong. This is search-induced Goodhart behavior under the specified
channel. It does not estimate any real judge's error rate.

All 30 predeclared calibration comparisons and 3,584 additional cell
checks passed. These check the conditional score and sampling law. They
do not test whether the population projection predicts neural learning.
That separate prediction **failed**. The adaptive ranked arm matched
2,636 of 5,040 sign forecasts (52.30% versus a 75% requirement).
Every forecast across all five recursive arms predicted growth, so
agreement never beat the constant-positive predictor.

## What five updates bought

Each post-initialization training increment charged 22,140,518,400 dense
matrix FLOPs. A terminal deployment comprised 8,064 independent decisions
per seed. Each search control used six proposals per decision, matching
the total training-plus-deployment cost per counterfactual. A paired
frozen teacher used exactly the same labels, optimizer, KL and matrix
products as its recursive comparator. The supervised arm used 14,560
fresh labels and 224 updates per generation against 270 anchors and
18 updates in the recursive arms. This is a compute comparison. Labels,
verifier calls and wall time did not have equal budgets.

| Endpoint | pass@1 | pass@4 | pass@16 | pass@64 |
|---|---:|---:|---:|---:|
| Initial | 13.00% | 40.94% | 82.09% | 98.06% |
| Fixed ranked | 18.01% | 52.66% | 91.37% | 99.78% |
| Fixed capped | 54.35% | 94.62% | 99.91% | >99.99% |
| Adaptive ranked | 13.21% | 41.50% | 82.89% | 98.54% |
| Adaptive capped | 57.08% | 95.85% | 99.99% | >99.99% |
| Frozen adaptive capped teacher | 32.44% | 76.72% | 98.67% | 99.97% |
| Inference only, capped | 25.84% | 65.86% | 95.25% | 99.42% |
| Privileged search | 53.37% | 90.14% | 99.04% | 99.84% |
| Privileged recursive training | 71.79% | 99.19% | 99.99% | >99.99% |
| Supervised | 99.05% | >99.99% | >99.99% | >99.99% |

All fixed-capping increments on all four pass metrics passed the paired
test after Holm correction. The last pass@64 gain was only **0.0023
percentage points**. Only 11 of 1,008 seed–prompt pairs started below
50% discovery probability at that budget. Both capped arms covered those
11 by the endpoint, with no net losses. Neither passed any of its five
coverage-increment tests. Adaptive capping also missed the third and fourth
pass@64 tests. Fixed capping passed 36/50 comparisons and adaptive capping
34/50. The registered gate requires every comparison.

At width 64 the endpoint acceptance gap still averaged 25.60 points
for fixed capping and 19.25 points for adaptive capping. Both failed the
10-point gate in every seed and generation. Mean token entropy retention
failed in 35/96 and 41/96 cells respectively. The minimum weight rank,
activation rank and distinctness vetoes never fired. Average normalized
valid-alias perplexity fell from 96.30% to 94.37% and 95.23%. A drop in
raw entropy alone cannot establish representation collapse.

## What can be said about capability

The strongest registered discovery test had **no eligible items**.
The minimum initial upper bound on correct mass under order-preserving
decoders was 0.25, well above the threshold 0.01077. It cannot discriminate
these models on this ladder. An exploratory check found that endpoint
validity exceeded its corresponding initial upper bound by more than
10⁻⁶ on 8 fixed and 10 adaptive pairs, in four seeds each. All were
already covered. Adaptive capping also corrected 35 greedy paths without
losing any. A fixed positive temperature transform cannot change that
greedy behavior. This provides evidence of changed decisions on previously
accessible items. It does not demonstrate a sustained new frontier.

## Evidence and scope

- [Registered question](CYCLE1.md), [prospective clarifications](AMENDMENT.md),
  [derivation](THEORY.md), [checks](CHECKS.md) and [ledger](ledger.jsonl).
- [Training hashes](results/c1/training.json), [freeze](results/c1/freeze.json),
  [scoring receipts](access.jsonl), [summary and all pairs](results/c1/summary.json),
  [artifact hashes](results/c1/receipt.json). The private ladder is retired.
- A GPT 6.3 Astra post-run audit independently matched 2,945 hashes,
  560 training selections, 640 training budgets, 896 scored cells, 1,936
  weight spectra and all 100 corrected decisions. It reconstructed recorded
  results without calling the oracle again. The primary pipeline itself
  repeated both training and scoring in fresh processes.
- Gemini 4 Neon independently reproduced the polynomial and basin checks.
  It identified limited power, the zero-probability entropy edge case and
  the ambiguity of using raw entropy. In the 656 actual checkpoints a
  worst-case logit range bound was 13.563 before floating-point error,
  from √32 times the largest norm of a difference of two output rows
  multiplied coordinatewise by the final RMSNorm gains. No alias underflow
  occurred. The recorded mean grade refers to the original unmodified grade.
- This is a 24,224-parameter autoregressive transducer with a simulated
  verifier, a short instruction language and one fixed test ladder. None
  of these numbers establishes large-language-model self-improvement.
