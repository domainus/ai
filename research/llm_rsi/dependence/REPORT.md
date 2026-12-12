# Abstention helped on average and missed the discovery target

**The neural prediction failed.** On the fourth sealed ladder, skipping
rejected labels raised mean exact single-draw validity from 1.852% under
fallback to 3.670% at step five. It won 14 of 16 paired seeds, a
1.818-point gain (one-sided sign p=0.00209, reported separately).
Only **8 of 16** seeds made a strict discovery. The joint prediction
required 12. Neither protocol established sustained frontier growth.

## Training and transfer

The only change between these two policies is whether to use the first
proposal as a CE target when the whole panel rejects. The old-model KL
remained active. Across 72,000 slates the abstaining learner kept 15,098
targets, of which 14,292 were valid. It discarded 51 valid fallback
returns along with 56,851 invalid ones. Fallback trained on all 72,000
returns, with 13,144 correct. These come from diverging policies after
the first update. Their slates need not agree.

| Generation | Sampled pass@1 | pass@4 | pass@16 | pass@64 | Covered / 1,008 | Strict discoveries |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.47% | 0.94% | 1.86% | 3.72% | 25 | 0 |
| 1 | 1.04% | 2.01% | 3.51% | 6.39% | 47 | 0 |
| 2 | 1.30% | 2.58% | 4.69% | 8.12% | 70 | 1 |
| 3 | 2.01% | 4.04% | 6.32% | 9.53% | 81 | 3 |
| 4 | 2.63% | 5.11% | 8.18% | 12.88% | 107 | 8 |
| 5 | 3.68% | 7.20% | 11.14% | 17.03% | 150 | 14 |

At the endpoint 131 seed-prompt pairs gained coverage and six lost
it. Only 427 were initially eligible for the strict rank-based test.
Of the 14 certified, three were at length 8 and 11 at length 10.
An item can gain coverage through rank-preserving sharpening unless
the initial rank envelope excludes it. Raw coverage gains therefore
cannot replace the discovery gate. Mean pass@64 increased on each
length by 23.02, 12.01 and 4.88 points respectively.

| Step-five control | Sampled pass@64 | Covered / 1,008 | Strict discoveries |
|---|---:|---:|---:|
| Fallback, same 195 votes | 10.88% | 94 | 2 |
| Abstain, frozen teacher | 12.83% | 104 | 5 |
| Five votes, fallback | 12.02% | 94 | 4 |
| 25 votes, fallback | 10.66% | 92 | 3 |
| Inference search, 195 votes | 8.50% | 70 | – |
| Inference search, five votes | 8.60% | 73 | – |
| Perfect verifier, abstain | 19.22% | 162 | 22 |
| Full supervision | 99.98% | 1,007 | 427 |

Every arm used the common dense Transformer budget. The full-supervision
control received 14,560 public labels per step, versus 270 anchors plus
7,200 checked candidates for each noisy learner. The short rules also
change the update, so their results do not isolate filter quality.

**41/90** paired comparisons passed Holm correction, made up of 4/25
increments and 37/65 endpoint tests. The four successful increments
were pass@16 and 64 at step one and pass@4 and 16 at step five. No
increment in coverage passed. No endpoint comparison with fallback,
the frozen teacher or full supervision passed. The four sampled
pass metrics against fallback each had 14 wins and adjusted p=0.10243.
Coverage won 12 times with adjusted p=0.84494. Fifteen directional
wins would have passed in this family.

Seeds 307 and 312 had zero baseline raw distinctness. That made 12
ratios undefined. At seed 303, step two, the ratio was 0.6383. All
other diversity checks passed. The minimum ratios were 0.9803 for
entropy, 0.9877 for weight rank, 0.9059 for activation rank, 0.9763
for conditional alias diversity and 0.9564 for its collision analogue.
The failed guard alone does not establish representation collapse.

## Independently registered width boundary

Of the 1,008 initial first-65 slates, 975 contained only errors. Each
width used the same 2²² repeated simulated panels on this pool. These
are conditional noise trials, with 16 independent model seeds.

| Proposals | Predicted acceptance on errors | Sample | Hits |
|---:|---:|---:|---:|
| 63 | 9.8466% | 9.8294% | 412,273 |
| 64 | 9.9948% | 9.9802% | 418,600 |
| 65 | 10.1428% | 10.1282% | 424,807 |

All three errors were within 0.08733 percentage points. The sample
resolves the two sides at 63 and 65. The analytic model identifies 65
as the first unsafe width. The sample at 64 cannot by itself resolve
the 0.00521-point margin. The result applies to the stated count laws
and private coins. All eight initial calibration checks and all 5,504
sampling checks passed.

On the unconditioned ladder the maximum expected absolute gaps were
0.01305 at width 8 and 0.09945 at 64. The sample exceeded 0.10 in
0 and 29 of 96 cells respectively. The maximum at 64 was 19/126 in
seed 310 at generations 1, 2 and 3. Across the initial block and five
candidate deployments, the decision became certain on average after
73.66 calls on wrong programs and 140.78 on correct ones. In training
46,709,601 calls would suffice for this stopping rule. All 112,320,000
were actually executed and charged.

## Evidence

[Plan](CYCLE4.md) · [moment bounds](BOUNDARY.md) · [projection](PREFIX.md)
· [review](REVIEW.md) · [training](results/training.json)
· [freeze](results/freeze.json) · [access](access.jsonl)
· [receipt](results/receipt.json) · [results](results/summary.json)

Fresh processes reproduced the 896 training and evaluation slots and
the pressure files. A GPT 6.3 Astra reviewer independently checked
2,720 training and 1,427 scoring files, all 1,792 access receipts,
the 7,870,464 saved trajectories, training masks, noise codes and
paired statistics. No discrepancy was found in that audit. The
[transition experiment](../exploration/CYCLE5.md) had already been
registered before reading these scores.
