# Cycle 5 · Five aggregate gains with substantial turnover

**No promotion.** The [preregistered candidate](CYCLE5.md) passed 25 of
25 growth tests and 46 of 65 endpoint comparisons. It beat the frozen
teacher and every ordinary inference control. It lost to full supervision
and did not establish an advantage for local verification over judging
whole programs. All 19 failed contrasts remain in the [summary](results/summary.json).

## What grew

At each generation the public curriculum exposed one additional opcode.
The teacher sampled its first action from an equal mixture of its own
policy and a uniform proposal. A noisy panel judged that action. Only
admitted first actions, plus separate additive anchors, received label loss.
No exploration or verifier enters the following unselected evaluation.

| Generation | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Certified vs warm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.30% | 0.70% | 1.36% | 2.75% | 17 | 0 |
| 1 | 0.81% | 2.47% | 5.55% | 10.07% | 86 | 16 |
| 2 | 3.90% | 9.58% | 16.89% | 25.18% | 240 | 59 |
| 3 | 8.16% | 18.38% | 29.23% | 39.78% | 376 | 112 |
| 4 | 15.78% | 32.31% | 45.96% | 57.24% | 571 | 198 |
| 5 | 24.46% | 46.79% | 62.47% | 73.18% | 734 | 267 |

Pass estimates use the unbiased without-replacement statistic on 128
independent decisions. Covered means exact path mass implies at least
one half chance of success within 64 tries. Counts are out of 1,008
seed–prompt pairs on one ladder. The 16 seeds are the paired units.
The initial order-preserving upper bound excluded 439 pairs even
under favorable tie handling. Of those, 267 crossed the threshold
with the required margins, including 10–25 per seed. Sharpening
that preserves initial token ranks cannot explain those crossings.
This measures usable finite-budget coverage. Softmax already assigns
positive mass to all finite strings in the real-arithmetic model.

The five successive gains survived one Holm family of 90 paired
one-sided tests at 0.05. Across all 71 successes, 60 had 16 wins,
seven had 15 and four had 14. The adjusted probabilities were 0.00137,
0.00778 and 0.04808, respectively. Sample and analytic pass differences
had opposite signs in six of 1,152 paired contrasts for this candidate.
One was an increment (seed 415, generation four, pass@1). The registered
sample tests stand. Endpoint mean pass@64 gains at lengths 6, 8 and 10
were 80.93, 70.54 and 59.80 percentage points.

## What the controls establish

| Control | Endpoint pass@64 | Candidate wins after correction, out of 5 |
| --- | ---: | ---: |
| No exploration | 30.33% | 5 |
| Uniform first token | 69.13% | 1 |
| Frozen proposer, evolving student | 66.95% | 5 |
| Whole judge, first-token training | 71.86% | 0 |
| Whole judge, whole training, exploration | 71.74% | 0 |
| Whole judge, whole training, no exploration | 22.14% | 5 |
| Additive anchors only | 1.61% | 5 |
| Fully supervised challenges | 81.35% | 0 |
| Best ordinary frozen search by pass@64 | 6.68% | 5 for each of five searches |
| Exact transition judge | 73.85% | diagnostic |

Mean coverage rose by 46.23 points over no exploration, with 16/16
wins. The gain over whole-path judging at the same loss scope was
0.79 points with nine wins. The evidence supports first-action
exploration. It does not isolate a material gain from a local judge.
The frozen proposer reached 666 covered pairs against 734 for the
candidate. Both coverage and pass@64 comparisons had 14 wins and
adjusted p=0.04808.

Each trained arm used 22,140,518,400 dense Transformer FLOPs per
generation. Full supervision bought 72,800 true token labels per
generation. The candidate bought 1,350 true anchor tokens plus at
most 900 admitted first tokens. The verifier simulator used truth
to generate noisy grades. Label costs, grade costs and wall
time differ. Frozen search spent the corresponding cumulative
budget on 1+g attempts per decision. Perfect diagnostics use truth.

## Exposure and failure modes

All 640 designated first-exposure cells received at least 12 correct
targets with eight candidates. Taking seven would also have passed
on these traces (minimum 11). The [guarantee](BOUNDARY.md) concerns
the worst initial policy. Without exploration 376 cells missed eight
and 98 received zero. Across 38,400 designated slates, the candidate
had 17,705 correct hits at seven versus 17,753.34 predicted, and
19,119 at eight versus 19,207.65. All 162 simultaneous comparisons,
eight initial calibration checks and 5,184 sampling checks passed.
Across all 72,000 training slates the candidate admitted 46,754
targets, of which 475 were wrong.

All six diversity guards passed. The smallest post-initial weight
and activation rank ratios were 0.991 and 0.964. Conditional alias
diversity and collision retention reached minima of 0.910 and
0.841. The maximum absolute **expected** whole-program acceptance
gaps were 0.01306 and 0.09962 at widths 8 and 64. The corresponding
sample maxima were 0.01786 and 0.13492. At width 64 the sample gap
exceeded 0.10 in 23 of 96 seed–generation cells. At generation five
there were 67 false positives and zero false negatives among 2,016
width-64 winners. An expectation bound leaves realized risk.

## Additional audit after retirement

Coverage is not nested. Relative to the warm model there were 720
new and three lost pairs at the end. Relative to each **preceding**
generation the gains/losses were 81/12, 173/19, 184/48, 242/47 and
223/60. Reapplying the rank certificate against each predecessor
gave 16, 18, 19, 27 and 18 crossings, spanning 97 distinct pairs.
The frozen proposer had 101 distinct adjacent crossings and improved
on 393/400 individual seed–metric steps versus 391/400 for the
candidate. Of the 267 endpoint certificates against the warm model,
162 also occurred in the frozen control. A curriculum that supplies
new rules and a student that keeps training explain substantial
growth without recursive proposals. These [descriptive results](../diagnostics/c5.json)
were outside the registered family.

A separate `gpt-6.3-astra` reviewer checked the 3,824 training and
scoring files, journal, proposal draws, panel codes, selections,
spectra, paths and all paired decisions. No further scoring or
oracle call was needed for this audit. The reviewer did not attest
to OS isolation. Both clean training replicas agreed. Both scoring
replicas agreed over 1,632 total logged batches. See the [receipt](results/receipt.json),
[frozen inputs](results/freeze.json) and [journal](access.jsonl).
The fifth ladder is retired.

From the repository root with the recorded interpreter and local raw
artifacts, run `research/llm_rsi/exploration/run.sh verify`. Recompute
the supplementary comparison with
`python -m research.llm_rsi.diagnostics.adjacent exploration local50 frozen_local50`.
