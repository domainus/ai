# Better estimates still chose the wrong upgrades

**Cycle 6B · failed transfer forecast** · [plan](EXPOSURE.md) at
`9351cfc` · [public populations and laws](active-6202.json) ·
[exact totals](grading.py). No fit or private exam. The 24 late
Strong offers from 6A were fixed. Two fresh sets of 24 worlds
supplied paired outcomes under ordinary and shifted conditions.
All comparisons concern a single start.

The 13 prior improvements had been impossible to detect on their
practice supports. Seven had nonzero gaps on new practice, meeting
the forecast exactly. Only one of those seven was better there.
Of 24 comparisons, the two practice winners **both lost** on
fresh transfer, by 28 and 99 of 18,432 starts. All eight new
transfer wins either tied (four) or lost (four) on new practice.
The largest gain was just 33 starts, 0.18 percentage points.
These are individual edits on the actual parent states. They do
not bound the gains on other trajectories.

## Scarce paired labels

Each row below integrates all possible grade sequences for 192
draws with replacement. Regret is the expected loss against choosing
the better member of the pair, in basis points of solve probability.
One basis point is 0.01 percentage points. Frequency of choosing
correctly excludes the nine exact practice ties. Averages use equal
weight per offered comparison.

| Sampling | Practice choice % | Practice regret | Practice choice scored on transfer | Direct transfer grading regret |
|---|---:|---:|---:|---:|
| Uniform | 85.515 | 2.72466 | 7.80503 | 9.61471 |
| Active, buy disagreements | 98.235 | 0.14732 | 7.40638 | 1.30801 |
| Range, price both directions | 98.235 | 0.14747 | 7.40651 | 1.35878 |

The last column is a diagnostic in which transfer labels themselves
are available to the chooser. **Keeping the parent** costs 4.29507
basis points on transfer. Exact knowledge of the entire practice
population still costs 7.16598. Sampling precision cannot prevent
a sign change across populations. These small public samples cannot
identify whether distribution shift or ordinary sampling variation
caused a particular reversal.

Three predictions failed. Active retained 43.54% of uniform's
mean practice variance, above the 25% forecast. Range had the
lowest mean variance, yet slightly higher practice regret than
Active. Its reduction in cross-population regret was 5.11%,
below the required 10%. At 48 draws, practice regret was 8.295,
2.003 and 2.061 basis points respectively. Cross-population
regret was 12.161, 9.057 and 9.110.

## Independent challenge

A read-only GPT-6.3-Astra reviewer checked the common-order
recursion and adaptive minimax argument and supplied a useful
counterexample. Take 191 incomparable purchase pairs that always
tie and one loss-only pair that loses on five of eight clients.
Active never incorrectly promotes. Range has lower variance.
Its normalized responses have probabilities (5,3056,3)/3064
for −1, 0, +1. It incorrectly promotes for a strictly positive
sum at 192 draws, probability **12.9063%** by exact convolution.
This is a row-law example, without claiming the specific graph
generator produces this population.

Generation 3 offer 1 repeats at generation 6 offer 5. Keeping the
registered weighting gives 24 slots, 23 distinct comparisons.
Dropping the second occurrence yields 8.099, 7.681 and 7.681
basis points of cross-population regret, preserving the ordering
to the displayed precision. The stored per-slot cross terms use
floating-point probabilities. The totals above recompute those
products from integers. The full public enumeration took 62.2 s.
It measures the expected effect of a sampling rule, not live
savings on a training job.
