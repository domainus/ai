# 39C · More kinds of examples helped, the learned checks fell short

**Public Tier 1, no advancement.** [Plan](CIRCUIT.md) at 4cc72e5d,
ledger 320. [Exact replies](circuit-strong-9154.json) and
[4% flips](circuit-blind-9154.json). One training key per condition.
The second learner writes a third learner's curriculum. The last
learner improved over the initial writer, yet missed the margins
against the other writers. Retaining all examples missed too.

## Two resets

Whole-migration pass@1, 4 and 16 as percentages, then D* at 50% @1.
The named comparison is the highest @1 among the non-lag controls
in that row. The gate takes a separate maximum at each endpoint,
including lag controls for pooling and count matching. Pupil and
next use 192 fresh queries each. Equal is a privileged diagnostic.

| Mode | Stage | Live G6 | Comparison | Control |
| --- | --- | --- | --- | --- |
| Strong | source | 81.25 / 86.76 / 89.36 · 24 | unweighted | 87.03 / 91.62 / 93.97 · 24 |
| Strong | pupil | 65.76 / 71.83 / 75.74 · 16 | unweighted | 65.52 / 72.29 / 76.49 · 16 |
| Strong | next | 63.92 / 70.15 / 74.11 · 16 | word | 64.76 / 70.80 / 75.07 · 16 |
| Strong | pooled | 87.60 / 91.06 / 92.63 · 24 | word | 87.10 / 91.04 / 93.01 · 24 |
| Strong | pupil equal | 64.60 / 70.96 / 74.63 · 16 | unweighted | 63.86 / 70.67 / 75.15 · 16 |
| Strong | next equal | 62.30 / 68.29 / 71.95 · 12 | unweighted | 64.96 / 71.09 / 74.33 · 16 |
| Blind | source | 76.08 / 81.86 / 84.82 · 16 | old | 79.57 / 84.89 / 87.72 · 24 |
| Blind | pupil | 63.19 / 70.52 / 75.22 · 16 | random | 61.62 / 68.29 / 72.62 · 16 |
| Blind | next | 61.67 / 68.02 / 72.02 · 12 | random | 61.89 / 67.94 / 71.35 · 12 |
| Blind | pooled | 83.57 / 87.91 / 89.73 · 24 | word | 83.11 / 88.34 / 91.07 · 24 |
| Blind | pupil equal | 59.52 / 66.23 / 70.68 · 12 | random | 61.37 / 68.30 / 72.40 · 16 |
| Blind | next equal | 60.21 / 66.94 / 71.73 · 12 | base | 61.16 / 66.88 / 70.24 · 12 |

G0 to G6, @1 in percent, same set of vendors at every snapshot.

| Replies | Stage | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | Source | 28.41 | 34.29 | 42.87 | 51.84 | 65.99 | 74.84 | 81.25 |
| Exact | Pupil | 45.28 | 51.59 | 54.40 | 56.22 | 59.38 | 59.78 | 65.76 |
| Exact | Next | 55.59 | 55.37 | 58.97 | 58.61 | 62.07 | 60.48 | 63.92 |
| Flips | Source | 28.41 | 34.38 | 43.78 | 55.04 | 61.67 | 70.81 | 76.08 |
| Flips | Pupil | 45.30 | 51.11 | 54.43 | 56.87 | 55.68 | 58.85 | 63.19 |
| Flips | Next | 51.77 | 53.88 | 58.40 | 59.93 | 58.68 | 58.50 | 61.67 |

All six trajectories passed growth and tail. All six failed the
margin, D* and calibration conjunctions separately. The G6 maximum
absolute acceptance gaps by stage were 12.34, 15.17 and 15.23 points
under exact replies, 12.14, 14.16 and **28.91** with flips. The gate
also includes G0–5. Under flips the pooled G6 signed gaps were +5.61,
+2.66 and −7.62 points with false approvals on 11.00%, 11.54% and
6.36% of attempts. Freezing at G4 beat the noisy source by 1.24
points. Freezing at G2 beat the next learner by .14.

For scale, subtract per-vendor means over the 16 tries within rung.
Take the square root of the sum of the seven sample variances divided
by 192 and by 49. These paired @1 standard errors **condition on the
fitted systems**. Against Unweighted, the exact-reply source difference
was −5.77 ± .78 points, the pupil +.24 ± .60, and the next learner
−.66 ± .62. With flips the pupil beat Random by 1.58 ± .73 and the
next learner trailed by .22 ± .73. No training uncertainty estimate.

## Which questions carried the gain?

All four ablations below use the same G6 source. Hits count real
matches among 192 questions, before reply flips. Rank and protected
count independent binary differences in S and R after approval.

| Replies | Stage and measure | Live | Raw | Soft | All | None |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strong | pupil hits | 192 | 191 | 192 | 192 | 189 |
| Strong | pupil rank | 160 | 106 | 160 | 160 | 171 |
| Strong | pupil protected | 152 | 104 | 150 | 155 | 55 |
| Strong | pupil @1 | 65.76 | 48.40 | 64.47 | 67.66 | 57.65 |
| Strong | next hits | 183 | 184 | 178 | 182 | 168 |
| Strong | next rank | 151 | 60 | 146 | 151 | 156 |
| Strong | next protected | 148 | 56 | 145 | 151 | 31 |
| Strong | next @1 | 63.92 | 35.05 | 61.78 | 64.22 | 54.51 |
| Blind | pupil hits | 191 | 192 | 188 | 90 | 189 |
| Blind | pupil rank | 152 | 91 | 152 | 61 | 162 |
| Blind | pupil protected | 141 | 90 | 142 | 44 | 31 |
| Blind | pupil @1 | 63.19 | 46.42 | 64.08 | 45.02 | 54.92 |
| Blind | next hits | 178 | 190 | 176 | 164 | 169 |
| Blind | next rank | 136 | 65 | 134 | 122 | 138 |
| Blind | next protected | 135 | 53 | 129 | 118 | 20 |
| Blind | next @1 | 61.67 | 36.73 | 60.82 | 55.03 | 50.71 |

Raw found 190 true matches in the last noisy classroom, 12 more
than Live, yet produced only 65 directions and 36.73% @1. Enforcing
independence alone (Soft vs Raw) raised that to 60.82%. Soft also
beat Live on the first noisy pupil. The evidence for diversity is
stronger here than the evidence for learning the checking policy.
Thinning kept 183 then 172 genuine approvals under exact replies,
167 then 161 under flips and zero false in all four cases. This also
breaks dependencies and changes weights. It does not isolate the
causal effect of example count. With full retention the fixed initial
collector got 80.91% and 78.93% versus 87.60% and 83.57% for Live.
It did less search at handoff. Word beat Live at @16 both times.

## A mistaken approval can certify several wrong relations

Nine of ten forecasts held. Live gained 61 and 42 protected dimensions
over Plain. Both G0 contrasts and the attenuation held in each mode.
In the first noisy handoff Live found 101 more matches than All.
**The predicted corruption of the Live source never occurred.** All
18 nonzero error projections stayed independent. Random had 19 at
rank 18 and two bad protected dimensions. Unweighted had 14 at rank
11 and two bad protected dimensions. Neither can rescue the forecast.

Exploratory [fixed-book intervention](circuit_shock.py). At visits
4–6, 17, 18 and 27 checks already in S lay outside the true span.
All 62 were rejected. The probability of reaching at least 62 such
checks with no erroneous approval in the first 62 is at most
$.96^{62}=.07958$ by conditioning just before each such bit.
This is a post hoc description. Treating the adaptive questions as
a fixed list conditional on the completed run would be invalid.

In turn flip each of those answers alone, hold all other questions
and replies fixed, refit and write the first 160 new questions.
The approved check backs every error row in its representation.
Since the original projections are independent, their count is the
exact new projected rank of R. The counts 1, 2, 3, 4 occurred 27, 16,
14, 5 times. The original 159 genuine matches became 145–160, mean
151.47. This experiment measures immediate sensitivity of the final
book. It does not regenerate the later source decisions.

## Audit and scope

Gemini 4 Neon High challenged the registered plan. Greedy coverage
has its guarantee only for the assumed probabilities. On the last
Blind visit Live forecast 40.65 directions, the truth-conditioned
expectation was 11.63 and the actual gain was six. Probability .96
on every check spends slots on tiny marginal gains. The policy picked
102 checks in Blind and 58 in Strong. One representative per mask
forbids redundancy. XOR can also merge orthogonal signed differences
such as (1,−1) and (1,1). Unbacked rows have .15 weight for Plain,
Unchanged and reset None. Each loses more influence when it generates
fewer checks. An R-only sender was absent. These ablations could veto
the interpretation even if the named comparisons had passed.

The [checker](circuit_check.py) replayed both runs, every question,
SQLite outcomes and flips, model hashes, confidence fits, rates,
gates and two deployment vendors per cell. It does not recompute
every deployment. Source training per arm took .54–.77 s and .34–.45 s,
handoffs .18–.35 s and .13–.16 s. Full mode times were 112.3 and
95.7 s. Budgets match SQL calls, with unequal CPU work. Both learners
share the vocabulary and the immutable Qwen cache. No new LM calls,
private keys or sealed exams. A useful next test must exploit negative
answers and check whether the improvement rule transfers separately
from these learned word relations.
