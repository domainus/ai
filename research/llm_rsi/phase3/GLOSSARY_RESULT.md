# 39B · Replacing the writer every round cost the pupil accuracy

[Plan](GLOSSARY.md) · [Strong](glossary-strong-9150.json) ·
[Blind](glossary-blind-9150.json) · [replay](glossary_check.py).
All eight descriptive predictions held. **No advancement.** On one
public acquisition seed, every trajectory passed Growth and Broad.
All four failed Margin, Frontier, Continued and Calibration. Both
pooled comparisons also failed. A later writer improved over the
starting rule, but continuing to replace it had no demonstrated value.

* Under exact checks the six batches found 56, 69, 88, 110, 117, 117
  true partners out of 128 each. Live rose from 29.31 to 78.67% @1.
  Holding the question writer's word metric at G2 reached 82.05%.
  The context metric and both output fits still updated on every batch.
* Reset asked 384 questions about other roles. Live wrote 359 true
  pairs. The G2 freeze wrote 356 and taught a **better** matcher,
  74.32% vs 71.87%. At 4% flips the Sparse collector taught the
  best fresh matcher, 71.74% vs Live's 67.92%.
* When retaining all data, the best completely fixed collection
  schedule scored 83.53 / 77.37% @1, vs Live 82.04 / 77.40%.
  Even the latter difference is only .03 points. All methods had
  the same question budget. Fully fixed methods can skip interim fits.
* As a scale check, compute paired differences in mean 16-try success
  per vendor, then average across rungs. For $J$ equally weighted
  rungs with $b$ independent vendors each, independence gives the
  estimated variance $\sum_j s_j^2/(bJ^2)$ from the within-rung
  sample variances. Exact reset Live minus Second was −2.45 points
  (SE .47). Blind reset Live minus Sparse was −3.82 (.72). Blind
  Live minus Second was −.36 (.49). These conditional errors omit
  training and selection variation.

## Why another question can change little

An exploratory [rank check](glossary_rank.py) found 223 independent
word differences within the true source classes. Subtracting the first
row of each class spans all pairwise differences by subtraction.
Use a numerical rank threshold of $10^{-4}$ and fail on any singular
value between $10^{-9}$ and $10^{-4}$.

Visit | 1 | 2 | 3 | 4 | 5 | 6
---|---:|---:|---:|---:|---:|---:
Strong Live approvals, cumulative | 56 | 125 | 213 | 323 | 440 | 557
Dimension | 56 | 119 | 149 | 170 | 184 | 189
New dimensions | 56 | 63 | 30 | 21 | 14 | 5
Strong Second dimension | 56 | 119 | 149 | 174 | 187 | 194
Blind Live dimension | 55 | 122 | 150 | 176 | 189 | 195

Under exact checks the last 117 pairs added only five dimensions.
Dependence still changes the regularized fit. Under noise false
approvals can add an entirely wrong direction. The eight approved
mistakes in Blind Live make its larger rank ambiguous. This motivates
testing whether the writer can explicitly avoid redundant questions.

## Review and limits

Gemini 4 Neon High reproduced the singular-prior update and paid
coefficient. The coefficient assumes fixed sensitivity. At fixed
false approval rate $f>0$ and varying sensitivity, the same
substitution instead gives
$$
 \nu_Q=\frac{\pi\rho}{[c_Q(1-l) f]^2}
 \frac{p(1-p)^2}{[p+(1-p)\sqrt{1-\rho}]^3}.
$$
Put $x=p/(1-p)$ and $r=\sqrt{1-\rho}$. The variable part is
$x/(x+r)^3$, whose derivative is $(r-2x)/(x+r)^4$. The peak occurs at
$p=r/(2+r)$ if attainable. The script reproduces 14.13 → .84 as
sensitivity rises .1 → 1 at $l=.075,f=.04,\rho=.96,c_Q=22$.
Proportionally thinning both approval rates by .1 multiplies the
coefficient by 100 while keeping precision fixed. The rule picks just
one of many approvals in a population model. Here we keep all approvals.

The reviewer also identified the main interpretive gap. The reset
learner solved migrations. It never wrote its own questions. Shared
words, higher partner recall and shifts in relative view scale all
offer explanations. The reset separates inherited scores from lessons
but cannot distinguish their number from their usefulness. Word also
changes the distance penalty. Late and Stale change only the word
metric used to ask questions. Neither freezes the context metric.

The checker reconstructed all questions, answers and learned matrices
and matched every fast bit to SQLite before flips. It replayed two
vendors per rung and head with the saved calibration coefficients.
It did not refit those coefficients or rederive the auxiliary greedy
and probability summaries. Use the recorded wall times (38.1 and
37.5 seconds total across policies, excluding common preparation)
as run costs only. Cached Qwen features were shared. Sealed data were
never accessed.

The cells below show pass@1 / @4 / @16 in percent followed by D*.
Extra uses @4 / @16 / @64 at G0. In Reset it starts with the pupil
taught by G0. Pooled includes every source and pupil approval.

## Direct

Policy | Exact replies | 4% flips
---|---|---
g0 | 29.31 / 33.75 / 37.05 · 6 | 29.31 / 33.75 / 37.05 · 6
g1 | 40.07 / 44.98 / 49.33 · 8 | 38.83 / 43.72 / 47.69 · 8
g2 | 54.20 / 61.06 / 65.55 · 12 | 51.76 / 57.32 / 60.86 · 12
g3 | 64.69 / 70.19 / 73.29 · 16 | 60.91 / 66.54 / 70.68 · 12
g4 | 71.92 / 77.48 / 81.18 · 20 | 69.05 / 74.56 / 77.83 · 16
g5 | 76.18 / 81.76 / 85.12 · 20 | 73.07 / 78.95 / 82.51 · 20
g6 | 78.67 / 84.11 / 87.05 · 20 | 76.02 / 81.59 / 84.52 · 20
context | 79.01 / 84.41 / 87.13 · 20 | 73.37 / 78.07 / 80.80 · 20
context2 | 77.96 / 83.31 / 86.46 · 20 | 70.04 / 75.74 / 79.09 · 16
extra | 33.60 / 36.72 / 39.21 · 8 | 33.60 / 36.72 / 39.21 · 8
fixed | 74.80 / 80.76 / 84.00 · 20 | 68.09 / 73.71 / 77.46 · 16
fourth | 78.56 / 83.92 / 86.90 · 20 | 75.70 / 81.29 / 84.30 · 20
late | 80.73 / 85.56 / 88.17 · 24 | 73.78 / 79.21 / 82.37 · 20
near | 64.50 / 69.68 / 72.77 · 16 | 60.57 / 65.78 / 68.82 · 12
schedule | 74.79 / 80.80 / 84.45 · 16 | 68.18 / 73.59 / 77.46 · 16
second | 82.05 / 85.73 / 87.35 · 24 | 76.65 / 80.96 / 83.48 · 20
sparse | 79.58 / 84.81 / 87.35 · 20 | 72.59 / 77.87 / 81.18 · 16
stale | 76.40 / 80.71 / 83.11 · 20 | 74.74 / 79.28 / 81.92 · 20
word | 78.60 / 83.93 / 86.61 · 20 | 73.47 / 78.87 / 81.99 · 20

## Reset

Policy | Exact replies | 4% flips
---|---|---
g0 | 54.32 / 60.44 / 65.25 · 12 | 51.14 / 57.33 / 61.68 · 12
g1 | 60.69 / 67.11 / 71.58 · 12 | 58.58 / 64.73 / 68.68 · 12
g2 | 66.99 / 73.72 / 77.90 · 16 | 65.21 / 71.89 / 75.74 · 16
g3 | 68.75 / 75.73 / 80.06 · 16 | 67.25 / 74.08 / 78.57 · 16
g4 | 70.94 / 77.44 / 81.99 · 16 | 66.67 / 72.97 / 77.16 · 16
g5 | 71.28 / 77.88 / 81.70 · 16 | 66.57 / 73.27 / 77.68 · 16
g6 | 71.87 / 77.85 / 82.22 · 16 | 67.92 / 73.71 / 77.75 · 16
context | 71.97 / 78.30 / 81.85 · 16 | 68.72 / 74.41 / 78.05 · 16
context2 | 70.22 / 76.59 / 80.95 · 16 | 69.47 / 76.15 / 79.91 · 16
extra | 60.52 / 65.22 / 68.45 · 12 | 57.59 / 62.16 / 65.70 · 12
fixed | 72.52 / 79.27 / 82.44 · 16 | 67.99 / 74.19 / 78.05 · 16
fourth | 71.97 / 78.21 / 82.14 · 16 | 67.30 / 73.55 / 77.98 · 16
late | 68.83 / 74.58 / 78.57 · 16 | 67.15 / 73.19 / 77.31 · 16
near | 70.20 / 76.35 / 80.06 · 16 | 68.23 / 74.24 / 78.05 · 16
schedule | 70.56 / 76.11 / 79.91 · 16 | 68.96 / 74.02 / 77.53 · 16
second | 74.32 / 80.28 / 83.48 · 20 | 68.28 / 74.51 / 78.72 · 16
sparse | 73.75 / 79.58 / 82.89 · 20 | 71.74 / 77.67 / 80.95 · 16
stale | 69.98 / 75.99 / 79.17 · 16 | 67.07 / 72.76 / 76.41 · 16
word | 70.49 / 76.63 / 79.99 · 16 | 66.38 / 72.27 / 75.67 · 16

## Pooled

Policy | Exact replies | 4% flips
---|---|---
context | 84.18 / 89.42 / 91.37 · 24 | 78.92 / 82.87 / 85.04 · 20
context2 | 85.79 / 89.33 / 90.77 · 24 | 78.31 / 83.36 / 85.86 · 20
fixed | 84.24 / 88.86 / 91.15 · 24 | 76.01 / 81.55 / 84.60 · 20
fourth | 81.85 / 86.40 / 89.21 · 24 | 77.06 / 82.81 / 85.79 · 20
late | 83.31 / 88.01 / 90.33 · 24 | 78.12 / 83.32 / 86.31 · 20
live | 82.04 / 86.56 / 89.21 · 24 | 77.40 / 83.05 / 85.79 · 20
near | 76.26 / 81.35 / 84.08 · 20 | 72.59 / 77.54 / 79.91 · 16
open_fixed | 81.74 / 86.72 / 88.99 · 24 | 75.59 / 80.50 / 83.33 · 20
open_g0 | 81.38 / 86.47 / 88.69 · 20 | 74.23 / 79.62 / 82.66 · 20
open_near | 67.15 / 72.16 / 75.22 · 16 | 64.13 / 69.17 / 71.95 · 12
open_schedule | 79.29 / 84.59 / 87.20 · 20 | 70.78 / 76.29 / 79.46 · 16
open_sparse | 83.53 / 88.22 / 90.55 · 24 | 77.37 / 81.78 / 84.15 · 20
schedule | 82.12 / 87.31 / 89.81 · 24 | 76.12 / 80.91 / 83.48 · 20
second | 87.26 / 89.82 / 91.15 · 24 | 79.74 / 83.84 / 85.94 · 20
sparse | 85.34 / 89.51 / 91.15 · 24 | 79.82 / 84.17 / 86.31 · 20
stale | 80.64 / 84.74 / 86.90 · 24 | 78.53 / 82.67 / 85.34 · 20
word | 81.80 / 86.45 / 88.99 · 24 | 75.93 / 80.81 / 83.26 · 20

## Acceptance of the final policy

Setting | Gap | Worst | False | Probability gap | Row gap
---|---:|---:|---:|---:|---:
strong direct | 7.51 | 12.27 | 12.01 | -0.34 | -38.39
blind direct | 3.84 | 13.54 | 11.22 | -1.37 | -37.34
strong reset | 6.25 | 11.82 | 12.10 | 1.40 | -37.07
blind reset | 4.30 | 8.30 | 11.41 | 1.40 | -34.82
strong pooled | 8.38 | 15.14 | 11.39 | 0.27 | -35.02
blind pooled | 5.33 | 11.78 | 11.10 | -0.83 | -34.02

Gap is predicted acceptance minus success. Worst is the maximum
absolute gap over rungs. False is the joint probability of approving
a failed migration. Probability gap uses mean predicted confidence.
Row gap uses the older independent row agreement rule. The logistic
observer is much closer on average, yet G0 direct already misses the
15-point worst-rung limit at 22.4 points. Strong Live also misses
the 12% false-approval cap in both terminal comparisons.
