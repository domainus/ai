# 41A · Refit the solver to grade its teacher

**No advancement. The intended likelihood test is invalid.** At
`bd64c485` I omitted the normalizing sum over candidate columns
after taking the product of two soft alignments. The independent
reviewer caught it. Keep these results as a test of the *unnormalized*
score only. Use that commit for original training. The deployment
measurements below use independent exact permutations. They describe
the actual policies. See [correction](ADJOINT_FIX.md).

The teacher improved six times in a row under
noisy practice. A zero-update change to its original lesson weights
beat that entire gain. Both the initial and learned teachers can
already rank examples well enough to benefit from that change.

[Plan and proof](ADJOINT.md) · [clean](adjoint-strong-9168.json) ·
[noisy](adjoint-blind-9168.json) · [rank swaps](adjoint-swap-9168.json) ·
[fixed controls](adjoint-sharp-9168.json). Public only. One training
draw, two independent teacher applications, shared deployment vendors
and shared vocabulary. All percentages are descriptive.

## What changed with full credit

|Teacher|Clean @1 / @4 / @16 · D*|4% flips @1 / @4 / @16 · D*|
|---|---|---|
|First|49.10 / 55.35 / 58.85 · 8|45.73 / 51.89 / 55.73 · 8|
|G0|59.29 / 64.81 / 67.41 · 12|49.72 / 56.00 / 59.64 · 8|
|G1|60.08 / 65.32 / 68.27 · 12|52.78 / 58.49 / 61.87 · 12|
|G2|60.22 / 65.48 / 68.53 · 12|53.92 / 59.67 / 63.10 · 12|
|G3|61.40 / 66.51 / 69.38 · 12|55.18 / 60.70 / 63.73 · 12|
|G4|60.96 / 66.10 / 68.90 · 12|55.85 / 61.44 / 64.40 · 12|
|G5|61.67 / 66.69 / 69.61 · 12|56.51 / 61.91 / 64.81 · 12|
|G6|61.44 / 66.51 / 69.35 · 12|57.04 / 62.34 / 65.22 · 12|
|Last|56.63 / 62.34 / 65.89 · 12|51.50 / 57.45 / 60.97 · 12|
|Half|60.04 / 65.47 / 68.49 · 12|55.31 / 61.02 / 64.32 · 12|
|Five|62.27 / 67.19 / 70.05 · 12|56.97 / 62.39 / 65.33 · 12|
|Static|54.39 / 60.18 / 63.47 · 12|47.48 / 54.09 / 58.22 · 8|
|Extra (4/16/64 tries)|64.85 / 67.71 / 69.57 · 16|55.78 / 59.61 / 62.20 · 12|

With clean practice, pass@1 grew by 2.15 points. With 4% flips it
grew by 7.32. Both exceed the forecast of under two. Both pass
the growth gate. Neither beats every control or reaches a higher
rung. At G6 the worst absolute approval gap was 27.73 and 32.52
points, including **under**-approval on difficult schemas. Wrong
approvals reached 23.5% and 22.4% of attempts on individual rungs.
The confidence check failed.

### A real reversal in the training signal

For one checker, hold its state fixed and consider changing the
coefficients by a tiny step against the gradient from just the last
call. Would the loss on the *retrained* solver increase? Each cell
below counts wrong directions on the twelve school-step pairs
along the Full path, before momentum. These are correlated.

|Practice|1 call|2|3|4|5|6|
|---|---:|---:|---:|---:|---:|---:|
|Clean|4|1|0|0|0|0|
|4% flips|1|0|0|0|0|0|

At clean step 3 the cosines after pooling were −.434 for one call,
−.005 for two, +.294 for three and +.977 for five. Direct retraining
confirmed uphill slopes +.04778 and +.10170 in the two schools
along the negative unit last gradient. The noisy reversal in school
two at step 6 also reproduced (+.00752) but disappeared after pooling.
Worst absolute disagreement on four secants was below 4e−9.
Mean practice loss fell from .405 to .318 clean and .880 to .773
noisy by the start of step six. These three predictions held for the
implemented score only. Using the actual update's pooled gradients,
the counts of Last reversals were two clean and zero noisy. The sharp half-window theorem has stronger
assumptions than this application. Zero observed errors at three
calls give no universal guarantee.

Training took 9.7–12.8 seconds per full derivative arm, 4.2–5.0
for Static on the M5 Max. Full evaluation and checks brought the
two runs to 79.3 and 67.1 seconds. Last, Half and Five computed
discarded partials. No backward speedup was measured.

## Could the original ranking do the same job?

Post hoc. [Intervention code](adjoint_swap.py). Transfer one
teacher per reset school with unchanged inputs. In the rank
interventions, sort one policy's exact 4,096-mass vector onto the
other's order. This uses the donor's unlabeled output distribution.
The last four controls need no other policy. Double only the final
logits before solving for the same capacity, or select exactly
4,096 positives with unit weights. Neither changes earlier graph
updates. All controls use the same downstream solver.

|Teacher|Clean @1 / @4 / @16 · D*|4% flips @1 / @4 / @16 · D*|
|---|---|---|
|G0 × 5 then G6|61.28 / 66.62 / 69.42 · 12|55.61 / 61.17 / 64.43 · 12|
|G6 × 5 then G0|59.62 / 65.00 / 67.86 · 12|51.69 / 57.60 / 61.20 · 12|
|G0 at G6 norm|60.40 / 65.93 / 68.82 · 12|52.69 / 58.56 / 61.94 · 12|
|G0 ranks, G6 weights|61.90 / 67.14 / 69.83 · 12|56.69 / 62.19 / 65.10 · 12|
|G6 ranks, G0 weights|58.90 / 64.34 / 67.30 · 12|50.80 / 56.76 / 60.31 · 8|
|G0 ×2 final logits|64.64 / 69.67 / 71.99 · 16|58.05 / 63.50 / 66.56 · 12|
|G6 ×2 final logits|64.73 / 69.72 / 72.17 · 16|60.49 / 65.59 / 68.53 · 12|
|G0 top 4,096|65.69 / 71.35 / 73.88 · 16|61.11 / 67.04 / 69.79 · 12|
|G6 top 4,096|65.54 / 70.43 / 72.62 · 16|61.24 / 66.79 / 69.79 · 12|

Effective sample size $(\sum p)^2/\sum p^2$ in the two noisy
schools fell from 6,905 and 6,795 to 5,375 and 5,275. Leaving the
original order intact and copying the new weights recovered 6.97
of the 7.32 points. The reverse swap recovered 1.08 points.
The effects need not add. The fixed top cut already surpassed
G6 at every budget in both conditions. Comparing the two **hard**
teachers directly gives −.15 points clean and +.13 noisy at @1.
The extra credit changed concentration much more than useful order.
A fresh test of learning to choose lessons must hold their weight
distribution fixed and measure whether a replacement learns better.

## Audit boundary

Gemini 4 Neon also reproduced the window theorem and both examples.
The necessity argument is uniform across dimensions and uses a plane.
One real dimension with a constant scalar Jacobian alone does not
force the cutoff. The thin SQL parameter matrix cannot have full
row rank. The theorem about unweighted windows concerns contiguous
suffixes. For example lags 0,2,4 pass the root test at depth six
but require five calls of history.

The training graph's contextual kernel uses soft weights, including
at G0, which was initialized on hard graphs. The differentiable
objective fits individual rows at a fixed temperature. Deployment
uses rescaled scores and exact permutation optimization. Static's
first five rows are frozen during training but changed at deployment.
First, G0 and Extra spend 3,072 fewer practice bits. These controls
test cheaper shortcuts. The two post hoc interventions reproduced
all their saved outputs exactly after consolidation into one script.
Nine focused tests passed. No private input was used.
