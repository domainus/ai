# 41A correction · the fixed prefix wins

**Do not promote.** Correct the practice likelihood and let a fixed
teacher run the same way it trained. It beats six uses of the learned
rule at *all three* retry budgets in both conditions. Selecting the
initial teacher's top 4,096 pairs also beats the final teacher's
top 4,096 in all six comparisons. The improvement came with a change
in the distribution of weights. It did not require a better ranking.

[Original result](ADJOINT_RESULT.md) · [corrected clean](adjoint-fixed-strong-9168.json)
· [corrected noisy](adjoint-fixed-blind-9168.json) · [recalculation](adjoint_check.py).
Post hoc on the identical public draw 9168–72. No new seed, private
data, confirmatory claim or change in the sealed test.

## What failed and how much it mattered

The two uncertain alignments $A,B$ are row stochastic. The score
$M_{ij}=\sum_r A_{ir}B_{jr}$ need not sum to one over $j$. I left
out the division by $Z_i=\sum_j M_{ij}$ in the training code.
Gemini 4 Neon found the error. If all rows name the same old role,
$M$ is all ones. Every possible three-bit reply gets mass one
under the old objective, even with flips. Each must get mass $1/8$.

[align](adjoint.py) now uses log softmax on the product across
candidate columns. The correct negative log likelihood is the old
score plus mean $\log Z_i$. A derivative test alone cannot detect
a wrong objective. The [tests](../../../tests/test_rsi_phase3_adjoint.py)
also enumerate all eight observations for both channels, exercise
collapse, and move each of the six calls separately.

I rebuilt both sets of seven policies per condition on both schools
using the existing NumPy solver and the saved public inputs. The
two loss calculations agreed with their corresponding stored values
within $2\times10^{-11}$. Mean $Z$ near one was misleading. At G0
the two schools' average row minimum was .047 clean and .073 noisy.
Final practice NLL in nats per row, evaluated **with** normalization
even for the old weights, was

|Channel|G0|Original G6|Corrected G6|
|---|---:|---:|---:|
|Clean|.348288|.261408|.258886|
|4% flips|.831460|.717159|.717172|

## Who improved the next solver?

|Teacher|Clean @1 / @4 / @16 · D*|4% flips @1 / @4 / @16 · D*|
|---|---|---|
|G0|59.29 / 64.81 / 67.41 · 12|49.72 / 56.00 / 59.64 · 8|
|G1|60.63 / 65.87 / 68.68 · 12|52.62 / 58.38 / 61.72 · 12|
|G2|60.66 / 65.95 / 68.90 · 12|54.20 / 59.88 / 63.21 · 12|
|G3|61.61 / 66.69 / 69.49 · 12|54.43 / 60.11 / 63.47 · 12|
|G4|60.98 / 66.12 / 68.94 · 12|55.76 / 61.33 / 64.43 · 12|
|G5|61.78 / 66.83 / 69.64 · 12|56.34 / 61.87 / 64.84 · 12|
|G6|61.52 / 66.55 / 69.35 · 12|56.44 / 61.93 / 64.73 · 12|
|Last|55.58 / 61.54 / 64.92 · 12|50.63 / 56.73 / 60.31 · 12|
|Half|59.19 / 64.71 / 67.86 · 12|54.59 / 60.60 / 64.06 · 12|
|Five|62.18 / 67.15 / 69.94 · 12|56.28 / 61.90 / 64.92 · 12|
|Static|52.41 / 58.53 / 62.17 · 12|46.38 / 53.01 / 57.37 · 8|
|Static with matching prefix|63.13 / 68.37 / 70.68 · 16|56.72 / 62.64 / 65.77 · 12|
|G0 equal|65.69 / 71.35 / 73.88 · 16|61.11 / 67.04 / 69.79 · 12|
|G6 equal|65.40 / 70.59 / 72.88 · 16|59.73 / 65.66 / 68.90 · 12|
|Matched Static equal|64.78 / 70.74 / 73.81 · 16|58.57 / 64.58 / 67.97 · 12|

Each entry averages two fresh teacher applications with the same
deployment panel of 192 vendors per width. “Equal” trains the new
solver from exactly 4,096 unit-weight examples after ranking. All
other entries use a soft distribution with the same total mass.
The graph updates before the final selection are unchanged.

Static originally froze the first five calls during fitting and
changed all six during use. Matching its training prefix at use
time raises pass@1 by **10.72 and 10.34 points** with no additional
answers. Full minus this matched control is **−1.61 and −.28 points**.
Full minus initial for equal weights is **−.29 and −1.37 points**.
G6's largest absolute gap between acceptance and success was 27.73
and 32.75 points. Only noisy practice cleared the growth check.
Neither cleared margin, rung or calibration. Changing this surrogate
cannot repair the attribution failure.

The original G0, First and Extra scores are carried over. Both answer
streams and the two starting programs were checked before rescoring.
The equal-weight G0 score files matched the earlier independent
[control](adjoint-sharp-9168.json) by room. Static's recorded
`final` loss, like that of every stored terminal vector, uses six
repetitions of that vector. Its matched-prefix comparison is at
deployment only. The extra controls cannot turn a failure into a pass.
The rowwise model still ignores the joint assignment constraint and
deployment rescaling.

## The direction test survived

Last reversed the full derivative on 4 of 12 clean and 3 of 12 noisy
school-step pairs. After *averaging* both school gradients, as used
for training before momentum, Last reversed on 2 of 6 and 0 of 6.
Half never reversed in either comparison. The largest difference
from a direct retraining secant was below $4\times10^{-9}$. These
are empirical observations. The [window theorem](ADJOINT.md)
requires a constant contracting Jacobian and identity injection.
The learned system changes the Jacobian and maps just 25 parameters
into thousands of scores.

Reproduce the correction with `python -m research.llm_rsi.phase3.adjoint_trial`
on a copy with the original records present and corrected outputs
absent. Check the committed records in place with
`python -m research.llm_rsi.phase3.adjoint_check`. Both use one
Torch thread. Training and evaluation took 122 and 138 seconds in
this run. Logical inputs were identical. Wall time includes controls
and concurrent local work.
