# 34C · Better planners did not make better editors reliably

[Design](BREED.md) · [Qwen proposals](breed-menu-9021.json) ·
[edits locked before transfer](breed-fit-9022.json) ·
[all reset counts](breed-reset-9024.json) · [gates](breed_gate.py)

**All four public screens failed.** A higher score on fresh planning
problems was a poor guide to which procedure could improve a fresh
optimizer. A fixed rule beat the best live endpoint in both jobs.
There is no positive-slope clearance for a sealed test.

## What changed

The selected program directly modified the logits that defined it.
G0's fixed procedure also got to edit these logits over six rounds
(Static). We checked the current program on a second job. Give it
a different optimizer, let it make three revisions, then test that
optimizer with every solver reset. Only the procedure crossed over.
The two Qwen panels shared no identical 13-token program. They did
share all eight fixed programs and the same instruction set.

| Feedback and job | G0 | G1 | G2 | G3 | G4 | G5 | G6 | Static | Grid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strong, direct | 33.44 | 34.42 | 34.99 | 35.48 | 36.18 | 36.24 | 36.59 | 36.27 | 36.33 |
| Strong, recipient | 34.74 | 35.23 | 35.53 | 35.67 | 35.61 | 35.71 | 35.75 | 36.16 | 35.25 |
| Blind, direct | 31.98 | 32.82 | 33.06 | 33.40 | 33.89 | 33.57 | 33.56 | 33.25 | 33.76 |
| Blind, recipient | 32.41 | 32.50 | 32.67 | 33.22 | 32.91 | 33.19 | 32.97 | 33.23 | 33.28 |

Pass@1 in percent. Each fit has 1,536 client reports scored on 16
starts. These share 48 installations and four recipients. The two
fits share the very same test tapes. G6 beat G0 for both recipient
fits in both modes and on three of four recipient cases per mode
when pooled. Static beat G6 on recipients in both pooled modes.
Four G6 recipient changes relative to G0 in points, averaging fits,
were +1.88, −.23, +1.13, +1.25 Strong and +.90, +.58, +1.50, −.72
Blind. These are exploratory paired measurements.

| Feedback and job | G6 @1 / @4 / @16 | D* at G0 → G6 | Records ≥ .2 pp | G6 margin vs best eligible @1 / @4, pp |
|---|---:|---:|---:|---:|
| Strong, direct | 36.59 / 74.35 / 94.82 | 2 → 3 | 5 | +.024 / +.021 |
| Strong, recipient | 35.75 / 73.43 / 94.40 | 2 → 3 | 2 | −.458 / −.565 |
| Blind, direct | 33.56 / 70.72 / 93.78 | 2 → 2 | 4 | −.653 / −1.120 |
| Blind, recipient | 32.97 / 70.26 / 94.27 | 2 → 2 | 1 | −.769 / −.697 |

The design said six trained rivals in one sentence. It named six
other update paths **plus** Grid. The screen includes all seven.
A full control matched or beat each G6 frontier. Strong recipient
also lost .10 points at @16. None of the eight late recipient edits
beat all five replacements. G6 versus G0 as **last editor only**
gave +.05 points Strong and −.77 Blind. The two same-radius swaps
matched all 13 incoming probe scores in all 32 comparisons. Donor
training accepted 20/24 revisions. Some intervention children tie
because the jury kept the same incumbent.

No broken certificates. The largest absolute live forecast error was
.83 points. This is an evaluator-side prediction from known client
membership. It does not validate the internal practice score. At
G6 the direct practice score exceeded client accuracy by 8.61 points
Strong and 13.10 Blind. Recipient gaps were 8.39 and 12.72 points.

## Does Qwen's program content matter at deployment?

[Post-fit removal](breed_strip.py) · [outcomes](breed-strip-9024.json).
An independent GPT-6.3 Astra check identified a missing comparison.
The direct control list contained four of the eight hand rules. G531
uses raw reward, radius two, unit multiplier and zero momentum. It
received 94.97%, 99.92%, 100.00% (rounded) and .0034% of final mass
in Strong 9022/9023 then Blind 9022/9023. Total hand mass ranged
from 93.73% to above 99.99%. Compare G531 and the renormalized G6
logits after removing either source of **donor** code.

| Job | Full G6 | Hand only | Qwen only | G531 alone | R531 alone |
|---|---:|---:|---:|---:|---:|
| Strong, direct | 36.59 | 36.61 | 30.23 | 36.70 | 35.85 |
| Strong, recipient | 35.75 | 35.87 | 33.01 | 34.86 | 35.89 |
| Blind, direct | 33.56 | 34.09 | 29.56 | 33.99 | 33.52 |
| Blind, recipient | 32.97 | 33.36 | 31.66 | 33.09 | 33.40 |

Hand only preserves or improves mean @1 on all four measurements.
Individual reports and some retry rates change. This removal leaves
training and the recipient menu intact. It cannot separate any benefit
of Qwen during learning. G531 matched Strong 9023 Grid exactly on
both jobs. Before committing the removal archive we corrected a
descriptive mass lookup from G431 to G531 from the locked logits.
No programs or outcomes changed.

## A direct solver from the scalar feedback

[Additional challenge](breed_contrast.py) · [counts](breed-contrast-9024.json).
On this feedback model, the report incidence matrix is hidden but a
simple contrast recovers the ordering of practice frequencies in the
population. Let a uniform test set S have b of n streams and a fixed
report e have k < n streams. Its exact score is Y = 2^(|e ∩ S|−k).
Write X for the inclusion vector of S. For i in e and j outside e,

    E[(X_i − X_j)Y] =
      Σ_t C(k−1,t) C(n−k−1,b−1−t) 2^(t−k) / C(n,b) > 0.

Pair each set containing i alone with its swap containing j alone.
Given t other report members the former has twice the latter score.
Equal memberships cancel and reverse memberships change the sign.
Average over reports of common size k. The contrast is that constant
times their difference in practice frequency. Independent fair error
patterns preserve it in expectation over the tapes. A fixed noisy
tape can bias it. Client frequencies may differ. Nor must top
frequency maximize a nonlinear joint objective. Exhaustive small
checks covered 204 triples of n, b and k.

Take 69 random slates and center their design and responses. Use
either the empirical contrast or a ridge fit with penalty one quarter
of the expected uncentered sum of squared deviations from b/n per
column. Test the fitted top 20 once. Return that slate. Random returns
the best of 70. These direct policies were added outside the gate.

| Policy | Strong @1 / @4 / @16 | D* | Blind @1 / @4 / @16 | D* |
|---|---:|---:|---:|---:|
| Random | 30.29 / 67.58 / 92.19 | 2 | 29.44 / 66.49 / 92.12 | 2 |
| Contrast | 40.69 / 77.43 / 94.99 | 3 | 35.89 / 72.81 / 94.53 | 2 |
| Ridge | 48.65 / 80.70 / 95.64 | 5 | 41.22 / 76.27 / 95.64 | 3 |

All direct policies use 70 practice queries. Ridge uses different
slates and a linear solve. Its Blind practice optimism reaches 16.73
points. A fixed deployment policy spends no donor training budget.
A full donor path evaluates 6 × 16 × 24 planners, each with 70
practice calls and one secondary score. Each recipient spends
3 × 16 × 12 such planners. Counts match within each learned
comparison. Wall times and machine instructions differ.

Independent review reproduced all four failures, contrasts against
the strongest eligible rival, fixed-radius score equality, archive
hashes and direct ridge rates. The subsequent removal is an additional
diagnostic. The SQL check in [the reset](breed_reset.py) samples one
real execution per table block. The other outcomes use the exact
binary service simulator. Run `python -m research.llm_rsi.phase3.breed_gate`
from the repository root. Hits are base-17 digits in size, installation,
report order. No hidden ladder was opened.
