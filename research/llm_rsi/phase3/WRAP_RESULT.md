# 51B · Better at building, worse at teaching

[Protocol d888e7b2](WRAP.md) · [Qwen features](wrap-bank-9331.json) ·
[one public chain](wrap-9334.json) · [new futures](wrap-redraw-9336.json)

**No promotion.** After fitting once, freezing the teacher produced
the very same final program as the live loop. Keeping the original
weak teacher for all six visits gave a stronger final program. It also
trained a stronger fresh pupil on the same candidate pairs.

## What changed

The jury accepted Live at visits 1 and 4. Up through visit 4, First
and Live had identical teachers. Their labels differed on 282 and 265
of 1,152 pairs at visits 5 and 6. Neither new Live fit won. The compiler
therefore never installed a rule that depended on changing the teacher
again after G1. The final equality with First holds for the coefficients,
not just for the rates. Base retrains on a growing archive too, with G0
always writing the labels.

Mean public pass percentages across depths 6–12, on 64 jobs at each of
19 and 21 lanes. Each pupil fits once from that source's 1,536 fresh
pairwise labels. A dash means the control only does extra planning.

| Source | Direct @1 | @4 | @16 | Pupil @1 | @4 | @16 |
|---|---:|---:|---:|---:|---:|---:|
| G0 | 20.31 | 45.85 | 68.64 | 75.34 | 88.78 | 94.64 |
| G1–3 | 72.38 | 85.78 | 93.53 | 73.34 | 86.97 | 94.08 |
| G4–6 = First | 72.76 | 86.08 | 93.42 | 73.63 | 87.20 | 94.75 |
| Base | 73.89 | 87.41 | 94.98 | 73.33 | 86.95 | 93.97 |
| Strong | 70.00 | 84.74 | 94.31 | 72.57 | 86.33 | 94.64 |
| Retain | 68.46 | 82.65 | 90.85 | 64.79 | 79.40 | 89.40 |
| Random products | 73.67 | 86.78 | 94.08 | 72.64 | 86.53 | 94.20 |
| Linear | 71.92 | 86.25 | 93.64 | 72.05 | 85.48 | 93.53 |
| All products | 65.40 | 82.02 | 91.07 | 64.67 | 78.34 | 88.06 |
| First legal | 20.26 | 38.63 | 51.45 | 73.48 | 87.41 | 94.64 |
| Keep | 66.76 | 81.91 | 90.62 | 74.29 | 87.58 | 93.86 |
| Duo | 68.65 | 83.93 | 92.52 | 70.51 | 84.36 | 93.08 |
| Preview | 41.95 | 58.68 | 71.65 | — | — | — |

Direct D* moved from 6 to 10 after one fit. Base, Duo and Live
ended at 10/11/12 for the three retry counts, as did the G0 and G6 pupils.
All eight primary checks failed. On @1 the direct G6−G1 difference
was +0.38 ± 0.38 points. G6−Base was −1.13 ± 0.42. With Duo making
the first move for everyone G0 rose to 55.63%, G1 reached 72.15%,
G6 reached 72.60% and Base 73.68%. The G6−G1
difference of +0.45 ± 0.38 missed the 0.5 point check.
The gain from training included valuable later moves. No advantage
of the model's feature choices over random products was established.

## A sampling problem and a fixed-input check

The original pilot plays each deck before choosing a random fork.
An independent Astra review pointed out that if K layers have at
least two legal continuations, selection weights each one by 1/K.
K depends in part on offers after the chosen fork. For example,
if two equally likely futures yield K=1 and K=2, the first has
probability 2/3 conditional on choosing the root. This follows the
protocol but changes the distribution of the label. The flat pilot
also follows the first sibling, so pairing need not cancel the effect.

The original G0 and G6 teachers changed 791/1,536 fresh labels.
The G6 pupil scored **1.72 ± 0.41 points lower** than the G0 pupil.
To check sensitivity, [redraw](wrap_redraw.py) replaced only the offers
*after* each teaching fork twice. It verified the original input hashes
for every teacher and reused the same 9334 jobs. These are post hoc
checks on one source fit and one set of prefixes.

| Pupil @1 | Original | New suffix 9335 | New suffix 9336 |
|---|---:|---:|---:|
| From G0 | 75.34 | 70.74 | 69.97 |
| From G1 | 73.34 | 60.25 | 65.21 |
| From G6 | 73.63 | 60.46 | 65.04 |
| From Base | 73.33 | 61.58 | 65.87 |
| From Keep | 74.29 | 66.11 | 70.01 |
| From Duo | 70.51 | 68.35 | 69.11 |
| From G1, force Duo first | 73.29 | 67.60 | 70.81 |
| From G6, force Duo first | 73.47 | 68.30 | 70.34 |

Changing futures affected 1,086 and 1,072 G6 labels. G6 lost to G0
on both redraws. The size of the loss is unstable. The table does
not estimate how much of the change came from selection bias versus
finite-sample variation. Standard errors above pair by deployment job
and condition on all training and teacher draws.

## Cost and scope

All eight fits received 6,912 pairs and 2,304 jury decks per arm.
Live used 3,835,578 candidate scans including its jury and 10,574,755
additional state checks, versus Base's 3,673,914 and 9,622,932.
The arm-specific training times were 0.79 and 0.72 s, excluding the
common prefix work. The model bank took 13.0 s. The main trial took
115.9 s including 83.5 s of independent replay. The sensitivity check
took 45.5 s. All 92,160 non-aliased main attempts and 36,864 follow-up
attempts passed the independent permutation check. The internal success
minus semantic success gap was zero. Identical policies shared execution
within comparisons. Extra Preview had 30.9 million state checks on
the direct exam versus Live's 6.1 million. Raw depth by attempt, work
and times are in the linked files.

One public source chain, no blind or sealed run. This online task
has a restricted offer mechanism absent from the unrestricted compiler.
