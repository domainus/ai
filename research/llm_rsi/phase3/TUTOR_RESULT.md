# 27G · Cleaner lessons did not reliably train a better rule

**Public failure.** The last Live revision used 989 correct
site labels out of 1,024. Restoring the original teacher at
that revision yielded just 422, yet the resulting procedure gained
131 starts against Live. Over all six revisions, leaving the
original teacher in place beat Live by 204. The static controls
can keep training while the teacher stays fixed.

[Plan and signal law](TUTOR.md) 1a8a25b · [frozen fit](tutor-8341.json)
4f2032e · [new worlds](tutor-8342.json) · [training](tutor.py)
· [reset](tutor_clients.py) · [tests](../../../tests/test_rsi_phase3_tutor.py)

## What changed at a single revision?

64 new worlds, seven widths, 16 starts per task. Same students,
optimizer states and public batches at the fork. Each contrast
uses the same deployment problems. Counts are checked witnesses.
Fork1 changes only the teacher to the one after the first Live
update. First branches there and keeps that teacher indefinitely.

| Revision | Correct sites / 1,024 | Live / 7,168 | @4 % | Fork0 | Fork1 | First |
|---|---:|---:|---:|---:|---:|---:|
| Blank | — | 724 | 14.43 | — | — | — |
| 1 | 348 | 712 | 14.53 | — | — | 712 |
| 2 | 400 | 877 | 17.80 | 865 | 877 | 877 |
| 3 | 511 | 1417 | 28.07 | 1285 | 1384 | 1384 |
| 4 | 681 | 2650 | 49.24 | 2657 | 2595 | 2615 |
| 5 | 936 | 3270 | 60.38 | 3239 | 3228 | 3158 |
| 6 | 989 | 3101 | 58.38 | 3232 | 3141 | 3039 |

Revisions 2 through 5 rose on both metrics. Revisions 3 and 5
also beat both teacher resets. At revision 5 Live beat Fork1
by 42 starts but won in only 27 worlds and lost in 28. At
revision 6 its advantage over First was +62, consisting of
−40 at the last step and +102 on the preceding history (Fork1
minus First). Live lost 169 starts relative to revision 5, 130
at width 48. Mean directional agreement fell from .91758 to
.90182, losing in 53 worlds. The final displacement in the 60
log parameters had norm .704 vs .921 previously. Its mean raw
gradient norm rose from 15.85 to 17.60 before clipping. This
does not isolate step length, direction or optimizer memory.

## What survived the reset?

All teaching counts accumulated over 6,144 sites in 1,536 panels.
For fixed archived teachers the same improving learner received
different public labels. Matrix and True have privileged feedback.
G0 through G6 and First6 in this table are **archived teachers**,
distinct from the contemporaneous Live and First states above.

| Teacher | Sites | Whole | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|
| Matrix | — | — | 46.58 | 61.75 | 71.65 | 20 |
| True | 6144 | 1536 | 45.38 | 59.77 | 70.54 | 16 |
| Source | 879 | 3 | 21.93 | 30.75 | 37.95 | 0 |
| G0 | 2350 | 187 | 46.11 | 60.30 | 70.54 | 16 |
| G1 | 3275 | 379 | 46.43 | 61.80 | 71.21 | 16 |
| G3 | 5737 | 1281 | 45.02 | 60.43 | 70.54 | 20 |
| G6 | 5997 | 1421 | 47.11 | 61.46 | 71.88 | 16 |
| First6 | 5942 | 1392 | 46.41 | 60.77 | 69.64 | 16 |
| G0 separate | 2218 | 72 | 46.93 | 61.49 | 70.98 | 20 |
| G6 separate | 5592 | 1099 | 46.94 | 61.43 | 71.21 | 16 |
| Live | 3865 | 653 | 43.26 | 58.38 | 69.42 | 16 |
| First | 2579 | 238 | 42.40 | 56.47 | 67.63 | 16 |
| Independent | 4126 | 613 | 47.34 | 61.22 | 71.65 | 20 |

G3 lost to G1, and joint decoding lost to separate at G0.
Both falsify the predicted orders. G6 beat archived First6 on
both pass rates, yet its mean directional agreement was .00109
lower. Independent, the live teacher with a fixed site decoder,
won more sites than Live and fewer whole words, and delivered
the most starts. No training curve alone decides the result.

## Costs and scope

Each ordinary arm used 96 worlds, 4,608 practice boards,
73,728 nominations and 4,718,592 link bits. Joint scanned
100,663,296 words per arm. Live 4.68 s, First 4.55 s, Independent
4.15 s plus 8.71 s common preparation. The fit took 67.95 s
overall and reset took 75.87 s. The single-precision polar
retry warning occurred at fit and reset. The registered fallback
recomputes only failed rows, with the same inputs. Live's 15
nonpreferred valid alternatives satisfy all constraints.

The blank solver with cap 4,096 reached 52.01% / 56.45% / 59.60%,
D* 20 in 2.48 s. At 16,384 it reached 66.89% / 71.44% / 74.55%,
D* 32 in 7.54 s. This swept search control beats the learners
when charging common preparation. Kernel time excludes generating
client puzzles and fitting the blank procedure. No exact time match.

The independent gpt-6.3-astra fit reviewer confirmed the snapshot
comparisons, and highlighted a stronger control. Transfer a teacher
of matched age from another run to remove dependence on a learner's
own history. Here the outer optimizer and decoder never changed.
The intervention tested improved teachers under fixed training
code. A new trial must let the *update rule itself* change and
measure how it improves a fresh procedure. One public run, no new
LLM calls and no private access.
