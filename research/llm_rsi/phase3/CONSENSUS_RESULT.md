# 27F · Share evidence, do not assume independent lessons

**All public tests passed.** With G6 the same 48 reference
choices yielded 15,145 complete lessons by joint scoring versus
11,846 by separate scoring. This large gain is available to a
**fixed** algorithm. G6 gained only 222 over First6 when both
used it. The latter won 8 worlds, G6 won 23, one tied. This is
one training history, not evidence of compounding.

[Theory and protocol](CONSENSUS.md) · [forecast](consensus-8331.json)
at 919e071 · [observations](consensus-8332.json)
· [independent recount tests](../../../tests/test_rsi_phase3_consensus.py)

## Whole words

Percent of 16,384 panels by teacher. Bounds are before sampling
allowance. Messages used four steps and a fixed reliability of .5.

| Teacher | Separate forecast | Separate | Joint predicted interval | Joint | Messages |
|---|---:|---:|---:|---:|---:|
| Source | .10 | .09 | .10–.49 | .32 | .22 |
| G0 | 4.20 | 4.31 | 6.87–18.14 | 12.87 | 10.95 |
| G1 | 10.38 | 10.66 | 17.46–33.21 | 25.76 | 23.73 |
| G3 | 57.52 | 57.32 | 78.88–85.95 | 83.62 | 82.90 |
| G6 | 72.26 | 72.30 | 90.42–93.34 | 92.44 | 92.07 |
| First6 | 69.75 | 69.65 | 88.74–92.28 | 91.08 | 90.66 |

All joint observations inside. Maximum separate miss .002782
rounded up vs .015412 allowance. All three late gains exceeded
.12 for joint and .08 for messages. Whole recovery is different
from maximizing correct sites. At Source, joint recovered 9,492
sites against 10,162 separately. At G6 messages recovered 63,961
sites against 63,957 joint, despite losing 60 whole words.

Measured across all 98,304 panels, separate took .27 s, joint
15.36 s, messages 18.56 s. At this size, exhaustive masks were
faster than iterated NumPy messages. The accounting includes
producing proposals, excludes grading. Each joint panel has
65,536 words. End-to-end 41.36 s on the M5 Max. The law does
not grant speed credit, imply independence between teachers,
or cover a decoder given per-reference confidences.

## Independent challenge

A gpt-6.3-astra reviewer checked the threshold and both finite
inequalities, reproduced the public forecasts and independently
enumerated an asymmetric tie example. The original lower-bound
code could lose small probabilities when raising near-unit
success to enormous powers. At 48 correct references, density
.7, eight sites and width 256 it gave zero. After the trial,
sum the smaller tail directly and use log1p. The corrected
lower estimate .999962416 is below the exact-model success
computed from the tie formula. The largest change to a
locked public number is below 7e-11. Keep the original forecast
and test it at this absolute tolerance. No reassessment of
observed words. These are float estimates of analytic bounds,
with no last-digit coverage guarantee.

Next measure a downstream update. The test supplies pseudo-labels,
but the value for skill acquisition can still saturate, be
amplified by early mistakes or disappear against a static teacher.
