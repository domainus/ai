# 21B · Every later choice on the Self path was already available to Start

**Public 7702. Both modes failed both resets.** On the [specified
test](ADVISERS.md) the model improved how to train a solver. There
is little evidence that it improved how to choose the next revision.

## What would have happened with the old judge?

An independent GPT-6.3-astra reviewer pointed out that a different
judgment also changes what Qwen sees next. Static and Self soon face
different options. The review covered the code and design, not outcomes.
After the pilot I [repeated the elections](adviser_replay.py)
on the [saved options](adviser-rules-7702.json) with exactly the same
eight panels and coins, replacing **only** the rule that tests
advisers. This replay reproduced all 55 recorded question traces from
rounds 2–6 and all non-privileged grade estimates exactly.

| Self round | Start choice | Frozen G1 | Hand | Live | Best J minus keep |
|---|---:|---:|---:|---:|---:|
| 2 | 5 | 5 | 5 | 5 | .02701 |
| 3 | 3 | 2 | 0 | 2 | 0 |
| 4 | 4 | 6 | 0 | 6 | 0 |
| 5 | 4 | 4 | 4 | 4 | .01974 |
| 6 | 1 | 1 | 1 | 1 | .00940 |

Indices are in proposal order. Zero keeps the current program.
All four rules attained maximum measured J **at each step**.
Round 4 changed an instruction with no effect on this score.
Neither this tie nor a changed ranking guarantees identical later
offers. The [replay](adviser-replay-7702.json) measures the immediate
choice only. Across *all* arms' 55 options lists the same sequence
of live judges missed zero maxima vs 13 for Start, one for G1 and
two for Hand. Mean gains were .012586, .007564, .012543 and .012123.
These are overlapping comparisons from one trajectory per arm,
with the same jury randomness reused within each round.

## Erase the solver, then erase the teacher too

[Checked starts](adviser-hits-7702.json) out of 18,432, in order
G0 through G6. Each column uses the same public 192 panels, six
rungs and 16 starts. Starts are not independent replications.

| Transfer | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Self | 10507 | 11638 | 11938 | 11938 | 11938 | 12895 | 12387 |
| Direct Strong | 10507 | 11638 | 12579 | 12579 | 12679 | 12900 | 12900 |
| Child Self | 11991 | 12120 | 11966 | 11966 | 11966 | 12049 | 12130 |
| Child Strong | 11991 | 12120 | 12172 | 12172 | 12092 | 12095 | 12095 |

All four passed the growth count at @1 and @4 and retention at
@16. None passed either margin or depth. Direct Self ended at
67.20 / 69.88 / 71.09%, D* 30. Hand got 72.42 / 75.31 / 76.22%,
D* 32. Strong Flat beat Strong 13,461 to 12,900 @1. Multiple
controls already reached the last rung. Even without the depth
comparison both margins would still fail.

In [Child](adviser-reset-7702.json) Self6 changed 80/192 decisions
vs Start, 68 vs G1. Mean chosen J was .66193 vs .64747 and
.66143. Against Static6, **the program produced by the frozen
judge**, the registered difference was .00192 vs required .02.
Hand got .66653. At @1 Self6 had 18 more hits than Static6 and
70 fewer than Race6. Even selecting maximum J attained only
12,327, 215 more than Static6. This is the measured performance
of a privileged selector, not an upper bound on test success.
All lists reuse one bank of 64 public programs scored on 256
calibration episodes. Child uses one vote per list and new random
options. The fixed-menu test above follows the actual eight-vote
protocol separately.

The reviewer's other counterexample is now a test. At Start
a new adviser scores 0, one check scores −.15 and two at most
−.30. At the 24-test cap each has two checks. Editing S8E4
changes the text but neither threshold can fire. The logged
`changed` flag tests syntax alone. Choice counts above test behavior.

One M5 Max pass took 134.46 s including 37.29 s on 27 physical
Qwen batches. Charged every logical draft, even on cache hits.
203 distinct development evaluations, 36 distinct deployments.
Exact covers only. No private data or weight updates. Next change
the **offers** and test them before any selection.
