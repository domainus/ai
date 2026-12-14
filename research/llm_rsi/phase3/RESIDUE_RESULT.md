# 44D · Harder homework did not improve the next teacher enough

[Public test](RESIDUE.md) · [result](residue-9219.json) ·
[collection](residue.py) · [full run](residue_trial.py).
**Failed.** Uniform deletions left tasks that the initial solver
finished 669/768 times, versus 541 for the last learned teacher.
Yet the fresh Uniform pupil finished 12 more of the 4,608 deployment
attempts. It used 73,635 proof nodes versus 123,931. No weaker run.

| Pupil | @1 | @4 | @16 | D* 12 | Proof nodes | Demo wins | Solve s |
|---|---:|---:|---:|---:|---:|---:|---:|
| g0 | 39.24 | 66.67 | 83.68 | 54 | – | – | 3.95 |
| sharp | 42.45 | 63.83 | 77.43 | 54 | – | – | 3.89 |
| g1 | 43.84 | 66.30 | 81.94 | 54 | 140,349 | 527 | 6.44 |
| g2 | 45.01 | 66.86 | 78.82 | 60 | 162,150 | 553 | 6.79 |
| fixed2 | 43.21 | 63.89 | 80.90 | 54 | 134,510 | 543 | 6.83 |
| g3 | 43.53 | 65.96 | 80.90 | 54 | 148,022 | 528 | 6.77 |
| fixed3 | 44.94 | 67.34 | 80.90 | 54 | 107,345 | 547 | 6.48 |
| g4 | 45.10 | 67.69 | 80.21 | 54 | 130,843 | 549 | 6.48 |
| fixed4 | 43.88 | 66.52 | 79.86 | 54 | 124,679 | 550 | 6.14 |
| g5 | 44.86 | 69.22 | 81.25 | 54 | 149,690 | 552 | 5.85 |
| fixed5 | 42.97 | 64.18 | 78.13 | 54 | 127,544 | 551 | 6.07 |
| g6 | 45.27 | 66.31 | 81.25 | 60 | 123,931 | 541 | 6.26 |
| fixed6 | 44.42 | 65.91 | 80.90 | 54 | 129,260 | 560 | 6.19 |
| first | 43.99 | 66.41 | 80.56 | 54 | 146,470 | 536 | 6.14 |
| lag | 44.34 | 67.09 | 81.60 | 54 | 129,803 | 538 | 6.06 |
| double | 44.01 | 66.69 | 81.94 | 60 | 138,893 | 558 | 6.33 |
| uniform | 45.53 | 66.36 | 79.17 | 54 | 73,635 | 669 | 6.01 |

Rates in percent. D* in gates. No arm reached 50% on either
16-wire rung. Demo wins counts one diagnostic attempt per residual.
G0 is Demo and Sharp doubles its logits at inference. Double instead
uses Sharp to teach an ordinary pupil at round six. First and Lag
swap in G1 and G4 to teach that same pupil. Timings sum solver
calls only, excluding independent replay. Overall time 118 seconds.
All 34,402 emitted programs passed. Zero gap on each rung.

Live and Fixed shared G1. Later paired pass@1 differences were
+1.80, −1.41, +1.22, +1.89 and +.85 points. The final advantage
over the best alternative was −.26/−.78/−2.43. Only G1 and G2
set half-point records, and Double tied G6 on the frontier.
Sharpening Demo alone bought 3.21 points at @1 but cost 6.25 at @16.
The trained pupils avoid some of this loss. None beats Demo at @16.

Each chain used 4,608 supplied programs and 36,864 training rows.
Live scored 756,764 teacher actions and spent 854,985 proof nodes
across 13,227 unexposed queries. Fixed scored 765,694 and spent
763,687 across 13,168. Repeated examples count toward the eight
draws per problem. On the last batch Uniform supplied 4,260
distinct task-action pairs versus Live's 4,903. There was no
carry-over of labels. Changes in the sample count of distinct pairs
are part of the effect of the teacher. No wall-clock efficiency win.

### Review of 44A and B

Independent Gemini 4 Neon review at `2c3992bb` highlighted why
a single-attempt win is insufficient. In [44A](DELETION_RESULT.md)
Demo was faster and won @16. The complete checker redundantly
searched known actions, and a zero from the weak teacher could
mean missing evidence. Here we skip exposed actions, train on
exact bits, charge each distinct query, and include a temperature
control. In [44B](RESCUE_RESULT.md) passive training took more
proof nodes at source but fewer when teaching the replacement.
The [44C selection effect](WINNER_RESULT.md) concerns the hindsight
teacher. A pre-answer policy with a sufficient observed input does
not have that bias. And 44A's uniform-word calculation does not
model a uniform choice at each state.

This one public chain shows that a fitted solver can change its own
training distribution. The small transfer differences do not support
successive improvements in that ability. The next mechanism should
change which computations the learner can perform.
