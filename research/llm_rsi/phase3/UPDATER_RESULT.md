# 21A · Better teaching, equally good fixed estimators

**Six gains after two resets. Failed both margins against Spectral.**
On one public seed the effect survived throwing away the parent
before a new solver learned. A fixed calculation on the same reports
was enough to produce an even better teacher on these tasks.

| Parent given to a new verifier | Parent cosine | Child cosine | Checked / 18,432 | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | .200 | .251 | 7,611 | 41.29 | 43.80 | 45.05 | 20 |
| G1 | .309 | .353 | 8,259 | 44.81 | 47.28 | 48.09 | 20 |
| G2 | .443 | .473 | 9,445 | 51.24 | 54.09 | 55.30 | 24 |
| G3 | .573 | .558 | 10,198 | 55.33 | 58.43 | 59.55 | 24 |
| G4 | .686 | .616 | 10,322 | 56.00 | 59.75 | 61.37 | 24 |
| G5 | .758 | .647 | 10,687 | 57.98 | 61.29 | 62.67 | 24 |
| G6 | .804 | .661 | 10,871 | 58.98 | 62.71 | 64.58 | 27 |
| Fixed at G0 | .471 | .496 | 9,375 | 50.86 | 53.98 | 55.30 | 24 |
| Fixed at G1 | .602 | .570 | 9,952 | 53.99 | 57.37 | 59.20 | 24 |
| Pool | .519 | .533 | 9,535 | 51.73 | 55.46 | 57.03 | 24 |
| Spectral | .922 | .706 | 11,027 | 59.83 | 63.10 | 64.58 | 24 |
| Two passes, post hoc | .865 | .685 | 11,014 | 59.75 | 63.13 | 64.67 | 24 |
| Exchange | .035 | .032 | 6,409 | 34.77 | 36.43 | 37.41 | 20 |

[Protocol](UPDATER.md) · [teacher and replacement records](updater-rules-7701.json)
· [raw counts and work](updater-hits-7701.json)
· [reviewer's two-pass challenge](updater-replay-7701.json)

The fixed-at-G1 arm still updates the parent through generation six.
Only the rule assessing those updates stays at G1. G6 gave 919 more
checked starts than this intervention. At 16 starts G6 added 97
solved tasks and lost 35. Against Spectral it added 38 and lost 38.
At multiplier 27 G6 cleared 50% by 13 starts in 3,072. This
threshold crossing is sensitive to small shifts. All claims were
checked in [crew.attempt](crew.py#L58-L62) against the original
matrix. No invalid acceptance. A common exact checker cannot measure
drift in the quality of the noisy advice.

## Which change survived the resets?

The [derivation](UPDATER.md) predicted the mean raw child gradient
along its target as .26383 and its mean squared perpendicular length
as .08633 for the fitted G6 parents. Observed .26305 and .08563.
The maximum absolute standardized error of the former over all
reported teachers was 1.32 or less. All three directional forecasts
passed. An independent GPT-6.3-Astra review reproduced the moments
with unequal tape sizes and suggested two decisive checks.

**Only signed alignment survives in law.** Fix the true parent
direction. For two unit teachers of equal signed cosine to it, there
is an orthogonal transformation fixing the truth and taking one to
the other (reflect along their difference when distinct). Apply that
transformation also to every fresh parent context z. It preserves
its Gaussian law, every reported preference, and every teacher
weight. The coupled children and subsequent solves agree exactly.
This is a distributional argument. Individual answers may change
on one common unrotated tape. No history advantage beyond the
cosine is identifiable here.

**Two passes suffice to challenge the result.** Pool
\(A_i=(X_i+Y_i)/2\) by school. The conditional second moment from
the protocol gives
\(E[A_i^\top A_i]=dI/(2n)+(1-1/(2n))a^2\theta\theta^\top\)
by applying the formula to each unit vector. Subtract the isotropic
term and apply the centered empirical matrix twice to the initial
axis. [Replay](updater_replay.py) matched the old G6 and child
records before scoring only this new competitor. Each of the two
passes uses one forward and one transpose multiplication per school.
This equals the four directional products in the symmetric update,
with extra averaging, retention and replay of the pooled matrices.
No additional labels. See the [coupling and matrix tests](../../../tests/test_rsi_phase3_updater.py).
The primary screen took 51.64 s, supplemental replay 10.79 s.

This is simulated supervision and a fixed numerical update. No
language model or private exam ran. To test an improvement to the
procedure itself, change which evidence becomes available, then
transfer that choice after erasing the panel calibrations too.
[Ledger 234](../ledger.jsonl#L234).
