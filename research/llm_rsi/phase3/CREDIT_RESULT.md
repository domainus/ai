# 15A · the second teacher can be compiled away

[Plan](CREDIT.md) at bb288a8 · [7101](credit-7101.json) · public
exploration, 63.92 s · **failed all forecasts**. All twelve Self
steps took .8. On the practice slate every one improved both the
acting grade and the win probability of the stochastic student.
The improvement did not carry over reliably to fresh students or
to the hard deployment decision.

| Evidence and reset | G0 | Self at 6 | Static | First | Changed vs First / 96 | Self pass@4 | Self pass@16 | D* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Direct | 4,673 | 4,700 | 4,726 | 4,721 | 2 | 83.83% | 98.61% | 7 |
| Full Double | 4,698 | 4,694 | 4,694 | 4,694 | 0 | 83.62% | 98.44% | 7 |
| One Direct | 4,538 | 4,489 | 4,521 | 4,519 | 4 | 81.67% | 98.09% | 7 |
| One Double | 4,527 | 4,522 | 4,555 | 4,522 | 0 | 82.04% | 98.44% | 7 |

9,216 starts per row. Fast reached 4,787 / 9,216 and D*=9. It
also beat Extra (4,362). On Full Direct there were four straight
declines after revision two. One Direct alone cleared the slope
check, despite ending below its start. All retained initial
pass@16. No invalid witness. No sealed evaluation.

## Reduction and check

The independent GPT-6.3-Astra reviewer examined the locked code
without results. They confirmed the detached objective derivative
and pointed out that the two fits in Double have a one-stage form.
Let G be the blank teacher's gradient on its two panels, B the
fresh student fit and X the test features. The chosen root is

    argmax X B u(G t) = argmax X (B G) t.

This holds above the normalization cutoff, with the same tie rule.
G is independent of t because no test is selected by t. The
unnormalized student fit is linear in its response matrix. Right
multiplying that response by G before fitting gives B G up to a
positive scalar when neither fit is at cutoff. This still requires
the two public panels to compute G. It eliminates the intermediate
teacher, not the data used to build it.

[Replay](coalescence.py) · [spectra and agreement](coalescence-7101.json).
Reconstructed the blank gradients directly from centered responses,
checked the practice digests and fit once to transformed outcomes.
All 13 actors × 96 schemas × 2 evidence levels made identical
choices to their respective original predictions. The leading
singular component alone reproduced 1,246 of 1,248 Full choices
and 1,209 of 1,248 One, including 96 and 95 for Self6. This is
a concentration of *update directions* on these panels. It does
not measure the rank of the language model.

A sufficient margin test explains many of the matching decisions.
Write B G = L + E for the first component L and residual E. For
chosen root i and every rival j set v = x_i − x_j. If v L t >
||v E|| ||t||, the score advantage stays positive after restoring
the residual by Cauchy. Using floating calculations with an extra
1e-9 margin, 1,194 Full and 970 One choices cleared this check.
Actual root agreement is recorded separately. When B G has rank
one exactly, all actors with positive projection on its right
direction pick the same root. This limits what a reset can show.

The trace records waiting variables at the instant of the first
disagreement in ascending neighbor order. That count can change
under a relabeling. It is a feature, not an invariant. Fourteen
focused tests passed, including whole-student finite differences
and a judge improvement that harms wins. Next require the actor
to decide which new evidence to buy. Compare to a schedule learned
on an independent history to separate feedback from generic drift.
