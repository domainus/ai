# 22B · Credit for the next update did not fix transfer

[Plan](CREDIT_STEP.md) · [teachers](credit-step-teachers-7802.json)
· [transfers](credit-step-transfer-7802.json) · [replay](credit_step_swap.py)
· [replay results](credit-step-swap-7802.json)

**Both failed.** Two histories in one 98 s M5 Max pass. On the
two trials the number of strictly improving steps was 2 and 0
under full grading, 0 and 2 under blind grading. The outcome
below is mean cosine to the true direction after learning a
replacement in two steps, then training new solvers. Neither
mode earned an assignment trial. No private access.

| Teacher | Full | Blind |
|---|---:|---:|
| Initial | .66599 | .66517 |
| G1 | .66566 | .66064 |
| G6 | .66514 | .66145 |
| Static | .66712 | .66026 |
| Frozen after G1 | .66693 | .66224 |
| Same age from other history | .66654 | .66224 |
| Trained with Adam | .66760 | .65632 |
| Constant mean recipe | .66913 | .67527 |
| Original with +.2 on all initial logits | .67716 | .67716 |
| No optimizer updates | .65712 | .65712 |

No updates includes both blank and perturbed initializations.
The code scored this diagnostic but did not gate it. The fixed
offset starts with otherwise blank parameters. All controlled
comparisons failed independently of this distinction.

## Does the new teacher propose a better change to itself?

An independent GPT-6.3-astra reviewer checked the nested derivative
and recommended separating step size. Replay from each saved
G1–5, before screening. Use normalized descent, but match both
observed displacement norms exactly in real arithmetic. The first
gradient matches the recorded gradient bitwise. Compute the second
gradient at the rival's own intermediate weights. Preserve the
original panels and child starts. Mean live minus alternative
over five forks, in thousandths of cosine on twelve new children
per fork, rounded.

| Mode and key | Original length | Live length |
|---|---:|---:|
| Full 7802 | −1.926 | −.655 |
| Full 7803 | −1.269 | −.569 |
| Blind 7802 | +3.989 | +1.939 |
| Blind 7803 | +1.161 | +.055 |

The last column is post hoc. The small positive paired effects
under Blind do not translate to higher final performance. Keeping
only the learned logit offset at deployment gives .66521 Full,
.65861 Blind. Keeping only the 24 fitted coefficients gives
.65776 and .65930. All zero gives .65764.

## Why a strong test of adaptation needs a shared cause

The reviewer identified a problem with interpreting the rotated
gradient control. A shift by one swaps blank and perturbed
starts. The second gradient then comes from a different state.
A loss from that disruption need not show that the practice data
carry useful information about a particular grading case.

In fact, condition on the trained teacher. Let R be the random
output of its two steps on a new child, including initialization.
The evaluation panels C are independent of R. Over any common
set of admissible outputs and for bounded reward J,

    E J(R,C) = E_R [ E_C J(R,C) ] ≤ sup_r E_C J(r,C).

A single best constant is enough in this population comparison
if attainable. This does not construct that constant or pay for
finding it. The mean weights need not attain it. It also allows
better algorithms for finding a good common recipe.

As a check, rotate *whole outputs* by even offsets, preserving
start type, and give each output the receiving child's grading
panels. The original hash and scores replayed. The true pairing
averaged .66514 vs .66298 over the other 15 shifts under Full
and .66145 vs .65913 under Blind. Of 256 pairs of rotations
including the identity, 32 and 44 respectively did at least as
well as the observed pair. These are post hoc counts on shared
data. No new training, no significant-result claim.

Next require practice and grading to share something an improver
can learn. Keep the actual questions and targets fresh. Measure
the value of a correct match against swapping complete replacements
and a fixed procedure that estimates the same persistent quantity.
