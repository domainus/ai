# 38B · Which part of a training rule survives a reset?

Public diagnostic using the two frozen 38A sources. No new source
optimizer search. This test can explain or correct a transfer result.
It cannot promote a system. [38A data](CARRY_RESET.md) stay unchanged.

## Correction to the earlier interpretation

Gemini 4 Neon High checked 59244f82. The sharp angle bound held.
The reset measured the log-coordinate transform T_L. Calling that
the effect of moving the student rule U_P into another learner would
be incorrect. T_L = T_{−L} exactly. It cannot distinguish a source
from its normalized inverse. Moreover the reset control names referred
to applying T to each method's **terminal state**. The actual frozen
training operators for Log, Long and Plain are the identity, for Static
the support prior, for Early the Live state at step 4. In 38A the
identity is already measured by reset G0 and Early's operator by
reset G2. No reset measurement there for Static's prior. Keep the
direct effects and failed gate. Withdraw any inference that moving
the actual U_P hurts the recipient.

If a symmetric signal S commutes with L, T_L S=S. The transform is
self-adjoint and all its multipliers are at least one. The numerator
of cos(T_L H,S) therefore stays fixed and the norm can only grow.
For positive alignment the cosine weakly falls. The inverse transform
weakly improves it. This can happen even with a very good teacher.

There is also no guaranteed ascent in 38A. For P proportional to
diag(10,1) and raw gradient diag(2,1), a positive multiple of
diag(1,−1) in L increases the already excessive eigenvalue ratio.
On a sphere the linear objective is proportional to
(2x+1)/√(1+x²) at ratio x, with derivative of sign 2−x. Trace
removal misses the radial projection in P. The small last-step swaps,
lack of a shorter log control and cancellation inside the signed gap
further limit interpretation. We report false approvals separately.

## Two different actions on a fresh gradient

Let L be a frozen source, l the recipient's current log state and
H its traceless normalized momentum direction as in 38A. For **Signed**,
form Y=sym(P_L H). Use the unique traceless direction proportional
to the inverse exponential derivative at **l** on Y, with its trace
removed. In the recipient eigenbasis let a_i=exp(l_i). Before removing
the trace the elementwise multiplier on Y is

    2 φ(l_i−l_j) / (a_i+a_j),     φ(t)=(t/2)/tanh(t/2), φ(0)=1.

This is the reciprocal divided difference in [38A](CARRY.md).
We may scale all a_i together. Subtracting identity in log space
only subtracts a radial vector before sphere projection. Normalize
the final direction. With l=L this recovers T_L. With l=0 it
retains the teacher sign. U0, Minus, U_log and U_two use L=0,
−L, the ordinary Log endpoint and Live G2 respectively. Aligned
and Misaligned subtract the projection of momentum on the current
P before trace removal for the ± teachers. This tests sensitivity
to the radial term. It does not guarantee ascent after the second
projection or a finite step.

For **Shrink**, work in the eigenbasis of the teacher L with simple
spectrum. Split H orthogonally into the line spanned by L, the rest
of the diagonal and all off-diagonal entries. Use weights (1,.65,.04).
Unlike Signed, the action of this filter is invariant to negation of
the teacher. It carries the teacher's axes, so it could reconstruct an
old answer. Compare with copying, dropping the old line, and replacing
the recipient's evidence.

## Price a fresh direction by repeatability

For two independent identical-law normalized initial gradients H,H'
let H_j be the projections just described. Conditional on the frozen
teacher, set b_j=E‖H_j‖² and s_j=E〈H_j,H'_j〉=‖E H_j‖². Independence
and expansion of the square give 0≤s_j≤b_j. Ignore null components.
For fixed weights w the expected alignment per root mean square
length, **before per-example normalization**, is

    R(w) = (Σ w_j s_j) / √(Σ w_j² b_j).

With u_j=w_j√b_j and v_j=s_j/√b_j, R=〈unit(u),v〉. Orthogonal
projection gives ‖v‖²−R²=‖v−R unit(u)‖². Hence the exact best
nonnegative weights are proportional to s_j/b_j for nonzero signal.
The squared attainable credit beyond just the old line is
s₂²/b₂+s₃²/b₃. For T_L use individual elements in the L basis
as the orthogonal coordinates and the same formula. This optimizes
a population signal ratio, with no guarantee about second steps,
whole assignments or pass@k.

From m fresh gradients estimate b by mean squares and s by the
average over ordered distinct pairs. Expand the latter to obtain
(m‖mean‖²−b̂)/(m−1). Both estimates are unbiased. The fitted ratio
is clipped to [0,1] and its plug-in optimum is descriptive only.
Nothing in training sees this diagnostic. In development on 9111
with source-fold repetitions the off-diagonal share reached .84–.88,
its fitted weight .04–.05, the remaining diagonal .64–.67.
Copying the entire source direction also looked competitive.

## New public checks

Recover Live and Log from 9130 and verify every update hash before
proceeding. At key 9133 take 32 fresh 32-vendor gradients at I on
folds 5–6. Report all six snapshots. At G6 in each channel predict

1. Off-diagonal share >.75 with weight <.09. Old weight >.90.
   Remaining diagonal weight in (.35,.90).
2. Plug-in R increases strictly from T_L to Raw to the old line to
   Shrink. Shrink is within .015 of the three-block plug-in optimum.
3. Signed beats Minus by >4 pass@1 points and U0 by >3. Shrink beats
   Raw by >6. The absolute difference using Shrink with the Live
   versus Log teacher is <3. Unmodified solver reuse beats Shrink
   by >10.

Use four fresh paired classrooms at 9134. Score them on new public
vendors at 9135, in all other respects as for the second reset of
38A. No changes to SQL feedback, budget, scaling, acceptance or rungs.
Raw uses the incoming direction unchanged. Fast grants it step 8
instead of 2.5. Inflate repeats the old T_L transfer. Diag keeps the
whole diagonal. Perp drops the old line from Shrink. Shuffle assigns
the same replies to unrelated vendors. Source replaces the two
recipient panels by two new panels of the same size on source roles.
Copy costs no recipient queries and takes the old log direction out
to the maximum two-step path length 5. Reuse takes the unchanged
source head. Log and g1–g5 use Shrink with alternative axes.
Control costs differ. This is a mechanistic check only.

For a strong operational witness of useful transfer beyond copying,
require Shrink to beat Copy, Source, Log, Diag and Fast by at least
one point at pass@1, weakly beat all at pass@4 and pass@16 and extend
D* in each channel. Compare Signed to U_log, U_two, Copy, Fast,
Minus and U0 by the same rule. If a branch fails, reject that witness.
None of these checks identify a recursive effect on their own.

Run `research.llm_rsi.phase3.repeat_trial` in the 38A environment.
Verification includes the operator sign control, Fréchet derivatives
at different base points, exact paired products, orthogonal
decomposition, trajectory hashes and all packed rate checks.
