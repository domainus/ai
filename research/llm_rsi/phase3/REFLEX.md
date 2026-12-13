# 22A · Can an optimizer propose a better update to itself?

**One public screen, 7801.** Test the proposals before paying for
a new assignment trial. [21B](ADVISERS_RESULT.md) found no room
to improve immediate decisions on its actual Self menus. Replace
menus with continuous changes. The optimizer that learns from
judgments also proposes how to change its own update. This is
a differentiable procedure with one frozen Qwen3-4B authoring
call. Only the procedure's coefficients can change.

## Fresh solver, fresh grader

Each panel has a uniform unit vector u of dimension 12 for the
[assignment solver](REWEIGHT.md) and 12 unfamiliar sources
with signed qualities q from [21B](ADVISERS.md). The source
gives one known-positive response c, then ten answers to fresh
Gaussian comparisons x and another ten for evaluation. Each
answer is an independent sign of mean q times the correct sign
of the inner product with u. The simulated reports are not model
judgments. The learner sees c and signed inputs l = yx.

Fit a solver vector w and source logits z. Use the working probability
\((1+\tanh(w^\top l)\tanh z_j)/2\) for a response from source j.
The true comparison law uses a step. Up to a constant the negative
log likelihood for one response with \(a=w^\top l\) is

\[
 \log\cosh a+\log\cosh z_j-\log\cosh(a+z_j).
\]

This follows by expanding cosh of a sum. The two derivatives
are tanh of each argument minus tanh of the sum. Add one
calibration derivative \(\tanh z_j-c_j\) per source. Start at
\((0,c/2)\), take six full gradient steps on this fixed batch.
Prior public development checked a grid of fixed step sizes and
a gradient direction on unrelated draws. Base descent was already
strong, about .63 cosine at ten answers per source.

## What changes

[Update code](reflex.py) · [interventions](reflex_trial.py)

Qwen writes six groups of four gated vector operations once
(384 padded inputs, nine outputs per row, 2,352 forward positions).
Concatenate all 24, including repeats. RMS normalization uses
a floor inside the square root of 1e−8 added to the mean square.
Define a as the RMS-normalized gradient and F as these 24 rows
of directions times gates. Directions include normalized momentum,
soft sign, change from the last gradient, Adam, current weights
and a radial subtraction. Gates include timing and agreement
with prior signals. The exact finite language is in the code.
At width d a procedure with parameters r proposes the displacement

\[
 -\frac{h}{\sqrt d}\left[a+3\tanh(F^\top r/3)\right].
\]

Use h=1 on the joint solver. Differentiate **through all six steps**
with respect to r. Strong maximizes mean cosine to the known u.
Blind only gets mean log likelihood versus fair guessing on new
responses from the same sources using normalized w. This criterion
ignores a simultaneous reversal of w and z. Calibration in the
practice data breaks the symmetry. Neither criterion is a guarantee
on fresh assignments.

For six generations use that same update with h=.09 to change
r itself, starting at zero. Use a fresh 64-panel gradient per
generation. Accept the proposed change only for strict improvement
on 128 other fresh panels under the corresponding criterion.
Keep gradient history even after rejection. Every arm sees the
same data and same Qwen code. Start keeps normalized descent in
the upper role, First freezes after step one. Also try fixed Adam
and normalized momentum (decays .8 and .95 for first and second
moments). Length keeps only Self's step length on that arm's own
trajectory and Direction keeps only its direction. All arms train
r. Each computes both upper moves even if it only uses one.

## Two erasures and six interventions

Direct transfers the procedure alone to train blank solvers.
Child starts the coefficients at zero again, applies the transferred
procedure for six steps on new batches of 64 without screening,
discards it and transfers the child alone. Include fixed optimizers
directly in both roles. Test on 1,024 fresh panels after training.

At each state on G0's Child path fix the parent weights, gradients
and optimizer history. Evaluate all proposals on the same fresh
panels, also swapping only length or direction with G6. For the
negative-reward gradient g and any displacement s, first-order
reward gain is \(-g^\top s\). If g and s are nonzero, expanding
the squared norm of their unit vectors' sum gives
\(-g^\top s\le\|g\|\|s\|\), equality exactly in the direction
of normalized descent. The zero cases give zero directly.
**At fixed length a better direction therefore needs generalization
or finite-step effects.** This concerns the in-batch linearization.

Forecast both modes gain at least .03 mean true cosine over G0
and .01 over every control including Self1 after each reset,
with three or more rising transitions. The mean paired gain
over the six interventions must also be positive and beat keeping
only the learned length. If either mode fails, stop before spending
on exact covers. These gates only screen a mechanism. They say
nothing yet about held-out pass rates. No private instances.

Run python -m research.llm_rsi.phase3.reflex_trial in the 20B environment.
