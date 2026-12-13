# 22B · Credit for what a replacement learns

Two public histories 7802 and 7803, one pass. Keep the
[22A](REFLEX.md) source and comparison law exactly. Its teacher
learned to improve a solver and then failed as a teacher of a
fresh optimizer. Here every training reward passes through
a new optimizer. Ask if this fixes the problem, and if teaching
oneself is necessary.

## Which derivative?

A child starts with the original Qwen program of 22A, including
its 24 trainable coefficients. Give every child one more scalar.
Twice its value offsets all initial source logits, a direction
[previously excluded](POLARITY.md). Half of children start at
zero. Half start .2 from zero in random directions. Each child
fits a solver and verifier on each new panel in six steps as in
22A. Its merit J on a batch averages the resulting Strong cosine
or Blind prediction of new answers. No child sees the other
children's gradients.

Take two steps from child x with a teacher t and initially empty
optimizer history. Every step uses the [22A update](reflex.py)
with the **new** Qwen code, h=.10, moments and times 1,2 of
the six-position schedule. The teacher has 24 coefficients. Its
Qwen code is shared across histories and roles. Its raw model
budget is the original one call of 2,352 forward positions.
For each child use separate practice batches A and B of 16
panels and a separate grading batch C. Suppressing history,

\[
 x_1=U_t(x,-\nabla J_A(x)),\qquad
 x_2=U_t(x_1,-\nabla J_B(x_1)).
\]

Train t on the sum of \(J_C(x_2)\) over children. The first
gradient is independent of t. The derivative through the second
includes the product of the Hessian of \(-J_B\) with the
derivative of \(x_1\). [Implementation](credit_step.py).
Compare centered differences through the entire computation.
The paired first-order baseline from 22A does not order these
finite steps. This is a controlled test of *training a procedure
to train another procedure*. No gradient passes through the
assignment search.

## Six rounds

[Trial](credit_step_trial.py). Two more steps, now on t itself.
In each use four fresh children, 32 grading panels per child.
Screen the resulting teacher against its incumbent on eight
other fresh children with 32 grading panels each. Promote only
strict gains, throwing away all trained children and momentum.

Self freezes the current teacher during its two upper steps,
then uses the newly installed teacher next round. Static applies
normalized descent instead at this upper level. First holds the
actor from round one. Adam and Momentum use the fixed 22A
optimizers. Cross takes the other history's Self actor of the
same age, before promotion. It can neither see that history's
new actor nor affect Self. Cross borrows a separately trained
teacher to break dependence on one's own history. It is a causal
diagnostic with extra upstream work. Here and below all ordinary
training arms have identical model, gradient, panel and screening
budgets. No equality of elapsed time or instruction counts.

## After saving the histories

Give each teacher 32 fresh children, 16 per start type, each with
32 new grading panels and the same two practice budgets. Test
mean true alignment, separately record the training criterion.
Include fixed Adam and momentum as teachers. Rotate G6 child
gradients one position at each step to disrupt pairing. Also
test the single mean recipe trained by G6 on 32 different children
and the untrained fixed +.2 offset from 22A. These last controls
test shortcuts. No fresh feedback is required to deploy them.

At rounds 2–6 replay the two upper steps from each exact Self
incumbent with the same gradient batches, substituting only
normalized descent as the actor. Compare the two proposals before
screening on twelve new children per fork. The second gradient
can differ because the first proposal changed. Only the original
first derivative is fixed. None of this feedback affects training.

For each mode require at least three rising steps per history,
pooled improvement of .03 over G0, .01 over every listed
alternative and G1, and positive mean paired proposal effect
in each history. Keep the thresholds from 22A. If either mode
fails, no assignment or private trial. A shared universal teaching
rule could be useful while losing the comparison against Cross.
Run python -m research.llm_rsi.phase3.credit_step_trial.
