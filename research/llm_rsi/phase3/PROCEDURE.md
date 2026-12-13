# 20B · Can the system export a better learning procedure?

Public key 7602, one pass. [20A](REWEIGHT_RESULT.md) kept one
algorithm and improved a panel-specific estimator. Now **destroy
the estimator as well as the solver**. Transfer only the program
that learns the estimator. Use the same [error model](REWEIGHT.md),
with new masks, signs, observations, school directions and jobs.

## What changes

For every panel, each program starts at reference weights of one.
It makes six passes to infer the correction for that panel's reports.
It then teaches the local solver as in 20A. A program contains a 6×10
schedule and up to six conditional additions. There are no slots for
report identities, answers or fitted corrections.

[The interpreter](procedure.py) controls ten numbers on each pass.
Four logits mix dot products, cosines and two ridge versions of
the cosine matrix. Before deleting the diagonal the ridge kernels
are \((I+\lambda A/12)^{-1}A\) for \(\lambda=.25,1\), with A the
Gram matrix of length-\(\sqrt{12}\) directions. Each kernel has
unit mean squared row norm after diagonal removal, separately
within each panel. Apply the mixture to peer weights, optionally
add a multiple of the previous message and pool by context.
Three controls adjust the temperature, reference floor and tanh
gain in the 20A transform. A skip mixes in the old h before RMS
normalization. Feed back the new h minus an adjustable multiple
of each report's own message. The initial mixture is nearly uniform
and memory, skip and subtraction start at zero.

Qwen3-4B-Instruct-2507 writes bounded programs with two distinct
tests, signs, mean or
product, slope and size. The tests observe the preceding learner
state, including the agreement with its prior version, concentration
of its frequency scores and compatibility of the peer messages.
[The editor](procedure_editor.py) gives Qwen only the earlier accepted
tests and last contest gains. Each accepted edit changes the program
that generates the next learning trajectory and gradient. The language,
the gradient calculation and the external choice of winner remain fixed.

## Pricing a revision

For a proposed gate a add \(a(S_{it})b_t\) to the control vector on
pass t for panel i. Differentiate the final development utility J with
respect to a distinct temporary perturbation of each vector along
the current trajectory. Denote these derivatives by \(g_{it}\). Then

\[
 \left.\nabla_{b_t}J\right|_{b=0}=\sum_i a(S_{it})g_{it}.
\]

The new direct derivative is the gate output. The derivative through
its argument multiplies zero at insertion. Downstream paths through
the existing program are already in g. This gives an exact local
derivative where smooth, with the framework's subgradient at kinks.
Test it by finite differences perturbing the first pass only. Take
the sign times the proposed step size and **actually teach from
scratch** to judge the offer. A local slope need not predict a
large step. Score the incumbent first and break ties by order.

## Controls and budget

Train six generations. Each gets 40 fresh development panels for
one reverse pass. A fixed independent 56-panel jury scores all six
offers plus the incumbent. Each panel has 48 schools of 24 reports.
Informed gets mean signed correlation C with the actual correction.
Blind gets peer agreement on 32 other schools divided by
\(2q^2/\pi\), an estimate of \(C^2\) before selection. Do not
interpret the reused jury as an unbiased assessment.

* **Self** inherits code and sends results back to the proposal model.
* **Open** inherits code in the same way, always prompts from scratch.
* **Flat** makes a one-edit offer from G0 using the current gradient
  batch, keeps the best to date. Open and Flat share the same drafts.
* **Schedule** learns independent controls for each pass by sign
  gradients. **Adam** uses bias-corrected accumulated gradients,
  including attempted steps that lost. Both search all six rates
  (.08, .16, .24, .36, .54, .81) each generation. No state gates.

Each model arm gets 36 logical drafts, 512 input and 8 output tokens
each, and 18,684 forward positions. Pair uniforms across arms. Use
a fresh batched cache per distinct call. Reuse identical drafts,
including G1. Schedule and Adam use no model and the same number
of lesson, gradient and jury passes. These are controlled counts,
not equal time. Report wall time. Compare separately to the
20A rule, doubled search cap for start, and **Hand**, a fixed
schedule developed during prototyping with angular ridge .25
and subtraction .15. **Mean** replaces Self's final state-dependent
controls by their per-pass jury means. It is a post-training
intervention. Known correction is privileged and unranked.

## Test after erasure

Save the code before scoring. Parse only program definitions and
labels for transfer. Rebuild every correction from ones on 48 new
panels with 46 schools and 48 with 50. No jury at transfer. Two
new students per panel each get the same 48 comparisons across
arms. Use the [20A solve protocol](REWEIGHT.md) on 1,152 new
tasks, 16 paired starts each. All six development generations
are scored on the same tasks. No result returns to the editor.
Use the fresh agreement check for diagnosis only.

For each of Informed and Blind require three or more actual edits,
three gains each in @1 and @4, at least two percentage points at
both and strictly higher @1 D* against every named control including
start and Mean, retained @16 from start and zero invalid covers.
A win over start alone cannot establish any need for state-dependent
edits. A tie with Open cannot establish improved proposal generation.
This is a small public test of a learned update within a fixed outer
optimizer. It cannot establish unbounded recursion or qualify for
confirmation. No private data, key, exam or deployment.

Run `python -m research.llm_rsi.phase3.procedure_trial` with the
offline MLX environment from [inventory](inventory.json) plus
PyTorch 2.15.0 and SciPy 1.18.1 on the M5 Max.
