# Phase II · Cycle 0 · Can neural verification survive recursive search?

**Public engineering pilot only.** Test the coupled generator and
verifier on one task. Choose model size, budgets and decision
thresholds from public development data. These choices require a
new, committed experiment before any confirmatory generation.
No run in Cycle 0 is eligible for promotion.

## Starting equipment

On 2026-12-12 the linked Bazzite environment and the host reached
through its existing authenticated SSH connection agreed on the
machine. The host reported Linux x86-64, driver 620.73.04, GeForce
RTX 5080 (12.0), 16,303 MiB total and 12,713 MiB free at inspection.
The existing project environment had Python 3.13.12, PyTorch
2.14.1+cu130 with native sm_120, cuDNN 92400, NumPy 2.5.5 and
Triton 3.8.0. The CPU host reported 31 GiB RAM with about 12 GiB
available and high swap use. Free disk was 287 GiB. Bound storage
and GPU memory from actual pilot measurements before scaling.

The project and ordinary model/dataset caches had no suitable
compact reasoning checkpoint or ready arithmetic corpus. Use
the existing environment without installing anything. A BF16
GEMM differentiated on device. Fixed-seed causal attention
forward and gradient tensors matched exactly on two draws each
with the flash and math backends. These smoke checks do not
establish deterministic training. Local Apple M5 Max, 128 GiB,
PyTorch 2.15.0 is for CPU tests, independent arithmetic and audit.

## Task and pilot

Given shuffled positive integers and a positive target, generate
a postfix arithmetic expression using each input once. Answer
tokens are operand references and +, −, ×, ÷. Only the syntactic
stack and unused operand slots constrain decoding. Zero or negative
intermediates and inexact divisions invalidate the answer. Require
the final integer to match exactly. Distinct expression trees can
solve a prompt. No ground-truth execution or hidden tests may
steer decoding or label ordinary recursive training proposals.

Use public generated problems with at most one large operand.
Vary arity, required operations, target and order. Reserve
combinations with multiple large operands for a fresh sealed
difficulty ladder. Keep test construction and its randomness
off the training host. Do not sample held-out cells to diagnose,
choose a curriculum, calibrate a judge, tune a threshold or stop
a run. Arithmetic unit fixtures are public. Measure difficulty
in the exam independently of the policy, including arity and
solution density. Preserve the exact definition of each rung
before generating it.

Start with a 50–120M parameter decoder. Train all weights using
causal next-token prediction on public worked examples. Fit
independent neural judges on public examples and incorrect
solutions. Measure the actual error overlap of independently
trained judges. A deterministic grader may supply public training
labels to fit the judges and a privileged public ceiling. Keep
the final examiner independent and log its accesses. Isolate
validation, public oracle and imperfect training roles. Check
prompt and expression permutations, exact arithmetic, gradient
updates, KV decoding, model dimensions, token likelihoods,
determinism, time and storage. Rejected or failed public pilots
remain in the ledger.

## What the confirmatory experiment must decide

* **A · Correlation and search.** Condition on true and false
  proposals separately. Predict where a fixed ordering fails as
  width increases, using the joint judge distribution. Compare
  it with an independence approximation. Also test a rule with
  randomized equivalent problem presentations and abstention.
  Keep a quantitative no-crossing outcome possible. A change in
  score alone is insufficient. Report false selections, false
  rejections, validity, abstentions and their denominators.
* **B · Timing.** Reverse the schedule of exploratory presentations
  while holding the realized count, training data budget, replay,
  candidate count, judge evaluations and model FLOPs fixed over at
  least five recursive updates. Compare all four OOD pass rates.
* **C · Combined mechanism.** Combine early randomized presentation,
  guarded selection and replay of earlier examples. Test against
  matched supervised gradient training, frozen-model Best-of-N
  search, the late and unguarded controls and a replay ablation.
  Include a public oracle-verifier ceiling. Estimate gains, losses
  and retention on the very same hidden problems across visits.

Lock numerical forecasts, sample sizes, all failed gates, accounting
units, tie rules and the paired Holm family before confirmatory
training. Seal the exact executor and difficulty ladder, reserve
every opening before use, and record hashes of configs, code, raw
rollouts, log probabilities, verifier scores, checkpoints and
examiner outputs. Inspect pass@1, 4, 16 and 64 separately at every
checkpoint. Record entropy, KL to the initial policy, unique valid
expressions, valid alternatives, weight and activation spectra,
and expected versus empirical selection errors. Require a clean
rerun, independent adversarial audits by the approved roster and
five consecutive corrected gains plus the matched wins and all
safety and diversity gates before any VERIFIED claim.
