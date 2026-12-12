# Cycle 3 · Does robust admission enable discovery?

Registered before public neural trials, training, or any access to this
ladder. This cycle isolates one mechanism. Repeat the same noisy verifier,
but **discount a unanimous panel** when one judgment may have been copied.
[Exact predictions and limits](BOUNDARY.md) are conditional on a known
simulator. The neural transfer hypotheses below can fail even if the
simulator behaves exactly as specified. No result promotes automatically.

## New instruction family

Keep the width-32 causal transducer, horizon 10, tied embedding, two output
aliases per state and dense [budget](../CYCLE1.md). State starts at zero.
Opcodes 0, 1, 2 add 1, 2, 3 respectively modulo eight. For each other
opcode j, compute SHA-256 of the ASCII string `domainus-rsi-c3/j/x`
with j and x replaced by their natural decimal representations. Map state
x to the zero-based rank of that digest among the eight digests for j,
smallest first. A collision aborts. The public simulator checks adjacent
proposed states. A separate, sealed interpreter advances its own correct
state by counting smaller digests. The learner receives no new-opcode
targets except in the explicitly privileged full-supervision control.
No per-token feedback comes from the verifier. Only a selected whole
proposal is distilled. These are new opcodes to the network at exposure,
not a claim of zero-shot generalization to untrained tasks.

Use seeds 201…216. Warm up for 128 updates of 65 independent anchor
examples, length uniform in 3…5 and iid uniform opcodes 0…2. Choose
aliases by fair coins. For each of five generations g, expose j=g+2.
Draw 900 length-five challenge prompts. Begin with iid anchor opcodes.
At one position uniform over the five, replace the opcode with j with
probability 1/2, otherwise uniform in 3…j. For g≥2 with independent
probability 1/2 replace a different uniform position with a uniform
previous opcode from 3…j−1. This includes rehearsals. The verifier
sees the whole program. Draw **eight** candidates per prompt before
any update. Add 270 new length-five anchor examples with only opcodes
0…2. Use the unchanged CE + 0.5 KL(previous || student), AdamW,
18 batches of 50 selected and 15 anchors per generation. Warm LR
0.003 and update LR 0.001. Reset optimizer each generation and never
reset the weights. Ignore inactive tokens but compute all ten positions.

## Verifier and comparisons

Each candidate receives 25 base grade draws. When the independent copy
flag fires, the first grade replaces all 25. Use exact integer draws
from 0…7199 for grade probabilities, 0…999 for copying and 0…124 for
the tie coin. Share draws across counterfactual rules. Keep the raw
draws, the applied grades or their lossless reconstruction, all selector
indices, confidences and trajectories. Initial d=1/4, then
d=3/8−(last selected valid count)/3600 in the public simulator for each
noisy training arm. The adaptive judge observes training validity only
to set this scalar. The middle grade remains informative at all d.
Every selector takes the first maximum with the first proposal as fallback.

- **robust25** admits 14…24 middle grades, or 25 with probability 31/125,
  at ρ=0.05. This is the sole candidate for a frontier claim.
- **shared5** admits at least four of the first five middle grades at
  ρ=0.05. **iid5** uses the same rule with independent calls. **rank**
  takes the first grade unchanged and **cap** clips it at one. Frozen
  versions of robust25 and shared5 distill from the fixed initial model,
  with the same labels, KL reference schedule and verifier evolution.
- **perfect** distills the first locally valid program, or the first
  proposal if none is valid. **anchor_sft** consumes fresh anchor labels
  only. **full_sft** uses labelled challenge examples, a deliberately
  strong control. Both take 224 batches of 65 per generation. The perfect
  control and full supervision have privileged public task feedback.
- Frozen inference-only search uses the initial model at width 1+g under
  rank, cap, shared5, robust25 and privileged perfect rules. It uses the
  initial channel and fresh groups of independent proposals per decision.
  The first decision block is shared across counterfactuals. Charge the
  full dense budget to each. Log actual grade and label work separately.

Use 22,140,518,400 dense Transformer FLOPs per generation or per extra
search proposal for a deployment of 63×128 decisions. Charge every
noisy training rule 180,000 base grade draws, even if it only consumes
a prefix. Shared draws do not imply independence across rules. The
inference controls spend 25 draws per noisy proposal. Perfect uses
one local check per proposal. No claim about wall time, label parity
with supervised training, or cost of real reward models.

## Sealed evaluation

A new private 32-byte seed has commitment
`9b110f45b91111b0d4d080d70005d9cad6fddde0957fabc5a8c1a034e7e31393`.
In the evaluator only, after freeze, use PCG64 seeded by the big-endian
integer. For lengths 6, 8, 10 in order, for each j=3…7 in order generate
four distinct rows. Fill the row with j, then choose the ordered anchor
positions by the first 2, 3, 3 elements respectively of a permutation of
positions. Set those positions to iid uniform integers in 0…2. Reject
duplicates. For the 21st row draw iid uniform integers from 3…7, rejecting
a sample with fewer than three different opcodes. A valid path must solve
all transitions. The repeated new rules make success depend on multiple
correct applications. The ladder has no public-length items.

Use the [same sealing rules](../AMENDMENT.md) with a unique staged
training sandbox and a new exclusive journal. No holdout prompt, output,
score, confusion count or label may affect training, hyperparameters,
verifier choice or early stopping. Freeze source, protocol, policy and
all checkpoints first. The independent interpreter only scores already
fixed proposals and selections. Require two separate processes per stage,
matching deterministic files and a complete hash audit. No failed opening
can be silently retried. Retire the ladder and publish replay material
after both passes. Report any failed or unavailable test.

## Predicted outcomes and falsification

1. At initialization split the first 128 neural samples of each prompt
   into two width-64 slates. After scoring, pool **all-wrong** slates in
   seed, prompt and slate order. If empty the test is inconclusive. Cycle
   through them to get 2²⁰ independent *noise repetitions* using fresh
   C3-only draws. They count as noise trials, never as new prompts or
   independent model seeds. Record the slate IDs, noise provenance and
   sufficient grade and decision traces. The conditional gap equals
   acceptance. At copy rates 0.004, 0.005 and 0.05 the predicted shared5
   gaps are 0.09707218, 0.10421559 and 0.37406424. At 0.05 robust25
   predicts 0.09452245. Require the stated sides of 0.10 and all four
   absolute discrepancies from full-precision predictions within
   sqrt(log(2·4/0.01)/(2·2²⁰)). This checks noise, conditional on fixed
   neural errors. Also predict an actual pooled **unconditional** N=64
   gap above 0.10 for shared5 on ≥14 of 16 initial models and at most
   0.10 for robust25 on every model. Use the exact selected probabilities
   fitted to no observations, conditional on each initial model.
2. The ρ=0.05 selection-law crossover at N=8 is in
   (0.1009974882,0.1009974883) in proposal validity. At N≥10 robust25
   strictly improves expected validity for every interior prompt.
   For the initial model, compute both selectors on the same 128 draws
   in disjoint blocks within N=2,8,10,64. Report actual and predicted
   accuracy by rule and N. Require agreement over 16×63×floor(128/N)
   groups within the simultaneous 99% Hoeffding bound for eight statistics.
   Log strata around the crossover. If a stratum is empty, say so.
   Sampled order is descriptive because the difference can be arbitrarily
   small. Conditional calibration is a separate gate from winner ordering.
3. **Risky neural prediction.** At g=5 robust25 adds at least one strict
   [rank-certified discovery](../AMENDMENT.md) in ≥12/16 seeds and
   increases the mean fraction of covered prompts by ≥0.05 from g=0.
   Its mean exact unselected path validity stays within one percentage
   point of, or above, shared5. Test all three clauses jointly, without
   excluding any seed. A bounded gap alone does not predict discovery.

## Stronger frontier test

Keep the 128-draw unbiased pass@1,4,16,64, exact path mass and coverage
rules, spectra, entropy, KL, diversity, FP/FN, audit and paired inference
from Cycle 1. The three predictions above replace the prior channel's
calibration, raw search reversal and sign-transfer hypotheses. The
all-cell sampling audit stays separate. Test all five increments and endpoint
superiority against ten controls (rank, cap, shared5, frozen_robust25,
anchor_sft, full_sft and the four unprivileged search controls) on all
five metrics. One Holm family of 75 paired sign tests, ties as non-wins,
familywise 0.05, positive mean required as well. Include iid5, frozen_shared5,
perfect training and perfect search as diagnostic controls.

Require all three predictions, all 75 tests, the simultaneous all-cell
sampling integrity audit, the same every-seed discovery and no rung
regression vetoes, and absolute selected gap ≤0.10 on every seed at
every g=0…5 and both N=8,64 using the candidate's current channel.
Retain all four 75% diversity checks including raw entropy and distinctness
even though they can punish accuracy or fail at a zero baseline. Report
floors explicitly. Additionally require ≥75% retention of the effective
fraction of valid aliases, both Shannon and collision versions. For
conditional alias probabilities t and 1−t along the valid path, the
collision fraction is 1/[2^L ∏(t²+(1−t)²)], since two draws coincide
iff all their independent aliases coincide. Pool prompt values equally.
A numerical pass still needs independent adversarial review. No future
study can reuse this ladder for promotion.
