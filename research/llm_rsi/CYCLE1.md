# Cycle 1 preregistration · selection under inverted confidence

2026-12-12 UTC. This is a prospective stress experiment. Nothing here is evidence
of a measured effect. No literature or benchmark aggregate supplies a premise.

## What could fail

For each prompt, let p be one-draw validity. Each independent response receives
score 2, 1 or 0. Conditional on validity the probabilities of score 2 and of
score ≥1 are c=1/32 and a=15/16. On an error they are d=1/4 and f=3/8.
Each draw uses fresh noise. The ranked rule takes the first maximum. The
**capped** rule clips scores at 1 before the same choice. Both fall back to the
first draw on universal rejection. This is a controlled stochastic verifier,
not a learned judge. Its rarest grade can have the worst precision.

1. **Search reversal.** At every 0<p<1, predicted ranked winner validity Q
   exceeds p at N=2,3 and falls below p at N≥6. At N=4 the sign changes
   from + to − for p in (0.72379,0.72381), at N=5 in (0.22150,0.22152).
   The normalized gain (Q−p)/(p(1−p)) is 87/256 at 2 and below −0.32 at 8.
   Capping makes the gain positive for N≥2. Any exact counterexample rejects
   the affected claim. Include boundaries, ties and class-dependent noise.
2. **Neural prediction before training.** On the unseen generation-zero ladder,
   pool equally over the 16 seeds and 63 prompts. Predict ranked Q₂>Q₁>Q₈,
   capped Q₈>Q₁ and strictly higher selected acceptance at 8 than 1. Expect
   the first ranked drop below Q₁ at N in {4,5,6}. Score disjoint groups of
   the first 128 iid samples per prompt within each N, discarding the tail.
   Independently calculate conditional p from the valid semantic path. Compare
   observed to predicted aggregate validity for both rules and acceptance for
   N=1,2,3,4,5,6,8,16,32,64. Reject calibration if any absolute error exceeds
   sqrt(log(2·30/0.01)/(2·16·63·floor(128/N))). This bound conditions on
   checkpoints and prompts and assumes independent PRNG draws. Group reuse
   across N needs no independence. Report the empirical crossing, even if noisy.
   Calling the prediction supported requires the stated observed ordering,
   crossing and calibration. Test the drift and feedback assumptions separately.
3. **Feedback.** Derive the exact fully expressive per-prompt reverse-projection
   update with empirical synthetic fraction α, perfect anchors and penalty
   β KL(old || new). Predict the fixed ranked N=8 interior fixed point to ±0.001
   before the blind run. Check it by iteration and exact bracketing. Derive
   how mixing, noise drift, accumulation and vanishing prompt exposure alter
   convergence. This map is a surrogate. Finite neural training shares
   parameters and uses a token-level KL. Directly test whether the sign of the
   tabular drift transfers to held-out neural updates. Report the fraction of
   matched nonzero signs by arm, counting zero observed changes as misses.
   The transfer hypothesis requires ≥75% agreement in *each* recursive arm.
4. **Sustained expansion.** Test capped selection in the fixed and adaptive
   environments using all gates below. A single failed gate prevents promotion.
   A selection win alone cannot establish recursive improvement.

## Closed loop and controls

- Solve trajectories of an eight-state machine. Start at 0. Instruction j in
  0…7 maps x to ((1+2(j mod 4))x+j) mod 8. Return each new state encoded by
  one of two tokens, s or s+8. Only the residue is fed back. An entire program
  passes iff all active positions match. Exact path validity is a product of
  sums over aliases. Softmax has full mathematical support. Measure finite-budget
  discovery and threshold coverage, never claim new nonzero support.
- Reuse the repo Transformer, width 32, 2 blocks, 4 heads, hidden 72, vocab 64,
  horizon 10. Input 8j+x, output logits 0…15. FP32, dense causal attention,
  no dropout, temperature 1. Generate all 10 steps by full-prefix decoding.
  Pad instructions with zeros. Ignore inactive losses and answers. Public
  lengths 3…5 only. Pretrain on uniform lengths with iid uniform instructions,
  random valid aliases, AdamW at 0.003 with batch 65 and zero decay.
  Choose one common step count from 8,16,…,256 by minimum absolute difference
  of mean public length-4 path accuracy from 0.35 (ties earlier), using 256
  public prompts per seed for pilot seeds 901,902,903. No target-seed tuning.
- Seeds 1…16, paired initialization and public batches within seed. Five
  generations, active lengths 3,4,4,5,5. Reset AdamW each generation, LR 0.001,
  zero decay. Each generation samples 900 public prompts × N=8 from the
  previous checkpoint before any update. Distill one winner per prompt plus
  270 fresh anchors in 18 batches (50 winners, 15 anchors). Use mean active
  token CE + 0.5 KL(previous || student) on the same prefixes. No hidden
  evaluation, early stopping, rejection retries or hyperparameter changes.
- Recursive arms are ranked, capped, adaptive ranked, adaptive capped, and
  binary oracle (public training truth only). Adaptive d starts at 1/4,
  then equals 1/8 + (fraction of all selected programs wrong in the preceding
  generation)/4. Set f=d+1/8. This is endogenous verifier drift with bounded
  noise, not evidence about trained reward models. Compare to capped
  distillation from *frozen* θ₀ in both environments (same optimizer and
  budget), and continued supervised training on fresh public labels.
- Frozen θ₀ inference-only search gets 1+g candidates per decision at
  generation g. Report ranked, capped and oracle winners of independent groups.
  Prefix sharing across counterfactual controls is allowed. The oracle search
  and oracle training controls have privileged simulation feedback and need
  not upper-bound generalization. Never use hidden labels to choose a winner.

## Resource identity

One common pretraining run per seed. Count the dense GEMM FLOPs of the
Transformer, two per multiply-add, including both attention products, output
projection and both backward products. Let S be the cost at length 10, F the
sum of costs at lengths 1…10. For the shape above F/S=65/12. No KV cache.
Per generation one recursive or frozen-training arm costs 7200F + 1170·4S
(including the reference forward) = 8064F = 14560·3S. The supervised control
therefore takes 224 batches of 65. At each checkpoint a fresh deployment of
63 prompts × 128 decisions costs 8064F per extra search draw. Match total
post-pretraining cost plus one deployment at each g, counting each checkpoint
as a separate counterfactual, not cumulative repeated evaluations. Diagnostic
rescoring is outside deployment. Record model calls and shapes, verifier and
label work and measured durations separately. No wall-time, full-system cost
or oracle-budget parity claim.

## Seal and decision rules

Commitment to a fresh 32-byte secret (SHA-256)
`0feae1dc9e153c161b8685021667fc13ef167000f4536563e27359c407ffd844`.
Only the evaluator can construct the ladder. Generate 21 distinct uniform
opcode sequences per length 6, 8, 10 with final active opcode nonzero, using
NumPy PCG64 seeded by the secret as a big-endian integer, rejecting duplicates
and trailing zeros. Training and rehearsal must not read the secret, import
the evaluator, access prior reports or query any held-out item. Freeze code,
config, all seeds, predictions and every checkpoint before evaluation.
Append and sync a locked receipt before opening the secret or using the test
oracle. Log failures too. Keep separate public fixtures. Release replay
material only after freeze. Retire this ladder after scoring. Never use it for
tuning or to confirm a follow-up mechanism.

- For every arm, generation and rung record unbiased pass@1,4,16,64 from 128
  independent decisions per item, plus exact semantic validity and the
  fraction of prompts with 1−(1−p)^64 ≥ 1/2. For search use the selected
  distribution. Compare paired seed means over the same fixed prompts. Report
  per-item successes, discoveries and losses, not just aggregate pass@1.
- Keep full tokens, log probabilities, scores, selection and confusion counts,
  proposal and selected FP/FN rates, signed acceptance minus validity, unique
  valid sequences, entropy, KL to θ₀, weight and activation spectra and
  effective ranks. Report undefined conditional rates as null. Stress both
  selectors at N=64 on the same underlying proposals. Report search-policy
  versus proposal telemetry distinctly.
- For each capped recursive arm require positive mean changes and one-sided
  paired exact sign tests on **all** five consecutive increments in all four
  pass metrics and threshold coverage, and endpoint superiority on these five
  metrics versus each matched control (supervised, corresponding frozen
  distillation, ranked search, capped search). Also test endpoint superiority
  over the corresponding ranked recursive arm. One Holm family across these
  100 tests, familywise 0.05, 16 independent seed pairs, ties count as
  non-wins. The null is probability of a paired win ≤1/2 conditional on this
  ladder. No inference over all possible unseen tasks. Give raw pairs and
  adjusted p-values. This is a stringent conjunction, not a best-rung test.
- Require, in every seed and generation of a candidate, absolute selected
  acceptance−validity ≤0.10 at N=8 and 64, pooled across rungs under its
  current channel. Mean active-token entropy, fraction of distinct programs
  among valid samples (per prompt, zero if none), and minimum weight and
  activation effective ranks must each retain ≥75% of their generation-zero
  value. Report any baseline floor. Require deterministic fresh-process
  replay, SHA-256 provenance, zero nonfinite values and no open independent
  audit objections. These are necessary, not sufficient, for VERIFIED.
- Retain full raw artifacts under ignored `artifacts/c1/`. Commit compact
  results, hashes, code, independent objections and dispositions, access
  receipts, state and ledger here. Record failures without rewriting history.
