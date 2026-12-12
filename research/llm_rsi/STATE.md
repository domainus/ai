# LLM recursive self-improvement

**Cycle 1 · training reproduced, OOD seal closed** · 2026-12-12 UTC · local branch `research/llm-rsi`

Can changing only how a generator chooses among verifier-approved programs reverse
a search-induced loss of correct mass, and can this rescue five successive OOD
gains after distillation? [Cycle 1](CYCLE1.md) fixes the question, negative
controls, budget, tests and rejection rules. [Ledger](ledger.jsonl) is chronological
and append-only. No test prompt or label has been generated. No claim is VERIFIED.

## Standing review policy · effective 2026-12-12 03:13 UTC

- Use **only `gpt-6.3-astra`** for all GPT/Codex agents, checkers and
  independent reviewers on this track. No older GPT variant is eligible.
- Prefer `gpt-6.3-astra` and `gemini-4-neon` for independent adversarial
  verification. Avoid Claude. If ever consulted, Claude must have **no write
  access**. Treat its output as untrusted and reproduce every claim from
  scratch. Do not accept its edits.
- This track-specific user instruction supersedes the model roster in
  the parent program. It preserves the independent review requirement.
  Before it arrived a GPT 6.2 review finished and two Claude reviews
  had been launched with read-only briefs in the shared checkout. Both
  were sent cancellation requests. None counts as approval. No reviewer
  file edits were observed. New reviews start from the primary evidence.

## Starting evidence

- Clean base `7bea404ad8095792af805c85061e87e2e6b2e283`. The parent
  [program](../../RESEARCH_PROGRAM.md) requires falsification, multi-seed end-to-end
  evidence and independent high-effort reviews. Apply the roster above.
  This track has its own state and ledger. It does not modify the parent tracks.
- Reuse the [causal RoPE Transformer](../polar_opt/harness_tier2_lm.py).
  [Tier 2](../polar_opt/harness_tier2_real.py) and its [tests](../../tests/test_tier2_real.py)
  show paired initialization, independent streams and manifest tamper tests.
  [C6-04](../quant_ptq/bench_c6_04_selective_fp8_hybrid.py) and its
  [audit](../../audits/AUDIT_cycle6_c6_04_gpt62_astra.md) set the precedent for a
  frozen producer, locked access receipts, raw evidence and independent rescoring.
- Apple M5 Max, 18 cores, 128 GiB, macOS 27.2.1, AC, 542 GiB free at inventory.
  Existing project Python 3.12.13, torch 2.15.0 (CPU and MPS), NumPy 2.5.5,
  SymPy 1.14.0, pytest 9.2.0. Use deterministic single-thread FP32 CPU workers.
  T3 reported Bazzite reachable. No remote job, hardware assertion or speed claim.

## Current evidence

- [Analysis](THEORY.md) and [certificate](certificate.py) isolate the
  fixed-verifier interior equilibrium in (0.47598046,0.47598047) and the
  adaptive basin threshold at d₀=1/4 in (0.85289934,0.85289935). From the
  deterministic low equilibrium, a prefix of three capped rounds, followed
  by unlimited ranking, reaches the high basin. Two do not. This is a
  homogeneous population prediction. It does not describe neural accuracy.
- The first independent mathematical check reproduced the fixed roots and
  identified the second adaptive basin. It flagged the privileged oracle
  and zero-exposure extrapolation for clarification before unsealing.
  The eligible GPT 6.3 Astra skeptic independently reproduced the rational
  results. Gemini 4 Neon challenged power and temperature confounding.
  [Clarifications and stricter vetoes](AMENDMENT.md) preserve the original
  tests and add a rank-based bound. No promotion.
- The public CPU pilot rehearsal selected 32 updates (mean public length-4
  path validity 0.33268642). Direct matrix interception confirmed the dense
  budget. All 19 theory, training and isolation tests passed. Final scoring
  and the independent implementation audit remain open.

## Before opening

- Producer `5e647f6` trained 16 seeds × (1 initial + 8 arms × 5 updates).
  All 656 checkpoints and deterministic training files matched an independent
  process replay. [Training hashes](results/c1/training.json) bind both
  runs. At generation 5, adaptive ranking selected 8.56% valid public
  programs while passing 99.91%. Adaptive capping selected 84.31% valid.
  This is a public, changing-curriculum observation only.
- The GPT 6.3 Astra pre-opening audit reproduced all 33 tests and found
  two one-ULP edge cases at the 50% coverage and 10% gap thresholds. We
  added exact comparisons and regressions before scoring, plus a raw
  token-hash check for every receipt. No training input changed.
- [Cycle 2](finite/CYCLE2.md) is registered before either exam opens. It
  separates a finite-population fluctuation from persistence after a
  two- versus three-generation intervention in a ten-step neural run.
