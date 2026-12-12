# LLM recursive self-improvement

**Cycle 0 · registered, no outcome yet** · 2026-12-12 UTC · local branch `research/llm-rsi`

Can changing only how a generator chooses among verifier-approved programs reverse
a search-induced loss of correct mass, and can this rescue five successive OOD
gains after distillation? [Cycle 1](CYCLE1.md) fixes the question, negative
controls, budget, tests and rejection rules. [Ledger](ledger.jsonl) is chronological
and append-only. No test prompt or label has been generated. No claim is VERIFIED.

## Starting evidence

- Clean base `7bea404ad8095792af805c85061e87e2e6b2e283`. The parent
  [program](../../RESEARCH_PROGRAM.md) requires falsification, multi-seed end-to-end
  evidence and independent high-effort reviews by Opus 5.5, Fable 5.2, GPT 6.2
  Astra and Gemini 4 Neon. All four were listed. Availability is not sign-off.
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
- Next steps are an exact finite-search certificate, public rehearsal, independent
  audits, freeze of every arm and checkpoint, then one logged blind opening.
  Any protocol correction must precede opening and leave a ledger entry.
