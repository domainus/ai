# Cycle 1 independent checks and implementation decisions

## Before training

- **GPT 6.3 Astra, mathematical skeptic.** Independently expanded the
  maximum-grade precision law and checked the degree-14 residual. Outward
  rounding at 32 decimal places reproduced the six- and seven-step witnesses
  and the intervention thresholds. Corrected the misleading statement about
  preserving selected false positives. The proof now distinguishes any pass
  from a correct selection.
- **Gemini 4 Neon, statistical skeptic.** Identified a sharpening
  counterexample, interference of accuracy with raw entropy and distinct
  counts, concentrated signs, low power and different supervised label cost.
  The review's example did not pass the gap or trained-baseline gates.
  Heterogeneous prompts also defeat an argument that high mean validity
  mathematically precludes any new coverage. We keep the substantive
  objections, not those stronger conclusions. See [prospective
  amendments](AMENDMENT.md). Report raw gates even when a better diagnostic
  disagrees.
- **GPT 6.3 Astra, training review.** Intercepted actual matrix products for
  two public generations of supervised, adaptive and frozen training. The
  counts matched. Reversed execution order gave identical manifests.
  A synthetic private file outside the first sandbox exclusions and cached
  evaluator code were readable. The real seed was in the excluded tree.
  We switched to explicit public staging with isolated Python, deny rules
  on the whole home directory and checkout, and per-worker output access.
  The pilot step count is rederived independently at freeze.
- **GPT 6.3 Astra, scoring review.** Found that tiny losses could appear as
  gains after cancellation, a strict crossing could be reported for a tie,
  and equilibrium signs could flip. The tests now use rational paired
  differences through the mean veto, integer calibration totals and rational
  drift near zero. Also fixed near-certain oracle search, saved independent
  greedy outputs and added an all-cell sampling consistency veto. All are
  tested on public fixtures.
- **No earlier reviewer supplies sign-off.** The original model roster was
  superseded by the standing user instruction in [STATE](STATE.md).

## Extra integrity checks before opening

Training and scoring each run twice in separate processes. Their deterministic
files must agree byte for byte. Exclude only host timing and access timestamps.
Record every scored batch in a locked, synced access journal. A failed
opening spends the exam. The tracked primary report includes all outcomes.
Reviewers may reconstruct results from retired records but never send them
back into training.

In addition to the registered checks, for each seed, model, generation and
rung (including pooled), test agreement of sampled and calculated success
probability. Let n count independent binary decisions and p̄ average their
success probabilities. For exponent t the log moment of the count is
Σ log(1+pᵢ(exp(t)−1)). Concavity in pᵢ bounds this by
n log(1+p̄(exp(t)−1)). Apply Markov to the upper or lower tail and set
exp(t)=x(1−p̄)/(p̄(1−x)), where x is the observed rate. The exponent becomes
−n KL(Bern(x)||Bern(p̄)). Use the limiting form at endpoints. Reject if
n KL exceeds log(2m/0.01) for any of m cells, by the union bound. This
additional veto addresses sampling and numeric fidelity. It cannot certify
a learning mechanism or independence of reused cells.

For n iid draws and c successes, average the success indicators over every
size-k subset. Exactly choose(n−c,k) subsets fail. Exchangeability gives
expectation 1−(1−p)^k. For two uniform subsets sharing r items, both miss
with probability (1−p)^(2k−r). Count such pairs by fixing the first subset,
then choosing r of its k members and k−r of its n−k nonmembers. Subtract
(1−p)^(2k) and average over that overlap distribution for the exact conditional
variance. This is rollout noise only, distinct from training-seed variation.

A search selector depends on programs only through the binary class and
independent simulated grades. Conditional on winning and on class, the
program therefore retains its within-class law. Its selected log density is
the proposal log density plus log(Q/p) when valid, or log((1−Q)/(1−p)) when
wrong. The exact KL to the proposal is the binary KL. Save the correction
separately. Raw token log probabilities refer to proposal draws.
