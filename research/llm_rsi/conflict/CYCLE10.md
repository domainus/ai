# Cycle 10 · Identical error rates, opposite learning

This plan precedes the ninth opening, all Cycle 10 neural runs and
any new sampled trials. A [review of periodic visits](../cadence/REVIEW.md)
challenged the assumption that verifiers agree on the order of
the answers. Here we change only **which candidates share a verifier**.
Every position has exactly the same marginal confusion matrix.
We ask which dependencies preserve learning and which reverse it.

## Mechanism and falsification

Use two verifier settings H and L. The correct pass rates are
1 and 0 respectively, the false pass rates 5/8 and 1/8. At any
one position both settings are equally likely. Hence TPR=1/2,
FPR=3/8. Each setting is chosen without seeing candidates or
truth. Conditional grades are independent given the settings and
answers. Draw independently across slates. Search takes the first
pass. Rejections provide no update.

Compare these routes with **identical per-position marginals**.

- **Alternate** starts with a fair coin and switches after each
  position, whether or not earlier positions passed.
- **Shared** uses one setting throughout a slate.
- **Fresh** draws an independent fair setting for every position.
- **Mixtures** use the shared route on a fraction ρ of slates
  and alternate on the others, independently per slate.

For correct mass p, let F be probability of at least one pass
and T probability of a correct first pass (zero on rejection).
Write D=T−pF, g=D/[p(1−p)] with continuous endpoint values.
For B independent slates, t starting at one, K total passes
(count one per successful slate), U correct first passes, update

    p' = (Bt p + c U)/(Bt + c K).

1. **Optimality.** Test whether balancing every prefix by a
   single random shift (alternation at equal marginals) maximizes
   D, conditional first-pass precision and expected p' among
   *all* exogenous joint setting laws with fixed marginal weight
   at every position. Try to prove this under an explicit two-setting
   sign condition. Test sharpness of the condition. Do not equate
   one-step optimality with stochastic or long-run dominance.
2. **Long-run phase changes.** At width eight and c=1 predict
   almost-sure success for ρ≤1/2, coexistence for
   1/2<ρ<6555965/7030976, and failure at and above the upper
   boundary. At both equalities predict inverse-logarithmic decay
   of the minority instead of a power law. At ρ=2/3 predict
   p→0.50845 within 0.00001. For shared alone, predict positive
   drift at N=2, negative at every N≥7, and *increasing*
   probability of at least one pass as accuracy falls for N=8.
   Derive the precise finite-batch exception for other c and
   B comparable to t^(λ−1). Challenge endpoints, forward invariance,
   rare paths, possible interior limits and the full support of
   outcomes with exact calculations and adversarial review.
3. **Six updates.** For alternate, fresh, shared, ρ=1/2 and
   ρ=2/3 start p=1/8, N=8, c=1. Use fixed B=22 and B=23
   separately. Before new draws, bound E[p after six] and
   P(p after six ≥ 1/8) to width 0.002 by integer arithmetic.
   Compare the 20 predictions against the 320 independent public
   rows per cell, using radius sqrt(log(40/.01)/(2·320))+10⁻⁵
   around the interval. Require the mean public correct mass
   advantage of alternate over shared to be at least .04 and over
   fresh at least .005, both pooled across the 640 rows. Require
   projected probabilities to match fitted targets within 10⁻⁵.
   This tests the projected part of a real checkpoint. The neural
   body and compositional transfer are distinct questions.

## Ahead-of-time predictions on hidden programs

Use the **same** 128 already scored independent program samples
per seed, prompt and generation of the candidate including warm-up.
Grade full-program validity under the two-setting law as a separate
stress diagnostic inside the examiner. Reuse the paid samples,
never generate extra proposals or feed information to the trainer.
Record all settings, grade draws and first-pass results or a
bit-exact replay thereof. Use disjoint groups within each statistic.

- Check acceptance F and the probability T at N=2,8,32 under
  shared, fresh and alternate, at each generation. Average the
  model prediction over the exact per-prompt p, never plug the
  mean p into a nonlinear law. Simultaneously require all 126
  observed values within sqrt(log(252/.01)/(2n)) of prediction,
  n=16·63·128/N. Also require **observed** mean D (correct
  first pass minus p times pass indicator), pooled over generations,
  negative for shared and positive for alternate at both 8 and 32.
- Before any exam, predict that at generation six the pooled
  analytic D on hidden programs first becomes strictly negative
  for shared at an integer N in 4…7. At width eight the ρ that
  makes pooled D zero should lie in [.70,.91]. Report the exact
  mixture root and the empirical signs even if the prediction fails.
- Predict final mean analytic OOD pass@64 gains of at least
  .05 over shared and .005 over fresh, each with at least
  12 positive paired seeds out of 16. These tests can reject
  practical transfer even if the local direction is correct.
  Check and report whether the **shared** training arm exhibits
  both falling average true mass from 1/8 and rising expected
  slate acceptance at generation six.

## Locked neural design

Use [Cycle 9's public grammar and training pipeline](../cadence/CYCLE9.md)
with namespace `domainus-rsi-c10/j/x`, seeds 901…916, six updates,
and the same initial uniform semantic proposal and prior on the
forty novel first inputs. Each visit gives 22 slates to each even
input ID and 23 to each odd ID, total 900. Use c=1 for all projected
arms. Keep the learned alias probabilities fixed after the first
calibration, update the body on the same noisy first-action targets
and additive anchors, and retain the token and spectral traces.
The first-position override is active only on calibrated novel
inputs. The contextual body uses the fitted logit offsets at all
positions. The examiner measures deployed and body probabilities.

The candidate `alternate` faces `shared`, `fresh`, `critical`
(ρ=1/2), `mixed` (ρ=2/3), `adaptive` with
ρ=1/2+(2A−1)/(4t) for previous fraction A of 900 slates with
a pass, initially A=1/2, `frozen` alternate with warm proposal
after the first visit, `perfect` first-action public oracle,
`gradient` alternate without projection, `anchor_sft` and
`full_sft`. Every ordinary deployment uses the same 195-vote
fallback judge. Include all six frozen-model search arms of
width 1+generation. Keep the two privileged oracle arms out of
the promotion family. The two supervised baselines keep 14,560
labels per update. Match 22,140,518,400 dense Transformer operations
per update as before. Report verifier calls, route randomization,
labels, diagnostic compute and wall time separately.

Keep the frozen length 6,8,10 grammar, 21 prompts per rung, with
a fresh sealed commitment
`7c032a7b148603ab0683c99f9d66c779c808c124720e68faa4af1b1f4c1651c5`.
Freeze after exact producer duplication and public replay, before
one examination with two isolated replicas, an append-only
journal and retirement. Same independent interpreter and controls.
Keep all five measures (unbiased pass@1,4,16,64 and coverage),
30 adjacent and 70 endpoint paired one-sided sign tests with
ties as nonwins and a single Holm correction at .05. Require all
100 as well as the prior rank, rung, retention, sampling,
pressure and calibration gates, new predictions, full replay
and an independent adversarial audit for promotion. Do not change
the stress or deployment route after observing a result. Preserve
every failed prediction and negative control.
