# Cycle 6 · Can the admitted target become a reliable next decision?

Registered before any Cycle 6 trials and before reading the fifth
ladder's scores. Work on the same verification bottleneck in two
settings. In an exactly projected finite batch one can lose a correct
state forever. In a neural generator even an available target may not
change the probability assigned at its next visit. The experiment
forces that probability into the learned parameters and tests whether
it transfers to deeper, previously unseen contexts.

## Predictions

Let a and f be the exact 195-vote rates from the [specified three-point
count laws](../dependence/CYCLE4.md), with independent panels and coins
on distinct proposals. For one semantic row with true mass p, B slates
of N trials, K accepted and U correct admissions, a free empirical
categorical fit with regularization β on every slate gives

    p' = (B β p + U) / (B β + K).

Here U is for evaluation only. The update uses the **entire histogram
of selected tokens**, with no access to which ones are valid.

1. **Rare-state boundary.** After any initial pulse, with η=0, α=1
   and β=t/c at visit t≥1, the proposed infinite-visit threshold for
   every fixed finite batch size is c[1−(1−f)^N]≤1 for almost sure
   recovery from an interior state. At c=10 the last safe width is 64.
   At initial p=10⁻⁵ and B=1, we predict a probability above 0.63 of
   converging to zero at N=65. Even at 64 the probability of no
   correct proposal through 10⁴⁰ visits exceeds 0.54. These are claims
   for an exact stochastic process. No finite neural trajectory can
   validate the infinite limit.
2. **Finite falsifier for the same chain.** From p=10⁻⁵, B=1, find
   whether the first nonzero update in seven visits decreases p. No
   change counts as false. Until that update the proposal law is
   unchanged. Set z=ap+f(1−p). The chance of this event is
   f(1−p)[1−(1−z)^(7N)]/z. At widths 60, 61, 64, 65 predict
   0.498111, 0.503827, 0.520582 and 0.526040. The first above one
   half is 61. Use 2²¹ independent streams of 455 proposal outcomes
   from three categories (correct pass, wrong pass, rejection), fresh
   fixed domain tag `c6-first-change`, one PCG64 stream, blocks of
   4,096. Reuse prefixes across widths. Save the first pass location
   and sign, no-pass code and seed provenance. Require the predicted
   sides and simultaneous absolute errors ≤sqrt(log(2·4/0.01)/(2·2²¹)).
   This simulation is separate from every neural trial.
3. **Neural first-exposure prediction.** A one-time 50% uniform first
   token mixture ensures q≥1/16. Given current q, set z=aq+f(1−q),
   S=Σ_{i=0}^{N−1}(1−z)^i. Each slate contributes +1, −1 or 0 to
   2U−K with probabilities aqS, f(1−q)S and 1−zS. Increasing q
   stochastically increases this score. With β=0.1 and any p≥0, a
   score sum ≥B/10 suffices for p'≥1/2. At p=0 the worst-case joint
   first-exposure probabilities over the B values below are about
   0.97578005 for N=7 and 0.99652337 for N=8. Require **all 640**
   first-exposure post-update masses on the actual pulse checkpoints
   to be ≥0.5−10⁻⁵. For every exposed row after every update of every
   projected arm require agreement with its specified empirical optimum
   within 10⁻⁵ in every token probability. Test on canonical first
   prefixes with the actual saved neural weights. Align the float64
   base probability with the pre-update policy, never a fitted rate.
   Keep the worst-case event separate from the implementation check.
4. **Transfer risk.** Relative to the ordinary gradient control at
   generation five, predict ≥0.25 higher mean OOD coverage and ≥12/16
   paired coverage wins. Also require strict rank-certified discoveries
   in ≥12 seeds. Test all three clauses jointly. Mapping a single
   transition correctly need not solve a composition.

## Policy and public training

Fresh seeds 501…516. The [Cycle 5 task](../exploration/CYCLE5.md)
uses namespace `domainus-rsi-c6/j/x` here. Use length-five training,
the same warm-up, architecture, optimizer, masks, independent proposal
switches, label rules, full ten-step rollouts, grade draws, histories
and K=5. The public curriculum introduces j=g+2. Give 60 slates to
each of its eight initial states. Assign the other 420 as evenly as
possible across the previously exposed novel (opcode, state) pairs,
or the eight current pairs at g=1. Randomly permute before assigning
the remainder, then shuffle the whole batch. Draw additive suffixes.
Thus at g=1 four cells have 112 and four have 113 slates per seed.
The other 512 first-exposure cells have 60. Each row's visit t counts
from one at first exposure. The first instruction alone gets a noisy
verdict. Always sample the suffix, which receives token KL. Charge
195 calls on each noisy proposal. Keep the private perfect diagnostic
separate from ordinary selection.

Use a residual table with one 16-logit offset for each of the 64 input
token IDs. Initially zero. It adds to the Transformer's first 16 logits
at **every** occurrence of that input. Keep it fixed while the shared
weights take a generation's AdamW steps. The objective remains CE on
the admitted first token, CE on all anchors and β_body=1/2 old-to-new
KL on every active prefix. After fitting, for each exposed novel
(opcode, state) use the pre-update first-token probabilities π, the
admitted histogram H and regularization β to form

    π* = (B β π + H) / (B β + ΣH).

Give both aliases of each admitted residue half a count each.
An explicit ablation below uses the raw alias. Fit a residual by
subtracting the post-AdamW **unbiased** canonical first logits from
log π*. This replaces that row's previous residual. Its reuse on
longer prefixes transfers a logit offset while leaving contextual
corrections possible. No deployment-time label or verifier lookup.
Save the learned offsets in each checkpoint, all counts, calibration
inputs, old probabilities, fitted targets and measured residuals.
Report offset spectra separately. The six retention guards apply to
the same weights and activations as before. The initial zero residual
has no meaningful rank retention ratio.

## Arms and cost

- **pulse** uses 50% first-token exploration on a row's first visit,
  zero thereafter, with β=t/10. **always** keeps exploration on.
  **never** always samples the teacher. **raw** uses pulse with the
  unsymmetrized alias counts. **flat** uses constant β=1/10 with
  pulse. **frozen** proposes only from the warm model, still applies
  the pulse, and uses its own previous student for the projection and
  KL. **perfect** uses the pulse and an exact public transition judge.
- **gradient** uses the same pulse, channel, optimizer and original
  CE on the actual admitted token, with no residual. **anchor_sft** and
  **full_sft** are the original 224×65 supervised controls on additive
  and first-step challenge prompts, respectively. Both start from the
  same seed's warm model. Each has zero residual.
- On projected arms train 900 challenge winners and 270−2g anchors
  in 18 batches of 50 plus 14 or 15 anchors, using one fewer anchor
  in each of the first 2g batches. Spend the remaining 8g complete
  length-ten forward passes calibrating the exposed rows on a public
  prefix taken from that row's current prompts. The gradient arm
  instead uses all 270 anchors. Record this small supervision difference.
  With F and S as in [Cycle 1](../CYCLE1.md), 7,200F+4(1,170−2g)S+8gS
  equals 22,140,518,400 dense FLOPs. Include all 64 output rows.
  Offset additions, histograms and verifier work are separate.
  Post-checkpoint probes and oracle telemetry are diagnostic costs.
- All six [frozen search controls](../exploration/CYCLE5.md) run as
  before, 1+g proposals per decision. Compare against all except
  privileged perfect search. Keep 128 independent decisions per prompt,
  first-maximum ties and the same common-random-number design.

## One-shot evaluation

New private 32-byte seed commitment
`66fba4cf930f947aead4c1ab9b81f4025ed4ae64e18e985dc6fc86508f3eb01e`.
Use the [Cycle 5 ladder algorithm](../exploration/CYCLE5.md) on this
seed with a separate Cycle 6 interpreter. Start at zero. No prior
holdout is reused. Require the same public-only sandbox, logged
exclusive opening, frozen code, counts and checkpoints, paired clean
replicas, SHA-256 receipts, counterfactual stress, KL, entropy,
spectra, grade and time telemetry. Report both sample and expected
gaps and calibration failures. No tuning or early stopping.

The sole candidate is pulse. Keep the full [Cycle 5 gates](../exploration/CYCLE5.md)
3 and 4 with these arms, the same 90-test family, all five consecutive
increments, eight learning controls, five ordinary search controls,
six diversity guards, exact gap checks through width 64, every-seed
discovery and no mean rung regression. Replace Cycle 5 predictions 1
and 2 by the four tests above. The limit requires an executable proof
audit and independent hostile review. It remains a separate theoretical
claim. Require the finite simulation, first-exposure and transfer
predictions, all earlier integrity checks and a separate post-result
audit for any mechanism promotion. A failure in any component must
remain visible.
