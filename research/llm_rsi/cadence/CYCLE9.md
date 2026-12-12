# Cycle 9 · Can successes persist while the better answer disappears?

Registered before Cycle 9 data and before reading the eighth ladder.
[Cycle 8](../aliases/TIERS.md) assumes bounded batch sizes.
Here a scarce visit and an abundant one can have very different
effects even if they spend the same two-visit budget as a balanced
control. The corrective intervention assigns less weight to a small
batch without dropping it.

## Risks fixed in advance

1. **Infinite visits.** Keep the finite-type update from Cycle 8.
   Allow periodic phases h, Bₜ comparable to t^(λ_h−1) within
   phase, λ_h≥1. Use c_h>0, βₜ=t/c_h, width N_h and common ordered
   pass-rate tiers. Allow predictable rates within a uniformly
   summable perturbation on the harmonic scale. For a proposed
   winner r write F_h(x)=1−(1−x)^N_h, S_h(x)=F_h(x)/x for x>0,
   d=mean_h c_h F_h(r_h). For each positive-rate type i predict
   exactly the following possible sets G of phases admitting i
   infinitely often. Set

       a = d − mean_h 1[h∈G] c_h s_{ih} S_h(r_h).

   Require a≥0, λ_h>a on G, λ_h<a outside G. At least one type
   tied at r must have G equal to all phases. Predict all such
   profiles have positive probability and t^a πᵢ converges to a
   finite positive limit. Always-zero types have no admissions and
   exponent d. Attempt to falsify both strict boundaries, ties,
   independent couplings, the attainable profiles and the converse.

   For N=8, passing rates 1/4 correct and 1/5 wrong, take successive
   pairs of visits m=1,2,… with b=4+2m². Use B=1 and B=2b−1 in
   either order. Equal pressure c=7/2 permits a wrong win, even
   with infinitely many true admissions. Smoothing B to b,b or
   setting c=1 on small and c=6 on large should exclude it.
   Predict the sharp large-batch c threshold on c_small+c_large=7
   before any trial. These asymptotic claims concern a fixed row
   without exploration after initialization. Finite tests cannot
   settle the infinite limit.

2. **Six-visit experiment.** Initialize true mass p=1/8, no later
   exploration. For pairs m=1,2,3 use the three schedules above
   plus inverted weights c_small=6,c_large=1. For both visit orders
   keep separate predictions. Derive outward-rounded bounds on
   E[p₆] and P(p₆<1/20), width at most 0.01, before trial paths.
   Here p₆ denotes mass *after* six visits. Require the equal-order
   average low-mass probability to drop by ≥0.05 under weighting
   relative to equal pressure. Retain the balanced control even if
   it is stronger. Quantize neither the actual simulation nor the
   model state to the proof grid.

   Use 2¹⁸ paths per schedule/order cell (7 distinct cells because
   the balanced schedule is identical in both orders). PCG64 tag
   `c9-scalar`, an independent stream per cell and blocks of 4,096.
   Draw conditional binomial totals and then conditional true counts.
   Store all six pairs of counts for every path and recover the
   final state from them. For all 14 means require distance to the
   interval at most sqrt(log(28/0.01)/(2·2¹⁸)). Check finite-law
   kernels separately by enumeration and raw candidate sampling.

3. **Transfer to a controlled neural feedback loop.** On the 20
   focal first-input rows per seed, the projected arms implement
   that scalar chain in their first position. Apply the same seven
   numerical forecasts to their six-visit distributions. Test all
   14 sample means against the intervals with radius
   sqrt(log(28/0.01)/(2n))+10⁻⁵, n=160 per order, 320 for balanced.
   Require at least 0.05 fewer rows below 1/20 for weighting than
   equal pressure on the pooled focal rows. Check every projected
   first-input probability against its fitted target within 10⁻⁵.
   Record every arm's exact first-step law in addition to the
   contextual Transformer probabilities. This is an implementation
   prediction for a public projection. It cannot establish general
   neural transfer.

4. **Sealed compositional risk.** On the new private ladder predict
   that weighting beats equal pressure by at least 0.01 in mean
   analytic pass@64 at generation six, with a positive difference
   in at least 12/16 paired seeds. Also predict the balanced control
   outperforms inverted weighting on the same two criteria. These
   are separate forecasts of contextual transfer. A public-row win
   alone is insufficient. Never replace the primary tests with an
   analytic comparison.

## Neural protocol

Use seeds 801…816, the [Cycle 8 grammar](../aliases/CYCLE8.md)
with independent public namespace `domainus-rsi-c9/j/x`, the same
warm-up and six updates. For each seed independently permute the
eight starts per novel opcode once. The first two starts are
small-first, next two large-first, other four comparison rows.
This makes 10+10 focal and 20 comparison inputs. Focal rows use
their assigned pair schedules. The other 20 always get 45−b
slates per visit and c=7/2. Thus each round has 900 slates and
each pair allocates exactly the same slates per input across the
four active schedules. The decreasing comparison allocation is
a six-visit budget device. It has no asymptotic interpretation.

Use a uniform first **semantic** proposal and prior on novel rows
on the first public visit. From visit two use the checkpoint's
16-token law collapsed modulo eight for the actual draw, with
the previous fitted semantic distribution as the first-position
mass on projected rows. At this position use the stored distribution
directly for both training rollout and deployment. Match contextual
logits by fitting offsets as in Cycle 8. No first-position override
on additive inputs. The two aliases retain the initial conditional
distribution on calibrated novel rows. At later positions use the
Transformer's contextual probabilities. The empirical projection
uses the selected semantic counts as in Cycle 8 with βₜ=t/c_h.
Keep the body objective, public label and padded work accounting
unchanged, including 40 paid calibration forwards per projected
arm per round. Each non-perfect challenge draws one independent
binary judgment per candidate on the first action. Draw full
ten-position proposals. Fix the first-pass index and drop challenge
CE on unanimous rejection. Keep the 195-call whole-program judge
for deployment and pressure testing so a change of verifier at
evaluation cannot create an advantage. Report its costs separately.

The candidate **weight** uses c=1,6 on small,large. **equal** uses
the same slates with c=7/2. **invert** swaps the pressures.
**spread** smooths the focal batch sizes at c=7/2. **adaptive**
uses the candidate settings with true pass rate
1/4+(2A−1)/(32t), where A is the fraction of all 900 slates
with a pass at the previous visit (initially 1/2). The wrong rate
remains 1/5. **frozen** keeps the warm proposer at visits 2–6 while
updating the student. **perfect** uses noiseless public first-action
judgments. **gradient** omits the table and uses 270 anchors.
Unless specified otherwise these use the candidate allocations
and pressure. **anchor_sft** and **full_sft** match Cycle 8's two
nonrecursive supervised controls, each receiving 14,560 labels.
Training and deployment retain the same per-round dense Transformer
budget of 22,140,518,400 operations. Freeze all data and weights
before one opening of the fresh 63-program ladder with commitment
`03a0ce4148b3b01a81e27156c8bd6db8418427f806d612b404fce9b306bb4a78`.
Use the prior separate interpreter, isolated workers, fresh-process
replicas, hash manifests, one append-only journal and retirement.
The trainer cannot read evaluations, ladder prompts or the secret.

Use all six frozen searches of widths 1+g, including the separate
privileged ceiling. Record all prior per-generation telemetry and
diagnostics, with 128 decisions per item. Keep all 30 adjacent
comparisons for the five metrics over six generations and 65
endpoint tests against eight unprivileged trained alternatives
and five unprivileged searches. Require all **95** positive
paired effects with strict one-sided sign tests, ties as nonwins,
Holm family error 0.05. Keep the strict rank-envelope discovery
requirement on every seed, no rung regression, all retention,
expected gap and calibration gates from Cycle 8, both empirical
forecasts, full reconstruction and independent adversarial review.
All failures remain public. No additional gate is dropped for
the weaker training signal.
