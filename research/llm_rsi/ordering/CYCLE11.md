# Cycle 11 · Same candidates and grades, different winners

This plan precedes the tenth opening. In [Cycle 10](../conflict/BOUNDARY.md)
the single-update optimum could damage long-run success by raising
the chance of an update before a rare answer had been seen. Here
the generator gets **exactly the same graded multiset on any fixed
slate**. Only the order of visiting graded candidates changes.
We test when that restriction is sufficient for a guarantee over
the entire trajectory. After weights change, later generated
candidates need not be identical. The separate pressure experiment
applies every ordering to exactly the same saved proposals and grades.

## Claims at risk

Consider N independent draws per slate and two conditional graders
H,L with pass rates (a_H,f_H),(a_L,f_L) on true and false answers.
The setting count M in a slate follows a prescribed distribution
on 0…N. Require H probability w=E[M]/N at each position. Order
without observing the answers or grades. Conditional on settings,
sample independent grades. Reordering candidate–grade pairs by
the settings is allowed. Choose the first pass and omit slates with
no passes from the empirical counts.

1. **All-horizon ordering.** If z_H>z_L at all interior p, where
   zᵢ=p aᵢ+(1−p) fᵢ, and a_H f_L≥a_L f_H, predict a single rule
   simultaneously maximizing the probability of a correct first pass,
   given any current p and prescribed M distribution. The rule
   minimizes dispersion of prefix counts subject to the remaining
   slots and prescribed mean. Prove feasibility at all prefixes,
   necessity of the sign condition up to degeneracies, exact
   stochastic ordering of all projected masses over arbitrarily
   many updates, and the weakest assumptions on adaptive competitors
   actually needed. Use identical deterministic Bₜ,cₜ and count
   laws for the comparison. Look for a simultaneous worst rule
   under symmetric counts and a counterexample to a universal
   worst rule when symmetry is absent. Separate existence of
   a coupling from ordering on the physically paired draws.
2. **A fold with unchanged acceptance.** Set N=8,
   (a_H,f_H)=(1,5/8), (a_L,f_L)=(0,1/4), and draw M=1 or 7
   equiprobably. Position marginals have TPR=1/2 and FPR=7/16.
   The minority setting is the one present once. Keep the relative
   order of the seven majority candidates. **Prefix** puts the
   minority uniformly in slot 1 or 2. **Block** puts it in slot 8.
   **Shuffle** puts it uniformly in any slot. **Mixture** uses
   block with probability ρ and prefix otherwise, per slate.
   Under the [previous count update](../conflict/CYCLE10.md),
   fixed c=1 and Bₜ between two fixed positive multiples of
   t^(λ−1), λ≥1, predict almost-sure limits 1 for prefix, 0
   for block, and .05301839 (within 10⁻⁷) for shuffle.
   We predict a saddle-node at ρ in (.31954696,.31954698),
   p in (.72534213,.72534216). At ρ=.32 the interior root
   near .67970 and endpoint 1 both attract with positive
   probability, while the root near .77225 has probability
   zero. Prove or falsify all possible limits on both sides of
   the fold, at the fold itself, at ρ=1/3 and at
   ρ=2093689/3916920. Derive critical rates. In particular test
   whether polynomial batch growth changes the claim of no atom
   at a repelling zero. These are statements about a fixed binary
   input with no exploration after initialization. No finite test
   can certify long-run attraction.
3. **Six visits.** Start at p=1/8. For fixed B=22 and B=23,
   c=1, predict the mean mass and probability of ending at or
   above 1/8 for prefix, block, shuffle, the .32 mixture and a
   control prioritizing H. Compute rigorous enclosures of width
   ≤.002 before any trial draws. Test the 20 statistics on the
   320 public rows of each size per arm. Require distance to
   forecast ≤sqrt(log(40/.01)/(2·320))+10⁻⁵. Use exact integer
   counts for the inclusive event. Require the overall mean
   advantage over block ≥.025 and over shuffle ≥.010. Check
   fitted masses within 10⁻⁵ separately from contextual transfer.
   Test the claim that block exhibits a reversal from the initial
   .125, lowering mean validity while increasing expected slate
   acceptance averaged over rows. Keep the two directions separate.

## Hidden paired order test

Use the candidate's warm samples and its six subsequent checkpoints.
Reuse the already scored 128 proposals per prompt in disjoint slates
of eight within each generation. Pair the setting assignment, grade,
and proposal across the three reorders and the H-first control.
Check that acceptance is identical on **every** slate. A grading
change is a harness failure. There is no additional oracle query.

Before unsealing, compute the exact probabilities of a correctness
gain and loss for prefix versus block as functions of p. Predict
a sharp floor in [.72976,.72978] on the chance of a gain conditional
on a change in correctness. This concerns conditional probabilities.
A physical pairing can hurt, and a finite sample share can cross
the floor. For every generation independently calculate the means
of six indicators over the 16·63·16 slates using the exact model
path probabilities, then compare to archived outcomes. Use common
acceptance, correct first pass under each of the three fair rules,
a paired gain, and a paired loss. Require all 42 observed counts
to have n·KL(empirical rate || mean predicted rate) ≤ log(84/.01)
with binary KL. At generation six require at least one loss,
at least 20 discordant outcomes and a one-sided exact fair-coin
tail ≤.01 in favor of prefix among discordances. Also predict an
observed gain share within .16 of the predicted pooled share, the
ratio of the two relevant sums. Do not treat the seven checkpoint
visits as independent.

With D=T−pF as in Cycle 10, at generation six predict the ρ giving
zero mean D on full hidden programs in [.40,.51]. Require a mean
analytic pass@64 advantage ≥.02 over block and ≥.01 over shuffle,
both with at least 12/16 positive paired seeds. Report the control
that deliberately prioritizes H. The three orders are subject to
the fixed-marginal constraint. The H-first training selector relaxes
that constraint and receives no oracle labels.

## Matched neural design

Keep the [Cycle 10 protocol](../conflict/CYCLE10.md) unless changed
here. Use seeds 1001…1016, namespace `domainus-rsi-c11/j/x`,
six visits with 22/23 slates per even/odd public input ID and
t/c=t. Warm and supervise as before. For each training slate,
put the minority judge on candidate index zero and the majority on
indices 1…7. All eight positions have iid proposals before ordering.
Use a fair coin for minority identity. Within the majority keep
the original order. Prefix and shuffle can share a uniform integer
0…7 via its low bit. No first-action count or target comes from
an all-rejected slate. Use the same candidate at index zero as
the KL context for a rejected slate regardless of ordering.
The calibrated first-input law uses exact integer sampling.
The remaining steps use the contextual Transformer.

The eleven trained arms are `prefix` (candidate), `block`,
`shuffle`, `fold` (ρ=8/25), `priority` (all H first),
`adaptive` (ρ=8/25+(2A−1)/(4t) with previous fraction A
of the 900 slates having a pass, initialized at 1/2), `frozen`
(warm proposer and prefix), `perfect` (privileged public
first-action truth), `gradient` (prefix without projection),
`anchor_sft` and `full_sft`. The asymptotic fold result is for
fixed laws. Adaptive is a finite sensitivity arm. All ordinary
deployments keep the 195-vote fallback judge and all six frozen
searches are included. Each step or equivalent search increment
costs 22,140,518,400 dense Transformer operations. Track extra
labels, grader calls, permutation choices and diagnostics separately.

A new 63-program sealed ladder of lengths 6,8,10 has commitment
`766c740674dab58a7d0586848b68b7d959cc4663a57c1bd70acc9d6bbae52ab4`.
Keep the separate interpreter, two exact fresh-process replicas,
single logged opening after committing all weights and source
digests, independent audits, and retirement. Keep the 100
one-sided paired Holm tests at family error .05 with ties as
nonwins (30 adjacent, 70 against all unprivileged controls).
Require every test, all new forecast margins, certified discoveries
in every seed, all prior trajectory, rung, pressure, calibration,
sampling and diversity checks and adversarial audit for promotion.
The comparison of grade ordering on common slates does not establish
sustained improvement on its own.
