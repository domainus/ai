# Cycle 8 · Does correct feedback protect equivalent answers?

Registered before any Cycle 8 draw and before reading the seventh
ladder. Use two adjustable but meaning-equivalent outputs per decision.
Separate loss of a correct semantic rule, loss of an equivalent way of
expressing it and saturation of the retry budget. The [previous setup](../hazard/CYCLE6.md)
introduces one rule per generation. This study makes the public exposure
distribution stationary from the first visit.

## Mathematical risk

Start with a finite distribution of answer types. Given an answer, a
verifier independently passes it with its type-specific probability s.
Keep the first pass in each independent slate of width N. At visit t,
use Bₜ slates, bounded positive integers. Keep no rejected CE targets.
With β=t/c and observed kept counts Jᵢ and total K, the empirical
update is πᵢ'=(tπᵢ+cJᵢ/Bₜ)/(t+cK/Bₜ). Take fixed c,N after the
last pulse. Define F(x)=1−(1−x)^N and S(x)=Σ_{j<N}(1−x)^j.

1. **Which types survive?** Conjecture that one group of equal pass
   rate r takes all limiting mass. The highest rate can always win.
   Any lower rate can win with positive probability exactly if
   d=cF(r)>1. Conditional on such a winner, put e=c(r−s)S(r).
   At d≤1 every initially active positive-rate type keeps receiving
   admissions. At d>1 the possible sets of types receiving infinitely
   many admissions are exactly the subsets with s≤r and e<1 containing
   at least one type at r. Predict power-law exponent e for each
   infinitely admitted type and d for the rest, with a strictly
   positive finite limiting prefactor. Test equality, ties and zero
   rates explicitly. This claim is for the ideal chain. No finite
   measurement can promote an infinite-time theorem on its own.
2. **A finite test with two correct aliases.** N=B=1, perfect acceptance,
   initial alias probability w=1/2. At each visit X is a Bernoulli(w)
   draw and w'=(tw+cX)/(t+c). Let H=4w(1−w). Predict conditional
   mean multiplier 1−[c/(t+c)]² and limit E[H]=1/binomial(2c,c)
   for integer c≥1. At visit five predict mean H=0.58333333 for
   c=1 and 0.005891544 for c=10. Probabilities of observing one
   alias exclusively through those five visits are 0.4921875 and
   0.94518555. Use 2²⁰ paired paths, one PCG64 stream with tag
   `c8-alias`, five independent uniforms in time order per path,
   common between c values. Store the full five-bit paths in order.
   Require all four mean and same-alias errors below
   sqrt(log(8/0.01)/(2·2²⁰)). Separately compare all 64 word counts
   to the exact enumerated probabilities. For expected count μ and
   absolute count error t require t²≤20(μ+t/3), a simultaneous
   Bernstein check. Neither comparison substitutes for the other.

## Neural intervention and prediction

Use the same 24,224-parameter Transformer and paired public warm-up as
Cycle 6. All aliases v and v+8 stand for the same residue v in 0…7.
After warm-up separate the semantics and the alias of an action.
Supply the preceding residue alone to the next step. On challenges
sample the semantic outcome first, then the alias with its own
independent random stream. Exploration changes only the semantic
draw. Judge the residue. For noisy training the judge uses the
195-call panel with the original marginal count law and the same
co-evolving non-middle grades. No surface preference enters admission.
An ordinary scorer cannot observe the hidden key or oracle outcomes.

For each first input i=(opcode,start state) and output residue v let
p be the previous student's semantic probability at this input, w
the previous probability of alias v+8 given v, B the number of
slates for i, Kᵥ the count of kept residue v and Xᵥ the number of
these with alias v+8. Initialize w from the warm first-position
conditional distribution. At later visits use the checkpoint's
stored conditional probability. For projected arms fit

    p' = (Bβp + Kᵥ)/(Bβ + ΣK),
    D = Bβp + Kᵥ,
    w' = w + λ (Xᵥ − Kᵥ w)/D.

The candidate **keep** sets λ=0, replacing the sampled alias count
by its conditional expectation. **raw** uses λ=1 and **half** uses
λ=1/2. Both counts concern the same semantic winners. For these
three arms use the same semantic and alias uniforms. All body
updates, accepted semantic decisions and verification outcomes
must be identical. Surface draws may differ. At every generation
the student's projection uses the pre-update first-step semantic
prior, recorded from the old network on its own public batch.
Use a float64 conditional alias table for all 40×8 active pairs
after fitting. Set the *same* logit offset on both aliases to
match each semantic target at a calibrated first prefix following
AdamW. At any occurrence of a novel input use the contextual
semantic mass and its input-specific stored alias probabilities.
Additive inputs retain the unmodified conditional distribution.
Both the logits and the conditional table belong to the generator.
Neither uses a true-answer lookup.

3. **Finite-batch transfer of the second moment.** Condition on the
   semantic training transcript, excluding all alias draws. For
   the three matched arms the conditional probability of a high
   alias is w. Thus Xᵥ is binomial(Kᵥ,w), and the predicted mean
   H at each visit is H₀ times the running product of
   1−λ² Kᵥ/D². Use the true public residue only for diagnosis after
   training. For each of five visits and both λ>0 average over 640
   (seed,input) pairs. Require residuals within
   sqrt(log(2·10/0.01)/(2·640))+10⁻⁸ for all ten statistics. Require
   mean H to be at least 0.12 larger under keep than raw at visit
   five, and lower for raw than half. Require alias probabilities
   under keep to stay fixed to 10⁻¹² after initialization.
4. **OOD falsifier.** The projection intentionally separates the two
   channels. For keep, half and raw require byte-identical trained
   body weights and semantic offsets and ≤10⁻⁸ maximum difference
   in each OOD valid path probability, at every generation. Test
   equality of exact covered sets as well. Changes in surface noise
   alone should produce **no new semantic frontier** in this design.
   At generation five predict an increase in the held-out normalized
   collision diversity of valid sequences of at least 0.15 on
   average for keep versus raw and paired wins on ≥12 of 16 seeds.
   This measure is the product of 1/[2(w²+(1−w)²)] along the
   valid path. It is defined even with zero correct sampled outputs.
   It is a secondary prediction. The raw uniqueness guard remains.

## Training, controls and isolation

Use new seeds 701…716 and public rule namespace
`domainus-rsi-c8/j/x`. Start with 128 paired 65-item warm batches
of length 3…5 with additive instructions and ordinary token CE.
On each of five rounds offer all 40 novel inputs (j=3…7, x=0…7).
Allocate 22 slates each and a further slate to 20 distinct inputs
from a random permutation. Shuffle the combined 900. Each prompt
has the designated novel input first and four independent additive
instructions. Sample eight complete ten-step proposals. Use a
50% uniform semantic mixture at the first action on visit one
only. Otherwise sample the current model. Use β=t/10.

Keep first-passing semantic CE on challenge winners and CE on all
active additive anchor tokens. For every challenge, including
rejections, use old-to-new semantic KL on the first position and
full token KL on subsequent active positions. Use token KL on all
active anchor positions. Body KL weight 1/2, normalizing by the
number of active positions as in Cycle 6. Use 18 AdamW batches,
learning rate 0.003, 50 challenges plus 14 anchors in the first
ten and 15 anchors otherwise. Use 40 charged full forwards for
post-body calibration on a current prompt per exposed row. Do not
train the alias channel through the body objective. Record the
sampling probabilities for both conditional stages, all votes,
winners, histograms, masks, priors, calibration inputs, fitted
distributions, checkpoint tensors and spectra. Report the conditional
channel and offset spectra separately from body rank retention.

In addition to the three λ arms, use **flat** (β=0.1), **never**
(no exploration), **frozen** (warm proposer, evolving student),
**perfect** (true public first-step verifier), all with λ=0.
**Gradient** uses the same semantic body objective, 270 anchors
and no projection or alias table changes. Both supervised controls
use token CE with 224×65 full labels. **anchor_sft** draws additive
sequences as before. **full_sft** samples the same stationary
challenge distribution with uniform first input and fresh suffixes.
Match 22,140,518,400 dense Transformer FLOPs per round. Label count,
verifier work, scalar operations and timing remain separate. Keep
the same six frozen inference controls, with 1+g proposals per
independent decision and the two perfect diagnostics separate.

Use a fresh [Cycle 6-style ladder](../hazard/CYCLE6.md), independent
ground truth, private commitment
`008cb935c77968d0cfe19fab84e77a2ddb1666e421a3b9832b08de3339ae9a9a`. No controller, training worker,
model or hyperparameter selection receives its data or outcomes.
Use the prior sandbox, immutable training manifests, two process
replicas, frozen checkpoints and sources, exclusive journal and
one opening. Each deployment samples 128 independent complete
outputs per item and never explores. Whole-program panels and
counterfactual pressure follow Cycle 6. Record expected and
observed gaps separately.

Keep all 90 corrected tests, paired sign tests with ties as
nonwins and Holm 0.05 across all increments and endpoint comparisons.
Keep the six 0.75 retention floors, exact discovery and coverage
tests, no rung regression, gap limits through 64, scoring audits
and independent adversarial checks. Require the four predictions
above and projection errors ≤10⁻⁵ per first-step semantic probability.
There is no promotion path via an alias-only effect. If the
registered semantic equality holds, the coverage superiority tests
against raw and half must fail. The objective here is to test a
mechanism for collapse and an impossibility result for interpreting
its repair as frontier expansion. Negative outcomes and saturated
metrics remain in the record.
