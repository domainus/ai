# Cycle 12 · Can a wrong answer learn to monopolize its own verification?

**Registered before opening Cycle 11 and before any new trial draws.**
The [ordering experiment](../ordering/CYCLE11.md) used one first
pass per slate. The other proposals had already been graded.
What if every grade moves the proposal distribution? We study
the boundary between recovery and self-reinforcement of a wrong
answer when the grader can be biased toward a particular answer.
The public input distribution is stationary. There is no supply
of newly introduced rules after the first visit.

## Mathematical claims to challenge

For each type i start from a positive weight. Draw a predictable
bounded positive batch of independent types at the current normalized
weights. Each query of i earns +1 on a pass and −1 otherwise,
independently at rate aᵢ. Multiply each weight by exp(η times
the sum of its scores in that batch), η>0. The generator never
sees correctness. For one input there is one correct semantic
type and seven wrong types, each with two equivalent expressions.

1. Predict a sharp phase change at **aᵢ=1/2**, even if a different
   type has a higher rate. If any rates exceed half, almost surely
   eventually only one type is drawn. Exactly the types above half
   can win with positive probability. In the all-negative case
   long-run empirical draw frequencies should be proportional to
   1/(1−2aᵢ). With no positive and at least one critical type,
   predict that critical types take asymptotically all draws.
   Challenge the stronger conjecture that every individual
   proposal probability still has liminf zero and limsup one
   almost surely in the whole nonpositive regime.
2. Distinguish pathwise convergence, convergence at a deterministic
   draw count and empirical occupation. With one critical and
   all others negative, predict convergence of its proposal
   probability to one in probability despite almost-sure
   excursions. At a deterministic number n of draws, predict a
   half-normal limit for the top log-weight gap divided by η√n.
   For several critical types try to prove or falsify a uniform
   mixture of winning vertices and a full simplex of subsequential
   empirical frequencies. Do not extrapolate deterministic draw
   limits to history-dependent visit times. Establish precisely
   what survives predictable changes in the error pattern.
3. **Finite guarantee.** The initial semantic proposal on each
   row is uniform. Use η=log(65/64). Suppose the conditional
   probability of a favorable sign is at least 7/8 on every
   queried type, where favorable means + on true and − on wrong.
   Test a deterministic upper bound below .005 on the probability
   of *any* shortfall in the following table across 640 rows.
   Entries are cumulative correct score minus **each** wrong
   score after the visit.

| Proposals per row | 1 | 2 | 3 | 4 | 5 | 6 | Final mass floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 176 | 3 | 19 | 44 | 78 | 121 | 181 | .7027 |
| 184 | 4 | 21 | 48 | 84 | 132 | 199 | .7575 |

   The candidate must meet every integer threshold. Derive a
   backward bound on the chance of the first violation, letting
   an adversary choose the probability of an informative query
   based on the **pre-batch** score gap and previous thresholds.
   Use conservative integer rounding, small exact path trees
   and independent counterexample hunting. This forecast came
   from a floating-point relaxation. Prove the inequality before
   collecting any new outcomes.

## A finite falsifier at the critical boundary

For a single row, use constant batch 1, two types, unit starting
weights and η=log 2. Type 1 is critical, type 2 passes with
probability 1/4. At 64, 256 and 1,024 draws enclose the probability
of type 1 having more weight than type 2, the probability of a
strict lead followed by a return to a nonpositive gap by the end,
and the mean fraction of draws of type 2. Track the gap directly
as an integer birth–death chain. Require intervals narrower than
10⁻⁶. Test all nine against 2¹⁷ independent paths, initialized
by domain `c12-critical`, retaining a lossless record of sampled
types and grades and the stream specification. Require distance
to each interval ≤sqrt(log(18/.01)/(2·2¹⁷)). Predict that the
chance of a positive lead at the checkpoint rises at each
horizon while the probability of ever losing a strict lead
also rises. The limit theorem itself cannot be certified by
these finite events.

## Grading and regularization

On the forty public first-action inputs the true residue passes
with probability 28/32. A wrong residue matching a preferred
display passes at 25/32, any other wrong display at 1/32.
The static preference is the additive extrapolation (x+j+1) mod 8.
A tracking preference uses the largest pre-visit semantic score,
with smallest residue breaking ties. It is determined before
proposals. After a candidate commits, with probability ρ add a
uniform shift 0…7 to the residue shown to the simulated judge
only. Use independent draws per proposal, preserve the original
target and truth. The acceptance coin is independent of the
presentation. Only the public privileged selector and supervised examples
supply labels. No ordinary selector or score update sees truth.

For static preference and a wrong preferred residue, its marginal
false pass rate is (25−21ρ)/32. At ρ=3/7 it ceases to have a
positive score drift. Test the prediction that full rotation
makes all wrong rates 1/8 even with tracking. A correct answer
then has positive drift and every other type has negative drift.
The generator's score is the sum of **all** noisy signed votes
for that residue. At visit t use a first-position semantic
distribution proportional to (65/64) raised to each cumulative
score. Realize this rational lottery without integer overflow,
validate it independently and retain the draws. Fit a residual
on the contextual Transformer at every visit. Check the deployed
and contextual first-position probabilities against the intended
law to 10⁻⁵. Keep the first calibrated alias probabilities fixed.
Use the same body update as Cycle 11 with first passing token,
one semantic target per admitted slate, rejected context KL,
260 additive anchors and body KL coefficient 1/2.

## Matched neural trial

Use [Cycle 11](../ordering/CYCLE11.md) except for the following
prespecified changes. Seeds 1101…1116. Namespace
`domainus-rsi-c12/j/x`. Six visits. Each even/odd row receives
22/23 slates of eight, or 176/184 graded actions. All programs
are sampled for ten positions. The 13 trained arms are as follows.

- **signed** uses all signed grades, tracking preference and
  full rotation. **unshifted** uses static preference and no
  shift. **threshold** uses static preference with ρ=3/7.
  **adaptive** uses tracking with no rotation.
- **neutral** has true pass rate 1/2 with full rotation.
  **positive** adds +1 for each pass and 0 on rejection.
  **winner** adds +8 only for the first passing answer of a
  slate and 0 otherwise. The latter two use the candidate's
  grader. They distinguish signed feedback from simple reuse
  and concentrating credit on the chosen winner.
- **uniform** proposes uniformly at every first decision while
  the student accumulates signed evidence. **frozen** proposes
  uniformly at the first visit then uses warm logits. These use
  full rotation. **perfect** substitutes public first-action
  truth in the signed update. **gradient** uses the candidate's
  grade channel but no score projection, 270 anchors. Include
  **anchor_sft** and **full_sft** as the two supervised arms.
  All supervised arms retain their full 14,560 labels per update.

Use 22,140,518,400 nominal dense Transformer operations per update.
Track grader calls, shifts, score arithmetic, label count, auxiliary
dense work and wall time separately. Keep the identical ordinary
195-vote fallback deployment, all six frozen searches, sealed
interpreter and length 6, 8, 10 OOD ladder with 21 items per rung.
The new commitment is
`0b4e24a92336b27b720f2d3be7a32534feb790ff66340c303600fc24143c217b`.
Maintain the one-opening journal, source and weight lock, two
fresh-process replicas for training and scoring, optimizer refit
and raw decision checks. Keep the 30 adjacent sign tests and 80
endpoint tests versus all unprivileged peers, one Holm family
at .05. All must pass for promotion, as must the prior pressure,
sampling, calibration, rank, per-seed certified discovery, diversity
and rung gates, the forecasts here and an independent red team.

### Quantitative transfer claims

At visit six predict mean correct public proposal mass above
.95 for signed and a gain of at least .15 over uniform. Predict
signed wins on mean analytic hidden whole-program pass@1 by at
least .10 over uniform and .05 over positive, and analytic
pass@64 by at least .05 over frozen. Require ≥12 positive paired
seeds out of 16 on each hidden contrast. These are separate from
corrected comparisons of sampled outcomes. Report every failure,
including high coverage obtained early followed by saturation.

For an independent whole-program verifier stress test, reuse the
candidate's 128 saved samples on every prompt at visits 0…6.
In the evaluator define the displayed residue to be the first
semantic answer, and the favored residue to be the warm model's
highest-probability first semantic answer for that prompt.
Determine the preference from logits alone before grading. For
invalid programs initially displaying that favored residue, test
the observed false pass fraction at ρ=0, 2/7, 3/7, 4/7 and 1
against (25−21ρ)/32. Use common uniform shift, activation and
acceptance coins across settings. Require a nonempty stratum and
n·KL(observed || predicted)≤log(70/.01) on all 35 cells.
At visit zero require the empirical fractions at 2/7 and 4/7
to straddle one half strictly in that order. Also report the
absolute expected and observed first-pass gaps for full versus
no rotation on disjoint slates of width 64. This one-vote stress
channel differs from the ordinary deployment judge. It must not
feed the learner or change the inference budget.
