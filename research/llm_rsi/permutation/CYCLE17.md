# Cycle 17 · Can a verifier teach a row it never grades?

Registered before opening Cycle 16 and before any Cycle 17
forecast or training draw. Keep the [previous protocol](../censored/CYCLE16.md)
unless changed below. Test one structural transfer problem.
Each operator is a permutation. Each has one input with **no**
proposals or grades in training. Its output is identifiable by
elimination given the other seven outputs. This deliberately
tests a known constraint. A first-action improvement alone
cannot establish neural generalization or new program support.

## Predictions from the observation law

Use $q$ states, a positive prior on permutations and $B_i>0$
independent groups per visit to each exposed input $i$.
Row 0 is unexposed. The noiseless answer is $T_i$. Conditional
on history before a visit the verifier favors a known label $h$
and emits one private suggestion per group with probability
$s_n(1+c_n1_{z=h}+r1_{z=T_i})$ at $z$, with $s_n=1/(q+r+c_n)$.
The learner receives equality bits only. Use $r>0$, deterministic
$c_n\ge0$ and $S_n=\sum_{t\le n}s_t$. The learner can steer
the favorite by choosing the mode of the first proposal law.

* For $N\ge q-1$, derive the minimum total variation change to
  a proposal marginal $\pi$ for a complete-list probability
  at least $t$. Predict $[\sum_j(t-N\pi_j)_+-t]_+/N$.
* With one missing row and $q\ge3$, predict that no predictable
  strategy can do better than exponent
  $B_{\min}r\log(1+r)$ for the posterior error of that row
  per unit $S_n$. Achieve this rate with complete lists by
  favoring a label of least summed posterior mass on the
  queried and missing rows. Prove consistency for this rule
  exactly when $S_\infty=\infty$. For linear bonus
  $c_n=c_0+v(n-1)$, resolve equality for eventual exclusively
  correct **deployment** draws. Each row gets a fixed positive
  number of independent draws per visit from its posterior
  marginal up to positive constant factors and an additive
  $O(n^{-2})$ upper allowance. These are separate from the
  informative training lists. At $r=2,B_{\min}=25$, predict
  thresholds $50\log 3$, $25(2-\log 3)$ and
  $25(2-7\log(1+2/7))$ for the proposed rule, complete lists
  with the queried row mode favored, and unaltered systematic
  posterior proposals, respectively. Test optimality against
  adaptive policies and arbitrary list dependence.
* For $q\ge4$ and iid positions within a list, retain evidence
  only for lists containing at least $q-1$ distinct labels.
  With $M$ observed rows and a proposal mixture of the joint
  and independent-row posteriors, give the independent rows
  weight $(1+S)^{-a}$ or zero. Predict a power of $S$ for
  error on an exposed row, with exponent
  $\max\{1/(q-2+k),(1-ka)/(q-2)\}$ when $M<q$,
  $k=\max(M-2,0)$. Omit the second term for zero weight.
  Predict double the corresponding exponent at $M=q$.
  Characterize identification at $M\le q-2$. For $M=7,q=8$
  predict $1/11$ with joint proposals and $1/6$ with local
  proposals, despite the same joint updater. Resolve the
  endogenous completeness probabilities and sampling floor.

These are asymptotic statements for the ideal filter. Require
independent counterexample searches and executable finite
checks. None predicts an infinite path from six observations.

## Family and separation

Use seeds 1601…1616. For each novel operator $j=3,\ldots,7$,
start with the ordered labels 0 through 7. For inputs
$x=1,\ldots,7$ remove the label at zero-based index SHA-256
of ASCII `domainus-rsi-c17/j/x` (decimal indices, big-endian
digest) modulo remaining length. It is the output for $x$.
The public grader table has a sentinel at input zero. Only
the examiner completes that table for scoring programs.
The training filter knows bijectivity and its prior. It cannot
query the grader for the omitted output. A separate supervised
control may deduce it from its own observed labels.
The three additive rules remain $x\mapsto x+j+1\bmod8$.

Each of six public visits uses 900 length-five challenges.
For each novel operator use 26 groups each for initial states
1…5 and 25 each for 6 and 7. The last four steps use only
additive rules. The warm model and additive anchors receive
no novel labels. Full supervision uses this same set of 35
visible novel inputs, drawn uniformly with replacement, then
four additive steps. Audit complete visible coverage each visit.

The fresh secret has SHA-256
`cd9f4c3775d2f3ce2b47d0c0674e1dfc44b6b0eaf22393650eb332c15eafa973`.
Use the same 21 programs each at lengths 6, 8 and 10, all
starting at state zero. **Every** first rule is novel.
Generate four distinct programs per novel rule at each length
by drawing additive rules uniformly and replacing the first
and 1, 2 or 3 other distinct uniform positions, respectively,
with that rule. One extra program at each length uses a random
permutation of all five novel rules, at the first and four
other distinct uniform positions. No public length-five
program trains this first action. Later occurrences test the
contextual body, including contexts unseen in training.
Keep the previous two isolated replicas of production and
scoring, locked preflight, one-shot access journal and retirement.

## Acquiring evidence

Use $q=N=8,r=2,c_n=4+30(n-1)$. The prior weight of an
assignment is the product of factors 4 on additive guesses
and 1 elsewhere. Independent filters start at its exact row
marginals. Update the edge weights for each retained cell
$C$ by $|C|+c_n1_{h\in C}+2\,1_{j\in C}$ for label $j$,
using all groups before computing the next state. For perfect
feedback use $1_{j\in C}$. Compute joint marginals by exact
integer permanent derivatives. Use the previous ticket grid
with denominator $2^{28}\max(1,g)^2$, per-label floor
$2^{18}$ and residual tickets on the mode. Lowest index wins
all ties. Initial checkpoint for deployment is the warm network.

By default choose $h$ minimizing the sum of the **ticket**
probabilities of the queried row and the same operator's
unobserved row. Propose from $15/64$ at $h$, $7/64$ elsewhere
with the Spread coupling from Cycle 16. Every list identifies
the suggestion, even if every proposal fails. When a different
proposal law is specified, $h$ is always its marginal mode.
The following first 13 arms enter the independent public
forecast. Unless changed, update the joint filter on every
cell, including universal rejections.

| Arm | Change from shield |
|---|---|
| shield | Primary candidate |
| confirm | Favor queried posterior mode |
| low | Favor queried posterior minimum |
| blank | Favor missing-row posterior mode |
| static | Favor the fixed additive guess |
| separate | Independent filters for proposals and deployment |
| pass | Ignore cells from universal rejections |
| cover | Spread after minimum TV correction of the queried tickets |
| joint | Spread directly from joint posterior row tickets |
| repeat | Repeat one draw from the shield marginal eight times |
| iid_gate | Independent draws from joint tickets, retain complete groups only |
| local_gate | Same gate, draw from independent-row tickets updated on those groups |
| reveal_gate | Same gate, use Reveal from joint tickets |

For cover, with step $D/8$, if the total excess above step
is larger than step, shrink excesses and deficits separately
in proportion to total step each. Round down and give spare
tickets to largest fractional remainders, ties to lower
indices for excesses and higher for deficits.

## Neural protocols and controls

Train the causal Transformer as before. Log the first passing
index (fallback to position zero) for selection metrics.
For body training use the first occurrence of the **updated
posterior mode** if present in that group. Otherwise skip its
semantic target. Only the first decision is taught. Record
selection and teaching separately. Use KL weight 1/2 and
260 additive anchors at every projected update. At all 40
novel inputs set the first distribution to the updated tickets
and use fair aliases. Use one metered batch of 40 length-ten
prefixes containing just the novel input ID and zero padding.
Set the centered novel logit offset to **half** the difference
between the log target and raw log semantic mass. This
geometric interpolation limits how far the posterior moves
later contextual decisions. The first distribution still
uses the exact tickets. Keep the original strict numerical
screens (span below 55, pair log odds below 30 and first
transport checks) before opening.

| Additional arm | Training rule |
|---|---|
| raw | Same as shield but teach the first pass, skip all rejections |
| frozen | Shield at visit one, then independent warm draws with their mode |
| perfect | Shield with perfect public first-action feedback |
| gradient | Shield at visit one, then independent native proposals, teach first passes, 270 anchors, no projection |
| anchor_sft | Additive supervision alone |
| full_sft | Supervise all visible inputs |
| matching_sft | Same supervised updates, then complete each bijection from observed labels for first-action deployment |

The last control sets the first ticket grid from the deduced
one-hot rows, uses fair novel aliases, leaves offsets zero and
removes this projection before the next supervised visit.
Require identical learned weights to full_sft throughout.
Require identical first tickets, suggestions and first semantic
proposals in shield and raw at every visit. Do not assume
identical continuations. Use 224 batches of 65 supervised
programs per visit for each supervised arm. Keep all six
frozen inference selectors. Charge 22,140,518,400 nominal
dense Transformer operations per increment throughout, with
separate counts of suggestions, comparisons, likelihood terms,
matching and routing work. This is no claim of runtime parity.

## Public forecast and falsifiers

Exploratory pilots used random synthetic permutations and
identity guesses. At slope 30 with 256 draws per arm (seed
171207), final mean true mass on input zero was about .652
for shield, .501 for confirm, .377 for joint and .117 for
separate. Low gave .652 too. Earlier designs at slopes 5 and
10 explored complete lists. Discard the intermediate slope
10 run that corrected tickets only at visit one. These
artificial trials selected the hypotheses and cannot test them.

Before training simulate 4,096 independent paths per forecast
arm, domain `c17-forecast`. Draw a visible operator uniformly,
simulate its 180 groups per visit and retain the input ID,
sets, coins and full ticket trajectory for replay. No direct
evaluation of missing-label accuracy here. Use fresh-process
reproduction, SHA-256 receipts and an independent reconstruction
of the updates. Compare six bounded means per arm. They are
final ticket mass on truth, fraction with a strict correct lead, first-decision
hit in 64, all averaged over the seven **visible** inputs,
maximum ticket probability on the missing input, and complete
and pass rates over all six visits. Over 80 seed–operator pairs,
require all 78 absolute errors at most

$$\sqrt{\log(156/.0025)/(2\cdot4096)}
 +\sqrt{\log(156/.0075)/(2\cdot80)}+10^{-10}.$$

Each trajectory contributes once per mean. The bound assumes
independent random coins across trajectories within each arm.
Require observed visible mean mass differences at least .08
for shield minus joint, .30 for shield minus repeat, and
.25 for reveal_gate minus iid_gate. Require 100% complete
lists for all eight designed complete forecast arms.

## Sealed predictions and promotion

In the examiner use the initial oracle paths to identify the
missing label per operator, with consistency across occurrences.
At every visit, for shield and confirm, compare the evidence
for truth to swapping the exposed and omitted labels. Save each
group's realized log likelihood ratio and its conditional
expectation computed by summing over suggestions. For each
arm and visit require mean error on 14,400 independent groups
conditional on past visits within
$2\log 3\sqrt{\log(24/.01)/(2\cdot14400)}+10^{-10}$.
At visit six predict at least .80 of shield favorites lie
outside the true pair, and shield's mean conditional log
likelihood ratio exceeds confirm's by .004 per group.

Forecast these analytic differences at checkpoint six,
averaged over the same 63 programs and 16 seeds. Each must
meet its threshold and be positive in at least ten paired
seeds. Test whole-program transfer separately from the
ungraded first decision.

| Shield minus | Quantity | Minimum |
|---|---|---:|
| separate | First correct mass | .25 |
| confirm | First correct mass | .04 |
| joint | First correct mass | .10 |
| separate | Whole-program pass@1 | .05 |
| confirm | Whole-program pass@1 | .02 |
| joint | Whole-program pass@1 | .04 |

Keep all inherited risk, sample, rank, coverage, nonregression,
diversity and selection-gap vetoes, plus all new checks and
forecasts. The 20 arms and six search rules give 23 endpoint
controls after excluding shield and both perfect selectors.
Require all 30 adjacent and 115 endpoint comparisons in a
one-sided Holm family at .05, paired by seed with ties as
nonwins. Record every failure. A positive first-action test or
a theory check cannot promote a mechanism in isolation.
