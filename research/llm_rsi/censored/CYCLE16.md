# Cycle 16 · When one judgment grades every proposal

This registration precedes the fifteenth opening and the
sixteenth forecast and neural draws. Focus on a single source
of dependence. The verifier suggests one noisy answer. A group
of eight proposals sees only eight bits indicating matches.
Even eight rejections can be evidence. Does requiring a fully
identified suggestion preserve useful learning, and should
a search policy maximize identification?

## Claims to challenge

There are $q\ge3$ possible answers, one truth $i$, and a
predictable favorite $h$. All $N$ positions have the same
marginal $\pi$ conditional on history. The verifier draws
one $Z$ independently of the group given history and truth,

$$P_i(Z=z)=(1+c1_{z=h}+r1_{z=i})/(q+c+r).$$

1. For $N\ge q-1$ predict that the largest probability of
   identifying $Z$ whatever it is equals
   $\min(1,\min_{|U|\ge2}N\pi(U)/(|U|-1))$. Derive an
   attaining coupling, including zero probabilities.
2. For $N\pi_h\ge1$ predict that systematic sampling with
   adjacent intervals for the rare labels maximizes the sum
   over ordered pairs of truths of the expected KL divergence
   between the corresponding censored observations. Test the
   same claim for squared Hellinger distance. Give a case
   where this rule never identifies all possible suggestions
   even though a different coupling often does.
3. Put $s_n=1/(q+r+c_n)$ and $S_n=\sum_{t\le n}s_t$.
   Use the exact cell likelihood on all groups, or only on
   groups that would identify any suggestion. Test the sharp
   consistency boundary $S_\infty=\infty$. On the consistent
   side and $s_n$ convergent, predict exponential decay of
   posterior error in $S_n$ with all evidence. With complete
   groups only predict powers $-1$ and $-1/(q-2)$ of $S_n$
   for maximum completeness and independent positions.
   Address the sampling floor, feedback from the favorite
   and visits with no useful observation.
4. At $c_n=c_0+v(n-1)$, $B$ groups per visit, $N\ge q$,
   predict eventual exclusive truth proposals for the full
   cell update exactly at
   $v<B[r-(q-1)\log(1+r/(q-1))]$ almost surely. With a
   wrong initial favorite and rejection discarded, predict
   a positive chance of eventual exclusive proposals of that
   favorite exactly at $v<Br$. Resolve equality. In the
   present trial, 5 and 6 should straddle the first critical
   slope at both 22 and 23 groups per visit.

Assume a positive prior, conditional independence across
groups within each visit, updates between visits, fixed
$r>0$ and deterministic $c_n\ge0$. Use a posterior mode as
favorite. Allow position masses between a fixed positive
multiple of posterior mass and a constant times posterior
mass plus $O(n^{-2})$. Seek independent counterexamples
and executable finite checks. The trial tests finite
predictions. It cannot establish an almost sure limit.

## Public training protocol

Keep the [preceding trial](../conditional/CYCLE15.md) unless
changed below. Use seeds 1501…1516, a new public rule family
`domainus-rsi-c16/j/x`, six visits to 40 public rows,
22 or 23 groups of eight each per visit, 900 groups in all.
Use $q=N=8$, $r=2$, $c_n=4+5(n-1)$ unless specified. The
favorite is the most probable proposed first residue before
this visit, lowest index on ties. The prior gives the
additive extrapolation weight eight and all other residues
one, with no use of the public truth. This intervention
applies to training. Checkpoint zero for deployment and
rank comparisons remains the unmodified warm Transformer.

Use exact integer first-residue weights. If any grade passes,
the observed set $C$ contains just that residue. Otherwise it
contains all unproposed residues. Multiply the weight for
residue $j$ by $|C|+c_n1_{h\in C}+2\,1_{j\in C}$ on each
retained group. All groups in a visit use the same prior
state. For the privileged public grader $Z$ equals the truth,
so multiply by $1_{j\in C}$ only. The learner may receive
the proposals, initial rule, channel parameters, favorite
and pass bits. It never receives the random suggestion,
grader coins or the truth as extra inputs.

At checkpoint $g$ take $d=\max(1,g)$, denominator
$D=2^{28}d^2$ and per-label floor $f=2^{18}$. Convert the
normalized weight $p_j$ to $f+\lfloor(D-8f)p_j\rfloor$
tickets, assigning leftover tickets to the posterior mode.
Use integer comparisons including ties. The total exploration
mass is $1/(128d^2)$. This deterministic discretization is
part of the forecast, proposal and deployed first-position
law. Store first weights or sufficient raw cells to recover
them and archive every score, first ticket law, proposal,
token log probability and continuation. Report the marginal
log probability for each semantic decision and identify the
joint route and its random choices separately.

* **Spread** sorts the tickets in decreasing order, stably
  on ties. Read the labels of eight equally spaced points
  shifted by a uniform integer in $[0,D/8)$. Permute positions
  uniformly.
* **Reveal** attains the complete probability in claim 1.
  For this probability $t$, allocate $w_i\le\min(8\pi_i,t)$
  in increasing label order up to total $7t$. With mass
  $t-w_i$ omit $i$ and include the other seven once. On
  the leftover branch start empty. Fill unused positions
  independently in proportion to $8\pi_i-w_i$, then uniformly
  permute. Use exact integer draws.
* **Independent** uses eight independent labels. **Same**
  repeats a single sampled label. In every arm continue
  all eight ten-token programs, with independent conditional
  sampling after the first residue.

| Arm | First-residue search and update |
|---|---|
| spread | Spread, every cell, candidate |
| reveal | Reveal, every cell |
| iid | Independent, every cell |
| same | Same, every cell |
| accept | Spread, skip every universal rejection |
| accept_reveal | Reveal, skip every universal rejection |
| complete | Reveal, use only lists with at least seven distinct labels |
| iid_complete | Independent, same completeness requirement |
| stranded | Spread, same completeness requirement |
| fast | Spread, every cell, slope 6 |
| static | Spread, every cell, propose always from the fixed initial ticket law |
| frozen | Spread at visit 1, then the entire frozen warm proposer with independent draws, every cell |
| perfect | Spread, every cell from perfect public grading |
| gradient | Spread at visit 1, then ordinary independent Transformer draws and gradient updates |
| anchor_sft | Nonrecursive additive supervision |
| full_sft | Nonrecursive supervision including novel inputs |

The incomplete-list filters apply to projected evidence only.
In all arms using grades fit the first passing semantic target
in each group, with no such target if all fail. Retain body
KL weight 1/2, fixed initial aliases on projected rows and
260 additive anchors per update for projected arms, 270
for gradient. The first projection changes the residual
body offset as in Cycle 15. Use the same 22,140,518,400
nominal dense Transformer operations per update or deployment
increment, including full supervision and six frozen search
controls. Record 900 noisy suggestions and 7,200 comparisons
per noisy arm and update. Perfect uses 7,200 comparisons
and no noisy suggestions. Report the separate data, routing,
likelihood and diagnostic work. The inference rules use
the inherited independent deployment selectors. This
experiment changes shared feedback during training.

## Public and neural forecasts

The [exploratory pilot](pilot.py) used artificial rows with
uniform nonfavorite truths, approximate continuous probabilities,
fixed label order and 2,048 paths per cell. It suggested
at prior eight and 22 groups about .76 mean correct first
mass for spread with all evidence, .42 for reveal with
complete evidence only, .08 for independent with complete
evidence only and .42 for reveal with passes only. This
motivated the trial. A second call used 4,096 paths at 23
groups and seed 777. Spread with passes only gave .47721,
versus .76846 with all cells. Keep these exploratory results
separate from the locked forecast.

Before training run 32,768 independent paths per arm and
batch size for the first eleven arms, domain `c16-forecast`.
Draw a public input uniformly from the wrong-extrapolation
rows in that size stratum. Use the exact ticket and evidence
updates. Archive enough to reconstruct every update, plus
source and archive hashes and fresh-process replay. For
each cell predict the final student's correct first mass $P$,
strict lead over the original favorite, fraction $P<.01$,
$1-(1-P)^{64}$, and the six-visit fractions of complete
and passing groups. Require 132 nonempty comparisons with
absolute errors at most

$$\sqrt{\log(264/.0025)/(2\cdot32768)}
+\sqrt{\log(264/.0075)/(2m)}+10^{-10}$$

for $m$ seed–row pairs in that stratum. Each trajectory
contributes one bounded observation per statistic. Public
pairs are independent within an arm assuming independent
random coins. No independence between arms or between
statistics is needed for the union bound. Require all
of the following pooled differences on the same stratum.

| First minus second | Metric | Minimum |
|---|---|---:|
| complete − iid_complete | Mean correct mass | .20 |
| complete − stranded | Mean correct mass | .20 |
| spread − complete | Mean correct mass | .18 |
| spread − same | Mean correct mass | .30 |
| spread − accept | Mean correct mass | .15 |
| spread − accept | Mean first-decision pass@64 | .20 |

Require zero retained complete groups in stranded and exact
unchanged normalized evidence there. Its small exploration
floor changes on schedule. Forecast the following differences
in analytic **whole-program** outcomes on the hidden ladder.
Each must meet the threshold and be positive in at least
10 of 16 paired seeds. These are hypotheses about transfer
through the Transformer, not implications of the rate proof.

| First minus second | Metric | Minimum |
|---|---|---:|
| spread − complete | pass@1 | .04 |
| spread − accept | pass@64 | .10 |
| complete − iid_complete | pass@1 | .04 |

## Sealed diagnostics

Use a fresh ladder with 21 prompts each of lengths 6, 8 and
10. Its SHA-256 commitment is
`55dc73a3108908b4643d36b6aee59b797104fa26309978c0ac0076192dd4bcdb`. Keep both
fresh-process replicas per stage, the staged producer,
independent audits, pre-opening numerical screens and the
append-only journal. Retire this ladder after the single
exam. Use the unchanged 30 adjacent and 95 endpoint paired
sign tests at one-sided Holm .05, ties as nonwins. Require
all 125 contrasts for promotion and all inherited calibration,
sample, coverage, nonregression, rank, selection-gap and
anti-collapse vetoes. Keep failures due to missing warm
uniqueness even if other diversity evidence is positive.
All additional forecasts and diagnostics are required too.

In the examiner only, take each of the candidate's seven
checkpoints on each of the 1,008 seed–prompt pairs. Extract
the eight marginal first-residue probabilities from the
stored first-token logits, discretize by flooring at
denominator $2^{28}$ and give leftovers to the mode.
With this mode as favorite and $c=4+5g$, draw 128 groups
from each of spread, reveal and independent. These draws
never select a program, use no labels, and incur no neural
forward passes. Save the first-residue lists. For every
list compute the loss of ordered KL and squared Hellinger
information relative to an identified suggestion, each
divided by the corresponding sum for full identification.
Average uniformly over ordered pairs before normalization.

At each checkpoint forecast the complete fraction for all
three routes by their exact laws. For spread also predict
the two normalized mean losses from the two adjacent counts
of missing nonfavorite labels. Require these 35 errors to be
within $\epsilon=\sqrt{\log(2\cdot63/.01)/(2\cdot1008\cdot128)}
+10^{-10}$. For the other 28 mean loss measurements require
observed losses at least the spread expectation minus
$\epsilon$. These simultaneous checks condition on the
archived probabilities. They test the conditional search law
on neural inputs. At checkpoint 1 additionally predict
reveal's **observed** complete rate exceeds spread's by at
least .03 and its observed KL loss exceeds spread's by at
least .005. Report the tradeoff even if either threshold
fails. No selection or retuning on the results.
