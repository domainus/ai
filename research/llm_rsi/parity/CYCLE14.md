# Cycle 14 · Can a verifier cancel every update?

This registration precedes the thirteenth opening and all
fourteenth trial draws. The [timing analysis](../temporal/TIMING.md)
found a pair of grades that preserve each marginal while
cancelling almost all variation on the path of a wrong answer.
That can let a small false advantage persist indefinitely.
Here the learner privately changes how much each grade counts,
after grading. The expected update given **all** proposals and
grades stays the same. Both the possibility of permanent failure
and finite program quality could change.

## Target and falsifiers

Use one correct type and a finite nonempty set of wrong types, finite starting
scores, proposal mass proportional to $\exp(\eta S_i)$ with
$\eta>0$, and a constant $b$ independent draws per visit conditional
on the past. The grader sees the whole list. Conditional on it and
the past, each correct sign has mean at least $3/4$ and each
wrong sign mean at most $d_n\in[0,9/16]$, deterministic by
visit. Dependence within the list is unrestricted. Add each
signed grade times its private integer weight to the score of
that proposal's type. Reveal weights after all signs, drawing
each vector independently with a known fixed joint law,
$0\le W_i\le h$ and $E W_i=1$. Previous weights may be public.

Test the following minimax conjecture with exact small cases,
proof and independent counterexample search. Define

$$ A_n=b\sum_{i=1}^n d_i,\qquad
R=\min_{z\in\{-1,1\}^b}E[(W\cdot z)^2]. $$

We predict existence of an admissible grader with positive
probability of eventually sampling only one wrong type exactly
in the following regimes. Outside those regimes predict eventual
exclusive sampling of truth almost surely for *every* admissible
grader.

1. For $R>0$, let $v_n=\max(1,A_n/\sqrt{Rn})$. Require
   $\sum v_n e^{-v_n^2/2}/n<\infty$. Include equality cases
   in the leading and second order timing tests.
2. For $R=0$, require $A_n\to\infty$ and
   $\sum_j 2^{-j}L_j<\infty$, where $L_j$ is the largest
   positive deficit $(\log n)/\eta-A_n$ in
   $2^j\le A_n<2^{j+1}$, or zero if none. At
   $A_n=c\log n+O(1)$ predict possible failure for
   $\eta c\ge1$, including equality. Test the need for
   feedback at equality.
3. Maximize $R$ subject to the weight constraints. We predict
   a uniform subset of size $b/h$ with each selected weight
   $h$ is optimal, randomly rounding the size between adjacent
   integers to preserve its expectation. Separate public groups,
   hidden random grouping, shared shocks, independent weights
   and fixed total weight. Seek counterexamples if the grader
   can see current weights or choose the drift schedule adaptively.

A disproof counts even if the neural comparison succeeds.
The finite trial tests predictions at six updates and an exact
finite sign law. It cannot identify an almost sure limit.

## Neural trial

Keep the [preceding experiment](../temporal/CYCLE13.md) except
as specified here. Use seeds 1301…1316, public rule namespace
`domainus-rsi-c14/j/x`, 40 novel public rows per visit, six
visits, 22 or 23 slates of eight per row in the existing order.
Generate ten tokens for each proposal. Use two aliases per
residue, a body KL weight of 1/2, 260 anchors and projection to
the signed first-residue distribution with base $65/64$ and
fixed warm alias law. The training prior gives a 120 point
lead to the public additive extrapolation $(x+j+1)\bmod8$.
Deployment starts at the unmodified warm checkpoint. The
training prior and the warm law are scored separately on
public inputs.

At visit $n$ each correct first residue passes with probability
$7/8$. An incorrect extrapolation passes at
$1/2+1/[4(n+5)]$, other errors at $1/32$. In each slate group
copies of each residue. For $c$ copies at rate $p$ take
$\lfloor cp\rfloor$ plus a Bernoulli draw with parameter
$cp-\lfloor cp\rfloor$ passes. Choose that many uniformly from
the copies. Use fresh randomization across types and slates.
An iid control draws passes independently at the same rates.
Use the first passing proposal for the first-position body
target, keeping the KL term on universal rejection. No private
weight enters this choice. The projection adds the weighted
positive and negative signs of **all** proposals by residue.

Draw weights separately by row and visit after grades are fixed.
A quota selects a uniform subset of 22 or 23 **individual grades**
out of 176 or 184 and gives each selected grade weight eight.
All unselected grades get zero. A slate weight is eight with
probability 1/8, otherwise zero, independent by slate. Shuffling
privately permutes the slots before assigning slate weights.
Thus slate and shuffle have identical total weight distributions.
Drop draws this weight independently for each grade.

| Arm | Training intervention |
|---|---|
| quota | Quota, candidate |
| signed | Unit weights |
| slate | Shared weight within each slate |
| shuffle | Shuffled slate weights |
| drop | Independent weights |
| quota75 | Quota, initial lead 75 |
| signed75 | Unit weights, initial lead 75 |
| fresh | Unit weights and iid grades |
| fresh_quota | Quota and iid grades |
| static | Quota, always use the original tilted first proposal distribution |
| frozen | Quota, use the entire frozen warm model as proposer after visit one |
| perfect | Quota, perfect public first-action grades |
| gradient | Initial tilt, then ordinary body fitting without projection, 270 anchors |
| anchor_sft | 14,560 additive labeled sequences per update |
| full_sft | 14,560 labeled sequences including novel first inputs per update |

A shared weight across a whole row is included only in the
diagnostic below. It can multiply the entire score range by
eight. Use the inherited pre-opening numerical screens and
also check the projected first position directly. Keep
22,140,518,400 dense Transformer operations per update or
deployment increment. Count calls, label tokens, grading,
allocation and diagnostics separately. Keep all six frozen
search controls, including a privileged oracle ceiling, and
the frozen 195-vote ordinary deployment rules.

On a forced path of only the favored error, the rounded
eight-candidate slates make the unweighted increment twice
a sum of rare Bernoulli events. Here $A_n=(b/2)\log n+O(1)$.
Predict positive probability of wrong lock for unit and
slate weights but almost sure true victory for quota,
shuffle and drop if the projected recursion were continued
indefinitely with these same rates and batch sizes. The
body and other token positions are outside this prediction.

## Finite predictions before neural draws

The design search used disposable public simulations only.
It varied grade dependence, leads and independent multipliers
([pilot](pilot.py)), tried concentrating a fixed noise budget
on different grades ([allocation](allocation.py)), then
tested the specified within-slate dependence ([slates](slates.py)).
The last pilot with 4,096 paths at batch 176 suggested a
candidate advantage around .09 at lead 120 and a disadvantage
around .10 at 75 in mean correct first mass on rows with a
wrong extrapolation. These values informed the design.

For the first ten arms in the table, independently forecast the
mean final correct first mass and frequency of strictly higher
correct score than the original favorite, separately at each
batch size. Use the wrong-extrapolation public stratum and
32,768 fresh paths per arm and size in domain `c14-forecast`.
Store sufficient counts for exact reconstruction of the updates
and final scores. Bind their hashes, code and predictions
before training. Require replay and bound the distributional
rounding error below $10^{-8}$ per path. For each of 40
comparisons require nonempty stratum and deviation at most

$$ \sqrt{\log(80/.0025)/(2\cdot32768)}
   +\sqrt{\log(80/.0075)/(2m)}+10^{-8} $$

for $m$ seed-row observations. Require the following pooled
differences over all such seed-row observations.

| First minus second | Mean mass | Strict lead frequency |
|---|---:|---:|
| quota minus signed | ≥.045 | ≥.18 |
| signed75 minus quota75 | ≥.045 | ≥.12 |
| quota minus slate | ≥.020 | ≥.045 |

The candidate may beat ordinary credit on difficult rows and
still concentrate probability on too few of them. On whole
programs predict a gain of at least .01 in analytic pass@1
for quota over signed and at least .01 for signed75 over
quota75, each with at least 10 of 16 positive seed differences.
Also predict a **loss** of at least .01 in analytic pass@64
for quota relative to signed with at least 10 negative pairs.
A correct prediction of that loss would be evidence against
frontier expansion. Record transfer predictions separately
from promotion gates. The pass@64 loss is a competing
collapse hypothesis, never a requirement for promotion.

## Sealed evaluation and allocation audit

Freeze 21 programs per length 6, 8 and 10. The fresh commitment is
`67d70fba2498d634c269eda061cb7a1f2b350b4218e7d34ccf307b12e75460fb`.
Use all preregistered adjacent and endpoint tests. Thirty
successive contrasts and 90 endpoint contrasts against 18
unprivileged peers form one Holm family at .05. Compute exact
one-sided paired sign probabilities with ties as nonwins for
sampled pass@1/4/16/64 and coverage. Promotion requires all
120 tests and the inherited rank discovery, nonregression,
selector gap, collapse, calibration, sampling and reproduction
conditions. Keep the full uncertainty, rank, KL, alias and
spectral measurements on every rung. Require the prespecified
public and diagnostic checks and positive pass@1 transfer tests.
A failure cannot be repaired by substituting a different arm.

At each checkpoint 0…6 use only the candidate's ordinary
128 saved draws per prompt. Before grading, fix the most
probable first residue of the warm model on each prompt.
For every invalid program starting at that residue, make two
independent diagnostic panels of identical copies, one with
16 grades in blocks of 8 and 8, the other with 15 in blocks
of 8 and 7. Apply the rounded rule with false pass rate 1/2.
Pair the **same** realized signs with six weight rules, unit,
slate, a single shared row weight, shuffle, drop and quota,
using independent weight randomization per rule. At 15 use
randomized rounding for quota. For each panel size and rule
derive the exact law of the weighted sign sum and predict
that the mean square attains $R$.

Log the raw signs, masks and randomization or their lossless
equivalents with deterministic independent replay. For each
checkpoint, size, rule and value with positive forecast mass
$p$ and empirical frequency $r$, require

$$ n\,\mathrm{KL}(r\Vert p)\le\log(2\cdot7\cdot2\cdot6\cdot33/.01). $$

Use the Bernoulli divergence with endpoint conventions.
Require nonempty strata and no impossible outcomes. There are
at most 33 values per cell. These extra copies have no role in
winner selection or the search budget. They probe conditional
allocation on forced errors. They do not estimate prevalence.

Keep the inherited sealed training stage, two deterministic
training and scoring replicas, code and artifact commitments,
append-only journal, fresh ladder retirement and independent
reviews. Record falsified hypotheses even after a veto.
