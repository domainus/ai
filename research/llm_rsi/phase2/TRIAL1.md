# Phase II trial 1 · Can safer search teach new arithmetic?

Preregistered before any trial fitting. [Pilot and corrections](PILOT.md) ·
[search derivations](SEARCH.md) · [test family](protocol.py) ·
[commitment](trial1/commitment.json). The sole candidate is **early**.
All comparisons stay in the report even if every prediction fails.

## What is independent

Use all 16 paired runs 3101–3116. Fit a fresh generator and all three
judges for every run. Each pair of conditions shares the starting
weights, panel, problems, anchor prefix, proposal digits, presentation
coins, replay indices and exam noise. Streams are SHA-256 namespaced
PCG64 or seeded PyTorch. Repetitions, widths, judge votes, tasks and
checkpoints are **not** independent seed replicates. Inference is
conditional on one fixed challenge set and software/hardware stack.

Local private entropy, 32 bytes, was committed by SHA-256 before
training. Keep it off the GPU host. The physical exam is built once
after a signed-off freeze. Its definition and seed already fix it.
No test prompts, grader calls, summaries or losses may influence a
training, threshold, stopping, protocol or model choice. No adaptive
retries, dropped seeds, selected checkpoints or second exam.

## One domain, with separate public roles

Input is a decimal integer and distinct positive cards. Emit a single
postfix program using each card exactly once. Intermediates must be
positive integers, division must be exact and the result must equal
the target. The mask tracks only syntax and unused references.
[Public generation](public.py) uses cards 1–10 and at most one of
12, 15, 20, 25, 50, 75 and 100. It samples a tree, discards trivial or
out-of-range targets and permutes the input. The identity is the
target and **unordered** set. Reject keys with mixer units digit zero
(development). Allocate remaining keys by the tens digit.

| Digit | Public use |
|---|---|
| 0–3 | Initial worked examples |
| 4–7 | Training the three imperfect judges |
| 8 | Supervised control and shared anchors |
| 9 | Recursive queries, supplied without the worked answer |

Sample with replacement inside a role, balancing arity and large-card
count. Report distinct keys and cross-role intersections. Each visit
uses fresh draws from the assigned banks. No disjointness claim across
seeds or across time within a role. All pilots are outside this study.

## Operator and controls

Train the [causal LM](model.py) from scratch on the RTX 5080. Eight
pre-norm layers, width 768, 12 heads, 56,790,528 parameters. Use
FP32 master weights and checkpoints, BF16 autocast, deterministic
algorithms and a fixed CUDA workspace. The [producer](produce.py)
fits 4,096 batches of 256 worked examples at arities 3–8. Peak LR
.00015. Fit three causal classifiers with 2, 3 and 3 layers at the
same width and batch count. Peak .0002. All four use AdamW
(.9, .95), decay .1, clip global norm 1, 128-step linear warmup
then $.6+.4\cos$ over a half period. Judge labels are exact,
below, above and illegal. Mix equal counts of worked answers,
operator mutations, slot exchanges and initial-policy draws,
regrading every example. Each judge sees its own draws. Freeze
the panel for five updates. Test policy shift with fixed judges.
Softmax scores need not be calibrated posteriors.

At visit $g$, generate eight independent attempts at each of 768
public queries (arities 4–8). Evaluate all three judges. Cold groups
use temperature 1 and original order. Hot groups use 1.30 and show
judges 1 and 2 two different uniformly sampled nonzero cyclic
rotations, with all program references translated. Judge 0 sees
the original. Early hot counts are (768, 768, 384, 0, 0).
Each timing arm spends 15,360 hot proposals and 30,720 changed
presentations. This is a **joint intervention**. Neither realized
entropy nor admission count is forced equal.

A pass is a judge's exact-class score at least .70. Teach the first
unanimity or two-pass candidate admitted by an independent one-in-three
coin, in slate order. Abstain if none pass the rule. Each winning
group contributes **one** program. Repeated independent groups may
produce identical programs. Fill a 4,096-row batch bank from 1,024
current public worked examples by balanced repetition after reserving
the admitted rows and, from visit 2, exactly 256 previous worked
anchors sampled without replacement from the concatenated prior
banks. The replay positions are paired across arms and independent
of past pseudo-labels. Cyclically relabel each target independently
and shuffle. See [update code](loop.py) for index and stream order.

At every visit start a fresh AdamW at .00003, (.9, .95), clip 1,
decay .1 on dense matrices except embeddings, no decay on vectors.
Take 16 full-gradient steps on masked token cross-entropy averaged
over live tokens, batch 256 for recursive arms and 512 for both
supervised arms. Carry forward the exact resulting weights. No
fitted answer tables, reward gradient through selection, explicit
KL penalty or adaptive learning schedule.

| Arm | Difference from early |
|---|---|
| late | Reverse the hot counts, with identical total spending |
| recent | Use current anchors in the replay slots |
| native | Keep hot temperature but present the original input to all judges |
| rank | Always teach the earliest maximum mean panel score |
| frozen | Propose with the initial generator and update a separate student |
| perfect | Teach the first valid public program or abstain, still pay for all judges |
| sft | 8,192 fresh supervised draws, no search |
| matched | Repeat only the shared 1,024 supervised draws to 8,192, no search |

Perfect is a privileged **selection** ceiling on each realized slate.
Its different later policy has no proven performance ordering.

## Matched service budget

Count two FLOPs per multiply-add in the dense causal GEMMs. At length
$t=28$, hidden size $d$, depth $L$ and output width $o$, four attention
projections and two width-four feed-forward projections give $12td^2$
multiply-adds per layer. Query-key and value products visit two
triangles, giving $t(t+1)d$. Include the entire output projection.
Thus $F=2[L(12td^2+t(t+1)d)+tdo]=3,181,387,776$ per complete
policy attempt, also exactly the sum of the three classifier forwards.
Bill every padded position including during incremental decoding.
Use $3F$ per training sequence for the forward, input and weight
matrix gradients. Each update costs

$$
(2\cdot6144+3\cdot4096)F=3\cdot8192F=78,185,785,982,976.
$$

This matches **nominal causal GEMMs**. Report counts of optimizer
steps, calls and labels separately. Exclude normalization, softmax,
masking, clipping, optimizer arithmetic, data generation, execution,
storage, kernel padding and backward recomputation. Shared initial
training is common sunk cost, including fitting the panel. Reruns
and instrumentation are additional research cost. Do not infer
hardware instruction, energy or runtime equality.

Amortize the first $g$ visits over one service of $k$ independent
**scored** outputs per task on $H=96$ tasks. Each raw output costs
$2F$, including a panel assessment returned alongside it without
filtering. For the same budget a frozen model can generate and score
$N=1+128g/k$ proposals for each output, since
$24576gF+2HkF=2HkNF$. Use both maximum mean score in native order
(`rank_search`) and rotated .70 first admission with first-attempt
fallback (`guard_search`). Use the panel once per candidate in
each service. Privileged any-hit search is diagnostic only. The
`frozen` student is a separate training control. Results depend on
service volume and scoring requirement.

## Sealed examination

For each of arities 5, 6, 7 and 8 take 24 distinct problems with
**exactly two large cards**. Draw each card subset uniformly within
class, then order uniformly. Construct a soluble target by repeatedly
picking an ordered pair of remaining subtrees uniformly and reducing
it. Choose +, −, ×, ÷ with integer weights 29, 27, 29, 15. For − and
÷ put the larger value first. Substitute + for illegal reductions.
Reject targets outside 10–999 or equal to a card, and repeated keys.
No filtering by judged difficulty or model performance. Use a locked
construction implementation before opening. Compute exact solution
density among $n! C_{n-1}4^{n-1}$ syntactically valid programs using
ordered-subtree counts, where $C$ counts binary tree shapes. Record
minimum solving depth. Arity defines strata. Density is a continuous
difficulty covariate. No assumption of a monotone neural success rate.

Freeze manifests and code for all trained models, exam implementation,
predictions, tests and a development-only end-to-end rehearsal before
access. Reserve the single construction and every scoring batch with
an append-only, fsynced access journal. Only unlabeled prompts go to
the isolated inference process. Never stage the private key, challenge
constructor or examiner on Bazzite. Reconstruct each checkpoint from
disk for inference. Freeze both independent deterministic inference
passes before local grading. The two local exam passes must agree,
including batch membership. No hidden output goes back into the
producer. On an invalid or incomplete opened run retain the record
and veto promotion. A transport retry may copy the same locked bytes.
Retire the ladder permanently after this study.

Use 128 independent raw trials at temperature 1 per prompt for the
initial policy and each of 45 checkpoints per seed. Also generate a
first-argmax greedy solution. Save uniforms, programs, all logits,
selected log probabilities, original and rotated judge scores and
coins. Evaluate the initial policy on the same sampled prefixes for
forward KL. Measure per-token grammar-masked entropy, all weight
matrix spectra and centered prompt activations across the 96 tasks
at the final prompt position after each block. Use effective rank
$\exp(-\sum_i p_i\log p_i)$ for singular values normalized by
their sum. A zero matrix has rank zero.

For each prompt and $k$ in 1, 4, 16, 64 use
$1-\binom{m-c}{k}/\binom{m}{k}$ given $c$ successes among $m$
attempts. Average over prompts. Pool 1,408 independent frozen draws
per prompt including the initial 128. For every search comparison
shuffle the pool independently of scores and truth 32 times. Within
each permutation use $m=\lfloor1408/N\rfloor$ disjoint groups,
choose one output per group and average the same unbiased estimator
across permutations. At $g=0$ use the common initial estimate. Each
set of $k$ groups costs the stated service budget. Extra groups and
reorderings reduce estimation noise only. No extra seed replication.

Record counts by prompt, rung, checkpoint and seed. Coverage is the
fraction of tasks with at least two hits in 128 attempts. Report new
and lost tasks, retention against initial and previous sets, greedy
solves, number of distinct valid programs per draw and probability
of two distinct answers conditional on both being valid. Use the
observed pair fraction on common eligible prompts with at least two
hits at both checkpoints. Coverage measures finite search. This
softmax has fixed mathematical support. A greedy gain rules out a
pure positive temperature change, which preserves every token order.

## Locked predictions and falsifiers

**A · Shared errors and the search transition.** At every checkpoint
estimate [first admission and mean ranking](SEARCH.md) per problem at
widths 1, 2, 4, 8, 16, 32, 64, with both display modes, and cutoffs
.50 and .70. Report empirical confusion counts, conditional error
correlations, admitted fraction $A_N$, returned accuracy $Q_N$,
$A_N-Q_N$, wrong admitted winner probability $W_N$, any false
admission, and ranked score and validity. Include training-slate
errors under actual search after freezing, outside the update.
Compare per-input plug-in curves using the three measured pair
intersections with curves using the products of the individual
vote frequencies instead. Compute powers before pooling. Compare
predictions from draws 1–64 with outcomes from draws 65–128.
These split diagnostics are noisy, especially on sparse tasks.

The following 11 signed effects are registered at generation 0,
using the common 128 draws. Use native .50 on wrong programs unless
specified. Except for the first three statistics, average probabilities
over tasks. A positive value supports the stated directional test.
All thresholds were fixed from public evidence and scientific margins.

| Name | Effect (larger is better for this prediction) |
|---|---|
| correlation | Mean of the three pooled within-wrong Pearson correlations minus .30 |
| shared | Observed triple false acceptance minus five times the product of the three pooled marginal false rates |
| within | Same-proposal pair acceptance minus cross-proposal pair acceptance on wrong answers, minus .002 |
| score | Native mean-rank confidence at width 64 minus that at 32, minus .005 |
| decline | Native mean-rank validity at 32 minus that at 64 |
| loose | Native .50 randomized guard $W_8-.10$ |
| strict | $.10-W_{64}$ for the rotated .70 guard |
| safer | Native .50 $W_{64}$ minus rotated .70 $W_{64}$, minus .10 |
| yield | Rotated .70 $A_{64}-.02$ |
| lift | Rotated .70 $Q_{64}$ minus raw pass@1 |
| rotate | Native .70 $W_{64}$ minus rotated .70 $W_{64}$ |

For within, on each prompt with $m\ge2$ wrong programs let $u_i$
be error counts and $b_{ij}$ joint counts. Compare $b_{ij}/m$
with $(u_i u_j-b_{ij})/[m(m-1)]$ by counting ordered **distinct**
program draws. Average over pairs and eligible prompts equally.
Repeated strings at different draw indices are distinct draws.

The risk cliff is the first measured width where $W_N>.10$, or
`>64` if absent. Predict by width 8 at .50 and beyond 64 at rotated
.70. This is an operational risk limit. A **Goodhart reversal**
requires both score and decline. Record the first actual adjacent
decline with rising score even if the predicted 32→64 comparison
fails. Require correlation, shared and within for the dependence
prediction, loose, strict, safer, yield and lift for a useful shift,
and rotate separately to attribute benefit to presentation.
Neither rejecting everything nor a positive score slope suffices.
These are separate claims. No pooled causal claim follows from
the joint error rates.

**B · Timing.** Predict early minus late positive at visit 5 for
**all four** pass rates. Require all four corrected comparisons
and a mean advantage of at least .005 at pass@64. The pilot gives
reason to doubt this. The test stays directional.

**C · Sustained frontier.** Predict five successive positive changes
in all four pass rates and coverage, and a net greedy gain by visit 5.
At visit 5 require all four positive pass contrasts against fresh
SFT, repeated-label SFT, the frozen proposer and both frozen search
services. Also require positive coverage contrasts against those
three students. Search consumes a different number of raw attempts,
so only matched pass is compared with the two search services.
Minimum mean pass@64 advantage against each primary control is .005.
Estimate the same five contrasts against recent, native and rank.
A specific ablation benefit requires its own positive corrected
contrast. No claim of a necessary component follows from winning
against a weaker control. Report the public oracle even on a loss.

**Anti-forgetting and anti-collapse vetoes.** Apply at every
post-update early checkpoint. Keep generation 0 as reference and
report all other arms. Require these conditions on the arithmetic
mean of the 16 seed statistics at each visit.

* At both 8 and 64 under the rotated .70 guard, mean absolute
  per-seed gap $|A_N-Q_N|$ and mean $W_N$ at most .10. Require
  mean $A_{64}$ at least .02. Always include raw ranked controls.
* At least .90 retention of initially covered tasks, .90 retention
  relative to the preceding covered set and no final mean loss of
  coverage within any rung.
* At least .75 of initial entropy, unique valid strings per draw,
  conditional valid-pair diversity, and effective rank **for every**
  weight and activation matrix. Use per-seed ratios to the initial
  metric, with the same common eligible prompts at both dates for
  the pair metric. Mean per-token KL to initial at most .20 nats.
  Average token metrics over live positions within each task, then
  equally over tasks. Report absolute values and all denominators.

## Inference and promotion

One Holm family at .05 across [79 planned tests](protocol.py).
Use one-sided binomial upper tails for strict paired seed wins
against probability .5, with ties as nonwins. Apply step-down in
ascending p-value order, breaking ties by test name, with running
maximum adjusted p-values clipped to 1. An undefined required
quantity gets no win, p-value 1 for its comparison and vetoes
its claim. No denominator substitution. Require positive mean
contrasts as well as corrected rejection. Fifteen wins out of
16 give $17/65536$, sufficient even at the first step. Fourteen
may fail. This tests tendency to win over seeds on this ladder.
It does not test the unrestricted population mean.

A mechanism may be considered VERIFIED only if C passes including
every primary contrast and guard, the useful shift in A and B
both pass, and independent review finds no unresolved soundness,
leakage, reward hacking, accounting or deterministic replication
failure. Require SHA-256 evidence from two clean training runs per
seed, both exam passes and independent recalculation. No change to
gates in reaction to outcomes. Report failures in A, B, C, vetoes
and individual ablations separately even if promotion is impossible.
