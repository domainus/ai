# Phase I · What survived seventeen sealed trials

**No mechanism cleared the sustained-expansion gate.** A model
can solve more problems, benefit from training on its own output,
and still lose to spending the same dense model FLOPs on fresh
supervision. The strongest positive results identify when a
particular verifier or update fails.

Each trial used its own frozen ladder. Within a trial the 16 paired
training seeds are the replication units. The 63 prompts and repeated
verifier draws are not additional seeds. Sampled pass@k uses
$1-\binom{128-C}{k}/\binom{128}{k}$ for $C$ valid independent draws.
Analytic pass@k uses the saved path masses $p$ and averages
$1-(1-p)^k$ across seed–prompt pairs. Coverage means that this
probability reaches 1/2 at $k=64$. These are finite-budget claims.
The later trials include exact first-action updates on top of a
small Transformer. Their probability laws describe those updates.
The [recount](diagnostics/phase1.py) verifies the tracked receipts
and all 1,955 paired decisions across 17 separate Holm families.

## 1. A verifier can get worse under search even as acceptance tends to one

Cycle 1 predicted a reversal between four and six candidates.
At six, rank selection returned 11.37% valid programs against
13.00% at width one, with 96.93% acceptance. At width 64, ranking
gave 2.13% valid and capping the same grades gave 27.13%. The top
grade had lower precision than the middle grade. Predicting the
sign of the corresponding **neural** update failed.

For independent candidates and first-admit selection with fallback,
a 10-point gap bound for every validity rate and width through 64
requires false admissions at most $b=1-0.9^{1/64}$ and false
rejections at most .10. With conditional middle-vote probabilities
$29/32,1/8$, arbitrary higher dependence and conditional pair
correlation at most $R$, **some finite panel works uniformly iff**
$R<0.01008882175658\ldots$. At $R=.005$ the minimum is 195 calls.
This is a worst-case guarantee for that channel. Copying 24 votes
instead of all 25 on a 5% shock lowered correlation yet raised the
old rule's worst gap from 9.97% to 30.47%. Measuring correlation
alone cannot identify a learned judge's cliff.

[Selection law](THEORY.md#1-a-finite-search-boundary) ·
[blind scores](results/c1/summary.json) ·
[copy trial](admission/results/summary.json) ·
[moment proof](dependence/BOUNDARY.md) ·
[integer witnesses](dependence/certificate.json) ·
[ledger 8](ledger.jsonl#L8), [15–21](ledger.jsonl#L15-L21), [27](ledger.jsonl#L27).

## 2. A better first draw can buy a worse tail

In Cycle 12, recursive signed credit beat uniform proposals on
analytic pass@1 by .28455 and lost on pass@64 by .06062. There
were 120 versus 49 pairs below 1% individual success. For the
saved probabilities the sign switches exactly once, between
8 and 9 attempts. This crossover was computed after retirement.

Cycle 15 fixed the conditional mean and covariance of score
increments given the same list and grades. Reflecting the rare
large moves changed the result. At initial lead 180, Down gained
.012492 over Up at one attempt. At lead 90 the sign reversed
and Up gained .049409. At 180 the archived mean ordering first
reversed at 30 attempts. The preregistered .03 loss prediction
at 64 **failed**. Higher moments differed together, so skew alone
has no identified causal effect here.

[Signed tails](diagnostics/resolution12.json) ·
[matched moments](conditional/DESIGN.md) ·
[registered outcomes](conditional/results/summary.json) ·
[integer switch](diagnostics/crossings15.json) ·
[ledger 83–85](ledger.jsonl#L83-L85), [114–116](ledger.jsonl#L114-L116).

## 3. A late snapshot can hide repeated losses of the lead

Under independent signed grades, bounded batches and exponential
score weights, any type with pass probability above 1/2 can take
all future draws. If one type is exactly critical and all others
are below 1/2, its policy mass tends to one in probability and
has almost-sure liminf zero. In the two-type calculation at 1,024
draws the critical type led with probability .97541, while .94713
of paths had already lost a strict lead at least once.

In Cycle 13, reversing the same six randomization probabilities
changed final sampled pass@64 from .59336 (late) to .89438 (early).
All 16 seeds favored early, Holm-adjusted $p=.0016785$. The budget
was equal in expectation. Realized counts were 296,074 and 296,132.
Matched full supervision reached .94550. The timing effect survived,
the recursive advantage did not.

[Limit law](signed/MONOPOLY.md) · [finite enclosures](signed/walk.json) ·
[changing grades](temporal/TIMING.md) ·
[timing trial](temporal/results/summary.json) ·
[ledger 74–75](ledger.jsonl#L74-L75), [94–96](ledger.jsonl#L94-L96).

## 4. More coverage, retained skills and diverse strings are different outcomes

Cycles 5–7 each passed all 25 adjacent gain tests. Each lost
previously covered items **at every update**. Counts of losses
over the five transitions were 186, 56 and 68 respectively.
In Cycle 5, 267 pairs crossed a threshold that no decoder
preserving the initial token ranks could reach. The frozen proposer
with a learning student also crossed 162 of those same thresholds.
Fresh curriculum exposure explains part of the gain.

Cycle 8 isolated surface diversity. Preserving the conditional
choice between equivalent spellings improved the normalized
collision measure from .55537 to .87899. All 15,120 matched valid
path probabilities agreed within $1.23\times10^{-15}$. No coverage
decision changed. Losing valid alternatives and losing the ability
to solve a task need separate tests.

[Adjacent changes 5](diagnostics/c5.json), [6](diagnostics/c6.json),
[7](diagnostics/c7.json) · [recount](diagnostics/rechecked5to10.json) ·
[alias trial](aliases/results/summary.json) ·
[ledger 31](ledger.jsonl#L31), [36](ledger.jsonl#L36),
[43](ledger.jsonl#L43), [52–53](ledger.jsonl#L52-L53).

## 5. Elimination transfers to an ungraded input when the learner knows the constraint

In Cycle 17 each new rule was a bijection. Only seven of eight
inputs received grades. With independent suggestions, positive
prior, exact likelihoods, one missing input and deterministic
bias $c_t$, write $S_n=\sum_{t\le n}(q+r+c_t)^{-1}$.
When $S_n$ diverges, the sharp posterior error exponent per
unit $S_n$ for the missing input is $b r\log(1+r)$ where
$b$ is the smallest visible row budget. Shield attains it by
keeping the verifier's favorite away from likely swap pairs.

At visit six, Shield assigned .64554 probability to the missing
answer against .24694 for independent rows. The advantage over
Confirm was positive on 9/16 seeds, short of ten. Shield passed
13/30 growth and 77/115 endpoint tests. It beat plain supervision
on all five measures, then won **zero of five** against the
same supervised weights with the same bijection constraint.
In the earlier diagnostic Cycle 16, fixed first-action proposals
also beat the adaptive policy on sampled pass@64, .85223 vs .78468.
That trial failed its numerical screen before opening.

[Missing-row theorem](permutation/BOUNDARY.md) ·
[transfer and controls](permutation/results/summary.json) ·
[retired receipt](permutation/results/receipt.json) ·
[Cycle 16](censored/results/summary.json) ·
[ledger 119–122](ledger.jsonl#L119-L122), [126](ledger.jsonl#L126),
[129–133](ledger.jsonl#L129-L133), [138](ledger.jsonl#L138).

**Phase II test.** Remove posterior projection. Hold the public
task stream, number of randomized presentations, verifier calls
and model FLOPs fixed where the contrast requires them.
Predict selection failure from joint errors before opening.
Measure both new successes and forgetting after every gradient
update. A positive result must beat supervised learning and
frozen inference search on the same sealed problems.
