# Trial 1 · pre-opening challenges and responses

This log records objections raised before any held-out inputs existed.
[Original predictions](TRIAL1.md) · [pre-fit corrections](PREFIT.md) ·
[sensitivity code](sensitivity.py) · [stress cases](../../../tests/test_rsi_phase2_sensitivity.py).
The protocol and addendum are digest-locked. The additional checks
below can qualify interpretation. They cannot rescue a failed test.

## Audit trail

| Reviewer and target | Main challenge | Resolution |
|---|---|---|
| Two GPT-6.3-Astra reviews of `6afe1e1` | The number of winners moved replay examples into different gradient steps. A small absolute winner risk need not give a clean teaching set. | Fixed replay slots before fitting. Added pooled teaching precision and twenty conditional bounds in [the addendum](PREFIT.md). |
| GPT-6.3-Astra on `f383867` | A replaced public report, a rolled-back journal or two substituted inference receipts could look self-consistent. A disk failure could consume the challenge. | [Reconstruct teaching](teaching_audit.py) from the actual winners, targets and inverse presentations. Require prior stages in Git, locally captured receipts from two GPU processes, separate scratch, capacity checks and [all checkpoint reloads](preflight.sh). |
| Gemini 4 Neon, provider reported high, on `ba5250e` | Reproduced the integer oracle, three-vote constraints, nominal budget, first-admission law and primary sampling bound. Challenged the statistical interpretations and numerical checks below. | Keep the registered family. Harden the input contracts. Report per-seed safety, alternative tie ordering and wider conditional uncertainty. |
| GPT-6.3-Astra on `a7bdaf8` | A conflicting logit on an incorrect program could invalidate a [prefix-order witness](ORDER.md) while escaping checks on correct programs. | Check the original across all sampled, greedy and counterfactual prefixes. Do the same for each checkpoint. An affected diagnostic is unavailable. The reviewer also checked 4,775 hulls, 90 nested LPs and 2,058 exponential brackets independently. |

These checks address honest implementation error and detectable changes.
A party able to replace Git history and both machines is outside the
threat model. The only private key material is a random challenge
seed kept locally. There is no signing service or external timestamp.

## What a seed win means

The paired sign test asks whether the **finite procedure** wins more
often than half the time. It cannot establish a positive expected
difference across an unknown distribution of fitted models. For
example, probability .99 of a .006 advantage and .01 of a .95 loss
gives mean -.00356 yet all 16 win with probability $.99^{16}$.
Asymmetric noise can also favor one method in sign at an equal or
lower expected success rate. In particular the 641-wide search
service at k=1 has only two disjoint groups per permutation.

The 79 sign-null p-values are corrected together. A nonpositive
sample mean vetoes a claim even if its sign-null p-value is small.
A reviewer observed that a vetoed row can change other rows'
Holm ranks. That is real. It does not invalidate control of family
error for the registered sign hypotheses. If there are $m_0$ true
sign nulls, rejecting any requires the first true one in the order
to pass at most $.05/m_0$, since at least $m_0$ tests remain there.
A union bound controls this event without independence across rows.
Additional filters can only remove accepted claims. As a sensitivity
check also report any losses if nonpositive-mean rows get p=1
**before** sorting. Zero ties and nonzero values within $10^{-12}$
are distinguished in the pressure table.

Only 58 of the 79 tests are required for numerical eligibility. They
cover the useful risk shift (5), timing (4), growth (26) and matched
comparisons (23). The remaining 21 test dependence, reversal, the
benefit of rotation and the three ablations. All are reported.
Eligibility alone establishes none of those additional claims or
component necessity. No code path declares VERIFIED.

## Conditional sampling error beyond the primary controls

In addition to the original one-sided primary check, report two-sided
bands for the 68 timing and frontier contrasts. Given the fitted
policies and prompts, apply the [block argument](PREFIT.md#independent-check-on-estimation-noise)
with radius $\sqrt{13\log(2)/(2\cdot1536\,l)}$ on each side.
For coverage, the target is probability of at least two hits among
128. The whole 128-draw block is one indicator, so $l=1$. Greedy is
deterministic conditional on the fixed stack and sample of tasks.
For every stochastic difference add both arms' radii. The probability
of any failure is at most $4\cdot68/8192<.05$. This is a separate
family. It cannot quantify generalization to other prompts, other
model fits or other hardware.

The preregistered arithmetic averages can hide substantial seed
heterogeneity. Fifteen ratios of .625 and one of 3 average .7734.
One 151/151 teaching set can mask fifteen 0/10 sets. Report counts
of defined and passing seeds, minimum, median and maximum, plus
ratios averaged after clipping at one. Only the registered pooled
or arithmetic criteria enter the decision. Undefined required
quantities still block claims.

## Selection diagnostics

**Ties.** The registered first-maximum statistic is unbiased under iid
slates. Original index breaks ties and can add variance. For ranks
$j=0,\ldots,127$ the [subset weights](SEARCH.md#ranking-and-finite-observations)
give differences $d_j=w_j(32)-w_j(64)$. In each block of identical
scores with $c$ correct programs, put those $c$ labels at the smallest
or largest $d_j$ to attain the exact two extrema of the decline under
a common tie order. Uniformly shuffling the block replaces each label
by $c$ divided by block size. Scores and their slope are unchanged.
With constant scores the shuffled decline is identically zero.

**Composition.** Pooled correlations can arise from prompt difficulty.
For eligible prompts with $m\ge2$ wrong draws, let $B$ be the
same-draw pair frequency and $D$ the distinct-draw frequency
$(u_i u_j-b_{ij})/[m(m-1)]$, using the joint count $b_{ij}$.
Then the plug-in product is $u_i u_j/m^2=D+(B-D)/m$. The discrepancy
can be large on sparse prompts. Report each term averaged over
prompts and pairs. Subtracting the product of the mean marginals
from mean $B$ splits into the within-prompt difference $B-D$ and
a residual containing prompt heterogeneity and estimation noise.
These equal-prompt summaries differ from raw frequency pooling.
The original split predictions retain the specified plug-in law.

**Two-sided likelihood check.** For valid program $y$ let $p,q$
be its initial and current probabilities. The weight
$\tanh((\log q-\log p)/2)=(q-p)/(q+p)$ multiplied by validity
has expectations under $p$ and $q$ that sum to the change in valid
mass, by summing $(p+q)(q-p)/(p+q)$ over valid programs. This uses
both orientations even with paired draws. Dropping the old-policy
term can invert the sign. For two valid outcomes with probability
vectors $(.25,.25)$ and $(.44,.01)$ the correct change is $-.05$,
but the current-only answer is positive. [Sampling](deploy.py)
and [measurement](measure.py) supplied both orientations before
the review. The [helper](tokens.py) now rejects missing inputs.
The bridge has no universal variance advantage and makes no decision.
The identity assumes ideal softmax sampling from fixed prefix laws.
Finite precision and pseudorandom draws are approximations.

Finally the guard checks require exactly the 35 policy matrix names
and eight activation names. The count-based safety quantities use
integer counts and rational thresholds. Means of continuous telemetry
such as KL and singular-value entropies still use floating point.

## Two independent pre-opening challenges to `d062bd0`

The custody review by GPT-6.3-Astra caught a missing Path import in
the public-assessment entry point. Invoking its help reproduced the
failure. The CLI now has its own test. An ordinary Git restore could
also erase an interrupted grading reservation. Before any grading,
exclusively create a stage directory outside Git and sync its parent.
Reject an earlier grade path before calling either interpreter. Check
for an already committed opening even if the working copy is missing.
Bind the locally captured inference stream at acceptance and verify
its committed bytes and per-seed contents through retirement. Require
52 GiB free on the GPU volume and 6 GiB in scratch at preflight, above
the 48 and 4 GiB launch thresholds. Recheck actual space near launch.

The recount reviewer, also GPT-6.3-Astra, constructed a false numerical
pass with **zero** mean lift. At 20 hits in 128, scoring one correct
admission on one problem in 15 seeds exactly offset 81 problems with
one wrong admission in the last seed. The signed numerators satisfy
$15(128-20)=81(20)$. A floating average was about $2.6\cdot10^{-18}$.
With 24 hits and 65 wrong admissions the two implementations even
disagreed on the sign. Both examples now give zero. The $10^{-12}$
win threshold remains separate from the positive-mean requirement.

The [decision path](pressure.py) now uses exact rational averages for
all count effects and the recorded binary64 panel scores. The separate
[recount](recount.py) recomputes the subset distribution by ordered
sampling and successive rank-weight ratios. Correlation is undefined
if any relevant binary margin is constant, checked before dividing.
For numerator $v$ and positive denominator $\sqrt d$, use the exact
ratio if $d$ is square. Otherwise with $L=10^{60}$ and
$j=\lfloor\sqrt{\lfloor(vL)^2/d\rfloor}\rfloor$ the lower bound is
$j/L$ for positive $v$ or $-(j+1)/L$ for negative $v$. It is within
$1/L$ of the true value and never rounds a zero mean up. At $v=0$
return zero. An advantage inside this numerical uncertainty can be
missed. A secondary guard now compares continuous KL with the same
floating limit used in the primary check. The recount also validates
class totals, possible admissions, teaching subtotals, service counts,
greedy flags, ties and group membership. Growth includes the greedy
contrast in addition to the 25 successive comparisons.

The full-size public inference rehearsal covers one seed, two GPU
processes, two interpreters and two analyses. Family and archive
checks also use invented multi-seed count fixtures. Neither is a
successful execution of the future 16-seed one-shot exam.

## Independent retest challenge to `0f07dcf`

GPT-6.3-Astra reproduced 13,035 small patterns and 12,016
full-size count cases. It also checked 1,008 exponential moments
and the signs of the rational log errors. A separate count of
disjoint misses starts from arbitrary first and second sets that
miss. Exclude every shared position by inclusion and exclusion.
For overlap size $j$ in the intersection of the miss sets, this
adds $(-1)^j\binom{m-a-b+c}j\binom{m-a-j}{k-j}
\binom{m-b-j}{k-j}$ to the numerator. The review identified two
important failure cases outside the intended measurement contract.

* Counts do not certify index pairing. If each of two models has one
  hit out of 128 at the same position, disjoint 64-sets cannot both
  hit. Move one success by one index. Now the first set includes the
  first hit and excludes the second with probability
  $(64/128)(64/127)=32/127$. A count-only check misses the change.
  The [release](release.py) now compares every packed position and
  greedy result with the separate scalar grade archive. Its replay
  repeats this check. The public tables alone cannot establish
  provenance without the trusted manifest and raw commitments.
* The conditional intervals need independent randomness across
  seed-task cells. In half of all cells let initial and early be
  always right and recent always wrong. In the other half let recent
  be always wrong and replicate a single pair of independent initial
  and early streams across all cells. Set their common per-attempt
  accuracy to $1-2^{-1/64}$. True new contribution relative to initial
  is zero. With probability $(1/4)(3/4)=3/16$ all 128 initial
  attempts in the replicated rows miss and at least one early draw
  hits. The apparent new contribution is at least .25 with no negative
  disagreements. Apparent retention versus recent is .5. Both lower
  bounds are positive. This example violates independence.
  [Deployment](deploy.py) draws separate variates in each cell and
  shares them only between policies. Stream names and absence of
  cloned rows on development inputs are tested. These are wiring
  checks. They cannot prove random independence of a fixed generator.

The development rehearsal now also exercises packaging and recount
in memory. It repeats **one** development analysis in the 16 slots
and supplies invented all-miss teaching counts. The fixture must
fail safety. Only a digest of array names, shapes and types survives.
No fixture verdict or estimate enters trial evidence.

## A reproducible split check

The compact release keeps three binary votes and the admission count
as histograms, separately by true class. It includes totals and first
64 counts. Subtraction recovers the last 64. Check all class totals
against the corresponding hit positions, each display's invariant
first judge, and nesting of .70 admissions inside .50 with the same
randomized two-vote coin. Probabilities do not flow back to a model.

[Second implementation](panel_check.py) starts from those histograms.
On each task the one-draw admission mass in a specified class is
the count of accepting pairs divided by $3m$. A bit mask with $s$
positive votes contributes $\binom{s}{2}$. Under conditional
independence, sum products of marginal accept counts over unordered
pairs and divide by $3m$ times the class count. Empty classes
contribute zero. Use $m=64$ for forecasts in both cases. To recover
the reach sum $L_N(r)=1+\cdots+r^{N-1}$ at successive powers of
two, split into blocks of size $N$ so $L_{2N}=(1+r^N)L_N$.

For held and full measurements, if $H_c$ is the probability of
missing all $c$ admissions in $N$ distinct draws among $m$, start
at $H_0=1$ and update by multiplying by
$\max(0,m-c+1-N)/(m-c+1)$ to obtain $H_c$ from $H_{c-1}$. This
is the ratio of consecutive binomial coefficients. Recover the
first winner by its conditional class fraction and use the first
rejected candidate on abstention. Check all pooled curve entries
against [the original analysis](pressure.py) with absolute tolerance
$5\cdot10^{-13}$, including both forecasts. Also retain the public
training guard confusion counts and replay them independently from
the slates. In rank and perfect arms these counts describe what the
guard would do on those draws. Actual teaching uses the declared
arm. Neither split calibration errors nor training guard counts
introduce a new decision rule.

## Dispatch and accounting challenge to `1657f1d`

Gemini 4 Neon (provider-reported High) independently reproduced
the budget, exact count formulas, hypergeometric recurrence and
split forecasts. Over 500 simulated forecast trials the largest
reported discrepancy was $3.47\cdot10^{-15}$. The findings led
to these changes before the development GPU rehearsal.

* A warning on process teardown could become the inference receipt
  if stdout and stderr were merged and the last line was trusted.
  Both launchers now use the same CLI, keep stderr separately and
  require exactly one matching line with the right seed, digest
  of the actual manifest and a positive memory count. Both log files
  must arrive. [Shell tests](../../../tests/test_rsi_phase2_transport.py)
  inject late stdout and stderr and reject duplicate receipts.
* Missing, unreadable or truncated local entropy could consume the
  reservation before the constructor read anything. Check metadata
  without opening the file during preflight and immediately before
  issue. Its content and hash stay inside the logged constructor.
  Move the exclusive exam directory creation under the journal
  lock. Rehash all deployments before each grader and analysis
  stage. Validate all grade digests and spectra before analysis.
  Sync the enclosing directory of each exclusive stage marker.
  File loss, unexpected termination, corruption or a key mismatch
  after reservation can still invalidate a run. Never repeat an
  opened stage to improve an outcome.
* The independent teaching audit covered all decision counts but
  omitted the any-solution and first-attempt fallback totals. It now
  checks every count and confusion entry in each slice. The frozen
  CPU audit already checked the exact query assignment and hot group
  positions. Repeat role and schedule count checks locally. Require
  all training confusion subtotals during recount. Repeat the panel
  reconstruction in retirement verification.
* Continuous safety aggregates use the same array means within
  seeds and math.fsum over seeds in both implementations. A warning
  about different summation orders did not apply to that code path.
  The independent noise-radius comparison did use an unrounded
  floating value at the decision threshold. It now uses 80-digit
  decimal logarithms and the same upward rounding unit as the
  rational certificate. Test exact equality at all four block counts.

The review also limits interpretation. The rotated .70 exam guard
describes a specified service. The late cold visits of early use
native .70. Report native risks and actual training contamination
alongside rotated risk. A passing safety average would not clear
every seed, class, display or visit of the other arms. Examine the
conditional sensitivity bands even where they are not vetoes.
Supervised controls use the same step count and twice the batch
size. They do not test a separately optimized 32-step schedule.
Frozen service uses temperature one. A higher temperature might
help or hurt. Hot proposals combine temperature with presentation,
so timing includes recency and cannot identify separate causes.
Search budgets apply to one scored 96-task service. Nominal FLOP
parity does not imply wall time, energy or label parity.

The duplicate-receipt tests initially failed on local Bash 3.2.57.
In a direct probe, a failed double-bracket condition under errexit
still ran the following command. Bazzite's Bash 5.3.15 stopped as
expected, including the check used by the locked training script.
Add explicit exits to the staged inference and preflight guards.
The locked producer and its running processes remain unchanged.

## Fixed marginal counts · independent review of fa5ffaf

A read-only GPT-6.3-Astra skeptic formed a polynomial for each
possible winner. The coefficient of degree k in the product of
$1+(1-g_j)x$ over all other proposals, divided by
$m\binom{m-1}k$, gives the probability the winner is at position
$k+1$ with no previous admissions, before its own coin. Include the
rejected first draw on universal rejection for valid fallback.
This independent calculation reproduced the extrema across 665,840
small-pool cases, 36 width and vote panels at m=128, 4,900 iid
boundary checks and 194,481 factorial comparisons on invented data.

The reviewer found a missing feasibility check. A stored tally
cannot reject a unanimous row or admit a row with fewer than two
votes. Reject impossible class counts in the standalone reader.
Report the number of seed failures per forecast condition as well
as all five flags. A three-row counterexample supplied by the
reviewer reverses the bound for a common random coin. Reproduce
both directions by enumeration in the [test](../../../tests/test_rsi_phase2_coupling.py).
The result requires independent admission coins across proposals.
No public or hidden training or evaluation outcomes entered this check.

## Disjoint search groups · independent review of cabf87e

A GPT-6.3-Astra skeptic conditioned on unordered first groups and
recursed on the remaining pool. All 15,759 ordered tie histograms
through eight proposals agreed on the exact conditional average,
independent redraw and upper bound across 292,087 feasible cases.
This included 21,216 nontrivial cases with leftovers and 40,824
with mixed ties. A separate two-tier calculation agreed at 192
full-size settings. The unique top example attained the gap bound.
The inconsistent pair example gave 16 successes in 24 permutations.
The two-tail probability bound is .00557181 under ideal permutations.

The reader initially checked which release the pool claimed to
describe. It lacked an independently supplied digest. Moving one
valid entry from top to bottom on one of 96 invented tasks left
the prefix, total and guard counts intact. At 11 proposals per
winner and 64 retries, the exact mean moved from 1/2 to 95/192.
That changes a strict win against an early model tied at 1/2.
Replaying the 32 original permutations rejected the fixture.

The [reader](shuffle_audit.py) now requires the pool SHA-256 from
the original export or retirement receipt and hashes the exact bytes
it parses. Before retirement, [rebuild](release.py) the compact
pools from bound inference and both closed grade archives, reproduce
all terminal shuffle counts, and reconstruct all four supplements
byte for byte. Bind those four digests into the final access record.
An authenticated digest still depends on trusting the recorded
commit or receipt. It does not replace independent raw review.
