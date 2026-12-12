# Cycle 16 · Rejections carry useful evidence, fixed proposals still win

[Protocol](CYCLE16.md) · [Information design](DESIGN.md) ·
[Feedback rates](BOUNDARY.md) · [Forecast](FORECAST.md) ·
[Preflight failure](NUMERICAL.md) · [Audit](REVIEW.md) ·
[All outcomes](results/summary.json)

**Permanently rejected before opening.** Three checkpoints
failed a numerical screen. The registered diagnostic supplement
kept the original policies, ladder, predictions and vetoes. A
frozen-proposer control then exceeded the actual limit. Spread
also failed 40 of 125 Holm comparisons. All three predictions
for whole programs succeeded. They tested whether the choice
of evidence mattered. They did not require recursion to beat
a fixed proposal distribution.

## Six visits under a changing verifier

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Analytic @64 | Covered | Strict |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00630 | .01187 | .02030 | .03845 | .03357 | 23 | – |
| 1 | .04545 | .12527 | .25289 | .39905 | .40808 | 389 | 98 |
| 2 | .11099 | .26687 | .44362 | .60504 | .60169 | 596 | 4 |
| 3 | .17111 | .36994 | .55637 | .70656 | .70842 | 709 | 0 |
| 4 | .22570 | .44043 | .60600 | .73203 | .73037 | 730 | 1 |
| 5 | .27510 | .49864 | .64789 | .75999 | .76172 | 773 | 0 |
| 6 | .31107 | .53447 | .68063 | .78468 | .79088 | 791 | 0 |

For each of 16 paired seeds, the 63 unseen prompts have 128
draws each. The first four columns are unbiased subset
estimates. Analytic values integrate the two valid aliases at
each position. Covered counts seed–prompt pairs with analytic
pass@64 at least one half. Strict counts [crossings](../diagnostics/c16.json)
from below one half even under the previous checkpoint's
optimistic rank-preserving decoder, with the registered margin.
Full softmax support is present from the start.

At the endpoint, 311 pairs cleared the **warm** rank bound,
at least 13 per seed. Just four strict adjacent crossings
occurred at visit two and one after that. The last three
visits added 92, 86 and 72 covered pairs and lost 71, 43
and 54. Sampled pass@64 increased in 16, 16, 16, 10, 11
and 12 seeds on successive visits. Only the first three
increments passed Holm. The last visit passed none of five.
In all, 17 of 30 adjacent and 68 of 95 endpoint tests passed
in the single preregistered family. This fails sustained
expansion.

## The control that matters

| Arm at visit 6 | pass@1 | pass@64 | Analytic @64 | Covered fraction |
|---|---:|---:|---:|---:|
| Spread | .31107 | .78468 | .79088 | .78472 |
| Reveal | .29126 | .77289 | .77780 | .77877 |
| Independent | .27531 | .77108 | .76466 | .75397 |
| Same | .03734 | .33209 | .33521 | .31448 |
| Passes only | .18985 | .30465 | .30376 | .29960 |
| Reveal passes only | .13829 | .22238 | .22064 | .21627 |
| Complete only | .08373 | .49698 | .49962 | .47817 |
| Independent complete | .00750 | .12473 | .13256 | .09623 |
| Stranded | .00651 | .10847 | .11590 | .07143 |
| Slope 6 | .30723 | .76891 | .76982 | .76190 |
| Static | .43277 | .85223 | .85090 | .85218 |
| Frozen proposer | .09973 | .46220 | .46621 | .46429 |
| Gradient only | .01738 | .05357 | .05313 | .03274 |
| Anchor supervision | .00959 | .01673 | .01728 | .01488 |
| Full supervision | .85831 | .93016 | .92811 | .92460 |
| Frozen fallback search | .01379 | .07823 | .07399 | .06746 |
| Frozen copy-25 search | .01387 | .07890 | .07427 | .06845 |
| Frozen ranked search | .00536 | .03168 | .03048 | .01885 |
| Frozen cap search | .00911 | .05254 | .04982 | .03869 |
| Frozen short search | .01388 | .07813 | .07449 | .06845 |
| Privileged public training | .74427 | .98955 | .99018 | .99107 |
| Privileged frozen search | .01429 | .08090 | .07651 | .07143 |

Static keeps sampling the same initial **first-residue**
distribution. It still updates the likelihood, the deployed
first action and the continuation model. Frozen instead uses
the original entire proposer from visit two. Full supervision
uses more true labels under the same dense model budget.
Spread beat all five unprivileged frozen search controls.
It lost on the mean of all five endpoints to Static and full
supervision. For sampled pass@64, Spread won just 3 and 2 of
16 paired seeds against them. These counts describe direction,
without a new reverse test. At lengths 6, 8 and 10 its sampled
pass@64 was .88003, .76103 and .71299 versus Static's .90160,
.86952 and .78557.

The initial training distribution itself represents a large
intervention. Its mean total variation from the warm model
on public rows was .79050 and the mean probability of the
correct first residue changed from .11899 to .14815 before a
single grade. The warm deployment baseline stayed unchanged.

### Post-retirement decomposition

The [path calculation](../diagnostics/paths16.json) exchanges
the first-position and remaining valid-path factors in both
orders and averages their contributions to analytic pass@64.
It accounts for the entire difference on stored paths. It
does not simulate refitting with a different body.

| Spread minus | Total | First position | All later positions |
|---|---:|---:|---:|
| Passes only | +.487123 | +.079823 | +.407299 |
| Static | −.060017 | +.003155 | −.063172 |
| Full supervision | −.13723 | −.014934 | −.122296 |

[Exact retry comparisons](../diagnostics/resolution16.json)
use the stored binary64 probabilities as dyadic values. At
one try, Spread had higher valid mass than Passes only on
782 of 1,008 pairs, and higher mass than Static on 347.
Below 1% valid mass the counts were 214 for Spread, 706 for
Passes only and 142 for Static. The [sorted integral test](../diagnostics/RETRIES.md)
gives the ordering for every integer retry budget on this
pooled sample. Against Passes only, the ordered differences
are positive 831 times then negative 177 times, with positive
total at one try. Spread stays ahead. Against Static there
are three positive differences then 1,005 negative ones.
Outward-rounded power sums give a negative difference at
4,006,644 tries and a positive one at 4,006,645. The latter
crossover depends on the extreme tail and has no practical
bearing on the registered comparison at 64.

## Which predictions survived

On public inputs where the initial extrapolation is wrong,
all 132 comparisons to the pretraining forecasts passed.
Maximum absolute error was .05143. The six pooled margins
in protocol order were .35494, .36383, .32849, .48787,
.24719 and .39688. Stranded retained no complete groups.
On whole unseen programs, all three analytic differences
were positive in 16 of 16 seeds.

| Registered difference | Metric | Required | Observed |
|---|---|---:|---:|
| Spread − Complete only | @1 | .04 | .226713 |
| Spread − Passes only | @64 | .10 | .487123 |
| Complete only − Independent complete | @1 | .04 | .075870 |

The 63 pressure checks also passed. Across 2,709,504
diagnostic groups, 35 two-sided errors were at most .001127
against a .006049 allowance and 28 lower-bound checks held.
At visit one Reveal gave .10869 complete lists versus
.00314 for Spread. Its excess ordered KL loss was .03195,
and its excess squared Hellinger loss was .03245.
Specific routing arrangements can recover more information
from incomplete lists even as fewer lists fully identify
the suggestion. The fixed-marginal information optimum
requires the favorite's expected multiplicity to be at
least one. It does not rank all feedback policies.

## Goodhart and collapse checks

From visit one to six training acceptance rose from .71097
to .83590, selected context truth from .21806 to .79444
and precision conditional on a pass from .25816 to .80286.
Deployment uses separate verification. At width 64 there
are 2,016 selected outputs per checkpoint across all seeds.
The rates below condition on actual validity among selected
outputs and differ from the per-proposal channel.

| Visit | FP | FN | FP rate | FN rate | Acceptance − accuracy |
|---:|---:|---:|---:|---:|---:|
| 1 | 137 | 2 | .10899 | .00264 | .06696 |
| 2 | 95 | 1 | .11364 | .00085 | .04663 |
| 3 | 75 | 1 | .11962 | .00072 | .03671 |
| 4 | 75 | 0 | .13066 | 0 | .03720 |
| 5 | 65 | 1 | .12621 | .00067 | .03175 |
| 6 | 61 | 1 | .13232 | .00064 | .02976 |

Across 112 seed–checkpoint checks the maximum absolute
expected gap was .099545, within .10 at both widths.
[Six observed gaps](../diagnostics/precision16.json)
exceeded .10, five at the warm checkpoint. All were at
width 64. The maximum was .11905. Minimum retention ratios
were .92306 for aliases, .85777 for collision diversity,
.99825 for weight rank, .95244 for activation rank,
.90319 for entropy and at least one for valid uniqueness.
All denominators were defined. The conditional probability
of at least one zero warm denominator was .47989 under
independent sampling from the stored warm masses.

## The failed numerical screen and its consequences

The three-tilt bound reached 31.92647. The limit was 30.
The diagnostic recorded 81,900 positions in each of three
visit-six checkpoints. Maximum observed pair log odds were
20.78529 for Static seed 1509, **30.44374 for Frozen seed
1511**, and 24.46815 for Frozen seed 1515. Both softmax
calculations remained strictly interior at all 245,700
positions.

The [independent arithmetic check](../diagnostics/precision16.py)
matches all sampled log probabilities to 1e−12, and aligns the
reference logits and greedy choices. Fifteen positions at or
above 30 occurred in 15 active rollouts on three prompts.
One occurred at token six, seven at token eight and seven
at token nine. None of the affected programs was valid.
Re-evaluating those draws from their recorded logits and
regenerated uniform digits at 80 decimal digits changed no
token. The smallest mass outside the leading pair there
was about 6.00 × 10⁻¹⁴. This check concerns the captured
draws only. The rejection stands.

## Provenance and scope

The [training record](results/training.json) binds 4,688
files, representing 9,676,800 ten-token proposals in each
training replica. The [freeze](results/freeze.json) preceded
the [journal](access.jsonl) and diagnostic exam. Both scoring
replicas agreed. The [receipt](results/receipt.json) binds
2,307 retained files and 3,104 reference scoring batches.
Recount covered 2,128 rows, 12,515,328 panels and 2,440,488,960
votes. Eight calibration and 8,512 sampling checks passed.
Each budget increment used 22,140,518,400 nominal dense
Transformer operations. Additional diagnostic forwards
used 34,555,630,620,672 per examiner replica. Verifier,
routing and exact-integer work are separately accounted.

An independent GPT 6.3 Astra auditor reproduced all 7,017
file hashes including 22 forecast archives, paired decisions,
forecasts, pressure checks, numerical screen and retention
ratios. A second GPT 6.3 Astra auditor independently reproduced
the path and retry comparisons, all 241,920 sampled draws
at binary64 precision, and the 15 exceptional draws at 105
decimal digits. The auditor caught double rounding of the
zero-denominator risk in the initial report. The journal binds the independent reference calls.
In the examiner a local deterministic simulator evaluates
validity to generate noisy grades before the logged reference
call. The existing journal does not separately record this
earlier computation. Choices are fixed before the reference
returns. The grader and optimizer share a process in public
training. These source and replay checks cannot rule out
out-of-band access. No new oracle call was made for the
post-retirement diagnostics.

Local raw evidence is under `censored/artifacts/c16/`.
The result covers one task family, one ladder and six visits.
It supplies no evidence of a sustained advantage over fixed
proposals and does not establish an infinite-time theorem.
