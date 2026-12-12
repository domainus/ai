# Cycle 17 · Learning an answer by elimination

[Registration](CYCLE17.md) · [Forecast](FORECAST.md) ·
[Information bound](BOUNDARY.md) · [Preflight review](REVIEW.md) ·
[Results](results/summary.json)

**Negative for sustained recursive improvement.** The generator
inferred a substantial share of answers for an input that was
never graded. Shield beat the independent-row filter by .39860
on that first action and by .19814 on analytic whole-program
pass@1. Yet only 90 of 145 one-sided Holm tests passed. Two
vetoes also failed.

## What was inferred

Each of five novel rules is a permutation of eight labels.
Training queried seven inputs per rule. The first action of
every test program required the omitted eighth input. Shield
formed a posterior over permutations from agreement bits with
a noisy, biased suggestion. It favored a label unlikely to be
either the exposed or omitted answer. This keeps the verifier's
bias away from the pair the learner most needs to distinguish.

At visit six, first-action success averaged .64554 under
Shield, .24694 for independent rows, .57617 for Confirm and
.49664 for Joint. Each average weights the 63 prompts equally
within each seed. The comparisons below were registered vetoes.
Each needed the mean floor and at least ten positive paired
differences among 16 seeds.

| Shield minus | First action | Floor | Wins | Whole program @1 | Floor | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Separate | +.39860 | .25 | 16 | +.19814 | .05 | 16 |
| Confirm | +.06937 | .04 | **9** | +.05594 | .02 | 11 |
| Joint | +.14890 | .10 | 14 | +.10458 | .04 | 15 |

The Confirm first-action prediction failed on replication
across seeds. All three whole-program predictions passed.
The estimates use the analytic valid path probabilities.
A known bijection and exact posterior inference contribute
to the first action. The Transformer also learned through
gradient updates and received half the semantic logit offset
on subsequent steps. This experiment cannot establish that
gradient training alone discovers the constraint.

## Which programs improved

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Analytic @64 | Covered | Strict |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00372 | .00716 | .01467 | .03356 | .02931 | 18 | – |
| 1 | .05559 | .15283 | .29881 | .45683 | .45462 | 438 | 104 |
| 2 | .12514 | .28848 | .46199 | .61139 | .61490 | 617 | 4 |
| 3 | .16882 | .34823 | .52379 | .68043 | .67444 | 671 | 1 |
| 4 | .22611 | .43800 | .61152 | .73930 | .73379 | 737 | 0 |
| 5 | .24885 | .44571 | .59525 | .71455 | .71728 | 721 | 0 |
| 6 | .27207 | .47956 | .62872 | .73985 | .74667 | 751 | 0 |

The sampled rates use 128 independent decisions per prompt.
Coverage requires analytic pass@64 of at least .5. The last
column counts new crossings beyond the most favorable decoder
preserving the previous token order. It is a sufficient test.
The six transitions added 427, 223, 152, 128, 72 and 97 pairs
and lost 7, 44, 98, 62, 88 and 67. Of the 1,008 seed–prompt
pairs, 898 were ever covered and 751 ended covered. Against
the **initial** ranking bound, the endpoint certified 274 of
429 eligible pairs. See the [adjacent recount](../diagnostics/c17.json).

Only 13 of 30 successive gains passed. All five tests passed
at visits one and two. At four, pass@1, pass@4 and pass@64
passed. No other increment passed. From visit four to five,
sampled pass@1 rose .02273 while sampled pass@64 fell .02475.
Analytic pass@64 also fell, by .01651. This separates first-try
improvement from finite-budget expansion on the same tasks.

## Same dense model budget

| Endpoint | pass@1 | pass@64 | Analytic @64 | Coverage |
|---|---:|---:|---:|---:|
| Shield | .27207 | .73985 | .74667 | .74504 |
| Confirm | .21609 | .66924 | .67133 | .66468 |
| Low | .29587 | .76360 | .76005 | .75794 |
| Blank | .23199 | .72934 | .72979 | .72421 |
| Static | .26332 | .73499 | .73843 | .72520 |
| Separate | .07341 | .54311 | .54107 | .53373 |
| Passes only | .22357 | .70017 | .69835 | .69444 |
| Cover | .23091 | .69002 | .68490 | .68155 |
| Joint | .16665 | .57879 | .57667 | .56349 |
| Repeat | .01897 | .27166 | .25885 | .22817 |
| Independent, gated | .00648 | .11749 | .11320 | .08730 |
| Local, gated | .00709 | .10381 | .10057 | .06845 |
| Reveal, gated | .07128 | .36380 | .35810 | .33433 |
| Teach first pass | .09604 | .59159 | .59902 | .59325 |
| Frozen proposer | .12006 | .53718 | .53770 | .51885 |
| Gradient only | .00690 | .04355 | .03999 | .02778 |
| Anchor supervision | .00408 | .01401 | .01333 | .00794 |
| Full supervision | .05386 | .13173 | .13396 | .11409 |
| Matching supervision | .63539 | .69536 | .69704 | .68750 |
| Frozen fallback search | .00802 | .08121 | .08074 | .07639 |
| Frozen copy-25 search | .00797 | .08182 | .08111 | .07639 |
| Frozen short search | .00806 | .08089 | .08142 | .07639 |
| Frozen ranked search | .00291 | .02618 | .02568 | .01290 |
| Frozen cap search | .00515 | .05056 | .04907 | .03274 |
| Privileged training | .51900 | .92075 | .92014 | .92361 |
| Privileged search | .00832 | .08348 | .08419 | .08036 |

Shield passed 77 of 115 endpoint tests. It beat all ordinary
frozen searches, the frozen proposer, Separate and full
supervision without matching on all five measures. Full
supervision and matching supervision used the **same trained
weights**. The latter also deduced the omitted output from its
visible labels at deployment. Its first-action mass was .99981.
Shield had zero corrected wins against this control and zero
against Low, Static, Blank, Cover and Confirm. Low reached the
highest sampled pass@64 among the nonprivileged trained arms.

The Shield and teach-first-pass arms used identical first
tickets and suggestions. Their analytic pass@64 difference
was .14764. In a [retired path decomposition](../diagnostics/paths17.json)
the entire difference is in the later conditional probabilities.
Against Confirm the .07534 advantage separates into .00875
at the first action and .06659 later, averaging the two
replacement orders. These are descriptive calculations.
They do not identify a causal mediation effect.

## What the verifier revealed and what the guards missed

All 78 public forecast errors were below .04500 against a
loose simultaneous tolerance of .28600. The visible-row mass
advantages over Joint and Repeat were .14282 and .62562.
Reveal with gating gained .37228 over independent gated
lists. All three floors passed. The initial acquisition
distribution differed from the warm model by .79447 mean
total variation on exposed rows.

All twelve swap-evidence comparisons passed the .03613
tolerance, each over 14,400 groups. At visit six Shield
favored a label outside the true pair in every group. Its
mean conditional log likelihood ratio against a swap was
.013398 per group versus .006397 for Confirm, a difference
of .007001 against the .004 floor. Only 1.76% of the first
passing proposals in Shield were correct at visit six. Using
the posterior mode instead taught 87.28% of groups at 91.12%
precision. Agreement with the suggestion and learning from
its identity have different risks.

The ordinary 195-vote deployment verifier had maximum
expected absolute gaps of .01308 and .09990 rounded up at
widths 8 and 64. The observed limits were exceeded in zero
and ten of 112 cells respectively. The largest observed gap
was .15080 rounded up. All defined retention ratios were
above .84. Seeds 1604, 1609, 1610 and 1612 had zero valid
warm samples in the designated block. This left 28 undefined
unique-valid ratios and failed the diversity guard. A
[retrospective calculation](../diagnostics/resolution17.json)
conditional on the warm masses predicts 2.5313 such seeds
on average. The failure remains in the decision.

## Provenance

[Training](results/training.json) binds 5,840 files and
11,750,400 proposals per replica. The [final lock](results/freeze.json)
preceded a single [opening](access.jsonl) at `ecec14d`.
The two runs agreed on the [evaluation digest](results/receipt.json)
over 3,872 scored batches and 2,576 retained files. Verification
recounted 2,512 rows, 15,611,904 panels and 3,044,321,280 votes.
The rank check used the most favorable compatible pair at
6,404 ambiguous alias positions. All eight calibration and
10,048 sampling checks passed.

Each budget increment charged 22,140,518,400 nominal dense
Transformer operations. Evaluation diagnostics added
43,192,985,149,440 per replica. Exact matching, verifier and
routing costs are separate. The [review](REVIEW.md) records
the replay and rounding corrections before opening. Local raw
archives are under `permutation/artifacts/c17/`. Both
deployment and reference access were reserved at batch entry.
This is an audit of the recorded process on one ladder.

A GPT 6.3 Astra reviewer independently matched 8,429 archive
files against the manifests and reconstructed the 145 contrasts,
including eleven nonwinning ties, from the retained evidence.
The reviewer reproduced all forecast and swap checks, the
training and deployment cost totals and the 28 undefined
ratios. This audit used saved validity observations. It did
not recreate the ladder, rerun the models or independently
derive the fallback channel.
