# Cycle 7 · Rotation protects verification under search, with no clear learning advantage over fixed labels

**Failed promotion.** The [registered intervention](CYCLE7.md) cut the
initial expected acceptance minus accuracy gap at width 64 from
0.4111 to 0.0971. It reduced the number of false training targets in
only **10/16 seeds**. The required minimum was 12. None of the five
corrected endpoint tests against the fixed training presentation
passed. The marginal verifier used to deploy each trained policy
was identical. The attack below instead changes the verifier on
a fixed set of candidate proposals.

## Separate the two experiments

We used ten trained arms and six searches per seed. The table gives
means of the 128-draw pass estimators on 16 seeds × 63 frozen programs.
Covered means the chance of at least one success in 64 independent
draws under the checkpoint is at least one half. Counts are seed–item
pairs. No selector received hidden labels except the separate privileged
search diagnostic.

| Generation | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Newly covered¹ | Lost¹ | Strict² |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .0076 | .0149 | .0254 | .0427 | 33 | — | — | — |
| 1 | .0428 | .1006 | .1577 | .2133 | 204 | 192 | 21 | 59 |
| 2 | .1294 | .2515 | .3343 | .3966 | 389 | 205 | 20 | 65 |
| 3 | .2618 | .4376 | .5145 | .5638 | 568 | 190 | 11 | 61 |
| 4 | .4055 | .6191 | .7088 | .7587 | 763 | 208 | 13 | 52 |
| 5 | .5844 | .8413 | .9292 | .9678 | 982 | 222 | 3 | 60 |

¹ [Changes since the preceding checkpoint](../diagnostics/c7.json).
Every step loses some items. The covered sets are **not nested**.
All 33 initial items were covered again at the end.
² New coverage beyond the preceding model's rank-preserving upper
bound. Relative to generation zero, 411 of 432 eligible pairs passed
at generation five, 21–32 per seed. The union of strict adjacent gains
was 297, compared with 308 for the frozen proposer. Finite-budget
coverage differs from literal support of a softmax.

All 25 increments won on all 16 seeds with Holm-adjusted p = 0.0013733.
In the single family of 90 one-sided paired sign tests, 74 passed.
A common public curriculum supplies one fresh rule each round.

| Endpoint | pass@1 | pass@4 | pass@16 | pass@64 | Coverage | Corrected wins for rotate |
|---|---:|---:|---:|---:|---:|---:|
| Rotate | .5844 | .8413 | .9292 | .9678 | .9742 | — |
| Fixed | .5849 | .8405 | .9200 | .9644 | .9712 | 0/5 |
| Two shifts | .5798 | .8398 | .9256 | .9649 | .9712 | 0/5 |
| Constant β | .6207 | .8590 | .9289 | .9640 | .9663 | 0/5 |
| Warm proposer, fitted student | .3121 | .6133 | .8154 | .9078 | .9097 | 5/5 |
| No exploration | .4096 | .6235 | .7321 | .7949 | .7907 | 5/5 |
| Gradient only | .2437 | .4424 | .5880 | .7136 | .7024 | 5/5 |
| Full supervised | .6458 | .7218 | .7670 | .8083 | .8026 | 4/5 |
| Additive supervised | .0086 | .0108 | .0134 | .0176 | .0149 | 5/5 |
| Frozen search, robust panel | .0165 | .0273 | .0462 | .0789 | .0724 | 5/5 |
| Perfect training judge | .5715 | .8182 | .9041 | .9508 | .9544 | diagnostic |
| Privileged frozen search | .0171 | .0284 | .0481 | .0811 | .0764 | diagnostic |

The other four unprivileged searches lost all 20 comparisons.
Against full supervision only pass@1 failed. At pass@4 the sign
count was 14/16 and adjusted p = 0.03763. At pass@16, pass@64 and
coverage it was 16/16. The high score of the frozen-proposer student
limits how much of the absolute gain can be credited to recursion.

## Search pressure and training mistakes

These width-64 gaps use the **same** 2,016 independent decisions per
rule per row, grouped within prompts. The two rules share proposals.
Positive means more false admissions than rejected valid returns.

| Generation | Fixed expected | Fixed observed | Rotated expected | Rotated observed |
|---:|---:|---:|---:|---:|
| 0 | .41105 | .40377 | .09713 | .08978 |
| 1 | .34719 | .33730 | .08306 | .07788 |
| 2 | .27081 | .25893 | .06573 | .05952 |
| 3 | .19017 | .18601 | .04781 | .04216 |
| 4 | .12053 | .12103 | .02854 | .02629 |
| 5 | .03099 | .03274 | .00696 | .00645 |

Initially 814 vs 181 selected false positives and zero selected
false negatives produced the two observed gaps. All 16 expected
reductions exceeded .15 (minimum .28248). All 24 simultaneous checks
at 8 and 64 passed both the specified bounds and the supplementary
variance checks. Fixed expected gaps exceeded .10 on 16, 16, 16,
16, 13 and 0 seeds respectively. Rotation's maximum expected gap was
.0996573. Four realized width-64 gaps exceeded .10, the largest .12698.

Training checks only the first action. Rotate retained 50,570 of
72,000 slates and 393 false targets. Fixed retained 50,744 and
432 false targets. Two shifts retained 446 false targets. The
paired directional requirement failed despite the lower total.
The [theorem](BOUNDARY.md) concerns an infinite sequence of
independent slates with a specified rate model. Five student
updates cannot establish eventual recovery or extinction.

**Diversity veto.** Seed 610 had no valid warm samples in 8,064
ordinary draws. The chance of that outcome at its stored masses
was 0.44473. All six raw uniqueness ratios for that seed are
undefined. The guard fails. This is inconclusive evidence about
collapse. The minimum defined retention ratios were 1.000
(uniqueness), .951 (alias), .909 (collision), .819 (entropy),
.908 (activation rank) and .980 (weight rank), rounded. No
rung regressed on average. All 5,184 sampling and eight search
calibration checks passed. Maximum projection and prior discrepancies
for rotate were below 4.2×10⁻⁷ and 2.3×10⁻⁶ respectively.

## Prospective retry-budget check

The [secondary forecast](../diagnostics/PREDICTION7.md) entered
commit `7cf6cc6`, an ancestor of the opening commit `b750011`.
It sits outside the freeze's source list and changes no primary
decision. [Six of eight checks passed](../diagnostics/forecast7.json).
The [dyadic comparisons](../diagnostics/retries7.json) use each
stored valid probability directly. For rotate minus full supervision
the pooled differences at 1, 2 and 64 independent tries were
−.060842, +.055000 and +.163626. The smallest squared-miss prefix
advantage was +.00017223. The [prefix argument](../diagnostics/RETRIES.md)
therefore extends the pooled ordering to every retry budget ≥2
under those stored probabilities. Only 25 pairs had valid mass
below .01 versus 199 for full supervision. All first-power prefixes
against the gradient control were positive.

Both predictions of uniform dominance by constant β failed. Its
advantage over rotate at one draw was .03730 but fell to −.00201
at 16. It lost to full supervision at one draw by .02354. These
are conditional comparisons on one ladder. They do not imply
significance across new seeds or equal cost at other budgets.

## Evidence and independent challenge

[Training](results/training.json), [freeze](results/freeze.json),
[access journal](access.jsonl), [receipt](results/receipt.json) and
[complete summary](results/summary.json) bind 2,480 training files
and 1,440 scoring files on local disk under `artifacts/c7/`.
Two fresh-process replicas agreed. The 1,632 journaled score batches
cover two runs of 16 × 51 checkpoints. Run `./run.sh verify` with
the registered local environment and archived evidence. The ladder
is retired.

The audited dense budget was 22,140,518,400 FLOPs per round and
132,843,110,400 through five updates plus endpoint deployment,
excluding common warm-up. Per rotate seed training also consumed
1,320 anchors and 7,020,000 grades. The extra fixed attack cost
9,434,880 grades per seed per replica. Labels, votes, scalar
arithmetic and wall time differ between arms. A separate
gpt-6.3-astra reviewer independently checked raw checksums,
pressure choices, public errors, work counts, sign tests, Holm
decisions and exact retry prefixes. See [pre-opening objections](REVIEW.md)
for the model and implementation limits.
