# Cycle 10 · A search reversal without sustained frontier growth

**Failed promotion.** Alternating grader settings met both prospective
transfer margins. It beat sharing one setting across the slate in
all 16 seeds on all five endpoint measures. Compared with independent
settings the sampled evidence was inconclusive. Full supervision beat
alternation on all five measures in all seeds. Only the first of six
adjacent pass@64 tests survived multiplicity correction.

## Where the direction changed

The [design](CYCLE10.md) held marginal true and false pass rates at
1/2 and 3/8 at every position. The dependence across eight settings
changed. The projected update counts the first passing semantic action
on each public slate, with unit gain and no count on abstention.
All eight candidates are generated and graded. The first visit
uses a uniform semantic proposal. The frozen-proposer control
subsequently uses the warm model's logits. The contextual body
trains on the selected first actions plus additive anchors and
KL from its previous body. Rejections can supply KL contexts.

| Order | Mean predicted | Mean observed | Retained predicted | Retained observed |
|---|---:|---:|---:|---:|
| Alternate | .20180 | .20362 | .85976 | .85781 |
| Fresh | .18681 | .18634 | .81592 | .78750 |
| Shared | .11310 | .11163 | .35732 | .35781 |
| Mixture 1/2 | .15438 | .15347 | .67165 | .67344 |
| Mixture 2/3 | .13990 | .14104 | .57764 | .59219 |

The table averages two equal strata of 320 rows. Predictions are
midpoints of the [enclosures](forecast.json), and retention means
final mass at least the initial 1/8. All 20 stratum-specific
comparisons fell within the registered radius .11385. The largest
distance from an interval was .03985. This was a coarse test.
The largest absolute deployed probability error was below
1.12×10⁻¹⁵, and the contextual body with offsets was within
6.07×10⁻⁸. These checks concern the projected transition. A general Transformer
need not follow the scalar dynamics.

**Public Goodhart reversal.** Under a shared setting the mean
correct first-action probability went from .125 to .111629 while
the mean expected slate acceptance rose from .801995 to .804735.
Compute acceptance separately at each row before averaging. The
realized sixth batch had .805486 acceptance, .084792 correct and
accepted, and .105268 precision among admissions. The recorded
training selection rate .110833 includes representatives of
all-reject slates and is inappropriate as an estimate of precision.
This reversal concerns the public action verifier.

## Whole-program pressure test

At each checkpoint the separate stress experiment reused the
candidate's already graded draws. It made no additional oracle
query. Of 126 acceptance and correct-first-pass comparisons the
largest absolute residual used 43.63% of its allowed radius, rounded
up. Define D as the probability of a true first pass minus the
proposal probability times the probability of any pass, per prompt.
The observed version replaces the two pass events by indicators.
The registered pooled signs were correct.

| Settings | Width | Predicted mean D | Observed mean D |
|---|---:|---:|---:|
| Shared | 8 | −.00038224 | −.00027521 |
| Shared | 32 | −.00194873 | −.00183964 |
| Alternate | 8 | +.00304493 | +.00338217 |
| Alternate | 32 | +.00307458 | +.00308445 |

The width-eight shared result is fragile. Observed D was positive
at visits 1 through 4. Omitting visit 6 would leave a positive
mean of .00016067. The prespecified statistic includes all visits.
No separate significance claim follows from the pooled sign.
At the last checkpoint the first negative analytic shared D was
at width 7, from +.000106902 at 6 to −.000265157 at 7. The
registered window 4…7 is a model check. The stronger width-eight
prediction was a mixture crossover within [.70,.91]. The root on
the archived path probabilities was **.8918664667424**. The
corresponding diagnostics at initialization and visit one, .69650
and .91078, lie outside that band. Only the last was a prediction
gate. This root is conditional on the hidden panel and distinct
from the [asymptotic single-row boundaries](BOUNDARY.md).

## Held-out ladder

Each estimate averages 16 seeds and 63 prompts, using the unbiased
estimator on 128 decisions per prompt. A covered pair has analytic
pass@64 at least one half. The [strict test](../diagnostics/c10.json)
requires the preceding checkpoint's entire rank-preserving envelope
to lie below the threshold and the new model to exceed it, with
the predeclared margins.

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Added | Lost | Strict vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00703 | .01199 | .01816 | .03065 | 23 | – | – | – |
| 1 | .00534 | .02041 | .06971 | .18472 | 148 | 141 | 16 | 4 |
| 2 | .00813 | .02986 | .09549 | .23223 | 206 | 93 | 35 | 3 |
| 3 | .00801 | .03028 | .10044 | .25169 | 234 | 67 | 39 | 0 |
| 4 | .00955 | .03589 | .11738 | .28480 | 251 | 56 | 39 | 1 |
| 5 | .01128 | .04169 | .13162 | .30519 | 277 | 59 | 33 | 2 |
| 6 | .01297 | .04752 | .14507 | .31820 | 308 | 70 | 39 | 1 |

The six transitions had 11 distinct strict crossings. Only two
of those pairs remained continuously covered from their crossing
through the end. Of 23 initially covered pairs, nine were absent
at the end. Comparing the last model directly with initialization
gave 33 strict discoveries from 433 eligible pairs. Six seeds
had none. Thus pooled growth coexisted with losses. Every token
retained positive mathematical support.

| Endpoint | pass@1 | pass@64 | Analytic pass@64 | Coverage |
|---|---:|---:|---:|---:|
| Alternate | .01297 | .31820 | .33596 | .30556 |
| Fresh | .01261 | .30678 | .29923 | .27778 |
| Shared | .00353 | .13600 | .13285 | .09127 |
| Mixture 1/2 | .00766 | .22145 | .21091 | .18254 |
| Mixture 2/3 | .00562 | .17060 | .18270 | .14187 |
| Adaptive | .00743 | .22708 | .22752 | .20238 |
| Frozen proposer | .00933 | .12379 | .12163 | .09028 |
| Gradient only | .01281 | .17483 | .17324 | .14187 |
| Anchor supervision | .01118 | .01773 | .01908 | .01687 |
| Full supervision | .85504 | .92501 | .92230 | .92361 |
| Frozen fallback search | .01392 | .08102 | .07845 | .06845 |
| Frozen copy-25 search | .01383 | .08107 | .07878 | .06944 |
| Privileged public training | .24919 | .60647 | .60871 | .60317 |
| Privileged frozen search | .01432 | .08442 | .08161 | .07440 |

Analytic pass@64 gains over shared (+.203103, 16 wins) and fresh
(+.036721, 13 wins) met the two thresholds. The corresponding
sampled gains were +.182203 (16 wins, Holm p=.001526) and
+.011424 (11 wins, Holm p=1). None of the five comparisons with
fresh survived correction. Frozen fallback search lost at four,
sixteen and sixty-four tries and on coverage, but the candidate
had only 9/16 pass@1 wins. Full supervision had .92501 pass@64
and the privileged public first-action control .60647. They
differ substantially in where true labels enter training.

The candidate's final sampled pass@64 on lengths 6, 8 and 10 was
.63704, .25301 and .06455. On length 10 only 7/336 pairs were
covered. Fresh reached .07448 pass@64 there. The aggregate
advantage is not a uniform length advantage.
The [position decomposition](../diagnostics/paths10.json) assigns
.023708 of the analytic difference from shared to the first
position and .179395 to later positions, averaging the two
orders of substituting path factors. Versus fresh the contributions
were .007345 and .029375. This is descriptive. A change in the
shared body or its offsets can affect every subsequent position.

## Decision and verification

The [fixed family](results/summary.json) passed 52/100, with
7/30 adjacent and 45/70 endpoint tests. Initial seed 913 had
zero valid sampled programs among 8,064 draws. All seven
unique-retention ratios for this seed are undefined, vetoing
promotion. The smallest observed ratios for activation rank,
weight rank, valid-alias diversity and collision fraction were
.9092, .9362, .9407 and .8914. The largest absolute expected
fallback gap was .099441 rounded up. Observed absolute gaps
exceeded .10 in zero width-eight and 40/112 width-64 cells,
peaking at .17460. The eight calibration and 6,592 sampling
checks passed. The maximum sampling statistic was 6.402
against 14.092.

The [training record](results/training.json) and [freeze](results/freeze.json)
preceded the [opening](access.jsonl) at `b6d73af`. Both examiner
replicas matched, with 2,144 journaled score batches in the
[receipt](results/receipt.json). Independent GPT 6.3 review
checked 3,248 training and 1,808 evaluation file hashes, batch
token hashes, 20 public comparisons, all pressure tests and all
100 paired decisions from archived data. The reviewer used saved
validity and probabilities. The journal has no outside attestation
of absence of other access.

Every ordinary endpoint spent 154,983,628,800 nominal dense
Transformer operations beyond warm-up. That covers six updates
plus one deployment or seven frozen-model proposals. Each
projected update generated 7,200 programs, used 260 additive
labels and, except under the privileged selector, 7,200 noisy
grades. Full supervision used 14,560 labeled sequences per update.
The 195-vote judge and the auxiliary 8,128,512 grade decisions per
replica are separate from matched dense compute. The diagnostic
dense cost was 23,759,601,868,800 per replica. Summed primary
worker time was 72.20 seconds for alternate training, 67.89 for
full supervision and 1,664.70 for all scored checkpoints. The
times are descriptive and exclude other evidence work.

Run `./run.sh verify` here. From the repository root run
`python -m research.llm_rsi.diagnostics.adjacent conflict alternate shared`
and `python -m research.llm_rsi.diagnostics.splice conflict alternate shared fresh frozen full_sft`.
The supplemental [optimizer refit](../diagnostics/refit10.json)
reproduced 60,608 steps and 1,072 checkpoints from archived
examples using the same optimizer kernels. The independent
[sampling recount](../diagnostics/rechecked5to10.json) also
matched across Cycles 5–10. Neither check called an oracle.
The tenth ladder is retired.
