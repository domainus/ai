# Cycle 8 · Equivalent answers survive without expanding semantic coverage

**The diversity intervention worked. The frontier test failed.** Across
16 seeds, preserving the warm conditional alias probabilities raised
the endpoint mean collision fraction from .55537 to .87899. Every
seed improved. The matched policies assigned the same probability
to a valid program to within 1.23×10⁻¹⁵ in all 15,120 comparisons.
No item changed coverage as a result. The [registration](CYCLE8.md)
anticipated this negative outcome. All primary gates were retained.

## What changed

After each batch, all three matched policies update the probability of
each semantic answer using the same accepted counts. The surface
update uses either the expected alias count given that answer
(**keep**), the sampled count (**raw**), or their mean (**half**).
The verifier and state transition ignore the alias bit. In particular
the model still has to learn which answer is valid. Each policy saw
all 40 novel public inputs in the first batch, unlike the staggered
exposure of the previous three studies.

| Generation | Mean H, keep | Half predicted | Half measured | Raw predicted | Raw measured |
|---:|---:|---:|---:|---:|---:|
| 1 | .98393 | .95629 | .95671 | .87337 | .87610 |
| 2 | .98393 | .94839 | .94865 | .84455 | .84496 |
| 3 | .98393 | .94205 | .94009 | .82199 | .81592 |
| 4 | .98393 | .93669 | .93410 | .80326 | .78856 |
| 5 | .98393 | .93205 | .93026 | .78736 | .77547 |

H=4w(1−w) for the conditional alias probability w of the correct
public residue. The [conditional predictions](MOMENTS.md) average
over 640 input–seed pairs using their semantic histories, excluding
the sampled aliases. All ten errors were below .01470 against a
registered simultaneous tolerance .07706. Keep had zero alias
drift, and its endpoint advantage over raw was .20846 against
a required .12. All matched body tensors, semantic offsets and
training choices modulo eight agreed. Maximum projected semantic
mass error over all seven fitted arms was below 1.54×10⁻⁷.

| Generation-five deployment | Keep | Half | Raw |
|---|---:|---:|---:|
| Collision fraction of valid strings | .87899 | .76247 | .55537 |
| Alias diversity | .93468 | .85957 | .67894 |
| Mean token entropy in nats | .81388 | .80335 | .77051 |
| Unique fraction among sampled valid strings | .74354 | .72668 | .67680 |
| Endpoint seeds below 75% of warm collision fraction | 0 | 1 | 16 |
| Analytic pass@1 | .77139 | .77139 | .77139 |
| Analytic pass@64 | .99223 | .99223 | .99223 |
| Pairs covered out of 1,008 | 1,000 | 1,000 | 1,000 |

The collision fraction is the inverse collision probability divided
by the number of equivalent valid strings. The paired keep−raw
increase was .32362, range .22991 to .40014. A supplementary
[enumeration](../diagnostics/aliases.py) constructs all 2^length
products of the conditional probabilities along the valid path.
The probabilities multiply because only the semantic residue enters
the next state. For each item the total variation distance is half
the sum of absolute differences between these two normalized
distributions. At generation five the [mean distance](../diagnostics/aliases8.json)
was .32857, and 131 pairs had distance at least .5. The enumeration
reproduced each keep and raw collision fraction within 10⁻¹².

The equality is for **ancestral semantic probabilities**. A common
uniform can select different residues from two 16-token cumulative
distributions even when every pair of aliases has identical total
mass. Keep and raw differed on 4,839 of 129,024 sampled validity
bits at generation five (99,499 vs 99,502 successes). Greedy
validity differed on six of 1,008 pairs (918 vs 922 correct).
A token-level argmax need not preserve the argmax of the pair sums.

## Where growth stopped

| Generation | pass@1 | pass@4 | pass@16 | pass@64 | Analytic pass@64 | Covered | Added / lost¹ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .0147 | .0214 | .0286 | .0433 | .0465 | 34 | — |
| 1 | .2640 | .5833 | .8177 | .9245 | .9203 | 935 | 902 / 1 |
| 2 | .5522 | .8717 | .9542 | .9796 | .9777 | 986 | 64 / 13 |
| 3 | .6668 | .9133 | .9634 | .9851 | .9816 | 992 | 17 / 11 |
| 4 | .7357 | .9378 | .9762 | .9914 | .9902 | 997 | 12 / 7 |
| 5 | .7712 | .9460 | .9799 | .9909 | .9922 | 1,000 | 7 / 4 |

¹ [Turnover compared with the preceding checkpoint](../diagnostics/c8.json).
There were 382 gains beyond the previous ranking envelope at the
first update and zero at each subsequent update. This certificate
is sufficient, so absence of a certificate cannot exclude all new
semantic behavior. Relative to the warm checkpoint, 420 of 426
eligible pairs crossed by the endpoint. All 1,008 pairs were
covered at least once. The final pass@1 gain was .03545 (15/16
seed wins, adjusted p=.01012). Sample pass@64 fell .000561 while
analytic pass@64 rose .001988. Only three seeds gained coverage.

**55 of 90** corrected tests passed, including 11 of 25 consecutive
increments. Endpoint scores below use the same pass estimators as
the primary tests. The count column shows significant wins for keep.

| Control | pass@1 | pass@64 | Wins out of five |
|---|---:|---:|---:|
| Raw | .7712 | .9903 | 0 |
| Half | .7707 | .9900 | 0 |
| Constant β | .8523 | .9969 | 0 |
| Full supervision | .8443 | .9268 | 0 |
| Frozen proposer, fitted student | .3624 | .9489 | 4 |
| Gradient only | .4255 | .7532 | 5 |
| No exploration | .3813 | .6412 | 5 |
| Additive supervision | .0175 | .0275 | 5 |
| Frozen search with robust panel | .0232 | .0931 | 5 |
| Perfect training judge | .7934 | .9938 | diagnostic |
| Privileged frozen search | .0236 | .0959 | diagnostic |

All four other ordinary searches lost all five contrasts each.
No mean rung regressed. All six registered retention floors held
for keep, with the lowest ratio .81282 (entropy). Its expected
gap stayed below .09808 in every seed and generation at widths
8 and 64. Measured gaps exceeded .10 at width 64 in 12/16
warm cells and none after training. The maximum was .15873.

## Audit trail

The [training record](results/training.json) binds 2,480 training
files. The [frozen sources](results/freeze.json), [access log](access.jsonl)
and [receipt](results/receipt.json) bind 1,632 checkpoint batches
in the two agreeing replicas, 1,344 scored files and the
[full decisions](results/summary.json). Raw evidence is local
under `artifacts/c8/`. The common dense cost was 22,140,518,400
operations per update and one additional unit for deployment.
Search used six proposals per independent decision at the endpoint.
The [work accounting](REVIEW.md) separates grades and labels.
Use `./run.sh verify` in the recorded environment to check the archive.

A separate read-only gpt-6.3-astra reviewer reproduced all 3,824
file hashes, 90 contrast decisions, ten moment checks, 576 retention
ratios, 5,184 sampling checks, and 14,334,713 prefix token decisions
on the warm and three matched arms from retired evidence. The result
concerns a conditionally independent alias channel inside a small
projected Transformer. It gives no assurance that unconstrained
language-model training preserves semantic accuracy when alternative
expressions influence future inputs. This ladder is retired.
