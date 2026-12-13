# 35C · Does trusting a solver make it harder to discover its mistakes?

Tier 1. A public intervention on a single learning decision after
[35B](PEEL_RESET.md). See the [law](DISPUTE.md) for what can be
predicted. This is a falsifiable diagnosis of one failure mode. It
does not train the two underlying solvers or test frontier growth.

## Which training labels can a policy generate?

Use the frozen 9071 **Blind** G0 and G6, including the [same Qwen
programs](write-menu-9051.json). Obtain both 48-query proposals via
Blind practice scores. Both teaching modes use these same proposals.
For every disagreement make one separate exercise. Initialize just
that field by a Bernoulli choice between G6 (New) and G0 (Old).
Initialize the other fields from G0. Scan the 32 second-laboratory
reports by increasing absolute G6 logit with stable ties, moving
this field last. Discard all labels except the last. As in [35B](PEEL_TRIAL.md),
Strong scores use 2⁻ᵈ and Blind scores use binary pass. A strict
change on the last flip tells us which solver was right. Weight
that lesson by the square root of the absolute count change,
doubling the count before the root for Strong. Ties carry no weight.

One scalar log-odds learner refits on these new weighted labels
after each visit. Discard previous labels, retain only log odds x.
Use q = f+(1−2f)σ(κx) to choose New. Each dispute has a fresh
uniform coin, paired across arms. A vectorized replay computes
both potential histories once. Every policy receives only its
chosen signed change. All arms cost 96 practice scores per
installation and 65 laboratory scores per disagreement. The
fixed balanced collector has the identical budget. Strong is a
mechanism control. Changing scores there should leave no dependence
on the choice of initial value.

## Forecast from retired 9072

Exploration already tried both starting backgrounds, probe orders
and several weight functions on those public cases. The working
choice isolates a single change to the old solution under the
new policy's ordering. The 256 installations yielded 5,654
disagreements and New was correct on 2,975. The Blind joint
masses were (0.452859, 0.300358, 0.385393, 0.254580). The fitted
population curve changes root count at κ=13.30. The uniform
floor threshold is .3001 and the one-pulse threshold at κ=32
from x=−.4 is .2603. Normalizing masses within each class would
erase the actual base rate.

| Arm | Initial x | κ | Minimum probability f | P₁ | P₆ |
|---|---:|---:|---|---:|---:|
| cold | −.4 | 32 | 0 | .4380 | .4381 |
| warm | +.4 | 32 | 0 | .6401 | .6401 |
| mild | −.4 | 4 | 0 | .4728 | .6073 |
| balanced | −.4 | 32 | .5 | .5406 | .5406 |
| floor | −.4 | 32 | .4 | .5204 | .5608 |
| pulse | −.4 | 32 | .4 on visit one | .5204 | .6401 |
| small | −.4 | 32 | .2 on visit one | .4794 | .4381 |
| split | −.4 | 32 | .1 on visits one to four | .4588 | .4381 |

P is σ(x), the **learned share** favoring New, not its correctness,
the deployed action probability q or a client pass rate. Pulse and
split have equal sums of floors, i.e. the same scheduled expected
number of fair-coin overrides **per exercise per visit summed over
time** (use a fair coin with probability 2f). Actual numbers of
disagreements differ across visits. Do not infer equality of total
realized overrides. The fixed balanced teacher already predicts
the right side on these cases.

## Prospective test at 9075

Six fresh visits of 768 installations each, 64 fields, size eight,
the two-team design. One seed. No model receives client data
from an evaluation. Second-laboratory scores only for training.
After both modes finish, measure correctness across all disputes
and estimate the four joint masses by pooling both potential
outcomes. Use them to compute a **plug-in population** fold and
thresholds. This check is separate from the eight sampled paths.

Require all of the following.

1. New wins more than half of disputes. All Strong paths agree
   exactly and favor New in both final visits. Fail on any
   incorrect certificate or violation of the paired inequalities.
2. Blind pooled Old-initialized training favors Old, balanced
   and New-initialized training favor New. Require κ* in [7,30],
   floor in [.15,.45] and one-pulse threshold in [.12,.39].
   Undefined thresholds fail.
3. On **both** visits five and six, require Cold, Split and Small
   below .5, and Warm, Mild, Balanced, Floor and Pulse above .5.
   These are sign predictions on the fresh trajectories. The
   numerical forecasts in the table come from a smaller population
   estimate, with no coverage guarantee.

Run `python -B -m research.llm_rsi.phase3.dispute_check` before
`dispute` for the retired forecast, then after it for the screen.
No retry or partial success. Save predictions that fail. Even a
pass cannot establish that feedback caused the 35B transfer result.
