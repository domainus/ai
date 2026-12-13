# 35C · Perfect labels kept the wrong solver in charge

**Public diagnostic passed.** On 4,608 fresh installations the
solvers disagreed 103,207 times. New was right 53,518 times (51.86%).
Yet six updates from a skeptical start gave it only 42.97% of the
training weight in the last batch. An early randomized intervention
restored the correct majority. An ordinary fixed balanced collector
also got it right, and estimated the base rate much more closely.

[Prediction and budgets](DISPUTE_TRIAL.md) locked at `2165014d` ·
[mechanism](DISPUTE.md) · [raw masses, decisions and hashes](dispute-9075.json)
· [readout](dispute_check.py). This concerns a **single scalar**
learned from disputed fields. The original SQL solvers never changed.

## Which evidence reached the learner?

Blind percentage of certified weight favoring New. Forecast uses
retired 9072 only. Last column counts certified lessons across
all six visits, before weighting.

| Collection | V1 | V2 | V3 | V4 | V5 | V6 | V6 forecast | Labels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 41.87 | 43.02 | 42.32 | 42.41 | 41.88 | 42.97 | 43.81 | 47,189 |
| warm | 62.37 | 62.84 | 62.79 | 62.19 | 61.43 | 63.11 | 64.01 | 47,987 |
| mild | 45.37 | 49.52 | 52.19 | 54.30 | 54.99 | 57.09 | 60.73 | 47,596 |
| balanced | 52.37 | 53.06 | 52.56 | 52.51 | 51.69 | 53.26 | 54.06 | 47,601 |
| floor | 50.26 | 53.39 | 54.65 | 54.50 | 53.71 | 55.34 | 56.08 | 47,611 |
| pulse | 50.26 | 54.65 | 62.72 | 62.19 | 61.43 | 63.11 | 64.01 | 47,866 |
| small | 46.00 | 43.14 | 42.32 | 42.41 | 41.88 | 42.97 | 43.81 | 47,229 |
| split | 44.03 | 45.09 | 44.25 | 44.41 | 41.88 | 42.97 | 43.81 | 47,227 |

Strong gave identical fitted probabilities across all eight arms.
They ended at 53.26%. Every strict difference certified the right
bit. The checks covered both possible initial guesses on every
dispute. Only the chosen arm's evidence entered each refit.

The first Blind pulse barely crossed 50% on visit one. The next
round drew different evidence and by visit four the last three
updates reproduced Warm exactly. In the last batch Pulse initialized
17,204 of 17,204 disputed fields from New. Split initialized only
one. A learner's confidence can increase while its estimate of
the base rate gets worse. The 20.14-point terminal contrast
measures a change in belief. Both solvers returned the same frozen
answers under all arms.

## Predicting the boundary

The pooled Blind joint masses A,B,C,D on 9075 were .46246, .30670,
.41643, .27801. If all disputes start with Old the mass fraction
for New is 42.41%. With a fair coin it is 52.55%. Always starting
from New gives 62.45%. The disagreement labels that could have
been observed under the other start enter these diagnostics
only after fitting.

| Quantity | Prior point | Required interval | Fresh plug-in |
|---|---:|---:|---:|
| First sharpness giving a second basin (infimum) | 13.30 | 7–30 | 9.57 |
| Minimum uniform exploration floor (infimum) | .300 | .15–.45 | .373 |
| Single initial pulse threshold | .260 | .12–.39 | .349 |

The direction held more closely than the point values. The measured
sharpness shifted by 28%. These are two estimates of the population
map. The runs did not sweep the sharpness axis to estimate a
transition probability for finite batches. The eight checks in
the protocol all passed, including the last two decisions on each
sampled path. They share cases and coins. No significance test.

## Cost, scope and reproduction

Each arm used a logical 442,368 practice scores and 6,708,455 lab
scores. The paired engine shared the two solvers, computed both
possible histories and selected one signed difference per learner.
End-to-end wall time 18.87 s. Pulse and Split schedule the same
sum of floors. Because counts change, their expected total numbers
of fair-coin overrides conditional on the workloads are 13,640.8
and 13,770.8, respectively. Split actually has the slightly larger
expected budget. These are expected counts under an equivalent
mixture. The code drew one Bernoulli choice directly.

Use `python -B -m research.llm_rsi.phase3.dispute_check` for the saved
screen, or run its `forecast()` with the frozen [35A weights](PEEL_RESULT.md).
In a copy without the output run `dispute` to regenerate. The
[tests](../../../tests/test_rsi_phase3_dispute.py) compare the two
histories against individual full scans and count roots using
integer polynomials. This experiment supplies a reason to include
a choice-independent measurement when judging an update. It does
not show this particular mechanism caused [35B](PEEL_RESET.md)
to fail or that the pulse beats a static teacher on fresh solvers.
