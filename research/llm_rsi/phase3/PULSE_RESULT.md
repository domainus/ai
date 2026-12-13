# 35D · The late reversal was too slow

[Predictions and review corrections](PULSE.md), committed in `98ce39a5`
before draws 9076–77. [Raw paths](pulse-9076-77.json) · [check](pulse_check.py).
Tier 1 public. **Failed on both draws.** The late pulse missed the
5.5-point tolerance twice and the terminal majority once. The other
18 final errors were below 2.36 points. No retries.

The two fixed solvers disagreed on 414,069 and 413,970 fields.
Sample 327,680 each, grouped by visit. New won 51.49% and 51.69%.
The following percentages are the **learner's fitted weight** on
New, not those win rates or the probability of sampling New.

| Arm | V8 forecast | 9076 V8 | 9077 V8 |
|---|---:|---:|---:|
| Cold | 43.29 | 42.87 | 42.16 |
| Gentle | 60.39 | 58.69 | 58.03 |
| Early pulse | 62.40 | 62.13 | 61.12 |
| Split | 43.57 | 42.97 | 42.23 |
| Late pulse | 59.43 | **49.07** | **53.12** |
| Early plus half-weight prior | 43.48 | 42.97 | 42.53 |
| Balanced once plus unit prior | 43.94 | 43.28 | 43.02 |
| Balanced throughout | 52.55 | 52.35 | 51.40 |
| Weak floor | 46.05 | 45.07 | 44.37 |
| Same weak floor plus adjustment | 52.55 | 52.46 | 51.22 |

The early pulse left the learner at 48.14% and 48.67%, still favoring
Old. Both crossed at visit three with no further forced choices.
Splitting the same 25,600 forced choices did not flip either majority.
Retaining the old distribution at half weight also prevented a switch.
The first visit of this arm had exactly the early pulse's observations.
The paired adjustment control had the same first observations as Weak.
Reweighting by inverse choice probability got the majority right on
every visit of both draws. It used the same total **query** budget as
all policies, with 40,960 forced choices over eight visits. It still
targets weighted exposure and cannot guarantee accurate win rates.

## Sensitivity at the separator

| Inferred from both potential histories | 9075 forecast | 9076 | 9077 |
|---|---:|---:|---:|
| First fold κ | 9.569 | 9.038 | 8.948 |
| Middle share at κ=11.5 | .47743 | .48081 | .48106 |
| Pulse floor for escape, no retention | .25648 | .28826 | .29079 |
| Uniform floor for immediate majority | .37300 | .38865 | .38913 |
| Pulse floor with half retention | .44892 | .49180 | .49355 |

All pooled shape checks passed, including no escape with unit
retention in one pulse from the specified start. These are fitted
population maps. The paths trained on only one potential per dispute.

Post hoc, plugging each new pooled mass into
`pulse.predict(m)["late"][-1]` gives 54.32% and 53.93%. The measured
late post-pulse shares were only .00154 and .00571 above the new
pooled separators. Starting at those observed shares and taking three
population steps, `logistic(m.trace(odds(p5),11.5,3)[-1])`, gives
49.25% and 53.44%. This accounts for most of the discrepancy with the
registered 59.43%. It uses the same draws, including later batches.
An asymptotic basin crossing need not yield a finite-horizon majority.

Timings were 55.2 and 50.7 seconds for paired simulation of all arms
per draw. No further LLM calls or solver training. Solver training
uncertainty remains unmeasured. Independent review of the preceding
law is recorded in [PULSE](PULSE.md). These results motivate balanced
tests of a learning rule on a separate learner. They demonstrate no
growth in solver capability or OOD transfer.
