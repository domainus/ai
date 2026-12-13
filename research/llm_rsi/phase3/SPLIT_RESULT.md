# 27D · The local teacher effect reversed over a full training history

**Both public screens failed.** In Blind the current teacher improved
three consecutive decisions after erasing the fitted solver. Keeping
only the first teacher for all later training finished six starts ahead.
Spending the offline time on extra search beat every learner. No
sealed evaluation.

[Protocol](SPLIT.md) 14bdfab · [offers and fitted rules](split-fit-8311.json)
5c629c5 · [extra controls](split-controls-8311.json) 8646a78 ·
[restart](SPLIT_RESET.md) 028fb8e · [reset counts](split-reset-8312.json)
· [tests](../../../tests/test_rsi_phase3_split.py).

## One-step substitutions and entire histories answer different questions

Each entry is the number of verified solutions in 7,168 attempts.
Only the sixty numbers defining the six-pass learning procedure
transfer. Each reset used 48 new unsolved practice boards per world.
No fitted instance, teacher, judge or training transcript transfers.

| Procedure | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong Self | 582 | 890 | 2110 | 2794 | 3037 | 3120 | 3107 |
| Strong First | 582 | 890 | 2110 | 2794 | 3003 | 3106 | 3087 |
| Blind Self | 582 | 837 | 1711 | 2642 | 2830 | 3063 | 3104 |
| Blind First | 582 | 837 | 1711 | 2606 | 2795 | 3015 | 3110 |
| Blind Static | 582 | 837 | 1669 | 2498 | 2837 | 2894 | 3038 |
| Blind Fixed | 582 | 853 | 1917 | 2709 | 2995 | 2995 | 3085 |

Both arms accepted all six Self changes. Both pass@1 and @4 rose
on G1–5 in Strong and G1–6 in Blind. At both rates only Strong G4
and Blind G4–6 beat replacing the teacher by either G0 or G1 for
that single update. Each of those four joint comparisons survives
removal of any one world. Worlds share a trained recipe. This is
sensitivity within one training run.

Let $L$ denote ongoing revision and $F$ freezing the teacher at G1.
Let $Y_t(h,A)$ measure the result of one step with teaching policy
$A$ on the entire prior history $h$, including optimizer state and
the incumbent test program. First still selects test programs and
trains students. Add and subtract $Y_t(L,F)$ to get

$$
Y_t(L,L)-Y_t(F,F)=
[Y_t(L,L)-Y_t(L,F)]+[Y_t(L,F)-Y_t(F,F)].
$$

The first term measures this step's teaching effect. The second
measures the effect of the history under a common final intervention.
No attributing it solely to a better or worse student. The sum of
the first terms alone need not predict the endpoint.

| Blind | Current step @1 | History @1 | Net @1 | Current @4 | History @4 | Net @4 |
|---|---:|---:|---:|---:|---:|---:|
| G3 | +36 | 0 | +36 | −176 | 0 | −176 |
| G4 | +26 | +9 | +35 | +2781 | +4160 | +6941 |
| G5 | +28 | +20 | +48 | +7853 | +7764 | +15617 |
| G6 | +41 | −47 | −6 | +3603 | −939 | +2664 |

@4 units are successful subsets out of 815,360. At G6 all four
interventions vetoed their proposal, retaining G5. Self's public
approval margin was +7.5 and the one-step G1 margin −90.0.
The First trajectory gained 95 starts in that round, Self only
41. We did not score the rejected trials. The 41 counts the veto
policy as well as proposal quality. The four contrasts share a
comparator. At G4 and G5 the separate benefits of changing judge
code alone were +2 and +7 and of changing its source alone +10
and +1. Removing one world can flip the first +2 and last +1.
In Strong G4 using G1 judge code alone would have gained 10.

## Transfer and cost

| Final procedure | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|
| G0 | 8.12 | 12.56 | 17.19 | 0 |
| Warm | 26.12 | 35.45 | 44.42 | 0 |
| Tuned | 31.07 | 42.88 | 52.90 | 0 |
| Strong Self | 43.35 | 58.83 | 70.54 | 20 |
| Strong Static | 43.85 | 59.35 | 70.31 | 20 |
| Strong First | 43.07 | 58.39 | 69.64 | 20 |
| Strong Fixed | 43.55 | 58.53 | 69.42 | 20 |
| Strong Grid | 43.35 | 58.30 | 70.09 | 20 |
| Strong Random | 43.47 | 58.61 | 69.64 | 20 |
| Strong Uniform | 43.08 | 58.01 | 68.53 | 20 |
| Blind Self | 43.30 | 58.45 | 69.42 | 16 |
| Blind Static | 42.38 | 57.89 | 68.08 | 12 |
| Blind First | 43.39 | 58.13 | 67.63 | 20 |
| Blind Fixed | 43.04 | 59.14 | 71.43 | 16 |
| Blind Grid | 43.67 | 58.96 | 70.09 | 16 |
| Blind Random | 42.93 | 59.00 | 70.09 | 20 |
| Blind Uniform | 42.27 | 57.87 | 69.64 | 12 |
| Degree | 41.25 | 56.96 | 68.30 | 12 |
| Direct, privileged | 45.01 | 59.77 | 70.31 | 20 |
| G0 with 4,096 branches | 52.66 | 56.69 | 60.49 | 20 |
| G0 with 16,384 | 68.07 | 71.91 | 74.33 | 32 |
| G0 with 65,536 | 78.71 | 81.36 | 83.48 | 32 |

Blind Self ended at 511/1,024 at width 20. A single success
could move D*. At @16 it gained 19 and lost 11 world–width pairs
against First, gained 16 and lost 25 against Fixed. All accepted
witnesses passed the separate pair checker. Blind and Strong Self
had 38 and 42 feasible alternatives to the planting. The primary
feasibility gap is zero. Long at 65,536 had 205 alternatives.

The selected Blind grader's true pair quality on the reset panel
grew from .0766 to .5656. But holding its code at the default
gave .0809 and .5656 on those same teachers. At G4 the selected
Qwen program gave .3829 against .3808. The system reverted to
the default for G5–6. Qwen's contribution is unestablished.
The strongest public clue is that even grading directly against
the true map gained only 1.70 points in @1 over Blind Self.

Using the shared M5 Max, the six Qwen batches took 8.44 s
(36 proposals, 18,432 padded input and 288 generated tokens).
Each main arm saw 8,064 boards including the degree probes.
The full fit with diagnostics took 133.99 s. The reset with 97
different recipes and five extra search caps took 153.89 s after
[one interrupted attempt](SPLIT_RESET.md). One row required the
float64 fallback. Blind and Strong time allowances were 29.93 s
and 30.05 s, including 15.57 s of data preparation with both
kinds of approval probe. Long at 16,384 took 5.24 s and 65,536
took 15.49 s. Even excluding all preparation, 16,384 still fits.
At cap 64 Blind Self spent 337,284 client branches vs 439,952
for G0. Cost depends on the number of clients and hardware load.
No FLOP parity or learning-speed claim.

An independent gpt-6.3-astra challenge of the split law and fit
found no failed identity and suggested the Degree alternative
and hand menu. Both were added before reset. The factorization
is exact in the ideal Bernoulli model. Float32 sampling discretizes
its probabilities. The gradient identity is conditional on an
update fixed before seeing the current judge graph. A selected
program needs new measurements.
