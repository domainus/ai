# 47E · Six gains were possible without improving the teacher

[Design](STREAM_SCHOOL.md) · [choices](stream-promotion-9279.json) ·
[transfer](stream-handoff-9281.json) · [scoring](stream_handoff.py).

Check improved on every step. **Removing feedback from the later
rules when selecting each new rule gave 95 more successes** in
23,040 submissions. Training the six rules independently sufficed.
This is one public training draw. No promotion.

## Paired readout

Point percentages over 240 new services, each queried on six ports.
Each of 16 independent attempts per service starts with no replies.
D* uses the largest tested depth at or above 50% for that column.

| Test designer | @1 | @4 | @16 | D* | seconds |
|---|---:|---:|---:|---|---:|
| Raw ordered pairs | 24.74 | 40.70 | 54.17 | –/9/11 | 0.82 |
| Full least visited | 44.51 | 65.20 | 77.71 | 9/11/13 | 0.89 |
| First over 1,024 | 44.55 | 65.41 | 76.88 | 9/11/13 | 0.82 |
| G0 uniform | 41.87 | 62.46 | 75.00 | 9/11/13 | 1.60 |
| G1 both grades | 44.89 | 65.29 | 77.78 | 9/13/13 | 1.58 |
| Stage disagreements A | 53.37 | 71.98 | 82.08 | 11/13/15 | 1.56 |
| Stage and port E | **55.66** | 73.42 | 83.47 | 11/13/15 | 1.61 |
| Rarity J | 53.88 | 73.29 | 83.82 | 11/13/15 | 1.55 |
| E + J | 55.61 | **73.95** | **84.17** | 11/13/15 | 1.53 |
| Strong Live | 48.33 | 68.13 | 79.17 | 9/13/13 | 1.57 |
| Strong Zero | 52.33 | 71.67 | 82.50 | 9/13/13 | 1.53 |
| Strong Fixed | 52.53 | 71.21 | 81.32 | 9/13/13 | 1.59 |
| Strong Flat | 55.10 | 73.26 | 83.47 | 11/13/15 | 1.61 |
| Strong Random code | 52.40 | 71.55 | 81.88 | 9/13/13 | 1.58 |
| Check Live | 53.47 | 71.98 | 81.94 | 11/13/15 | 1.57 |
| Check Zero | 53.88 | 71.96 | 82.08 | 11/13/13 | 1.58 |
| Check Fixed | 50.49 | 69.45 | 80.56 | 9/13/13 | 1.66 |
| Check Flat | 54.51 | 73.01 | 83.06 | 11/13/15 | 1.56 |
| Check Random code | 52.48 | 71.67 | 82.01 | 9/13/13 | 1.50 |

The gaps against E at @1 were −7.33 points (Strong) and −2.19
(Check). Their descriptive standard errors over services were
0.41 and 0.33 points. Average the 96 paired differences per
service first. Sum the five within-depth sample variances
divided by 48, take the square root and divide by five.
These omit training uncertainty. Strong selected using real
execution, a noisy ranking on 384 particular training services.
Check's higher score does not establish a better grader.

## Where the gain came from

| Transfer @1 | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong | 41.87 | 44.89 | 46.99 | 46.99 | 46.99 | 48.33 | 48.33 |
| Check | 41.87 | 44.89 | 48.11 | 49.66 | 50.88 | 52.20 | 53.47 |

Strong retained a uniform chooser in three slots, and two of
its three installations reversed Qwen's signs. Check reversed
four of six. Flat's best Strong rule repeats the same reversed
program that Live installed for probe two. A single rule beat
the six-slot assembly under **each** promotion grade.

At G3, G5 and G6 compare Live with changing just the newly
chosen slot to Zero's corresponding choice. Then erase all
other rules on both sides and put E in those five slots. The
second comparison was diagnostic. Values are Live minus Zero
in percentage points of @1.

| New rule | G3 | G5 | G6 |
|---|---:|---:|---:|
| Strong with its later tools | −1.69 | +0.79 | −1.36 |
| Strong in an E schedule | −2.34 | +0.21 | −1.45 |
| Check with its later tools | 0 | 0 | +0.10 |
| Check in an E schedule | 0 | 0 | −0.17 |

Both Check zeros were identical choices. Neither version passes
the swap requirement, the margins or the frontier requirement.

## What an independent grade fixes

On the Check G6 schedule, the learner's own model overpredicted
success by 42.01 points. An independent posterior draw reduced
the signed gap to −0.72 points. It still had **1,928 false
approvals and 2,094 false rejections**. Strong G6 gaps were
+46.99 and +0.07, with 2,121 and 2,106 errors on the second
grade. Near-zero signed error can hide many wrong decisions.

All 944,640 submissions across 41 distinct schedules replayed
through independent packed arithmetic. The first report failed
to serialize a NumPy boolean after printing both decisions.
Converted the flag to a native boolean and serialized before
opening the output file. Repeated the public monitor on exactly
the same frozen inputs. All decisions and printed contrasts
matched. No retraining. The stored times are from the repeat.

Each search charges 126 schedules × 384 services, six tests per
service. The shared Qwen proposals took 17.15 seconds. The 666
distinct training schedules across all arms took 84.81 seconds.
Summing the observed times with each duplicate charged again
gives 15.72–16.81 seconds per arm before proposal costs. Random
syntax needs no Qwen. Human rules need no training. Transfer
times cover one pass, excluding compilation and independent
replay. The first three controls generate one tape per probe.
The rest use twelve plus six common models. Matching probe counts
does not equalize all planner work. No private tasks were used.

### Review clarification

The names Strong and Check specify **which feedback selected the
schedule**. Every pass rate, frontier and swap above is based on
execution on the original service (the `hit` slice in
[the scorer](stream_handoff.py)). The independent skeptic correctly
flagged a different estimand. A newly sampled grader on every
restart would not preserve the joint law of one hidden service
shared by 16 restarts. For example, with no observations and one
answer that works on half the services, repeat success stays at
one half on the same service. Independent grading would report
1−2^(−k). Only single-attempt exchangeability is used here.

[Training](stream_promote.py) used exactly **one** attempt per
service per ballot entry. The six votes on that attempt are six
requested commands. They are never maximized over fresh graders.
Small signed calibration error can still hide individual mistakes.
In the Check arm the grader and real service disagreed 4,022 times
out of 23,040 decisions on the final schedule.

Live selected each slot with the deployed suffix. Zero selected
against uniform future slots. Only the latter suffix changes in
this swap. A win could have been ordinary coordination with
the remaining tests, with no change to Qwen or to the search
algorithm. The observed loss already fails that weaker comparison.
The public review also found cheaper fixed proposals worth keeping
as controls if this interface is used again.
