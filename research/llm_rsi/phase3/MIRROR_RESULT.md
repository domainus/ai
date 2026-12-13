# 29C · A familiar mistake can look exactly like a good lesson

[Locked plan and bound](MIRROR.md) 33bb12b · [code](mirror.py)
· [tests](../../../tests/test_rsi_phase3_mirror.py)
· [measurement](mirror-8521.json)

**Public mechanism screen passed.** With a quarter of the familiar
signal energy missing, same-sign agreement favored zero novelty.
The fitted update raised the error from 1 to 1.7353. The sign
contrast selected 1/3 novelty, reducing error from 1 to .41431.
Neither estimate used the true new direction. The environment
generated each trial from that direction, and the auditor used
it after fitting.

| Novelty | One sign, best | Balanced, best | One sign, old fit | Balanced, corrected fit |
|---:|---:|---:|---:|---:|
| 0 | .00003 | .00010 | −.73532 | .00000 |
| 1/3 | .45311 | .58572 | .43089 | .58569 |
| 2/3 | .42995 | .45183 | .42921 | .45178 |
| 1 | .11985 | .11839 | .11913 | .11769 |

Numbers are reductions in mean squared error using **one common
scalar** for all 32 attempts in a class. Best fits choose it
after seeing the evaluation outcomes, separately for each row
and sign policy. Blind fits used 128 prior groups, each with 32
exercises per sign. Both fits transferred to 256 new groups.
At a fixed novelty the two ways of grouping the records use
identical exercises, hits, search steps and total alignment.
At 1/3 the mean squared norm of a summed class fell from 16.99
to 13.14. Less shared error accounts for the .13258 advantage
over the best single-sign fit. The largest absolute error of the
four locked forecasts was .01785. Runtime 42.56 s.

An independent gpt-6.3-astra reviewer reproduced the four
predictions and flagged a more informative control. The count
of successful searches is observable. Using it to vary the
weight can beat the single-scalar baseline. Also, QR signs in
the simulation were not standardized, so the frame distribution
can have axis biases. The proof conditions on fixed directions
and the measured scalar policies have no coordinate features.
The no-information statement at zero novelty concerns changes
of the target holding other directions fixed. A learner with
prior information about the axes is outside that claim.

This screen tests a repair to self-grading. It does not establish
that a system learned or improved that repair, that the angle
generalizes to uncontrolled errors, or that downstream solvers
improve. No sealed access.
