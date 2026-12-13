# Learning to adapt helped. Reusing the learned teacher did not compound.

**18C · public 7401 · failed.** [Locked procedure](MARKET_TRIAL.md)
at `e333f28` · [examples and decisions](market-rules-7401.json)
· [all snapshots and rungs](market-hits-7401.json). One pass.
No sealed access. Shared markets, starts and overlapping grades
preclude treating observations as independent replications.

A procedure trained on its own verified assignments rose from
48.03% to 56.23% pass@1 with Full grading. The final procedure
trained with the first proposal as a fixed example generator
got 56.80%. On Rebuild the first accepted Self procedure taught
a better replacement than the last one. More teaching successes
need not help a student.

## Larger catalogues

Each entry has 6,144 starts, 48 markets, eight rungs. Hit rate
and pass@4/16 in percent. D* is the largest worker multiplier
clearing 50% at pass@1. Rebuild G0 already includes a fit on
G0's successes in 128 fresh schools. First freezes the **generator**
after one proposal and keeps updating the student.

| Full | Direct hits | @1 | @4 | @16 | D* | Rebuild hits | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 | 2951 | 48.03 | 56.02 | 59.11 | 12 | 3375 | 54.93 | 63.25 | 66.93 | 13 |
| Static | 3381 | 55.03 | 62.94 | 66.67 | 13 | 3422 | 55.70 | 63.91 | 67.71 | 13 |
| First | 3490 | 56.80 | 65.00 | 68.75 | 15 | 3438 | 55.96 | 64.28 | 68.49 | 13 |
| Flat | 3242 | 52.77 | 60.23 | 63.28 | 12 | 3431 | 55.84 | 63.88 | 67.45 | 15 |
| Linear | 3450 | 56.15 | 64.57 | 68.49 | 15 | 3489 | 56.79 | 65.01 | 69.27 | 13 |
| Self | 3455 | 56.23 | 64.30 | 67.97 | 15 | 3432 | 55.86 | 63.90 | 67.97 | 13 |
| Extra | 3371 | 54.87 | 62.52 | 65.89 | 13 | 3764 | 61.26 | 68.54 | 71.09 | 15 |

Full Self Direct hits by generation were 2951, 3317, 3382, 3382,
3382, 3382, 3455. Rebuild had 3375, 3458, 3430, 3430, 3430, 3430,
3432. Direct gained 57 previously missed tasks and lost 23 vs
G0. Rebuild gained 16 and lost 12. Rotating calibration by one
market lowered final Self to 2080 Direct and 2084 Rebuild. The
rule depends strongly on the right local experience. Qwen wrote
23 distinct strings in 36 draws. Linear omitted those terms and
lost only five starts Direct, winning by 57 in Rebuild. No evidence
here that the model-written terms were needed.

Small Self Direct had 2951, 2951, 3398, 3398, 3398, 3429, 3428.
Rebuild had 3375, 3375, 3437, 3437, 3437, 3497, 3438. Both had
two increasing steps. Final gains over Static were 27 and 43
starts respectively. D* was 13 in both, vs Static's 15 and 13.
No setting reached the 123 additional starts required even for
the two-point pass@1 comparison with Static. There were no invalid
acceptances. This says nothing about promotion precision. Full
chose three Self edits. Small rejected the initial +10/64 change
on a tie and promoted a final edit that lost 59 Rebuild starts.

## Which training signal survived?

Full Self collected 193 verified practice assignments vs Static
172. It gained 50 and lost 29. Against First it gained six and
lost eight. Full and Small crossed the 24/480 motion forecast
vs Static with 79 and 64 changes. On the 128 replacement lessons
vs First they changed one and nine success flags. Both changed
the fitted operator. Only Small met both motion targets.

An independent GPT-6.3 Astra review of the locked code, blind
to results, flagged that motion measures which problems get
solved. It does not count changes to which assignment is taught.
[Retrospective intervention](market_swap.py) · [results](market-swap-7401.json).
For each comparison, start with the control's replacement archive.
Make three possible edits. Add examples unique to Self. Remove
examples unique to the control. Switch the shared successes to
Self's actual witnesses. Fit all eight combinations with the same
fresh code, ridge and calibration as Rebuild. Both endpoint hashes
must reproduce before evaluating any new fits. Reuse a score only
for identical procedure hashes and keys. Attribute total successful
starts by averaging each edit's marginal effect over all six orders.
In every order the changes telescope to Self minus control.

| Control → Self | Jointly solved | Added | Removed | Credit add | Credit remove | Credit swap | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Static | 36 | 5 | 3 | 8 | 2 | 0 | 10 |
| Full First | 40 | 1 | 0 | −6 | 0 | 0 | −6 |
| Small Static | 38 | 2 | 3 | 2 | 41 | 0 | 43 |
| Small First | 36 | 4 | 5 | −31.5 | 39.5 | 0 | 8 |

All four comparisons have the **same multiset of worker qualification
rows on every joint success**, checked by [regeneration](market_recount.py).
Changing worker indices among duplicates leaves F identical and
also Z since the subtracted job term has identical rows there.
Averaging a witness is invariant to row order in exact arithmetic.
Thus the shared-case Gram, context and target cannot transmit a
difference. In this run all 384 task counts matched across all
16 swaps, and also in four fits restricted to the shared problems.
The entire measured teaching effect in these comparisons came
through the success mask. The attribution can mix count, identity
and the change in total ridge penalty. Across all 24 replacement
teachers, 70 problems got solutions, 14 got more than one index
set and six got different qualification multisets. No universal
uniqueness claim follows.

Using all 128 known constructions instead got 3516 starts
(57.23%, D* 15). This privileged reference is not an upper bound
on selective teaching. It still trailed Extra by 248 starts.
Future tests should change how calibration evidence is collected
or used, with direct controls for extra deployment search.

## Work and provenance

The run took 45.82 s including 17.20 s through freeze. Frozen
record digest `d6a6798eb3fe22907cdd33fcd5cc84732f1962ced7ad25ac56fd43d68abb94c3`.
The follow-up made 19 new public interventions in 9.23 s.
[Tests](../../../tests/test_rsi_phase3_market_swap.py) recount all
pass metrics and intervention effects. Shared calls save elapsed
time. Each Direct procedure is charged 11,520 input and 144
output tokens. Each replacement adds 1,920 and 24. Extra gets
9,984 more selections **in cap** than the whole revision budget
in exchange for skipping revisions. There is no token-to-search
conversion.

The review also caught missing initial calibration work counters.
The [recount](market-work-7401.json) reconstructs only those small
searches, matching saved calibration counts wherever available.
These are reconstructed logical costs. Including practice,
both sides of promotion, calibration and final tests, Full Self
Direct used 390,710 selections, 43,202,819 rows scanned to compute
degrees and 147,558 forks. Static used 392,691, 43,529,689 and
148,069. Full Self Rebuild used 403,389, 43,871,427 and 152,313
vs Static 403,945, 43,934,242 and 152,782. Extra Rebuild used
347,987, 46,609,338 and 123,375. Caps match between learning arms.
Real costs, the size of active catalogues and processing per fork
vary. Use these observations only for public development.
