# 23B · New tests improved the next edit. A single fixed fit did better.

Public development, one Qwen3-4B trajectory, 7902. **Both modes
failed** the [screen](RECODE.md). No sealed data. Strong and Blind
installed the same sequence of programs. They share all draws,
so this is one observed path. The table reports Blind controls.

| Teacher | Tests issued / 27,648 | Exact new programs / 576 | Checked starts / 9,216 | @1 | @4 | @16 | D* at @1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 6,528 | 93 | 3,783 | 41.05% | 43.07% | 44.10% | 20 |
| G1 | 9,697 | 193 | 3,955 | 42.91% | 44.97% | 45.66% | 20 |
| G2 | 12,867 | 313 | 4,439 | 48.17% | 51.03% | 52.26% | 24 |
| G3 | 16,050 | 403 | 5,142 | 55.79% | 59.08% | 60.07% | 24 |
| G4 | 19,152 | 462 | 5,978 | 64.87% | 68.69% | 69.97% | 28 |
| G5 | 19,153 | 462 | 5,978 | 64.87% | 68.69% | 69.97% | 28 |
| G6 | 19,154 | 462 | 5,978 | 64.87% | 68.69% | 69.97% | 28 |
| Static | 9,748 | 190 | 3,938 | 42.73% | 44.84% | 45.49% | 20 |
| First | 16,052 | 396 | 5,223 | 56.67% | 59.94% | 61.11% | 24 |
| Fixed, jury choice | 19,340 | 479 | 6,070 | 65.86% | 69.09% | 69.97% | 28 |
| Joint | 25,582 | 536 | 6,492 | 70.44% | 73.84% | 75.00% | 28 |

[Teacher programs and calls](recode-library-7902.json) →
[new programs and interventions](recode-children-7902.json) →
[all 96 × 6 assignment counts per arm](recode-hits-7902.json).
G6 solved 156 tasks G0 missed at 16 starts and lost 7. Rotating
the new libraries between schools gave 3,798 starts, exactly as
many as ignoring them. Double local search gave 3,800. True child
code gave 6,632 and D* 32. The deterministic checker re-evaluates
every success. Its acceptance gap is zero by construction. At the
imperfect test stage G6 issued 975 wrong labels in 19,154 attempts
that got an answer, up from 351 in 6,528. Most of the benefit
comes from answering more often at similar conditional precision.

## Where the gain came from

Replay a single decision with **the same incumbent and the same
six menus**. The mean agreement of the installed programs with
the six original truth tables over all 256 inputs changes as
follows. Missing programs receive half credit.

| Blind input replaced with G0 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|
| Both | .5833 | .6667 | .7500 | .8333 | .8333 |
| Training labels | .6042 | .6667 | .7708 | .8333 | .8333 |
| Jury labels | .6667 | .7500 | .8333 | .8333 | .8333 |
| Neither | .6667 | .7500 | .8333 | .8333 | .8333 |

Thus new tests caused better next edits on three recorded states.
At G5 and G6 the Blind jury accepted programs scoring .1566 and
.0909 in signed agreement. Both have true signed agreement zero.
The two remaining slots needed product of five signs. The correct
gate form was absent from all 36 offers there. The prompt even
explained its diagnostic. At G5 the fifth-order correlations peaked
at 48 of 48 and 37 of 45, with all lower peaks at most 21.

## Post hoc attempts to remove the need for recursion

* [Replay](recode_repair.py) just G5–6 from the saved G4 state.
  When the fifth-order peak strictly exceeds all lower peaks, insert
  the missing product form in the third position. Both modes recover
  all six rules. Even swapping the producer back to G0 for these
  two steps works. This human repair used the observed failure.
  [Program hashes](recode-repair-7902.json) match Joint for all
  96 new libraries. Its first two full fits alone teach 513 exact
  programs and yield 6,433 starts at the same 108 nominal sketches.
* A still simpler [counterexample](../../../tests/test_rsi_phase3_recoding.py)
  removes **every** feedback step. Keep the records public and pool
  all G0 tests from fit and jury into a single exhaustive fit. Even
  the noisy jury split alone gives 37, 37, 27, 40, 27 and 26 tests.
  Each version gives the identical six strings as Joint at G6.
  Therefore the deterministic downstream result is identical. No
  jury remains for selecting candidates in this control. It uses no
  clean labels. A validation split can be an artificial handicap.
* The full compiler has 17,416 distinct truth tables per slot.
  Six full passes can score 626,976 distinct-per-slot-per-pass
  candidates, less than the 725,760 ordered bindings scored by Self.
  Qwen made 36 logical proposals per arm, 11,520 padded input and
  108 sampled output tokens, 20 distinct calls across arms. Count
  all proposals even where reusing a call. This is a real defeat by
  an inexpensive alternative. The budget is an upper bound, with
  different CPU kernels and unequal elapsed time.

## Independent challenge

The Gemini 4 Neon reviewer at `e131795` found that 34 of 36
Self and Static menus were identical in order, 35 as sets. I
rechecked both counts. The compiler dropped candidates tied on
the training set before the jury saw them. Fixed jury choice
can compare one fit per form. These are different selection
procedures. Also, Double pays for local work with zero advice.
The pass/fail function checks the quantitative comparisons.
Invalid terminal certificates abort in [crew](crew.py), outside
that function. It has no veto for a bad *internal* promotion.
Interpreting that as an invalid acceptance gives two further
failures. All 576 new program strings were unchanged from G4 to G6.

I ran the reviewer's [direct attack](recode_bypass.py) on public
records. Score all forms on each service's calibration messages
over 16 fields. Each winner with at most one error adds a vote
for its program. Retain the top six, with catalog ties. On the
original fit checks alone this recovered the full unordered set,
so one can omit even the masked training words. Running it
separately in each new school **without a teacher or replacement
training** found 533 of 576 programs and scored 6,481/9,216,
74.14% at @4, 75.87% at @16 and D* 32. That costs 13,375,488
32-check comparisons per school. These vector comparisons cost
more scalar checks than the parent's 28.3 million. Separately, G0
with triple replacement data on a fresh draw got 450 exact and
5,728 starts. Neither is a matched primary comparison.
[Cases and outcomes](recode-bypass-7902.json).

## Reproduction and scope

Training took 49.53 s across arms on the Mac and the child stage
7.80 s. At commit `e131795` both were saved. The public grade
stopped because the old generator guard rejected the planned
multiplier 36. Raised only that cap from 32 to 36 and tested
unchanged matrices and planted rows at the five earlier rungs
on a check case. The first resume computed scores but failed to
save them due to a local variable in the extracted routine. After
fixing the reference and testing a saved fixture, the final grade
took 51.31 s. No new programs, sampling decisions, rungs or
thresholds. The saved time excludes failed attempts.

For a replay with those two input files and no grade output,
call `recode_transfer.finish_7902()` in this package. The function
requires the exact saved child hash. The original training source
hashes refer to `e131795`. The grade binds the two revised files.
The focused tests check the program shortcut and reconstruct the
metrics from counts. The 96 schools are conditional on a single
source language. The test generator improved within that language.
These data cannot establish that the rule for building a new test
generator improved across languages. That requires erasing the
language too and retaining only a learned procedure.
