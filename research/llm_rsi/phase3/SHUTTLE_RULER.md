# 54J · Can a grading rule improve the way it teaches?

Public Strong screen. One source run, eight independent resets.
This follows the [self-grading calculation](SHUTTLE_ANCHOR.md).
The inner learner here is approximate, so its response field need
not have that potential. We can measure its effects directly.

## Two uses of the same rule

A rule x scores a search by taking its inner product with

    v = (win, −2 proof, 2 (1−work/cap), −6 forks/cap,
         −20 empty/cap, −30 skipped/cap, −10 cycles/cap).

Proof means the chosen branch was refuted. A timeout carries
neither win nor proof. Start at e=(1,0,…,0). Only the seven numbers
can be passed from one generation to the next. The proposal noise,
step schedule, ridge, feature map and cap are fixed.

1. **Teach a solver.** On each practice board take a known solution
   from the reverse generator. Present its swaps in the random
   rank order chosen by [Skip](SHUTTLE_COVER.md). At each contest
   fork the prefix into the supplied move and a uniformly chosen
   rival. Run Skip with flat logits on both using the same fresh
   tape, including the initial commitment in a hard cap of twice
   the remaining swaps. The continuation receives no future moves.
   Check every success by literal replay, preserving both prefix and
   tested move. A proof against the supplied choice aborts the run.
   Fit a linear solver to predict x·(v_left−v_right) from the
   corresponding difference of event features. No intercept.
2. **Teach the grader.** Draw eight independent standard Gaussian
   vectors Z and try all 16 rules x±.34Z on the same paired book.
   Compare their new solvers on fresh ordinary boards. Average the
   resulting vectors v by solver. For each pair denote their
   difference by d. Set J=mean(d Zᵀ)/.68. Live grades those results
   by x again. Hold the grade fixed within that step. Let u be
   Jᵀx projected off x. At visit g install

       x ← unit(x + (.45/√g) unit(u))

   or stay if ‖u‖<1e−12. No validation filter, running solver,
   archive, optimizer memory or later schedule selection. This
   isolates changing the comparison applied to its own trials.
   On guaranteed-solvable outer boards the proof coordinate is
   always zero. It can still affect how the inner solver is taught.

We use centered Qwen3-4B-Instruct-2507 4-bit features from
[54E](SHUTTLE_LEARN.md). Keep the first 48 whitened principal
coordinates on the fixed 729-prompt dictionary. Each logical Qwen
arm pays 104,976 positions once, with identical immutable physical
reuse. No new language calls, sampling or changes to the backbone.
Combine both sides of a swap using the mean and absolute difference
of their local vectors and raw one-hop path summaries. These include
numeric fields and messages from the fixed algorithm. Divide pair
differences by their per-coordinate SD floored at .01. Minimize mean
squared error plus .03 times squared weight norm. The normal equations
are linear in x. Solve all columns together and count all proposals
and rollouts. At evaluation, center logits per board and scale to SD
5 with a 1e−10 denominator floor, then add standard Gumbels.

## Public protocol fixed before 9376

Development 9375 included smaller source runs, practice comparisons,
alternative losses, scale and architecture checks, and a harness
rehearsal. The coefficients and controls reflect this work. A small
development run ended close to the fixed outer grader. I expect
similar performance at reset and a loss against four plain restarts.

* **9376.** Six visits with fresh 40-board 7×7 schools at H=84,
  then fresh 40-board 8×8 exams at H=116 with two trials each.
  Per arm that is 96 candidate solvers and 7,680 outer searches.
  Each has a 2H cap. Same data, proposal noise, tapes and logical
  work across Live, Wins (only e grades outer comparisons), Early
  (lock the outer grader at G2), Anchor (grade by unit(x+e)), Flat
  (sample around e throughout and accumulate the projected win
  updates). Share physically identical candidates. At visits 3,5,6
  apply alternative graders to the identical Live measurements.
  Compare the successor to staying put, to e and to x from G(g−2)
  as grader. No proposal or state changes before that intervention.
* **9377.** Eight independent 8×8 schools, each with 48 boards at
  H=108. All rules in a school teach from exactly the same branches.
  Reset even the G0 and G1 pupils. No donor data except in Direct.
  Controls include favoring the witness on every pair (Left),
  Proof alone, spare budget alone (Fast), unit(1,.5,.25,0,0,0,0)
  (Blend), the rounded development grade (Tuned), G0 without Qwen
  (Numeric), a G0 pupil on pooled source and reset lessons (Direct),
  and 54E message networks fitted to the supplied witnesses
  (Deep with Qwen and Raw without, 144 AdamW batches of eight at
  .003). Direct can keep all source practice data. The networks
  need no paired continuations. Account for those differences.
* **9378.** Freeze every pupil before creating its new 9×9 tests.
  Per reset, six boards at each H=136,140,…,164. Use 16 tapes each
  at 2H. Also test SD 2 and 10 on G0, G6, Wins, Left, Numeric,
  Deep, Raw, Blend and Tuned. Include flat Skip and Extra, four
  independent flat restarts per attempt from 64 tapes. Extra pays
  4× the search cap. No early stopping across tapes. Report work
  and actual elapsed times separately. Comparisons match logical
  searches within a cap, with no claim of matched seconds.

Use pooled pass@1/4/16 from uniform subsets and D* (highest H
at 50%). Report paired errors across eight school/exam blocks.
These errors condition on one trained source. Compare the grader's
preferred sign with verified wins on outer pairs. Report disagreements,
replay failures and proxy gains separately. The utility is not a
predicted probability.

Require **all** of these to advance. G6 must set the best @1, with
at least three new records by ≥.5 points, one at 5 or 6. Each of
the three intervention points must beat staying and both swaps by
≥.5 points @1. G6 at SD 5 must clear the best single-cap control
(including G1, fixed controls and their listed scale variants)
by 2 points @1 and 1 point @4, hold @16 and exceed their @1 D*.
It must match or beat Extra at all three rates and allow no false
accepts. The source variants, diagnostic swaps and retries have
distinct roles. This is a public filter, with no confirmatory inference.
A miss ends this design before any Blind or sealed run.

[Experiment](shuttle_ruler_trial.py) · [grading rule](shuttle_ruler.py) ·
[branch collector](shuttle_forks.py) · [native search](shuttle_forks.cpp) ·
[tests](../../../tests/test_rsi_phase3_shuttle_ruler.py).
