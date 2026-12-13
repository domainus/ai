# 32C · Can a pooling program improve how it writes its next line?

Public Tier 1. [Model editor](symmetry_fit.py), [interpreter](symmetry.py),
[transfer](symmetry_reset.py). The [32B graph shortcut](BELIEF_RESULT.md)
now runs in every arm. All source weights and all solvers are erased
between populations. Only short instructions for modifying the optimizer
transfer. The language exactly expresses a shared structure chosen by the
simulator. This is a deliberately favorable identification problem.

## The same program applies to two different tasks

A source has a ten-bit label i. For nonzero mask d, sign b and strength
t (1 or 1/2) an instruction replaces every entry of an array z by

    (1 − t/2) z[i] + (t/2) b z[i xor d].

Install at most six linearly independent masks. A hard instruction
(t = 1) is the orthogonal projection onto z[i xor d] = b z[i].
Indeed the signed permutation is symmetric and squares to identity,
so averaging it with identity is symmetric and idempotent. All these
operators commute. For two arrays a and b let

    V[d] = sum_i a[i] b[i xor d].

Applying the program to V equals replacing a with its filtered version
before taking the cross-correlation. For a single translation this is
the substitution j = i xor shift. Linearity and composition give the
identity for a whole program, soft instructions included. With hard
instructions we can filter both arrays, since a second application
changes nothing. This supplies a direct intervention on the editor.

Sample six independent hard instructions by uniform rejection of
dependent masks, with fair independent signs. Apply them to fresh
independent Gaussian noise per population. Center, normalize and give
the ratings mean .65 and RMS 1. No rating, population or solver repeats
across revisions. Only the signed relations persist. No shared target
order, coefficient vector or unknown correct rating enters any prompt.
The simulator can inspect the known relations after the run.

**Inside a population** use the [bilinear model](CURATOR.md). Start
from all ones. After each gradient step, keep the mean and apply the
program to centered ratings. Restore RMS 1. Multiply .022 in both
regularization terms by the squared norm retained when filtering a
centered first unit vector, divided by its original squared norm.
By translation symmetry this is the retained energy fraction in
expectation for independent centered inputs (ratio of expectations).
Four steps from scratch per tape. With zero successes return all ones.

Collect six 16-site width-24 boards using G0 scores with messages and
gap-first ordering. Learn from legitimate witnesses. Use these ratings
to collect six harder 20-site width-32 boards with the same searches.
The upper-level collector can switch which program trains the ratings.
At transfer refit on both batches together before the client reset.
All collection uses 64 branches, the exact pair checker and six message
sweeps. No assignment label is supplied by a privileged teacher.

**Between populations**, obtain a and b from the unregularized source
gradient at all ones on the first and second tapes, normalized separately.
Zero remains zero. Use V and also the autocorrelation of the unit vector
along a+b. Keep each raw sum over rounds. A writer program filters the
two running means and the two fresh estimates over mask space. Cycle
through those four columns, nominating the largest absolute remaining
score (fallback to cumulative autocorrelation on an empty column).
Exclude the current span and all already nominated cosets. Break ties
by array order. Return twelve different mask proposals.

**Calibration 8821** used known valid prefixes. At six boards per batch,
the rank-two filter put a correctly signed option in the first four in
13/16 populations against 8/16 without filtering the evidence, using
autocorrelation for sign. At twelve boards both usually succeeded.
We chose six for the real pilot. The calibration [raw table](symmetry-headroom-8821.json)
measures feasibility given correct prefixes, with no learned result.

## Before public fit 8822 and transfer 8823

Qwen3-4B-Instruct-2507, MLX 4-bit, supplies four executable alternatives.
Each specifies a different proposed mask, sign and hard or soft pooling.
It sees the four signed columns scaled separately to max magnitude 99.
A fresh independent population per revision supplies six support and
six check boards at the initial difficulty. Use the same fixed message
solver with initial weights on both. Refit on support with each candidate
and the incumbent. Strong ranks the resulting weights by cosine with
the true ratings of this development population. Blind scores mean
cosine between the proposed solver directions and witness directions
on the check tape. An empty check gives all zeros. Both retain the
incumbent on ties and use proposal order otherwise. Jury never trains
the main proposals. Record both scores, pass only the selected program
and raw fit history forward.

* Live uses its current program for both collecting and writing.
  Static keeps both at G0 and First keeps both at Live's first edit.
  Both still write, fit and validate with a changing incumbent. Greedy
  takes the four largest magnitudes of the pooled filtered
  autocorrelation, following its sign with full strength. Its collector
  and writer evolve. It has no LLM cost.
* At revisions three through six replace only that revision's collector
  or only its writer with G0 or G1. Keep Live's incoming state and old
  votes and re-propose with paired token sampling uniforms. These are
  single-step interventions, never continued histories.
* After collecting everything also let a fixed analyst compose all six
  hard instructions directly. Use largest absolute autocorrelation and
  its sign, outside the installed span, either with a static ranking
  or refiltering votes after each choice. Try fit data alone and even
  pooled fit plus all jury data. Do this separately on Static and First
  histories. Report the same fits on Live history as attributions.
* All model arms have six calls, 576 input tokens after padding and
  13 generated per call, four proposals plus an incumbent, the same
  six two-population practice and jury panels and equal branch caps.
  Count shared identical draws as logical calls. No cache sharing
  between different prompts. Record time and actual physical draws.
  Programs vary in length, successful tapes in size, and some controls
  use no model. These are matched opportunities, no FLOP assertion.

Lock all histories before reset on 48 new populations. For each program
build new local weights on two blocks as above. Evaluate a fresh
384-report, 64-dimensional client using the seven 20-site widths and
16 restarts in [32A](CURATOR.md). Include the G0 optimizer under
the same cap, a doubled deployment cap, and direct message inference
plus gap ordering on each client. Also include no population training,
known symmetries, and true ratings. Extra G0 branch capacity exceeds
the 144 offline practice boards. Neither diagnostic oracle is a rival.

Use the same exact-count growth and margin screen as 32A. Require three
joint increases in pooled pass@1 and pass@4, including two later
increases beating all four substitutions at both budgets. The endpoint
must beat every named rival (including Greedy and the Static and First
direct fits) by .02 at both rates, hold pass@16 and exceed their best
D* (largest width averaging at least .5 @1). Both modes must clear
the gate with zero illegal acceptances. No reselection after reset.
A pass would call for replication and independent challenge. Keep the
sealed exam closed.

In a clean copy with model files present and no output JSON run modules
`research.llm_rsi.phase3.symmetry_fit` then `research.llm_rsi.phase3.symmetry_reset`.
Calibration is `research.llm_rsi.phase3.symmetry_head`. Use the same
[offline environment](CYCLE0.md) as prior public model runs.
