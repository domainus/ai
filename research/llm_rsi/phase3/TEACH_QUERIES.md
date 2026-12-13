# 16B · let the binary test designer choose how to teach its successor

Public Tier 1, seed 7202. Continue [16A](SCHEDULING.md) scheduling.
Uniform profiles. Keep the deadline, generator, solver, rungs, 29
calibration tests and 16 restarts. Replace the algorithm for designing
the two-job tests. The same program now chooses which experiments
to use for revising itself and teaching a new test designer.

## What would be new

A fixed program can already adapt to earlier test replies. In a
post-hoc check on the 64 retired profiles, choosing the cut closest
to half the remaining permutations gave 84.375% mean posterior
identification vs 71.224% from Bisect29. Other tie orders reached
85.156%. Optimizing just the final six tests of the first median
rule over all threshold trees, instead of greedy halving with a
different tie order in those last six, gave 87.803% vs 87.508%
conditional on the prefixes. Those observations motivated early
access and a stronger control. They are not forecasts.

To count as self-improvement, the acting program must change which
information it buys about new programs, improve the recipient's ability
to teach, and improve deployment **when neither teacher remains**.
A better isolated calibration policy does not establish this. No
changes to model weights, runtime harness, checker or language.

## One scoring program in three roles

A row of a histogram gives nonnegative masses for ordered outcomes
of a measurement. For each nonconstant cut after an occupied bin,
[the scorer](inquiry_rule.py) computes eleven features fixed to
millionths. They include split balance, excess above the remaining
binary capacity, number of occupied bins, concentration, flatness,
closeness to a power of two and which side is smaller by count.
Choose the largest dot product, tie by row then cut. Start at 24
on balance and zero elsewhere. Each Qwen3-4B draft adds three
signed digit terms. Clip balance to 12–36 and other terms to ±9.

1. **On a deployment**, rows are kernels and outcomes are possible
   durations. Use exact counts of remaining permutations. For used
   ranks S, [the kernel](histograms.cpp) counts prefix assignments
   and suffix completions by adding one allowed unused rank. The
   product across the transition assigning rank j to row |S| counts
   exactly the completions using that transition. Sum over S to get
   its marginal. Pad resolved cases with guaranteed comparisons.
   The program can ask only a type and cutoff. It receives one bit.
2. **Teaching**, a committee consists of the blank recipient and
   six model patches. Each votes on the best first calibration test
   in each public exercise. Order distinct first tests by kernel,
   then delay. Now a histogram row is one exercise and its mass at
   each bin is the weight of programs with that vote. The acting
   program chooses an exercise and a cut in this histogram. The
   lab reports which side's programs do better on average, or a
   tie. A losing voter gets one error. Halve its voting mass and
   normalize total mass back to seven. Retire the exercise. Use
   six questions, padding with an uninformative comparison when
   no disagreement remains. Promote the committee member with
   fewest errors, incumbent first. These votes are a heuristic.
   They need not encode a single consistent true program.
3. **Changing itself**, do the same to the *current* recipient
   rather than a blank one. Self uses that same current program
   to select the six questions about its own replacements. Commit
   the winner as both the next test designer and next teacher.
   A fixed acting teacher still sees the same history of replies
   within a lesson. Only the rule used to respond differs.

## The public assay

Each lesson offers 32 exercises. An exercise is a uniform catalog
of 96 distinct nine-kernel profiles. Generate an interval state
by separating two distinct completions with a random threshold,
taking a random side unless it retains fewer than 96 profiles.
Then take the other side. While more than 288 remain this is always
possible and removes at least one. Sample 96 without replacement.
No evaluation profile or solver outcome enters the exercise.

A first version paired every candidate's first test with a common
greedy continuation on variable sized practice cases. With six
synthetic patches only 1 of 60 comparisons gave a preference. The
final design uses fixed size and measures each program's **own**
seven successive tests on every row. In a separate development
check with those patches 54 of 60 gave a preference. Both the
catalogs and continuation changed.

Let L(p,j) be the number still possible under the program after j
answers from profile p. The payoff for p equals
673/L(p,7) + ∑ from j=1 to 7 of 1/L(p,j). The first term rewards
terminal identification. The second gives small credit for earlier
progress. For a uniform posterior the chance of guessing correctly
is 1/L. Its sum across a full catalog equals the number of leaves.
[Compute](committee.py) with integer multiples of lcm(1,…,96).
Full grades all 96. Four grades four paired profiles drawn without
replacement. Both use the same completed trees and only return
the direction of the difference of group means. No individual
assay scores are passed back. Ties are explicit abstentions.

## Controls and transfer

[Training](teach_queries.py) uses six rounds. The same bank of
six new patches at each round is offered to all arms. Qwen uses
a constant task description, with no learning-history input.

* Static always asks as the starting median rule. First uses
  the first accepted state from round one as actor throughout
  later revisions. Self and First must agree through round two.
* Donor uses a series of acting teachers trained on independent
  exercises with the same proposals. Replay on the recipient's
  own evolving programs and replies. This is a privileged control
  with one additional six-lesson trajectory per regime.
* Flat always proposes from the starting point with median as
  teacher. Keep the winner with the largest error reduction
  relative to that starting point across isolated rounds.
* Median and Bisect get the full deployment budget with no prior
  training. All arms use the same histograms when applicable,
  decoder, list budgets, independent graph keys and restarts.

At each snapshot discard the practice record. In twelve new schools,
the program trains a new teacher from the initial median and six
fresh Qwen edits. Call the resulting teacher Single. Discard its
creator. Single teaches a blank solver using another new lesson
and another six proposals. Discard Single. This solver is Double.
The two lessons in a school are the same across snapshots and arms.
Also deploy Self6 and Static6 directly for diagnosis.

Per full trajectory excluding donor, six practice and 24 transfer
lessons each receive six proposals of 320 input and ten output
tokens. This is 57,600 padded input tokens and 1,800 output tokens.
Transfer lessons refer here to **one snapshot**. Every snapshot
reuses the same transfer bank, with **fresh decisions**. Charge
all uses. Every lesson buys six assays of 7 × 96 × 7 logical
comparisons each. Cache identical pure calls only. Group equal
transcripts and score identical schedules once per key. Record
actual wall time. Equal logical budgets permit different CPU costs.

[Freeze](query_trial.py) both histories and both transfers before
any deployment. Use twelve fresh platforms per school. Generate
their 12-kernel profiles and graph schedules on separate random
streams. Collect all calibrations per platform before scoring.
Raw pass counts valid schedules. **Issued** pass counts schedules
certified for *all* remaining profiles. Each constraint on a fixed
schedule bounds one duration above. Therefore checking all coordinate
maxima is necessary and sufficient, even if those maxima do not
form a permutation. For b ≥ 5 issuance requires a singleton
posterior. Record both nominal success (the guessed duration fits)
and issued success minus actual validity. Veto any false issuance.

## Falsification

Predict in **both** Full and Four that Self6 changes at least one
Double solver vs First6, gains at least two issued pass@1 points
against both Static6 and Donor6, and raises the number of fully
identified platforms vs the hand-written median. Refute each
separately. Also inspect whether its own history changes which
questions it buys relative to Static starting at identical states.
To advance, in each regime and **both resets** require at least
three improving steps, ≥2 points over each of Static, First, Donor,
Flat, Median and Bisect on issued pass@1 and pass@4, higher issued
D*, retained initial pass@16 and no false certification. Require
a change in both questions and the deployed solver. No private
evaluation. Positive public results still require replication.
