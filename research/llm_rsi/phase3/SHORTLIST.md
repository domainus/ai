# Can the system improve the training rule for a new solver?

11B · public 6702 · one pass. [11A](PORTFOLIO_RESULT.md) made a
useful fixed selector and ruled out a two-point gain over it by
switching among 15 rules on that panel. All arms now get P-vertex
and the [same inherited response](ATTEMPT_RESULT.md). The editable
object is a program that trains a second ranking function from
new observations. A learned program cannot name a tactic, a pair,
an exercise, a fitted score or a graph.

## Candidate lists and training instructions

Use exactly the [same build](PORTFOLIO.md) with 24 paired tactics
and 12 exercises. Log ten [structural features](teaching.py) at
each of 288 observed probes. The eight active tactics each
nominate their eight highest ranked pairs at every state. Use
fewer if necessary. Use the original scores, including all
within-proof updates and tie coins. All nominations precede any
branch outcomes. Process slots in order, selecting the highest
reranked pair not yet used this round, allowing a repeat only when
the slot is exhausted. Break ties by nomination order. This is G0
when the reranker adds zero. Old suppresses the uniqueness rule
as well and reproduces the 11A algorithm.

Each instruction has five characters. The sign and digit encode a
weight w of magnitude 2^(digit−1). The third chooses F, P, C, S,
N or B from the [observed probe outcomes](PROBE.md). The last two
choose features. Matching on their values capped at seven gives
a cell with m observations, r of which had that outcome. For the
event frequency p over the build, add to each nominee's score in
units of 1/128

    round_even(128 w [(r + 4p)/(m + 4) − p]).

Thus unseen cells contribute zero. All counts include duplicate
probes and all 24 offers. The four pseudo-observations and cell
definitions are design choices. No independence or calibration is
assumed. Six instruction slots, padded with zero. Only now evaluate
the chosen eight probes, 16 child normalizations. Each proof can
use six rounds. This tighter limit leaves room on the upper rungs
after 11A, where P-vertex already covered 124 of 126 tasks at 16
attempts. The six-round cutoff on that retired public data gave
65.97% at one attempt and 76.38% at four. This is a new protocol.

## Who produces the next training program?

Six generations. Qwen supplies six complete recipes per generation
before any review. Each has one instruction per event. Move the
corresponding event to the front of each row in F,P,C,S,N,B order.
The model also supplies two batches of six tactics per build.
At each generation every arm sees the same **new** practice build
and the same donor recipes. No practice class is reused for another
review. Changed policies can reach different later states.

* Live appends a proposed first instruction to the current recipe,
  fits a new student, tests it and keeps the strict winner among the
  incumbent and six edits. Only that program becomes the next parent.
* Bank tests the same six instructions in isolation against G0, then
  appends each winning instruction to an untested list. No decision
  depends on any prior winner.
* Flat proposes six standalone programs as [in 10B](PROBE.md).
  Keep the winner compared with the incumbent on the current course.
  It can accumulate good results without composing edits.
* Full scores each student on two blocks of six separate practice
  graphs of 4,4,5,5,6,7 components. Scout can use just the first
  block. Both pay for both blocks. One start per graph, score 12
  minus length for a proof and zero for timeout. Keep the incumbent
  on ties, then prefer earlier offers.

The training program is revised by the system. The Qwen donor
distribution and the tournament protocol stay fixed. No mechanism
can edit the checker or increase a proof budget.

## Erase, build, compare

Freeze all histories **before** the six transfer builds. Each
starts with fresh Qwen tactics and fresh exercises. The student
never sees its predecessor or a prior graph. Fit from scratch.
Before any shifted graphs, commit in memory to all fitted tables,
nomination menus (via the build records), histories and controls.

Include a fixed Hand teacher (+4PCP, reward evidence of productivity
given common neighbors and three-edge paths), Old, G0, and Pool,
which buys a seventh G0 round. Also fit the final teacher on the
archive of all six **old** exercise sets instead of new observations.
Rotate shifts the event records by 12 slots within each fresh
exercise, preserving rates but changing feature association. Keep
the P-vertex base solver trained on correct new labels throughout.
These interventions isolate reranker fitting. Supplied labels need
not be independent and the rotation is not a significance test.

Each build gets five shifted worlds × seven rungs × 16 starts.
Compute [pass@1,4,16 and D*](DESIGN.md) on the 210 graphs. Abort
on any checker disagreement. Report the difference between internal
and valid completions. Charge each learning system 144 tactic draws
and 36 recipe draws (65,016 model forward positions, no intercall
cache). Six public reviews cost 3,240 rounds including the practice
builds. All systems pay 216 reset rounds and 3,360 proof attempts.
Learning costs 23,616 total rounds and Pool gets 23,736. Identical
jobs may share evaluation within one batch. All allowances are
logical, excluding additional evaluation of diagnostic snapshots.
They do not equate model cost with proof cost or wall time.

Predict G0 beats Old at pass@1 by two points and Full G6 changes
at least one post-first decision from Bank. Predict Full G6 gains
less than two points at pass@1 over Archive. To advance require
both views to increase pass@1 on three transitions, retain initial
pass@16, change at least one later Bank decision, and beat Old,
G0, Hand, Pool, Bank and Flat by two points at pass@1 and pass@4
and strictly on D*. Also require strict gains on both pass rates
over Archive, Rotate and G1. Any miss keeps confirmation closed.

Run `python -m research.llm_rsi.phase3.shortlist_trial --seed 6702`
in the offline model environment. Add `--check` for recount only.
