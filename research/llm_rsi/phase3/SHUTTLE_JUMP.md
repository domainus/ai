# 54D · What should a routing solver change after a failure?

A solution is a list of adjacent swaps that sends every token to its
target in exactly half the total Manhattan distance, H. The checker
replays the list. This public experiment tests fixed procedures for
ordering swaps and explaining failures. There is no learning in 54D.

## Check both paths

Keep the [required steps](SHUTTLE_CLAUSE.md) of each token. For a
prospective swap e let C(e) contain its two inputs and every fact
that might persist across e according to the forward and backward
pair tables. Close under the following rule for all other events v.

    v has outputs c and d in C(e)  =>  add both inputs of v to C(e).

For any solution through e, every placement before e belongs to the
closure. Immediately before e this follows from the initial marks.
An earlier swap puts **both** outputs in that state or an earlier one.
Induct backwards. Thus a prefix fact outside C(e) rules out e later.
The old rule required only one output for the corresponding token.
All events keep their identity, including the two token names and sites.
For example, on 4×2 with row-major goals and board (2,7,4,5,1,6,3,0),
swapping sites 2 and 6 is legal but fatal. The joint rule excludes it.

## A reusable explanation

**Prefix property.** If a complete solution contains every exchange
in a legal prefix, it can perform that prefix first. The first exchange
fixes its participants at their current sites. Neither can have moved
earlier and returned, since each step reduces its remaining distance.
So the exchange commutes past everything preceding it. Repeat. The same
argument works for any sublist closed under earlier exchanges on
either participating site. Such a sublist is legal by construction.

At a search node use a closed group of active sites from the
[cut solver](SHUTTLE_TABLE.md). To justify its ballot of swaps, mark the
placements on the group and its nominal targets, including stationary
sites. These suffice to reconstruct closure and all reciprocal options.
For each option that fails the pair test, the two outputs conflict
statically or we mark one current placement that blocks them. For an
option that destroys the last possibility of a required step, choose
one such unfulfilled step. Every alternative fails on the new outputs
or was already excluded by an earlier exchange. Mark a witness
exchange for each exclusion that needs one. That step stays unfulfilled
when we delete other exchanges.

Take the last exchange on each marked site and close all marked
exchanges backwards under predecessors on the two sites. Removing
unmarked exchanges preserves the marked placements and exclusions.
Any solution containing the retained exchanges can bring them to the
front. Its first swap touching the closed group can commute forward
and must be in the original ballot. We only need this group to be
closed, regardless of which cut the search would now pick.

An empty ballot therefore certifies an impossible **combination**.
If every child has a conflict, take the ballot justification and the
union of the child conflicts with each respective child choice removed.
Any completion containing this union would have to realize one of
those choices, contradicting the corresponding child conflict.
When a child conflict already omits its choice it applies immediately
to the parent. Jump past that fork. Timeouts supply no such conclusion.
A marked exchange alone may be entirely correct.

Development check on every nonterminal solvable 4×2 and 3×3 board,
eight walks (keys 0 through 7, cap 100,000) each. All 875,720 walks
solved. For the first empty ballot on each of 767 walks, replaying
only the marked exchanges (2,310 of 2,422 in total) left a position
absent from the exact reverse census. No open fork was skipped here.
The regression tests also check every permutation of 3×2.

## Route priorities and retries

Relax scheduling. Each token chooses a path in its rectangle and two
tokens must agree on whether they use their shared exchange. To send
an event a message, weight each edge of this token's paths by the odds
from its partner. The mass through the edge **excluding** that edge's
own weight is the product of the prefix and suffix sums. The mass
avoiding it is the sum through all other edges at this token's step,
including their weights. Send the log ratio clipped to ±10. Start at
zero, update all messages with damping 0.4 for four rounds and add the
two messages per exchange. These approximate scores only set the order
of a ballot using fresh Gumbel noise. They have no power to prune.

After a dead end, count all exchanges in its path, those needed by
the proof, or only direct reasons before predecessor closure. In the
last case include the last change to each marked site and explicit
step witnesses. Accumulate over leaves in the first search. Subtract
twice each count divided by the board-attempt maximum (floor one)
from the retry score. The resolved-choice variant instead subtracts
two for any exchange removed while backing out of a conflict that
included it. These four rules all start from the same backjumping run.
The two temperature checks use chronological backtracking.

## One public screen

The 54C review pointed out that two independent 2H walks with Rank
on its existing masks would have scored 49.88% @1 vs 44.63% for one
4H walk. This is an estimated retry allocation on 9364. Here we test
pairs directly on new boards. Development used key 9360. Run
`python -m research.llm_rsi.phase3.shuttle_jump_trial` for key 9365.
We use 48 boards per 9×9 rung H = 120, 124, …, 148, and 16 trials per
board. A trial pays for **two** searches capped at 2H node visits
each, always executing both. Count a hit if either solves. The @4
and @16 columns use groups of four and sixteen such trials. D* is the
highest H at or above 50% for each column. Seconds include preparation
and search, charging shared tables to each arm. Replay and task
generation are separate. Caps match, actual node counts and work vary.

| Rule | @1 | @4 | @16 | D* | Seconds |
|---|---:|---:|---:|:---:|---:|
| Rank, separate paths | 29.15 | 49.89 | 69.27 | 124/132/136 | 12.00 |
| Joint | 33.30 | 55.09 | 74.22 | 128/132/140 | 11.84 |
| Joint + messages | 39.55 | 61.29 | 78.39 | 132/132/144 | 11.92 |
| Add backjumping | 39.93 | 61.66 | 78.91 | 132/132/144 | 12.87 |
| Double message scores | 40.87 | 59.02 | 71.09 | 132/132/140 | 11.51 |
| Half scores on retry | 38.31 | 60.79 | 79.17 | 128/132/140 | 11.33 |
| Penalize whole path | 38.92 | 60.59 | 77.34 | 128/132/140 | 12.70 |
| Penalize proof | 39.99 | 62.11 | 80.21 | 132/136/140 | 12.40 |
| Penalize direct blockers | 41.23 | 62.88 | 78.91 | 132/136/144 | 12.91 |
| Penalize resolved choices | 39.66 | 62.09 | 80.99 | 132/136/144 | 13.23 |

Joint contributes 4.15 ± 0.45 points and route messages 6.25 ± 1.00
on @1. Backjumping skipped 12,322 open forks and added 0.37 ± 0.09
at extra cost. Direct blockers add 1.30 ± 0.33 over backjumping.
Their 0.36 ± 0.79 over doubled logits is unresolved, and the leading
@16 arm differs. All uncertainties are one paired SE stratified by H
on this single public draw. All 34,023 winning walks replayed with
zero false accepts. The [record](shuttle-jump-9365.json) includes
the 16-bit hit masks for both walks separately and together.

The strongest gains came from fixed search. A learned repair rule has
to beat the cheap heuristics, a learned static prior and temperature
controls before attributing anything to the content of a failure.
