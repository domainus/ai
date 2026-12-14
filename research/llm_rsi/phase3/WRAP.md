# 51B · Does a longer-lived compiler teach a better replacement?

Public Tier 1. The decision tests whether giving the current program
control of **how examples are labeled** improves the next program. A
single static rule can improve a solver. The extra claim here needs a
late gain and transfer through the training procedure.

## Contract and exact test

Use the [51A](AND.md) double exchange. Each input controls a permutation
that swaps two disjoint pairs of lanes. On w lanes start with a=(01)(23)
and b=(04)(15). A register machine offers a pair of programmable routing
slots for each additional flag. One option wires a swap g on the left
and a swap h on the right, triggered together if this flag is **absent**.
The machine has an outside-in stack. Write i1 < ... < ik for the absent
flags in installation order. The accumulated permutation is

    P = g_i1 ... g_ik h_ik ... h_i1 .

Return the commutator of a^x with P b^y P^{-1}. This instruction costs
4+8d reads after d extensions. All flags present gives the required
(01)(45) for x=y=1. For every nonempty missing set we require the
identity. A built instruction works on all inputs and can itself replace
a conditional permutation in a larger composition. The offer constraint
applies to the complemented slots. Pushing constants through the program
also gives an equivalent positive-control word in the unrestricted basis.
51A already gives cheaper static instructions in that basis. This study
tests an **online constrained compiler** with irreversible wiring. It
does not estimate the benefit of learning when wires are free.

Let Y consist of (a,b) and both instructions conjugated in chronological
order by the respective g,h over each nonempty missing set. For a possible
extension t=(g,h), write T_t(u,v)=(gug,hvh). The legal test is exactly

    every pair in T_t(Y) commutes. Then set Y := Y union T_t(Y).

Indeed conjugating the commutation test by the inverse of the left
product gives precisely these two instructions. Missing sets split into
those containing the new flag and those omitting it. For two double
exchanges, commutation means disjoint supports, equal supports, or
intersection in a common swapped pair. To see necessity, each must
preserve the other's support, so a nontrivial proper intersection is a
whole orbit of size two on each side. Sufficiency at equal supports follows
from the three double exchanges on four lanes forming a group with identity.
T is injective, its legal image omits the noncommuting root, and Y strictly
grows. The set of possible future edits only shrinks. Counting Y can be a
bad proxy for how many edits have actually been lost.

Draw the two double exchanges independently and uniformly by sampling
four different lanes in order, then canonicalizing. Reject until T sends
the root to a commuting pair. All options pass this necessary first test.
Every later step considers 48 such options. No solver observes future
decks. If none pass it must stop. Otherwise take the legal successor of
highest price, breaking ties by offer order. Zero price takes the first.
For independent offers and current feasible mass p the probability of
one more step is 1−(1−p)^48. Preview uses 32 new draws at a step,
shared across legal children, maximizing the number still admissible
with a small tie preference for smaller log state count. Those tests are
extra planning work. Preview cannot inspect the actual next deck.

## Search and teaching

The 24 prices use the summaries in `wrap.cpp` and the description in
`wrap_bank.py`. Qwen3-4B-Instruct-2507, 4-bit, wrote 16 programs of four
products each on public key 9331. This is one common basis for pricing
edits. The prompt and vocabulary were fixed before training and the
[draws](wrap-bank-9331.json) contain 55 distinct interactions. Charge
16 × 448 padded input and 16 × 9 output tokens, one shared run. The
model supplies these features once. The recursive variable is the rule
for rolling out the future of both edits in a teaching example.

In a fork, sample an existing legal prefix by a specified rule, choose a
uniform visited layer having at least two options and force the first two
legal options in separate copies. The teacher extends the two programs
on the **same remaining offers**. Its sole message is the signed integer
difference in total depth (second minus first). Fit the next teacher on
paired feature differences by ridge regression with mean squared error
plus 0.05 times squared coefficient norm. Standardize individual states
before taking products with a 0.2 standard deviation floor. Absorb centering
into lower degree terms. No previous coefficients or preferences enter
this fit. A separate paired public jury keeps the proposed rule only
on strictly greater aggregate depth.

* 9332. Six visits. Each has 128 fresh forks at each width 12,14,16
  crossed with first-legal, Diag and Duo prefix policies, 1,152 forks
  per visit. Archive all visits. Each arm gets 384 new paired jury
  decks per visit at widths 13,15,16. Both stages cap depth at ten.
  G0 minimizes log state count. Live uses the latest incumbent to
  complete both forks. Base, First, Strong and Retain always use G0,
  G1 (G0 at visit one), Duo or Keep respectively. They share data
  size, fit, jury, model basis and caps. Repeat the live algorithm with
  random, linear-only and all quadratic features to test model value.
* 9333. Each snapshot and each competitor now writes a new book on
  **the same 1,536 fresh forks**, widths 15,17, 256 per prefix rule per
  width. Discard every parent and all old training records, fit one
  pupil from its book with the common Qwen basis. No selection or jury.
  This is a second rollout-and-fit test. There is no transfer of old
  compiled words, rule weights or more examples for a better teacher.
* 9334. At each new width 19,21 generate 64 jobs of twelve successive
  pools of 96 offers. Each of 16 retries samples 48 entries without
  replacement at each layer in fresh random order, independently given
  the job. Use the same job and retry samples for all arms. At every
  depth 6 to 12 measure the exact mean over subsets of 1,4,16 retries
  with any successful prefix. Average over depths and jobs. D* is the
  highest depth reaching 50%, 0 below the grid. Report uncensored
  attempt counts and mean depth capped at 12. The spend ceiling is
  identical for the matched arms. Report actual scans, scored options,
  state checks (beyond root), shadow checks and time. Failed runs stop
  early. Equal caps need not imply equal elapsed times. Identical
  policies share evaluations within an exam.
* Independently check **every scored word** over all missing sets
  via the accumulated P. A disagreement stops the trial. Small cases
  also have literal positive-program tests. This checker is exact so
  the gap tests implementation. A noisier verifier requires a new study.

## Development and decision

On exploratory keys 483–485 and 111–112, keeping left and right
supports apart helped. A preliminary regression was stronger still.
It frequently kept all original lanes at the first step. Extract its
cheap shortcut Keep (maximize the smaller of the two average overlap
counts with the original supports, M). Duo uses 2L+2M−C+2X−P. Diag
uses 40I−4Q−P. Other fixed prices are in `wrap_teach.HAND`. Impose
Duo's first choice on G0,G1,G6 and competitors in a separate check.

Predict that G1 will improve on G0, but much of the initial gain will
be available to Keep and will survive a frozen labeler. For **both**
direct and fresh pupil exams, require at least three new @1 records
by ≥0.5 points including a record on visit five or six, G6 over G1
by ≥1 point, G6 over the best static per metric by ≥2/1/0 points at
@1/4/16 and a strictly higher @1 D*. Include all four frozen label
controls, all fixed hand prices and the extra-search Preview. In the
pupil exam Preview remains an independent direct challenge. Require
also ≥0.5 @1 points on G6 versus G1 with the common first move.
Report separate model ablations. A single public chain can reject this
proposal. Even a pass needs fresh replication and a subsequent test
of the learned checking loop before any sealed work.

Run `python -m research.llm_rsi.phase3.wrap_trial` from the repo with
the recorded model bank. No private data or prior ladder is involved.
