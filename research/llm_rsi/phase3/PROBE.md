# Does a better response to evidence survive reset?

Phase III · 10B · Tier 1 public exploration · 6602. The
[previous experiment](HARVEST_RESULT.md) showed that combining
probe evidence can reduce proof costs. This time the proof calculus,
cold solver, initial ranking, base menu and proof checker are fixed.
The only transferable state is a short program that changes **how
the next learner updates its probe priorities from new evidence**.
The solver gets no old scores, proof, graph or fitted parameters.
This is local adaptation during search, with the updater active.
It does not establish that students retain skills without the updater.

## Within a graph

Start with Agree and the same [6301 menu](continuations-6301.json).
Each of eight tactics maximizes its original score plus a bias.
All biases start at zero. Once a menu has returned, apply updates
once per distinct pair. Keep bias state for the whole depth-first
attempt, including across siblings. It has no power to assert facts.
Use current vertex IDs. A contraction keeps the lower representative's
score, ignoring the removed ID. Clear all state at every restart.

G0 subtracts 256 from the score of an exact pair after each attempt
at it. This discourages repeats without needing their outcomes.
Keep this instruction in every system. Add at most six clauses whose
form is signed digit, event, scope. Magnitude is two to the power
digit minus one, from one to 256. Add effects even if triggers overlap.

* F or P means no unconditional fact, or a fact or contradiction,
  respectively. C means either fork closes and S means both stay
  open but imply a common new fact. N means neither fork reduces
  vertex count further than its defining operation and B means
  both reduce it further. Count a refutation as full reduction.
* X updates that pair. V updates each endpoint. K and T update
  each vertex in the intersection and union of their neighborhoods,
  respectively. Future queries add both endpoint scores. H updates
  a structural class given by common neighbors capped at three,
  lower degree, three-edge paths and total endpoint triangles,
  each of the last three capped at five.
* Frozen suppresses all outcome events and preserves G0. Biases
  thus match G0 initially and after every identical menu by
  induction, giving identical paired searches. The [tests](../../../tests/test_rsi_phase3_probes.py)
  exercise this and reconstruct second-round choices independently.
  Blind instead reports F and N on every distinct attempted pair.
  Rotated misassigns the true labels by a random nonzero cyclic
  shift within each menu of at least two distinct pairs. It keeps
  label counts. Neither intervention changes actual proof checks.

## Across generations

Before practice, Qwen3-4B-Instruct-2507 generates six batches of
six programs. Each row has one term per event. Put event F, P, C,
S, N or B first in rows 1 through 6, preserving the other terms'
order. Every arm has the same offers. A new proposal cannot come
from public transfer data. The outer proposal distribution and
promotion test stay fixed. The question is whether accumulating
edits to the **inner** update also changes later edit choices for
the better.

Practice on two blocks of seven fixed public graphs with 3, 4,
4, 5, 5, 6 and 7 critical components of initial order 15. One
paired start each. Score zero for timeout, otherwise 24 minus
rounds used within 12. Sum scores. Keep the reference on ties,
then use offer order. Full sees both blocks. Scout, the noisy
upgrade verifier, can select from the first block only. Both pay
for both blocks. Practice can overfit. Report how decisions differ.

1. **Live** tests each first term appended to its current update
   on fresh learners. Keep the winner for every later round.
2. **Bank** tests each first term appended to G0, with G0 as
   reference at every round. Stack the six winners, omitting ties
   with G0, without ever consulting the effects of a previous edit.
3. **Flat** preplans six complete alternatives per round. Append
   prefixes of 1, 1, 2, 3, 4, 6 terms to G0, rotating lengths one
   position left per round. Keep the best over all 36 programs.
4. **Hand** adds −16 for classes H after F. **Shape** uses −16
   after any attempt at H. On a disposable development check on
   55 other graphs, G0 supplied 128 of 165 starts, Hand 139 and
   no memory 110. Include these cheap alternatives to test how
   much of a gain just comes from exploration.

All comparisons use fixed promotion machinery. Single proposals
have the same grammar in Live and Bank. Flat has more terms per
offer. The model supplies edits, not the judge.

## Public transfer and costs

Freeze histories, then generate 16 fresh shifted graphs per rung
of 2–8 joined critical components of initial order 16, with the
shifted assembly rule. Pair 16 independent starts per graph.
Check every distinct successful trace per graph. Fail closed on
inconsistency. Record the digest of paired moves, feedback codes
and proof rows, length bytes (cap+1 for failure), counters, time
and internal minus checker gap. Full and Scout share a monitor
but cannot see its outcomes. No hidden tasks or oracle access.

Each Live, Bank and Flat arm pays 36 model draws, 16,128 padded
input positions and 900 outputs, 16,992 forward positions. No
prefix reuse across calls. Each pays 6 × 7 × 14 practice starts
plus 1,792 transfer starts, with 12 rounds each, 28,560 rounds.
**Pool** gives G0 all search allowances rounded up to 16 rounds
per transfer start, 28,672 total. It forgoes model calls. Hand
and Shape also forgo practice and model calls. These controls
test probe budgets. They do not convert model costs to search
or match elapsed time. Charge identical logical trials even when
the exact same public input, rule, mode and coins are run only
once within a batch. Evaluation of earlier snapshots and label
interventions is extra diagnostic work, excluded from promotion.

Forecast that at least one Live review will change relative to Bank
in each view. Predict that Full Live beats G0 by two points on
pass@1 but gains less than two points over Blind. The gate requires
**both** views to improve pass@1 on at least three transitions,
retain initial pass@16, have zero invalid acceptances, change a
post-first decision vs Bank, and beat G0, Pool, Hand, Shape, Bank
and Flat by at least two points on pass@1 and pass@4 and strictly
on D*. Require strict gains at both k over Blind and Rotated.
Use the original [pass and D* definitions](DESIGN.md).
No move to a private trial on a miss.

Run `python -m research.llm_rsi.phase3.probe_trial --seed 6602`
in the offline model environment.
