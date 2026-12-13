# What could a proof learner get from discarded work?

Phase III · 10A · public mechanism check · 6601. No model selection,
training or private evaluation. This checks a fixed inference rule. It
cannot satisfy the self-improvement gate.

## One menu, three uses of its evidence

[Our case solver](branch.cpp) already tries eight nonedges per round.
For each pair it tests equality by contracting and difference by
adding the edge. Both children are normalized. The ordinary solver
uses those 16 reductions to choose **one** split by the fixed
[Expert score](teaching.py). It throws away everything learned from
the other seven probes.

* **Branch** does exactly this. The first move and all tie coins are
  identical at a shared state across arms.
* **Force** takes every relation whose opposite closes immediately.
  Two closed children settle the current subproblem. Otherwise apply
  all facts together and spend another round only if still necessary.
  With no new fact do what Branch would do.
* **Agree** also takes relations derived separately by both open
  children. Pull surviving representatives back to the original
  vertex names. A common class implies equality and two adjacent
  classes imply difference. Discard facts about deleted classes.
  Exclude pre-existing edges. Apply differences before equalities,
  in increasing label order within each group. A conflicting batch
  settles the subproblem.

Why this is sound for three colors. A vertex of degree below three
can always be colored on return. Two joined vertices use two distinct
colors, so their common neighbors must all use the third. Contracting
two such neighbors preserves every coloring, or proves a contradiction
if they are joined. The two branches partition all colorings. A fact
that holds in every surviving branch therefore holds in every coloring
of the parent. This justifies conjoining facts from arbitrarily many
probes at the same state. Each progress step either closes the case,
reduces vertex count, or adds at least one edge on the same vertices.
Ordinary branching must close **both** cases. There is no monotonicity
claim about proof *length*. Contractions and additions can affect
which pair the next menu proposes.

The [checker](implication.py) needs only a graph, the allowed rule
and a preorder trace. A row names eight legal probes, duplicates
allowed, and either the chosen index or the instruction to harvest.
The checker reconstructs every used implication independently in
Python. It checks a refutation and a round limit, not optimality or
which tactic generated a probe. Replay every distinct success per
graph. Abort on any false acceptance. [Tests](../../../tests/test_rsi_phase3_implication.py)
also check colorable inputs and all labeled five-vertex graphs.

## Prospective check

Use the last Qwen menu already paid for in [6301](continuations-6301.json)
with the same fixed Expert score for every solver. Use untouched public
keys, 16 new shifted graphs at each of two through eight joined
components and 16 paired independent tie streams per graph. No graph
witnesses or assembly labels enter search. Primary budget is 12 menu
rounds. Record entire first-completion curves through 24 rounds from
one run per arm, including all reversals. Compare against Branch
allowed 24 rounds too. One round always buys eight feature rankings
over all nonedges and 16 trial reductions. Child normalization,
representative tracking, agreement checks and Python replay have
additional costs. Report elapsed time and per-arm solver times.
This matches probe ceilings only. No speed or FLOP equality claim.

Forecast before drawing 6601. Force will beat Branch by at least two
points on pooled pass@1 at 12 rounds. Agree will add at least one
point over Force. Record each miss separately. Use the [pilot](pilot.py)
pass@1,4,16 and D* definitions and report losses in both directions.
The rationale comes from a disposable development check with a hand
menu on unrelated public instances. It included at least one case in
which keeping implications spoiled a successful search. This is not
a blind generalization result.

Run with the local Python environment and NumPy via
`python -m research.llm_rsi.phase3.harvest --seed 6601`.
