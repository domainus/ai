# Can an editor learn from the trials it chooses?

Phase III · Cycle 2B · public seed 5501 · six generations, single pass.
Keep the Qwen3 4B backbone, normal token boundaries, graph distribution,
interpreter and 64–192 vertex scale of [the reset experiment](OFFSPRING.md).

Each local win after E1 previously depended on **one** parent. A positive
age bonus was repeatedly lost. Instead of asking for new priorities after
showing a language model six winner margins, induce an executable edit
scorer from all the trials, losses included. Let it determine what data
the next scorer receives. Test both links of that feedback loop.

## Paid search creates the next editor

Start six lineages with the two fresh, two half-inherited and two
fully inherited repair parents defined in the reset experiment. Each
receives its own six new Qwen solver proposals per visit, independent
of the arms. The LLM supplies the complete inventory of new clauses.
The editor can choose a composition but cannot mint new terms or
store an earlier solver. Every visit has fresh public problems.

* Split the six donors into pairs. For each pair construct 32 possible
  edits of width 2, 4 or 6 respectively. Use seeded subsets of
  positions and shuffle donor terms within stage. Copy one donor's
  terms per edit. Only **two** edits per pair get executed.
* One slot belongs to the incumbent editor. The other belongs to a
  prospective editor fitted to all past outcomes. Rank the same bank.
  On agreement use the first other distinct alternative for the spare
  slot and count a tie in the editor contest. Empty rules use seeded
  bank order. Include all six children when choosing a solver.
* Practice on 18 new scouts and 18 new jury graphs per lineage, one
  start each. The solver keeps the most hits, then least residual
  clashes, parent first. Compare editor choices on **jury hits of
  the children**, including children rejected by the solver tournament.
  The challenger can become incumbent for the next visit only on a
  strict aggregate gain, improving at least two parents and more
  parents than it hurts. Record offered and adopted changes separately.
* For each previously scored seven-program tournament, contrast each
  program with its group mean. Target is the sum across all 36 starts
  of ten times the hit indicator minus residual clashes clipped at six.
  Fit a short additive score by repeatedly picking the signed clause
  predicate with the largest regularized reduction in residual squared
  error. Take up to four predicates per completed round. Candidate
  predicates describe feature, sign, stage and repair gate combinations
  observed in the actual code. The editor prefers splices with high
  predicted quality. Every deployment choice is still checked by
  running the chosen code. No stored table of solutions or graph IDs
  is available to the editor. The induction algorithm stays fixed.

## Two interventions

1. **Carry the solver forward.** Flat G0 tests all six unmodified donors
   and its retained best. Static selects two edits by bank order from
   each pair. Adaptive uses the two-editor procedure. First follows
   adaptive through the first accepted upgrade then freezes it, using
   the same spare-slot rule. Strong uses the adaptive procedure and
   the union of both suites for solver selection. Flat also uses the
   union. Other solvers select on scouts. Every system gets identical
   prompts, draws, public graphs and seven executed programs per lineage
   per visit. No discovery budget outside those trials.
2. **Reset the solver.** Keep a separate, one-way diagnostic. On the
   exact parents visited by adaptive, score the same number of uniform
   edits on the same problems. This extra work cannot feed any arm.
   Fit the same editor inducer separately on these observations. After
   locking all histories, test all adopted versions and both final
   six-round fits on twelve new parents. Give each editor the same
   fresh donor banks and 36 scouts. Each frozen scorer selects one
   edit per pair plus the shared spare-slot rule. Include the unedited
   parent and full-donor search. The two final fits isolate the effect
   of choosing the training edits conditional on the observed parent
   path. Neither final fit gets to change the deployed trajectories.

Only after fixing every decision, measure shifted public transfer on
six graphs per size, 16 starts each. Use one panel per pair of origins
in the live experiment and per batch of six in the resets. Report
pass@1/4/16, largest rung above or at 50% for pass@1 (D*), coverage
loss, invalid witness gap and scout versus realized gains. Scores
share graphs and model proposals. A start is not a statistical repeat
of a training run. Charge identical program tests in full even when
a deterministic outcome is reused. Report physical work separately.
No claim of matched wall time or exact instruction counts.

## Gate

Keep the [public trajectory gate](DESIGN.md) for strong and adaptive,
with at least three positive steps out of six, and require adaptive
to beat the frozen-first control by the same two points on pass@1 and
pass@4, strict D* and no pass@16 loss versus first. At least two
different promotions must have a later opportunity to act. For the
resets, require the last accepted editor to gain two points on both
pass@1 and pass@4 over uniform and first, retain uniform pass@16 and
change at least three returns versus first. Require the final fit from
active trials to beat the fit from paired uniform trials on both pass@1
and pass@4. A better solver without these effects cannot establish
improvement of the improvement procedure. No sealed exam on a miss.
