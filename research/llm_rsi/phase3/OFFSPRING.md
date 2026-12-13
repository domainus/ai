# Does a later editor buy a better next solver?

Phase III · Cycle 2A · single public development pass, seed 5401.
This is a test of the improvement procedure itself. It precedes a
separate test of a solver that inherits its own edits.

## Intervention

Reset the solver. Give each frozen version of the editor the same new
solver, the same three proposals from Qwen, the same tie breaks and the
same public validation budget. Let each version return one successor,
including the option to keep the parent. Score the successor on fresh
graphs. The estimand is the difference in successor success between
editors, paired by starting solver. The parent cancels. A better
inherited solver, a better prompt for generating solver material or
an extra attempt cannot explain a difference here.

An editor can only decide **which changes to try**. It cannot store
or emit a solution. Each edit copies 2, 4 or 6 corresponding clauses
from one donor. The initial editor samples slots uniformly. Qwen can
add two signed priority terms per round. A term can favor or protect
a particular repair feature, a solver stage, or a property of a
replacement such as adding a missing feature. Ties have a shared
random order. An editor can change an earlier preference by adding
opposing terms. Qwen sees its editor and the previous public contest
when proposing program changes. Its separate solver prompt stays fixed.

Use normal space-prefixed tokens for signs and letters, with gates
separated from features. In the older public logs, only 2 of 1,728
post-constructor repair signs were negative across 288 proposals
excluding the first-editor duplicate arm. The previous grammar emitted
the space and sign separately. Record the new rate. A change is not
a causal estimate of tokenization alone.

## Six rounds of public practice

Each round has six fresh Qwen parents, six Qwen donors and six proposed
editor changes. Two parents keep their generated repair, two inherit
three random repair slots from the common Cycle 1 start, and two inherit
all six. All constructors are freshly generated. Rotate the donor slate
by parent. Use the six sizes in [Cycle 1](CYCLE1.md) and six repair
sweeps everywhere. Generate new graphs every round.

1. For each parent and editor, test the parent and three children on
   18 scout graphs, one start each. Keep the most solves, then fewest
   conflicts, incumbent first on ties. All scores use checked witnesses.
2. Evaluate the **returned solver** on 36 independent jury graphs, two
   starts each. Sum jury hits across all six parents. Promote only for
   a strict gain over the current editor. The change can operate from
   the next round onward. Neither deletion effects nor rank agreement
   can earn a promotion.
3. In parallel, the same six proposed two-term changes compete as
   standalone rules against the best previously retained standalone
   rule. It can keep a discovery but cannot build on it. This comparison
   shares the adaptive writer's proposals. It isolates accumulation
   conditional on those proposals.

## Public transfer and stop rule

Lock both editor histories. Generate two more independent batches of
six parents and donors. Apply each editor from E0 through E6, the final
standalone rule and full-donor search to all 12 problems. Use 36 fresh
scouts with one start for promotion. Lock every decision before creating
the shifted monitor. Within each batch share a new monitor of six graphs
per size and 16 starts per graph. Report each context, parent class,
pass@1, pass@4, pass@16, largest rung averaging 50% at one start, and
proxy errors. Reuse identical deterministic evaluations within a
comparison and charge their full logical cost to each policy. No
cross-call KV sharing. Record wall time and physical evaluations.

Call continued revision promising only if at least two edits are
adopted, the final editor changes at least three of the twelve returned
solvers relative to the first learned editor, gains at least two points
on both pooled pass@1 and pass@4 over **both** E0 and first, preserves
initial pass@16 and beats the standalone rule on pass@1. Report all
comparators, including full-donor search. Distinguish an increase in
D* from pooled improvement. Differences are descriptive. Twelve resets
share two panels and one editor history.

Discovery costs are separate from this matched deployment experiment.
No conclusion about lifetime compute or compounding follows from a
reset win. A later closed-loop test must also give flat G0 and a static
loop the full discovery budget. Keep the [original gate](DESIGN.md),
including strong selection, live deployment, retention and strict D*
wins, before considering any sealed work. No private resources here.
