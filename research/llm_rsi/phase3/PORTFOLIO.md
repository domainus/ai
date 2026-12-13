# Can a chooser build a different solver?

Phase III · 11A · public capacity screen · key 6701 · one pass.
The [previous transfer](ATTEMPT_RESULT.md) preserved a good update
and failed to rediscover it. Give **every** arm that same update
(Both) and the same new pool of tactics. The only thing a future
teacher can transmit is a procedure for turning anonymous trial
outcomes into a six-tactic selection. No trial here trains a teacher
or qualifies for confirmation.

## Six independent builds

For each build Qwen writes two batches of six [linear tactics](teaching.py).
Offer each one and its negation and shuffle the 24 slots. Keep all
collisions. Every slot gets one first probe on each of twelve new
public exercises of 3–6 components from the [practice population](CONTINUATIONS.md).
Group eight slots at a time with independent tie keys across groups.
An exercise reports only attempted pairs and [outcome flags](PROBE.md).
No score-language features, origin, graph name, proof or answer can
reach the selection function.

Construct six slots greedily in the shuffled order on ties. For a
single event, maximize either the total count or the coverage of
different exercises, different (exercise, pair) tuples, or different
(exercise, endpoint) tuples. Count both endpoints. Use P (productive),
S (open branches share a fact), B (both simplify) and A (any attempt,
only pair and endpoint coverage). Include unranked First. All 15 use
identical observations. Return the chosen tactics in slot order after
the same two fixed proposals as before. No specialist names transfer.

Lock all selections before measuring on three fresh shifted worlds
per build, seven rungs × 16 restarts per world. Every start clears
the learner. Pair graphs and tie keys across rules. Verify every
successful refutation independently. Use [the same metrics](DESIGN.md).
Compare also against the fixed 6301 menu with Both and against First
with 13 rounds. The normal cost per build is 12 model draws (3,840
padded input, 156 output, 3,984 forward positions) plus 36 diagnostic
rounds and 336 × 12 deployment rounds, or 4,068. The latter control
gets 4,368 search rounds. No conversion from tokens to proof steps.

## Upper bound before optimizing

Let h(i,j,x) be the number of successes out of 16 on graph x in build
i by fixed rule j. A chooser that outputs a **single rule per build**
contributes the sum over x of

    C(16,k) − C(16−h(i,j,x),k)

divided by the same global denominator for every j. Its maximum
over assignments is the sum of the six per-build maxima divided by
126 C(16,k), by separability. For D* maximize the hit count at each
rung independently over builds and take the highest passing rung.
The winning assignment for that rung attains at least that D* and
no assignment reaches a higher one. Different endpoints can have
different maximizers. These retrospective maxima use the public
monitor and cannot be deployed. The bound need not hold for a
chooser that **creates new subsets**, changes choices by graph or
updates tactics inside a proof.

Forecast P-pair beats First by two points on pooled pass@1. Predict
the upper bound has less than two points left at pass@1 above the
best single rule. If there is insufficient room, test an editor
that can produce combinations outside this class before spending on
a trained classifier of fixed choices. Report the fixed 6301 baseline
even if it defeats the whole class.

Run `python -m research.llm_rsi.phase3.portfolio_test --seed 6701`
in the offline model environment. Add `--check` for recount.
