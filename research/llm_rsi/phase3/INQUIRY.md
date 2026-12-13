# 12B · does feedback within an experiment pay?

Fast public capacity screen, 6802. Ask eight questions, one at a
time. The answer can change which pair comes next, never the graph,
proof rule or budget until the round ends. Compare to planning the
whole round from its starting state. Both inherit the same feedback
*between* rounds. [12A](LINKS.md) supplies the exact same Joint
checker, ordinary split policy and six Qwen banks.

## Give the planner the strongest cheap signals too

On a normalized graph, adding a missing edge uv triggers an
equality or immediate contradiction exactly if

* u,v have at least two common neighbors, or
* some common neighbor w already forms a triangle on uw or vw.

The added edge is the only new edge. An old edge can gain a common
neighbor only if it is uw or vw. It gains exactly one. No vertex
lost degree, so nothing can be peeled first. This characterizes
the *start* of a cascade, with no guarantee about its eventual value.

Try the initial eight Joint offers plus every triggering pair. Use
the inherited between-round penalties and Hand table, then add one
for the trigger, three per length-three path and one per common
neighbor. Earlier tried pairs are ineligible until exhaustion.
Break ties with the same key per slot and pair as before. All 16
new policies share their very first question. Joint itself remains a
separate control, using its original eight choices.

[Rules](inquiry_screen.py) penalize each endpoint (U), common neighbor
(M), or endpoint per previous question (V) in a region. A signed
digit d means ±2^(d−1). E and N cover tried endpoints and their open
neighborhoods. Other regions require observing an answer. P, F, C
cover endpoints of productive, unproductive and case-closing probes.
S covers vertices in new equalities, R in any new relation, X in
conditional relations minus those already certain within the probe,
all excluding the probed pair. A productive probe closes at least
one case or reports a common new consequence. Every region resets
at the end of the round.

During design we tried 19, 51 and 24 scoring variants on small
practice sets. In the last set (180 order-15 compositions, three
starts each, four rounds), avoiding prior neighborhoods solved
470/540. The best of those variants using current answers solved
461. These were informal, reused comparisons. No inference from
their ordering. Test once on fresh shifted compositions.

## Is the gain large enough to train for?

Six banks × two shifted graphs per rung × seven rungs × 16 starts.
All arms run to four rounds. Derive three-round scores by truncation.
For three rounds compare first five preplanned rules to all 16.
Grant an impossible chooser the best deployed policy after seeing
all scores for each bank. Optimize each pass metric and each rung
separately. Any random or learned single-policy choice per bank is
bounded by this maximum on the realized starts. Then grant a separate
choice per graph, then per start. For graph selection maximizing
the hit count maximizes all three pass scores since failure is
C(16−hits,k)/C(16,k). These are retrospective bounds on these paths,
never estimates of performance by a usable learner or bounds on a
new policy language.

Predict the all-policy per-bank optimum fails to beat Neighborhood
at four rounds, and gains less than two pass@1 points over the
preplanned per-bank optimum. Expect per-start union to exceed the
four-round control. Only consider training this bank selector if
the three-round optimum can beat four-round Neighborhood by two
points at both pass@1 and @4 and strictly beat its D*. Other
outcomes direct work away from this menu. No new model calls, sealed
access, or advancement. Run `python -m research.llm_rsi.phase3.inquiry_screen`.
Add `--check` to recount.
