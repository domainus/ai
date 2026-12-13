# Which hypotheses from different experiments can coexist?

12A · public screen 6801. The fixed teacher in [11B](SHORTLIST_RESULT.md)
beat the evolving learner. Keep its six build records unchanged.
Investigate a source of information specific to each new proof.

## Three ways to use the same eight probes

The [existing proof rule](HARVEST.md) splits on equality or inequality
of a nonadjacent pair. If both alternatives fail, the state is impossible.
When one fails, **Agree** keeps the surviving hypothesis. When both stay
open, it keeps common consequences. **Survivor** additionally keeps
every reported fact from the surviving hypothesis after a failure.
**Joint** also rejects combinations of hypotheses that report opposite
relations for a pair. It keeps all facts established in every remaining
combination. Nothing carries between states. A fact means equality or
inequality of two previously nonadjacent vertices. A surviving branch
reports its own literal even if normalization removes those vertices.
Other relations use surviving representatives as in Agree.

In any coloring, each of eight probes has exactly one true side.
Its reported facts all hold, by edge insertion or identification,
followed by sound contractions and restriction to surviving vertices.
The eight selected sides are open and never conflict. Thus an empty
set of combinations certifies failure, and facts common to all feasible
combinations hold in every coloring. Feasibility is only a necessary
condition for a coloring. An empty set of unconditional facts leaves
the usual split option. The [checker](links.py) builds integer masks
over 256 combinations and replays the entire proof independently.
Opcodes 10 and 11 identify Survivor and Joint. A rejected proof aborts.

## Compute the intersection without iterating over worlds

In [links.cpp](links.cpp) make each side a literal. Write !i for
the other side. Put i → !i on a closed side and both i → !j and
j → !i on conflicting reports. Every arc has its contrapositive.
Take reflexive transitive closure. If opposite literals are mutually
reachable, neither can be selected consistently. Otherwise any
consistent forward-closed partial assignment extends. For an
unassigned pair, at least one side does not reach its opposite.
Take that side and its reachable set. Two opposing new literals
would imply a path to the opposite starting side by contraposition.
A conflict with an earlier literal would imply a path from that
literal to the opposite starting side. Then the starting pair
would already be assigned.
Repeat to complete.

Let S be the sides reporting a particular fact. In a satisfiable
instance this fact appears in every surviving world exactly when
!i reaches j for some i,j in S, allowing i = j. That path forces
i or j. Conversely, close the set of all !i for i in S. If it
contains an opposite pair, contraposition joins two paths to give
!i → j. Otherwise extend to a world reporting no such fact.
[Tests](../../../tests/test_rsi_phase3_links.py) compare to explicit
enumeration and test consequences on colorable graphs.

## Public screen

An informal check on 84 separate practice graphs (key namespace
`join-scope`, sizes 2–8) followed up to eight Agree rounds until
the first split or closure. Of 299 states, Joint changed the reported
conclusion in 199, but only 49 still differed after normalization
and seven newly closed. These are states on the baseline trajectory,
not an estimate of completed proof gains. Survivor might explain them.

Freeze all methods before 3 fresh shifted worlds per inherited
build, 7 rungs and 16 starts. Same nomination and [Hand](SHORTLIST.md)
training rule, tie keys, attempted-probe updates, and Expert on splits.
The same-state proposals and individual outcome labels must agree.
Run every method at seven rounds, deriving the six-round result by
truncation since the cap cannot change a completed prefix. Charge
14,112 rounds of eight probes per method. No new Qwen calls. Record
physical time without claiming equal instruction counts. Predict
Joint beats Agree by at least two pass@1 points at six, beats Survivor
there, but loses to seven-round Agree. Report pass@4, pass@16 and
D* as well. This measures a fixed inference rule. It cannot qualify
an improvement loop or open a sealed test.

Run `python -m research.llm_rsi.phase3.link_screen`. Add `--check`
to recount without solving.
