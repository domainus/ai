# 49B · How much of its own output must a compiler keep?

A compiler can stall forever by keeping the unique library that
builds the most shapes next round. In the example below, giving up
six of sixteen options is necessary to reach all 35 on schedule.
There is also a sharp memory cost. Four slots preserve eventual
universal coverage. Six preserve every attainable deadline.

These are exact results for a geometric programming language. A fixed
planner solves it. They give tests for an improver, with **no learned
advantage claimed**. [Census and example calls](inflate-9315.json)
· [geometry](inflate.py) · [logic](inflate_logic.py)
· [reproduction](inflate_census.py).

## The operation

Start with a library S of free hexominoes (six edge-connected unit
squares, all rotations and reflections allowed). A compiler writes a
function for a new shape by dissecting its doubled copy into **four**
calls to functions from S. A shape can appear more than once, with
arbitrary grid translations and square symmetries. No cutting through
cells. The only permitted arguments are location and orientation.
Pass the chosen functions to a new compiler. Nothing else carries.
A depth h function therefore tiles a copy enlarged by 2^h using
4^h primitives. The same definition works at any fixed tile area.

Let F(S) be all shapes constructible in one application. Use A through
Z then a through i in [the generator's](inflate.py) lexicographic order
of normalized (x,y) lists, taking the least among eight symmetries.
The principal example starts with H = `###/#/#/#` and Y = `##/##/.##`,
where / separates rows and # marks a cell. HLY means a set of three
shapes, not a sequence of calls.

Repeated F allows every reachable function to pass. Under capacity
c, keep any subset of F(S) of size at most c at each intermediate
handoff. Free original inventory, unrestricted final output. Count
distinct shape types at the current interface. Old internals can
be inlined or retained inside the data of a function. We do not limit total bytes, search work or the number of primitive
placements. The result covers hierarchical tilings only. Subdividing blocks in other ways could beat this grammar.

## A greedy compiler that cannot escape

Starting from HY, full retention at heights 0 to 6 gives
2, 3, 9, 11, 16, 23, 35 reachable shapes. Three slots already suffice
on this input. The following trace records what the selected functions
can compile in the **next** round.

| Round just completed | Retained | Can build next |
|---:|:---|---:|
| 0 | HY | 3 |
| 1 | LY | 9 |
| 2 | JL | 11 |
| 3 | HLY | 16 |
| 4 | JLN | 10 |
| 5 | ELY | 35 |
| 6 | all 35 | 35 |

At HLY, choose three of `AHJLMNQSTXYdfghi`. Among the 560 triples,
HLY uniquely maximizes next output (16) and recreates the same
choice forever. ELY is the **only** triple in the whole universe
that generates everything in a single step. Only JLN among the 560
can generate ELY. Monotonicity rules out smaller shortcuts. Thus
the loss from 16 to 10 is forced at this decision for the specified
deadline. This does not assert that every earlier choice must visit HLY.

The implementation expands all 35 final functions, then independently
checks coverage, overlap and primitive shapes on 143,360 placements.
The [tests](../../../tests/test_rsi_phase3_inflate.py) also inspect
each of the 750 elementary rules and check the greedy claim without
using symbolic iteration.

## Complete finite theorem

For every one of 2^35 starting sets, **F^7 = F^6**. Equality is sharp
by HY. The four possible fixed outputs have these basin sizes.

| Final shapes | Initial libraries |
|:---|---:|
| None | 11,685,808 |
| AHLQSTg | 567,097,840 |
| AHLQSTZbdeg | 6,731,392 |
| All | 33,774,223,328 |

This convergence is specific to the geometry. For the twelve
pentominoes, F^5 = F^3 and 118 of 4,096 libraries eventually
alternate between ABEKL and ACFHIKL. The two sets are incomparable.
The other basins are empty output (480), A alone (314) and all
(3,184). Order preservation by F is consistent with cycles.

Let U(h,c) say that all 35 can be built at exactly height h with
capacity c. For **every** inventory, U(h,6) agrees with unrestricted
universality at every positive height. Four slots suffice for every
h ≥ 5 and hence for eventual universality. Both thresholds are sharp.
For ABGVd the full outputs have sizes 5, 11, 35 but no five of the
11 suffice. AGg reaches all at height 5, yet even unbounded time
with three slots fails. The tests check both obstructions by direct
enumeration, including graph reachability over all retained triples
and smaller menus with too few outputs to fill them.

| Height | Unrestricted | 3 slots | 4 slots | 5 slots |
|---:|---:|---:|---:|---:|
| 1 | 11,316,232,192 | 11,316,232,192 | 11,316,232,192 | 11,316,232,192 |
| 2 | 30,860,143,680 | 29,490,234,176 | 29,680,954,432 | 30,853,921,856 |
| 3 | 32,564,746,176 | 31,492,353,008 | 32,391,084,016 | 32,539,706,304 |
| 4 | 33,203,377,328 | 33,009,096,192 | 33,181,473,728 | 33,199,681,712 |
| 5 | 33,363,353,328 | 33,070,885,872 | 33,363,353,328 | 33,363,353,328 |
| 6 | 33,774,223,328 | 33,587,383,264 | 33,774,223,328 | 33,774,223,328 |
| ≥7 | 33,774,223,328 | 33,595,596,256 | 33,774,223,328 | 33,774,223,328 |

## Proof by finite recurrence

1. Enumerate all free shapes by adding one edge neighbor and reducing
   by symmetry. Every connected shape occurs since one can remove a
   leaf of a spanning tree. For each target, generate every placement
   by the image of the first cell of a transformed tile. Recursively
   cover the first remaining cell. The placement covering it must have
   that cell as its first. Return the sets of called species, keeping
   one witness per inclusion-minimal set. Deleting supersets is safe
   since prefixing a placement takes a union. This gives 62 minimal
   rules on five cells and 750 on six.
2. Each output bit is an OR over rules of an AND of input bits. Compose
   all bits at once as reduced ordered binary decision diagrams.
   Inductively they represent the exact F iterates on every input.
   Ordered nodes split at the earliest remaining variable, merge
   identical triples and skip equal children. Consequently identical
   roots prove equality for all inputs. Count either branch with a
   factor two per skipped variable. At six cells the 35 roots at
   heights 6 and 7 agree pointwise. There are three distinct roots in
   that vector, nested by implication (checked by AND), giving the
   four basin counts by subtraction. At five cells there is also an
   exhaustive ordinary set iteration check.
3. U(1,c) is the conjunction of all first outputs. U(h,c) is monotone
   in the initial library. Extract its minimal true sets by recursion.
   At each node retain the low branch's minimal sets and add the node
   variable to each minimal high set that contains no low witness.
   U(h+1,c) is the OR over these sets of size ≤ c of the AND of their
   first-output functions. Necessity follows by shrinking the first
   handoff to a minimal witness. Sufficiency follows by composition.
   This proves the recurrence for exact height, with no assumption that
   success persists. Iterate to the first repeated root. All c from
   one to six stabilize, with immediate zero after height one for
   c below three. The equalities above are root comparisons, stronger
   than equal counts. Width monotonicity extends them to larger c.

Run `python -B -m research.llm_rsi.phase3.inflate_census` from a clean
copy with the output path vacant. Deterministic integer calculation,
no model calls, public tasks only.
