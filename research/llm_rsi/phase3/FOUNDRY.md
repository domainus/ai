# Cycle 8A · Can a proof improve the procedure for finding the next proof?

Public Tier 1, seed 6401, once. No sealed data. A hand-menu screen
on other seeds showed large headroom with shared subgraphs. The focus
here is attribution. Does using a checked rule *during discovery*
improve the final system and its ability to teach new rules? Does the
effect disappear on problems that expose no applicable premise?

## What the procedure learns

Use the [7A graph and case system](CONTINUATIONS.md). A solved graph H
is a new parameterized reduction. If H minus an edge appears in a larger
graph, every coloring forces the missing endpoints equal. Otherwise the
same coloring colors H. If a split vertex of H appears as two ports
with its edges distributed between them, every coloring forces those
ports apart. Merging equal ports would color H. The rules hold under
arbitrary vertex renamings. A proof of H can teach both directions
without seeing the new context or the choice of ports.

Search [enumerates](obstruction.py) two-vertex cuts and the two
orientations. The [checker](refutation.py) independently rebuilds
child A with an edge and child B with the two vertices identified.
A call on A lets search continue just on B, or vice versa. Both calls
suffice to close. Choose both if possible, then the smallest residual,
then seeded ties. Otherwise finish with the fixed Expert and eight-way
case menu from 7A, including six Qwen3-4B-Instruct-2507 tactics. Never
let a new rule justify itself. Store the entire successful graph and
its checked proof. Match only with a displayed permutation and exact
edge equality. No query sees generator ancestry, colors or hidden
labels. See [fold.py](fold.py).

Each learned application spends one split. A raw case proof of k
splits has k+1 leaves. Every found proof has one more leaf than splits
by induction, including calls as leaves. Valid calls are cheap because
the library was verified at installation. The search budget excludes
replaying a caller's past proofs. For a fresh student, recursively
inline every reference under its explicit rename, recheck with the
library empty, and retain only the new statement as a usable rule.
No internal parent proof can be queried. Report the number of expanded
nodes at this boundary, including renames. Exporting a long proof
costs more bytes and checking work. This is transfer by a proof
demonstration, not a fixed-bit communication channel.

**Necessary condition for a direct effect.** On any unrecorded root
where neither child of any enumerated cut matches any possible
practice fact, all libraries have an empty action set there. Search
falls through to the same case solver, key, menu and budget. Raw
cases never look up rules. This proves exact equality on every such
start, irrespective of upstream training. Check this per start.
Independently generated cores can be isomorphic. Report observed
overlap against all 84 public practice candidates, even unproved
ones. Do not silently remove collisions.

## Two checks on every generation

* **Full** checks a structural index, then exact isomorphism for each
  surviving premise. This is the strong proof generator.
* **One** builds a shortlist by vertex and edge counts. For each
  reduction, try one map on a largest candidate, breaking ties
  uniformly. Any mismatch rejects the proposed fold. Whole-goal
  calls, including on the remaining subgoal, still use the exact
  index. Count proposed maps and rejections. The proposal can err.
  Every released success must carry a replayable proof.

Full and One run sequentially on one shared set of tasks and programs.
No self-written verifier can change what constitutes a proof.

## Public intervention

Build 14 independent lines. At each of six levels, extend each
previous graph by one newly drawn critical piece through a fresh
random splice. Start with one piece. Regenerate labels. Every arm
gets all 14 problems per round, four splits on each, one Qwen menu
per round, the same tactic tie streams and no within-round activation.

* **Self** can invoke all earlier discoveries to make new discoveries.
* **Static** compiles everything it proves. It can invoke these rules
  at deployment and on the fresh teaching test, never during acquisition.
* **First and Third** stop updating the discovery tool after round
  1 or 3. Continue collecting statements through round 6.
* **Bank** is Static with the entire 336-split fund available up front,
  one sequential attempt per practice problem capped at 96. Actual
  splits are debited on success, the allocated cap on failure.
* **Hand** replaces Qwen tactics in Self with six fixed feature
  maximizers during discovery and direct application. This ablation
  costs fewer model calls. A tie would limit any attribution to Qwen.

Freeze each resulting solver and independently teach a blank learner
84 new statements (one per case below) using a new common tactic menu,
four splits each. A statement extends the corresponding line at rung
r by a new piece with the degree-biased split and balanced routing of
7A. The learner does not call any of its own new statements during
the batch. Reject a duplicate or teacher whole-task match. Do this
with G0, G1, G3 and final Self, Static, First, Third and Bank.
Freeze all histories and transferred statements before any monitor.

For 12 lines at each rung r = 1,…,7 test 16 paired starts. At r = 7
the base graph extends one level beyond practice. Each rung has four
**attached** clients with one new extension, four **buried** with two,
and four **foreign** built from a separately drawn line with one
extension. Use the degree-biased splits. The new monitor never gives
the algorithm a whole registered graph. The word buried denotes
generation depth. It need not hide every callable premise. The
student monitor extends each newly taught statement once more.
Both use a fresh eighth tactic batch. No more than 127 vertices.
A direct Pool control spends eight splits on G0 for each of 84
clients. One deployment across 84 clients plus six rounds at 14
clients costs 672 splits either way. Each of 16 draws estimates a
new one-start deployment of the already learned system. This
charges all discovery again on every draw for Pool. Extra student
tests are separate and identically funded across teachers.

Measure pass@1, 4, 16 and D* as in the [public gate](DESIGN.md).
Compare logical budgets. A split with separator scans and lookups can
cost more than an ordinary case split. Record cuts, maps, splits,
proof receipts and elapsed times. Share deterministic public
preprocessing across methods. Reserve the same eight six-sequence
model batches per full arm, 15,360 padded inputs, 624 outputs, 15,936
forward positions. No cross-call KV reuse. No claim of FLOP parity.

## Forecasts and vetoes

1. Full Self learns at least 75 of 84, Full Static at most 48.
2. Direct Full Self beats Static by ten points in pass@1 and gains
   two rungs of D*. One Self gains fewer rungs than Full over Static.
3. Both Self graduates teach a student with higher pass@1 than Static.
   The Full advantage is at least ten percentage points.
4. In One at least 20% of the discovery premise offers fail the map.
   Hand comes within five direct pass@1 points of Full Self.

Keep the earlier gate in both regimes. Three rising pass@1 transitions,
initial pass@16 retained, two points at pass@1 and 4 and strict D*
over both Static and Pool. Require wins at both pass rates over First,
Third and Bank directly and over every other final teacher plus G0
and G1 in the student test. Zero invalid acceptances. Regardless of
result, this is a library test with intentionally related tasks.
Before any sealed exam require a fresh replication, independent
review and a separate test transferring a *learning procedure* with
all graph-specific rules removed. The design cannot establish that
stronger result.

Run `python -m research.llm_rsi.phase3.recursive_rules --seed 6401`.
