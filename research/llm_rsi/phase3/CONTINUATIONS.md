# Cycle 7A · Does solving a harder task make the next lesson better?

Public Tier 1. Lock this protocol before public seed 6301. One pass.
Development used separate hand menus and a throwaway model repeat.
No private generation or evaluation. The bottleneck in the last
[experiment](GRADING.md) was almost no room left to improve a small
set of choices. Here each change affects decisions throughout a new
proof tree. No graph, theorem, proof or solution history can be used
at deployment.

## Counterfactual search as a teacher

Generate small edge-critical graphs by adding shuffled edges while
forbidding two triangles sharing an edge, stopping on failure of
exhaustive three-color search. Thin by deletion. Keep a three-coloring
witness after each surviving edge is removed. Join independently generated
graphs using the [certified split](ACADEMY.md), shuffle the resulting
vertices, then pass only the edges to the solver. A rung r joins r pieces,
r = 2 through 8. Practice starts each piece with 15 vertices and joins
random adjacent pairs. Transfer uses 16, grows a chain, biases split
vertices by degree cubed and balances flexible links. Removed vertices
need not be retained. Never assume that every larger graph is harder.

Drop vertices of degree below three, since every coloring of the
remainder extends. Common neighbors of a single edge must take the
third color. Merge the first two, or close on a contradiction if adjacent.
After exhausting these rules, split any nonedge uv. Adding uv covers
distinct colors and identifying u and v covers equal colors. Both
subtrees must close. A proof consists of the ordered split instructions
in preorder. Independent Python replay rebuilds both subtrees from
the root. Reuse a check only for the same graph and identical proof.
Each split strictly reduces (vertex count, missing edge count) in
lexicographic order. On an uncolorable input any policy terminates in
contradictions without a cap. An irreducible complete graph would
already contain the contradiction.

Each school round gets six fresh Qwen3-4B-Instruct-2507 tactics in a
four-term language over common neighbors, degrees, path and triangle
counts. Each tactic proposes a first split by maximizing its score.
Add a uniform tie draw and G0's favorite (three times common neighbors
plus degree sum and three-edge paths). Ties are keyed by episode,
move and slot, independent of traversal order. Fix that menu and
key throughout a tree. The student selects among the eight proposals
by scoring 20 features including the sizes of both immediately reduced
subproblems and indicators of contradictions. Feature 19 marks G0's
favorite. See [the interpreter](branch.cpp) for order and ties.

At a training root force each of the eight choices and let the teacher
finish the proof with its own current rule. A completed proof of length
L beats any timeout at cap ≥ L. Two timeouts give no preference. If a
tie or failure never supplies a strict preference, do not infer a sign.
For every known ordered preference append the better feature vector
minus the worse to a matrix. Divide each column by the square root
of its variance plus 0.2. Regress a target of one on the rows, no
intercept, ridge penalty 4. Undo the scaling and round coefficients
on a common integer scale with maximum absolute value at most 10,000.
Refit from scratch on all earlier and current rows. Default to G0 if
there are no rows. The deployed solver becomes the next grader. Wrong
relative judgments can arise from changes in the continuation even
when every proof is exact.

### Which improvement is guaranteed?

For fixed menu, key and normalized unsatisfiable state x, let C_a(x)
count the splits under policy a without truncation. It is zero on a
closed node. If b tries move m at x with children y,z, its advantage
in *splits saved* under a is

    A_a(x,m) = C_a(x) − 1 − C_a(y) − C_a(z).

Sum this over internal nodes of b's tree with multiplicity. Each nonroot
internal value appears once with each sign, each closed leaf contributes
zero and every internal node costs one. The result is exactly
C_a(root) − C_b(root). Nonnegative advantage everywhere on the **new**
tree suffices, with strict savings for any strict win there. A single
root preference does not suffice. On public generator key 2, three
13-vertex pieces, tie key 0 and the [test menu](../../../tests/test_rsi_phase3_continuations.py),
switching from G0 to degree sum changes move 2587 to 406.
The original tree costs 7. The new first move costs 5 with the old
continuation and 8 with the new one. Neither the fit nor averaging over
new graphs enforces the sufficient condition.

## Matched interventions

Six rounds of 28 fresh graphs each, four per rung. Use identical
graphs, model programs, tie streams, cap and fitting rule. In **Self**,
each newly fitted rule generates the next labels. In **Static** G0 labels
every round. In **First** freeze the first fitted grader permanently.
In **Expert** grade with a fixed closure heuristic prioritizing two
immediate contradictions, then individual closed branches and shallow
shrinkage. Also deploy Expert itself without learning. Run the full
comparison at 32 splits per forced choice and with scarce feedback at 12.
These are stronger and weaker bounded teachers. Neither is optimal.

After all fits, erase the learners. Give each Self snapshot, the initial
teacher, the fixed heuristic and the final learners of Static and First
one fresh common batch of 56 graphs and a new tactic menu. Fit a fresh
student using only these labels. No inherited observations or parameters.
Freeze all direct and reset policies before generating the public transfer
panel of 16 graphs per rung. All get a new common menu and 16 paired
starts per graph with a 24-split ceiling. Report hits, pass@1,4,16 by
sampling without replacement and D* at 50% pass@1. Check every accepted
proof. This is a public diagnostic, with no confidence claim.

Each arm is charged eight Qwen draws of six sequences of 320 padded
inputs and 13 output tokens, including one reset menu and one deployment
menu. Reuse only identical requests, no cross-call KV sharing. Each
search slot allows one complete eight-way proposal comparison and
one split. The 43,008 or 16,128 training split slots plus 43,008 final
deployment slots buy a second control **Pool** using unmodified G0 and
48 or 33 splits on each of 1,792 starts. Pool receives no fitted policy.
The model menus remain available and G0 always selects the fixed tactic.
Static is the control that puts all practice menus to productive use.
Charge reset lessons separately at 14,336 or 5,376 slots per teacher.
Sibling snapshots use the same evaluation allocation. Compare reserved
search capacity, not identical executed instructions. Short proofs can
return early. Log elapsed times, common deterministic work reuse on the
monitor and proof digests.

## Predictions and decision

1. From rounds 2–6, the short-budget Self teacher supplies at least 10%
   more strictly ordered pairs than Static on rungs 5–8.
2. Both final Self policies gain at least two percentage points in
   pass@1 over Static. The gain is larger with scarce feedback.
3. After erasure, both Self G6 teachers beat the original teacher, G1
   and the final Static and First teachers on fresh student pass@1 and 4.

Retain the public [gate](DESIGN.md) in both regimes. At least three
increasing steps in pass@1, no loss of pass@16 against G0, at least
two points over Static and Pool at pass@1 and 4, strictly higher D*
than both and zero invalid certificates. Also require a changed
preference, direct wins over the heuristic on both pass metrics and
prediction 3. Any miss blocks scaling. Require independent challenge
and a fresh public replication before considering a sealed exam.

Run with `python -m research.llm_rsi.phase3.continuations --seed 6301`
in the local MLX environment. All outputs here are exploratory.
