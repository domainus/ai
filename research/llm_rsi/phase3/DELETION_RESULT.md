# 44A · Teaching all endpoints from one program

A proof consists of a shortest-length word with exactly H operations.
The [lower bound](XOR.md) certifies its length. We ask for first moves
of reduction, at either end, and supply a shortest witness for each.
As in [42G](BRIDGES.md), write products in matrix order. A program
executes the rightmost gate first.

## Which moves can we certify?

**Deletion rule.** For each gate $g=I+e_i e_j^\top$ write $M=SgP$.
Compute
$$
 L=SgS^{-1}=I+(Se_i)(e_j^\top S^{-1}),\qquad
 R=P^{-1}gP=I+(P^{-1}e_i)(e_j^\top P).
$$
When both factors after I in L are unit vectors in adjacent positions,
mark that left action. Test R for the right end in the same way,
remembering that the column operation uses the opposite target index.
Return the position of g. This lists **exactly** the end moves for which
deleting one original instruction gives a certificate, with a unique
deletion per marked action.

Indeed $LM=SP=MR$. Invertibility forces these choices of L and R.
Over the binary field the product of two nonzero vectors is an
elementary adjacent matrix unit iff both are the indicated units.
Since each gate saves at most one, the child is tight. Two deletions
with the same matrix product would give $gU=Uj$ for the intervening
word U and two deleted gates g and j. Then $gUj=U$, contradicting
minimality. One deletion can supply both a row and a column action.

[Two scans](deletion.py) keep columns of the current context and rows
of its inverse. Each step appends g on the right and costs two bitset
XORs and two unit tests. Work is linear in the number of instructions
plus wires for a word-sized register set. With unbounded n, charge
$\lceil n/w\rceil$ machine words per vector at word size w. This includes
more than commuting gates. On rows (2,5,3), run additions (target,source)
(2,1),(1,0),(0,1),(1,2),(2,1). H is five. Deleting the first instruction
certifies a final (1,0) even though the original first two do not commute.

## A sharp price for collecting the missing labels

**Example.** On the [asymmetric family](BRIDGES.md#3-unbounded-equations-even-with-free-reversal),
each proof supplies precisely two actions, out of four viable. Uniformly
sampling r independent shortest **words** on the direct sum of m copies
covers every viable action with probability

$$
 \left[1-(1-p)^r-p^r\right]^m,\qquad p=1/(n-1),\quad r\ge 1.
$$

Only two words are necessary with targeted choices. With n fixed and
$m\to\infty$, random coverage instead has its transition at
$\log(m)/[-\log(1-p)]$. If $m(1-p)^r\to z$ for finite nonnegative z,
coverage tends to $\exp(-z)$, and when the product diverges coverage
tends to zero.

**Proof.** Each block has two classes with respective endpoint pairs
$(C,D)$ and $(D,B)$, with counts 2 and $2n-4$. A left exposure produces
a word with that left endpoint by prepending a gate to the deleted
word. To change class it would also have to change the right endpoint,
forcing deletion of the rightmost gate. Neither of the original endpoints
nor the new left endpoint is A. Thus the count of A cannot change,
contradicting the two distinct counts in 42G. The right case is
symmetric. Both original endpoints are always exposed.

In a direct sum the pivot orders stay within blocks so H adds, and a
gate crossing a block boundary cannot be a drop. After each internal
operation the same statements hold. All shortest solutions are exactly
shuffles of block solutions. Each tuple admits the same number of
shuffles, and each exposure test sees only its own block. The block
choices are therefore independent and coverage requires seeing both
classes in every block. Choose one word per class consistently in all
blocks to attain two. The limit follows from $p<1/2$. Uniform words
are an explicit sampling law, distinct from sampling random reduction
paths or from the learned policies. This family does not lower-bound
a solver that can split the input and target unseen actions.

## From more proofs to a better student

[Design before measurement](DELETION.md) · [public outcomes](deletion-9212.json)
· [tests](../../../tests/test_rsi_phase3_deletion.py). Among 27,034
choices in 2,304 practice problems, exhaustive search certified 23,799.
The first construction choice supplied 2,304 labels. One deletion
table supplied 18,760 (78.83% of all viable moves). Adding one
independent search raised this to 20,167. The next three added
another 1,112 for a total of 21,279 (89.41%). No false positives.
Four searches used 267,370 state visits. Complete proof search
spent 2,724,217, with different per-state costs.

| Teacher | @1 | @4 | @16 | D* 12 | D* 16 | Solve s |
|---|---:|---:|---:|---:|---:|---:|
| demo | 38.62 | 66.92 | 85.16 | 54 | – | 4.52 |
| first | 40.28 | 64.09 | 78.39 | 54 | – | 7.33 |
| proof | 45.12 | 65.12 | 78.39 | 54 | – | 7.83 |
| one | 46.04 | 64.78 | 75.78 | 54 | – | 8.28 |
| four | 46.57 | 64.02 | 75.78 | 54 | – | 7.79 |
| all | 50.02 | 67.96 | 80.21 | 54 | – | 8.31 |
| raw | 49.53 | 66.66 | 76.82 | 54 | 80 | 5.74 |

Percentages over six equally weighted rungs. D* in gates. An en dash
means even 80 fell short. Solve time covers paired retries on 384
new targets, excluding label collection, fitting and independent replay.
All 19,426 reported programs passed the symbolic check. The gap at
each rung was zero. The checker decides exact completion, while the
network predicts individual moves. A predicted move can still fail.

The prespecified gap between All and Proof cleared both thresholds,
+4.90 points at @1 and +2.84 at @4. Extra solutions closed only a
part of the gap at @1 and hurt at @4 and @16. Raw, which omits the
language model features, was within half a point at @1 and won the
16-wire frontier by a few tasks' worth of attempts (50.49% against
47.56%). One fit draw does not establish that the pretrained
features helped. Scores at @16 are below Demo for every new model.
The learned correction has a fixed multiplier. It could also make
the solver repeat the same mistakes across restarts. A later trial
needs a control for that change in exploration.

**No recursive claim.** This comparison isolates the target labels
for fixed data and a fresh learner. It measures the available signal
before paying for a mechanism that can change its own proofs.
