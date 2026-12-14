# 48C · What makes a lesson impossible?

[Public diagnostic](selftree_contrast.py) · [Per-task counts](selftree-contrast-9308.json)
· [Original handoff](SELFTREE_RESULT.md)

The G6 child agreed with First on **31 of 32** selected trees, with
Replay on 30, Frozen on 25, G0 on 22 and G5 on 19. These are multiset
intersections of reachable tree structures on the common 9304 book,
ignoring stale nodes below leaves. The Astra review identified the main
constraint. At depth three the teacher gets at most one ranking decision.
The exact base case below it breaks ties by column index.

Move the decision back to the evidence. Given all the forced split
outcomes, take one hit and one miss per mixed problem. Use G0's highest
rank on either side or draw uniformly. A selected miss may be a timeout.
Induce a tree that separates the two classes across 15 such pairs at once.
The same random indices and ranks are available to each collection rule.

| Highest rank on | Exact in 4 nodes | Out of fuel | Depth too small | Contradiction | Fresh hit % |
|---|---:|---:|---:|---:|---:|
| Neither | 303 | 49 | 27 | 5 | 28.67 |
| Hit | 361 | 14 | 3 | 6 | 30.23 |
| Miss | 32 | 20 | 282 | 50 | 20.64 |
| Both | 13 | 17 | 297 | 57 | 22.01 |

The last two rules starved the 32-place committee on both keys (16/16
and 7/6 programs). Using all survivors is a diagnostic. It does not
equalize votes. Only 17 of 371 failures for Both could be fixed by more
search at the same depth. Opposite identical inputs account for 57.
On the other 297 exhaustive search proves that depth three is too shallow.
At most one root and two exact child checks for each of 64 columns
suffice, hence the 129-node audit. It does not contribute any programs.

The best rule for producing exact programs also trailed the fixed
ranking (**31.01%**). Uniformly choosing a nonconstant column scored
5.58%. On 418/768 problems at least one forced column worked. These
are first-split hit rates with ties averaged exactly and one common G0
continuation per column. All problems count, including those with no
hit. They are **not** end-to-end pass rates. The depth limit explains
the shortage of programs under hard negative selection. It does not
explain the weak transfer of the abundant easy ones.

Exploration on 9306 included rescoring fixed panels and fitting linear
and polynomial rankings to all outcomes. These fit the development
books better than fresh ones. The table uses two new public keys
9307–08, 288 training and 192 fresh problems per depth and key. The
problems have 30/54 rows at depth 3/4 with 3/8 nodes. Distinct books
use different draws from the shared [Qwen predicates](selftree-qwen-9302.json).
The resulting 295/289 mixed tasks supply 48 validation pairs and the
remaining pool for 192 builds per rule per key. No trainable parameters,
new model calls or sealed tasks. The 140,658 forced trials include
collection of source examples. Total time was 7.34 s after compilation,
including the separate feasibility checks. No promotion.
