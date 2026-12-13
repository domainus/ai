# 15B · distinguish choosing a test from using its answer

Retrospective diagnostic on the [retired 7003 array](root-value-7003.json).
[Reproduce](decision_value.py) with
`python -B -m research.llm_rsi.phase3.decision_value`.
The action and observation restrictions were chosen after seeing data.

In each of 48 schemas, order roots by Fast, retaining the first six
and breaking ties by ID. Let each of twelve versions in turn provide
the rehearsal. A binary question tests one of the six roots on that
version at q=7,11 or 16 for ≥8 of 16 hits. Its answer is fixed on
this array. The final root is used on all six rungs of the other
eleven versions. The decision policy only sees the binary replies
and slots. No schema ID, structural features, counts or timing. Both
policies know the entire empirical distribution before the game.

For the set S of rows still possible, let U(S) be the largest sum of
the remaining-version hits in S for a single slot. A fixed set of
questions partitions S into cells. Its best payoff is the sum of
U over cells, since the decoder can use *all* answers. Maximize over
subsets. Repeating questions gives no new information. For an adaptive
policy with k remaining queries, V(S,0)=U(S). For k>0 choose either
U(S) or the best sum of V(S∩{reply=b},k−1) over the two replies to
one question. By induction every policy has one of these first steps,
and optimal subtrees can be joined. Constant questions can be
ignored. A randomized rule averages deterministic rule values.
Unused queries may be padded, so the compared limits agree.

| Tests | Best fixed + decoder | Best adaptive | Advantage, points |
|---:|---:|---:|---:|
| 0 | 315,678 | 315,678 | 0 |
| 1 | 320,079 | 320,079 | 0 |
| 2 | 323,904 | 324,656 | 0.124 |
| 3 | 325,245 | 327,608 | 0.388 |

Denominator 608,256 with overlapping folds. In the last row, merely
using replies to a fixed schedule gained 9,567, four times the 2,363
additional hits from choosing tests online. Even perfect adaptation
cannot clear two points against this in-sample fixed optimum at this
budget. No claim about new families, other observations, a weaker
learned control, or a solver able to choose a new order at every
step. Repeated rows are not independent evidence.

As a positive check, four ordered items with questions of the form
“is the index less than j?” and one point for exact identification
give adaptive/fixed totals 4/3 after two tests. A fixed pair cuts the
line into at most three cells. The adaptive policy first halves the
range and then splits the surviving pair. Both attain four at three
tests. The regression test also checks arbitrary sharing of identical
outcomes. Next require a measurable value for adapting *which* tests
to buy before investing in another learned testing algorithm.
