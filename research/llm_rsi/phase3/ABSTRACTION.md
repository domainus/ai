# Can an algorithm learn what to generalize about itself?

Phase III · Cycle 4B · one public pass 5901. No sealed task.
The [self-editing searcher](SELF_REFERENCE.md) only knew distances
between edits. This time the system learns from recurring features
of source code. Its representation of a useful feature is itself
written in editable code. A proposed change earns credit only by
training a fresh selector and measuring its chosen solver on other
graphs. All comparisons use a frozen Qwen3-4B writer and identical
constructor and repair interpreters.

## Why this edit space

Use only the 36 practice menus from 5801. On the first 18, cross
six Qwen constructors with six repairs made by keeping three terms
from the common starter and replacing three from Qwen. On each
[6 × 6 table](parts-room.json) of solve rates subtract its average.
The row and column effects are their respective averages of these
deviations. Subtract both effects to get an interaction with zero
row and column means. All three terms then have zero pairwise
inner products by summing over rows or columns. Average their squares
over all tables. Constructors, repairs and interaction account for
1.32%, 93.49% and 5.19% of measured within-menu variance.
[Source](parts.py). 23,328 graph starts.

The 53 repairs retaining +4AA in slot two solved 3,344/11,448
versus 158/11,880 for the others. This bonus rewards vertices
left alone longer. The association also reflects other changes.
**Require every candidate to keep the bonus.** A recipe can't
pass just by identifying it. Retain Qwen's whole constructor
and choose three of the other five slots to replace from that
same donor. Six samples without replacement per donor from
the ten possible subsets, across six donors. Thus 36 programs.
Programs may have equivalent behavior.

On the next 18 [practice menus](protected.json), a uniform pick
averaged 28.12%. Selecting by hits on 18 graphs and scoring on 18
others gave 45.68%. The unedited starter gave 37.50% on all graphs.
[Screen](assembly.py), 23,976 starts. Inspection of pooled practice
features suggested exact matching can waste evidence. Those trials
are exploratory. None enters the new fit.

## One learning rule, twice

Represent a program by six instructions with five categorical
fields each. For a Qwen program these are the repair slot number,
feature, sign, magnitude and gate. Ignore the constructor when
predicting. An optimizer consists of six nonempty subsets of these
five fields, represented as masks 1 to 31. For example, mask 6
compares feature and sign. When learning about an optimizer, its
source is the same six by five shape. Each row is then the five
membership bits of one mask. Summation makes instruction order
irrelevant at this level. Repeated masks increase weight.
The starting optimizer A0 repeats mask 31 six times.

For each observed program p let y(p) count wins minus losses
against its own comparison group, ignoring ties. For a field subset
m, add y(p) to a table entry for every instruction in p, keyed by
its fields in m. To rate a new program c, look up the entries at
each of its instructions and sum over its six instructions and
the optimizer's six masks. Unseen keys get zero. This is exactly

    score_A(c) = sum_p y(p) sum_{m in A} sum_{i,j} 1[p_i|m = c_j|m].

Grouping identical keys rearranges the finite sum. Because each
pair contributes opposite signs, a match count constant within
each group contributes zero. The procedure can transfer credit
through partial matches. It can also overcount common unrelated
features. All operations are integers. [Implementation](abstraction.py).

**Inside a project.** Each episode has six Qwen menus. To select
a solver on menu i, discard the learner and train from scratch
on the other five. Observe all 36 programs per support menu on
18 public scout cases, one start each. Rank within a menu by
hits then fewer remaining conflicts. Choose one of 36 on i
before any run on i, breaking ties by a shared seeded permutation.
Each fit excludes its own query. No state passes between fits.
Roles rotate, so these are dependent cases. A new solver trial
cannot merely copy a previously tested winner.

**Between generations.** Accumulate one new episode at each of
six visits. Every learner candidate earns the total solve count
of the above fresh fits over the prefix on independent public
jury graphs. Strong uses 18 per menu, noisy sees the first six.
These outcomes, grouped by visit, teach the very same algorithm
which learner revisions to try. The algorithm now takes learner
code instead of solver code. No graph outputs from a future visit
enter it.

At each visit draw six candidates per replacement count 1–6.
Resample that many slots in the installed program uniformly among
the 30 other masks, then sort it. Keep distinct multisets excluding
the incumbent. The number of slots drawn can exceed the final
multiset distance. The installed learner trains on all previously
tried revisions and their jury totals, relative to their own visit.
Try its highest-scoring candidate per count, first on ties. Also
test the incumbent. Select by current prefix jury total, first on
ties with incumbent first. This choice controls **both** the
next student training procedure and proposal ranking. The scalar
evaluator, sampling grammar and interpreter remain fixed.

* **Static** keeps learning and installing new student recipes
  but always uses A0 to train its proposal ranker. **First** uses
  its first adopted recipe to rank every later revision. Compare
  to **Self**, which uses each installed recipe.
* **Flat** uses independent full proposals regardless of current
  program, records the same scores and ignores the ranker. At
  deployment also measure A0, fixed masks (1,2,4,8,16,31), no
  feedback (first in the tie permutation), and the unedited starter.

## Public transfer and hard gate

Freeze all histories before six teaching and eighteen application
menus. Direct performance measures **retrained** students in three
new application episodes on the established shifted panels of
36 graphs per menu and 16 starts each. Score pass@1,4,16 and D*.
A valid witness passes a separate edge scan. Count success claims
by actual validity and abort on disagreement.

Repeat one level higher. In each of 48 reset tests provide six
groups of six learner programs (one per replacement count),
scored on the same separate teaching episode with 18 jury cases.
Each frozen teacher uses this evidence to select **one untested
learning program** from 36 separately drawn candidates in random
order. Exclude all programs the teacher trained on in that test.
The selected learning program must in turn
train a fresh selector on the new application menus. Measure its
returned solver on a second shifted panel of two graphs per rung
with one start. These 48 tests share episodes. Compute the exact
uniform expectation by averaging all 36 payoffs within each test.
The selection code never sees the payoff matrix.

Predict both final Self teachers beat initial, first adopted and
uniform expected higher-level performance by one percentage point
each. For direct performance require changed proposals, three
or more rising steps, two points at pass@1 and 4 and strictly
higher D* than **both** Flat and Static, pass@16 retention from
A0, and strict pass@1 wins over First, fixed mixed masks and the
starter. Both jury sizes must pass, with zero invalid claims.
A tie or miss fails. Require a fresh replication and review before
any Tier 2 work. No significance calculation on these correlated
observations. No private fixtures.

Each live arm buys six 36-candidate searches, seven full-prefix
learner tests per visit and the same public solver outcomes.
Discovery uses 36 calls of six Qwen samples, resets use 24 more.
Identical logical token, solver and graph budgets across live
arms, shared materialized tables and per-rule deterministic reuse.
Name and charge physical work separately. Sorting, memory access
and wall time can differ. No general speedup claim.
