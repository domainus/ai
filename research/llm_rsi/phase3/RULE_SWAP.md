# 43D · Do we have to inspect the new compiler?

[43C](CARRYWORD.md) exhibited chains of hidden requirements. Start
with a *full* 96-rule extension instead. To change one installed rule
we must take it out and add another. We can measure **every** such
exchange exactly before moving. The question is whether we need to
repeat that measurement around the changed compiler.

## When new measurements carry no new information

Fix a program and a deterministic terminating compiler. Let \(V(x)\)
be minus the output length when the optional rules have binary
settings x. At a current x measure
\(d_i=V(x^i)-V(x)\) and
\(M_{ij}=V(x^{ij})-V(x^i)-V(x^j)+V(x)\)
for distinct flips i,j. Set the diagonal to zero. For a set of changes
with indicator z the quadratic prediction is

\[
 V(x)+d^T z+\tfrac12 z^T M z.
\]

It is exact through any two flips, including every exchange. At
another setting y let a mark differences from x and put
\(S=\operatorname{diag}(1-2a)\). The predicted responses around y are

\[
 d'=S(d+Ma),\qquad M'=SMS .
\]

Indeed new changes z act on x as a+Sz, with no quadratic diagonal.
These maps compose exactly, regardless of prediction quality. For a
fixed program this gives the **true** responses at every y exactly
when V has multilinear degree at most two. Sufficiency follows by
substitution. For necessity, exact first responses determine all
edge differences on the cube and therefore V up to a constant. Values
with three or more flips enter only through the higher differences.
For example a signed three-tile chain in 43C returns zeros for both
tables at the empty setting but gives a nonzero interaction between
the last two switches after installing the first. The same identities
hold for sums over a fixed sample. Changing the sample adds another
source of variation.

Consequently, if no relevant interactions above order two exist on
each practice program, collecting every new table at the initial
setting and transporting it is indistinguishable from collecting at
the current setting. This applies even if the optimizer changes
adaptively, provided it uses only those tables, coupled randomness
and the same whole-slate tests. Couple the first visit, then induct.
It concerns the information in the tables. It says nothing about
how many operations a measurement costs.

### Exact sparse implementation

A run reads an optional switch when its left side matches a suffix
and the rule could take priority. Record disabled matches as well as
the rule that actually fires. A switch the run never reads has no
effect. If changing two switches alters the path, one of the two
must be read on the original path before the first divergence.
Replay each read switch once. For any pair with just one initially
read member, start with it. For two read members start with the one
whose index is higher. Replay both only if the other is read on this
new path. Otherwise the double result equals the single result.
The latter shortcut can still imply a nonzero interaction.

Thus on one word with d switches, of which a were read, we need one
base run, \(a\) replays of individual switches and at most \(\binom a2+a(d-a)\)
joint replays. The cost is lower when few new reads appear.
[toggle.cpp](toggle.cpp) applies this separately to each word.
[Tests](../../../tests/test_rsi_phase3_toggle.py) compare the results
with actual compilation, including shorter competing suffixes, both
signs of a two-switch dependency and a missing three-way dependency.

## Public screen · keys 9207–08

Development 92306–09 compared repeated pair measurements and short
exchange schedules. Pair interactions on separate small batches
correlated less than single effects on every alphabet. Fresh juries
could erase earlier gains. The comparison below therefore accumulates
the jury and includes a simple linear competitor. This is a test of
headroom under exact public feedback. All four procedures are fixed.

* Draw 576 seven-wire programs of 72 gates for each build. Take the
  160 most frequently encountered extra four-wire patterns against
  the starter from [43B](FORGE.md). Use a seeded tie order. Start
  with the top 96. All patterns already have exact matrix proofs.
* Six rounds each add 128 fresh nine-wire programs for local tables
  and 128 separate programs for jury tests. Each set splits evenly
  between uniform and walking gates, 160 per word.
* **Pool** takes a table at the current setting and averages all
  past tables after translation. **Start** always measures at
  the initial setting, then does the same. **Current** uses just
  the current table. **Linear** averages only the signed first
  effects. All receive the same draws. Linear computes the second
  differences for accounting but ignores them and could run cheaper.
* Each proposes staying and six greedy sequences of disjoint exchanges.
  Use the translated mean first gains plus either zero or half the
  signed initial pattern counts. Multiply the pair gains by 0, 1/4 or
  1, giving six paths. Linear uses six count multipliers from 0 to 2.
  At each step pick the unused exchange with the largest predicted
  incremental gain. Offer the prefixes of length 1, 4, 8 and 12.
  Compile all 25 options on the accumulated jury, including duplicates.
  Pick the shortest total output. Keep the incumbent on an exact tie.
* Use 16 independent builds for each of ac, ad and abd. Grade the
  starting compiler and all snapshots on the same fresh 13- and
  19-wire public draws, with the 9-wire monitor kept separate.
  [43B scoring](forge_read.py) measures the chance of shortening a
  program by at least 6% relative to the starter, D* at 50% and
  mean gate savings. Every output gets a symbolic check. A build
  is the unit of retry. These are public tasks on familiar families.

For Pool to warrant a learned extension, require three new @1
records of at least half a point, a final new record, gains of
2/1/1 points at @1/4/16 over all three alternatives, better mean
compression and a higher @1 rung. Logical panels and ballots match.
The number of real replays can differ. This screen does not test
language-model proposals or a learned update.

## Result · the extra information did not win

| Fixed builder | @1 | @4 | @16 | D* | Mean gates saved | Monitor gap at @1 |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 41.75 | 58.37 | 70.31 | 5 | 5.73% | −4.14 |
| Start | 45.82 | 63.89 | 76.39 | 5 | 6.12% | −5.50 |
| Current | 45.10 | 62.81 | 76.04 | 5 | 6.04% | −5.12 |
| Linear | **46.93** | **65.01** | **77.43** | 5 | **6.23%** | −7.02 |
| Pool | 46.76 | 64.75 | 76.74 | 5 | 6.20% | −6.69 |

Rates are percentages. Gap is the 9-wire success rate minus the
pooled 13/19-wire rate in points. It describes distribution shift.
The symbolic verifier found zero invalid outputs across 359,424
compilations. D* measures integer percent saved, so better average
compression can leave it unchanged. A retry can choose a different
compiler per program. The retry advantage cannot be attributed to
any one installed compiler.

Pool set four records of at least half a point in visits 1–4. It
reached a new high at the final visit. It still trailed Linear on
all three retry rates and mean savings. Linear had a wider selection
of count multipliers and proposed 131 distinct slates summed over six
visits on average, against 122 for Pool. This shows a fixed method
can match the observed growth. It does not isolate a negative causal
effect of adding interactions. No learned extension passed the entry
criterion.

Each build used 576 menu scans, 768 base runs and 67,200 jury
compilations. Pool made another 7,167 single and 40,963 double
replays on average. Across the four methods the latter ranged from
40,538 to 40,963 on average. Even 40,963 is under 0.42% of brute
force (768 × 12,720). Analysis and scoring are outside these counts.
Elapsed time for all 48 paired builds and grading was 106 seconds
with seven processes. Startup and shared caches make small wall-time
comparisons unreliable.

[Output lengths, masks and work](rule-swap-9208.json) ·
[runner](rule_swap_trial.py) · [policy](rule_swap.py).
The public check reconstructed each of the 1,200 non-base banks
from its saved mask, regraded every output and independently counted
the k-subsets with at least one success.
