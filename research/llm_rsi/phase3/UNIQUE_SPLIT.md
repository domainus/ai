# 36D · Construct the next SQL test

[Native writer](unique_split.cpp) · [interface](unique_split.py) ·
[exhaustive checks](../../../tests/test_rsi_phase3_unique_split.py) ·
[public pilot](unique_sweep.py). Same [SQL domain](UNIQUE.md).

## Isolate a true pair within one bit of optimal

Suppose an insertion fails and none of the known keys explain it.
Inside the equal columns let E be the m≥1 remaining possible pairs.
There is at least one true pair. With no promise on how many, there
is a constructive strategy finding one in at most

    ceil(log₂ W) ≤ ceil(log₂ m)+1  further tests,
    W = Σ_i 2^ceil(log₂ d_i).

Repeatedly remove a vertex of maximum remaining degree d_i until no
edges remain. Its star B_i consists of the removed edges. This orders
all m edges in blocks of nonincreasing positive sizes d_i. Each edge
joins its block's center to a later vertex. A test on the suffix of
remaining vertices at i fails exactly when some block j≥i contains a
true key. Only equalities within the original group are probed. All
other pairs there were ruled out.

Search for the **last** occupied block. Set block widths to powers of
two rounded up from d_i. They sum to W<2m. With at least two blocks
and h=ceil(log₂ W), every width fits into 2^(h−1). Their nonincreasing
dyadic widths tile a segment starting at zero. Each block starts on
a multiple of its width because every earlier width is a multiple.
So no block straddles the midpoint 2^(h−1), and there is a cut
with both parts nonempty and width at most that midpoint.

A suffix test at any such cut selects the side containing the last
occupied block. With the left side selected the right side is empty
of true pairs. With the right selected any keys on the left cease
to matter. Repeat on this contiguous sublist. Taking just endpoints
of right-side edges implements the same question because it includes
all those pairs, excludes every earlier center, and any discarded
later block contains no keys. The implementation chooses the most
even **edge count** among feasible cuts.

Once one block remains, no true pair joins two of its later neighbors.
Test the center with half its candidate neighbors and keep a positive
half or the complement of a negative half. This needs at most
ceil(log₂ d_i) tests. Each cut reduced the remaining width exponent
by at least one, proving the bound. The argument is independent of
n and of which additional edges are true. It also permits sparse
residual graphs after successful insertions.

No deterministic guarantee below ceil(log₂ m) works for all inputs
since a singleton truth could be any one of m edges. For the complete
six-column graph even four bits fail. The first question contains
choose(a,2) possible edges for a equal columns. Splitting 15 candidates
into groups of ≤8 requires seven or eight on one side and no such a
exists. Our W=8+4+4+2+1=19 gives five. This lower bound also applies
to randomized algorithms required to meet a hard limit with certainty
on each input, by intersecting the finitely many probability-one events.

This result is for **one** collision. It does not optimize the number
of tests to synthesize a whole schema. A clean split can waste a chance
to learn about keys outside the group.

## Prospective public comparison 9100

The independent 36A reviewer suggested three static challenges. Use
the same 1,024 fresh 11-column schemas per k=3–6, 16 tapes and 22
queries each, with exactly the [36A metrics](UNIQUE.md). Preserve the
same end decoder in every arm. These are fixed algorithms.

* **Balance**, **Short** (10B−3V) and **Review**
  (`-3VZ-1NZ+1SZ+1LZ|`) rank the original 16 offers.
* **Exhaustive** implements the reviewer's main control. Among all
  useful masks, with no unresolved clauses prefer a number of open
  pairs closest to min(7,open/2). Otherwise take the first smallest
  unresolved clause C. Maximize 4x(1−x)−.5b for x the fraction of C
  tested and b the number of additional open pairs. Break ties with
  the trial tape. **Offered** uses the same rule among 16 offers.
  These tie and sampling choices need not match the reviewer's.
* **Stars** uses Offered outside a focus and constructs a single split
  inside, continuing until that key is isolated or time runs out.
  **All Stars** instead starts each focus with the exhaustive rule.
  Ties for maximum degree use the tape. No other unresolved clause
  can accumulate under these nested clean tests.

Forecast Exhaustive will advance D* to five or higher with pooled @1
more than .025 above Balance. Expect both compact scores to beat
Balance @1. Predict Stars crosses .50 at five and beats Offered @1
by more than .025. Require Stars within .02 of Exhaustive @1 or
better while inspecting fewer candidate slots than Balance. Any
miss fails the forecast. Report elapsed time, calls, mask slots and
all retry rates. Slots count each offered mask once, including before
any rejections internal to the 16-offer generator. They do not price
the work of building a star plan. No training or private access.
