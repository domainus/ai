# 16C · a fixed calibration rule that the earlier update cannot learn

Retrospective public theory. [Code](singleton.py) · [exact census](singleton.json)
· [preceding experiment](TEACH_QUERIES_RESULT.md). One useful change
was invisible to the teaching procedure. We can describe that failure
on the whole population without another model run.

## Two different quantities

A depth-h binary tree has at most H = 2^h leaves. With m candidate
profiles let V(m,h) be the largest possible number of singleton leaves
if any binary split is allowed. For m ≤ H, V=m by separating every
profile. For m > H at least one leaf contains multiple profiles.
Thus V ≤ H−1. Assign one profile to each of H−1 leaves and dump
the rest in the last leaf. This attains equality, including at h=0.

With thresholds only, a cut into a and m−a and h tests **including**
the cut can identify at most V(a,h−1)+V(m−a,h−1) singleton profiles.
Use this upper bound as a greedy score for every permitted cut. Break
ties by the smallest absolute mass imbalance, then the smallest
integer mask of ranks possible for that kernel, then kernel index
and increasing cutoff. A bit at j−1 denotes rank j. We call this
Capacity. Sorted ignores the upper bound but keeps this tie order.
Median uses only mass balance then kernel index and cutoff, as in 16B.
These are fixed algorithms. The score can overestimate what future
thresholds can achieve.

With a uniform posterior draw the average probability of guessing
the correct profile is the number of nonempty leaves divided by 12!.
Singleton frequency equals the number of singleton leaves divided by
12!. These differ even on the same tree. At 29 tests we obtain

| Algorithm | Leaves | Singletons | Singleton rate |
|---|---:|---:|---:|
| Median | 408,798,113 | 344,170,384 | 71.85% |
| Median, optimize last question only | 408,798,113 | 365,930,708 | 76.39% |
| Sorted | 409,208,078 | 344,796,952 | 71.98% |
| Capacity | 409,336,845 | 386,427,369 | 80.67% |

Changing the final Median cut affects 87,278,686 profiles, adding
21,760,324 singleton leaves with **exactly zero** change in mean
guess accuracy. Both old and new questions split a node into two
nonempty children. For b≥5, [the workload bound](SCHEDULING.md)
makes singleton frequency a ceiling on certified success. Neither
column predicts the success rate of a finite dispatch search alone.

## The update cannot see this improvement

Consider adding the final-cut variant to a committee containing
its parent. Even if we extend the language to express it, the variants
cast the same first votes on every 16B exercise. They lose together
after **every** group answer, even under Four. With incumbent-first
ties the pure final-cut change cannot displace that parent. The Full
payoff also agrees because the number of occupied leaves at each
depth is unchanged. This concerns the comparison interface. A separate
change that alters the first vote could also alter the last choice.

## Counting without sampling

Run `python -B -m research.llm_rsi.phase3.singleton`. The recursion
keeps the positive marginal support of every unresolved kernel.
Removing impossible edges cannot discard a completion. Adding none
cannot create one. Delete every forced row and its unique column,
and pack the remaining ranked columns in increasing order. Every
completion of the smaller array lifts uniquely by reinsertion.
Cuts on occupied bins survive with identical masses and order.
For Median preserve original row order. Sorted and Capacity may
sort remaining masks since deleting common zero bits preserves their
numeric order. Equal masks are interchangeable under relabeling.
Memoize by masks and depth, adding both children even when identical.

The original Median implementation rounds balance to millionths.
For these populations exact and rounded comparisons gave the same
counts. The independent GPT-6.3-Astra review used a separate C++
implementation with symmetric prefixes to depth nine and full
permutation partitioning thereafter. It reproduced each Median
leaf-size count and the final-cut change. It also reproduced the
logged 16B handoff upper bounds. The new Sorted and Capacity counts
are internal calculations. [Small exhaustive tests](../../../tests/test_rsi_phase3_singleton.py)
check the unrestricted bound, compressed vs literal Capacity through
six ranks and the specific missing 16B edit. No claim of a globally
optimal threshold strategy, new learning result or sealed evidence.
