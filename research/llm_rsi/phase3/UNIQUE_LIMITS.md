# 36D–E · Review limits

Gemini 4 Neon reviewed `42df8324` independently. It reproduced the
isolated-key depth bound, orbit-count identity, and fixed-tape i.i.d.
mixture certificate. The restricted guarantees survived. Four limits
matter to the interpretation.

* The greedy star splitter is not optimal on every graph. On the four
  edges 01, 12, 13 and 04 it needs three queries in the worst case.
  Start with columns 0, 1, 4 and the two resulting pairs of candidates
  each take one more query. Added that executable witness. Corrected
  the SQL simulator test to use the first smallest pending clause and
  remove duplicates in insertion order, as the locked C++ does.
* The best blend of five specified trees cannot rule out a better
  fixed planner. The reviewer varied group size with remaining budget.
  The independent full-tree [36F census](UNIQUE_VALUE_RESULT.md)
  already gives a stronger fixed @1. Review's approximate policy
  comparisons have no preserved tapes here and are not study results.
  Offer slots omit mask retries and construction work.
* The prospective fresh-tape check compared pooled scores. Rung errors
  may cancel. For within-orbit success p(T) on tape T, independent
  fresh tapes give 1−(1−E p(T))^r ≥ E[1−(1−p(T))^r] by concavity.
  Strictness requires variation and r>1. The single-tape census only
  integrates over column names. Even a fixed schedule of different
  trees across attempts can beat i.i.d. mixing. The product of failure
  probabilities is at most their arithmetic mean to the r-th power.
* The orbit implementation is deliberately limited to six edges. The
  reviewer counted 285 cumulative orbits through seven edges. The
  current one-byte identifier cannot represent that many classes.

These qualifications leave all public runs, receipts and original
decisions intact. No hidden inputs were used.
