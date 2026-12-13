# How much search should an improver do?

Side analysis for [4B](ABSTRACTION.md) during public discovery,
outside the launch hash. No change to the live run or its gate.
Use only the common tables. Is a more selective teacher still helpful
when its student is already searching hard?

**Predictions before seeing shifted outcomes.** For each final Self
teacher, compared with picking a uniformly random learning program,
predict better performance on the teaching exercise when ranking
all 36. Predict a smaller lift on the actual new problems, measured
in percentage points. Predict a positive application lift from 1 to
4 teacher candidates and a loss from 4 to 36 when the student uses
all 36 solver choices. These are new exploratory predictions, not
criteria for moving to a sealed test. The exact curve can disagree
with a single sampled shortlist.

## Single level

Fix all scores, the tie order and all realized external utilities.
Rank the n candidates worst to best by the score with that tie order.
Write u_i for the utility at rank i, numbered from 1. Draw a size m
subset uniformly without replacement, independently of the scores.
Return its highest-ranked member. The number of such subsets with
winner i is C(i−1,m−1) by choosing the other entries below it.
Thus the expected utility is

    V_m = sum_i W_mi u_i,   W_mi = C(i−1,m−1) / C(n,m).

These weights sum to one by partition. No calibrated probabilities,
independent errors or exchangeable utilities are needed. The curve
conditions on this finite bank and these external starts. It does
not predict an enlarged bank.

Write d_j = u_{j+1} − u_j. Add d_j to u_1 when the maximum rank
exceeds j, an event with probability 1 − C(j,m)/C(n,m). Subtraction
at successive m and C(j,m+1) = (j−m)C(j,m)/(m+1) give

    V_{m+1} − V_m = sum_{j=m}^{n−1} (n−j) C(j,m) d_j / [(n−m) C(n,m)].

The numerator gives the exact sign test. In particular the last
increment is d_{n−1}/n. At m=1, j(n−j) pairs straddle each gap,
so the first increment is sum_{i<k}(u_k−u_i)/(n(n−1)).
Agreement on average can coexist with a loss on the last step.

**Sign changes cannot increase.** Comparing successive differences,
ignore all zeros. The number of reversals as m rises is no greater
than that in the rank-ordered differences d. To prove it form

    P(z) = sum_{j=1}^{n−1} (n−j) d_j z^j.

The numerator above is the coefficient of z^m in P(z+1). Replace P
by P + P'/h for positive integer h. Each new coefficient k is the
old coefficient k plus (k+1)/h times the next. A nonzero sign in
the new list therefore has a witness of the same sign at k or k+1
in the old list. Those witness indices are nondecreasing, and
strictly increase across sign changes. Thus one step cannot add
changes. Repeat h times. By the binomial expansion the coefficient
of derivative order l is C(h,l)/h^l, tending to 1/l! at fixed l.
There are only finitely many derivatives. Expanding the monomials
shows the limit polynomial is exactly P(z+1). Every finite chain
of nonzero alternating signs in the limit must occur for large
enough h, proving the bound. Dropping coefficient 0 and multiplying
by positive normalizers preserve it. In particular a single peak
in the rank means allows at most one change, from rising to falling.
For the direction, once the numerator is nonpositive, the next
weights multiply the previous ones by (j−m)/(m+1), nondecreasing
in j. This gives at least as much relative weight to all the later
nonpositive terms as to the earlier positive terms. The claim
applies to pooled data with **common n** by first averaging u by rank.

## Two levels

For each of 48 teacher tests, sort its 36 learner candidates by
the teacher. For each such learner, on each new application menu,
sort its 36 solver choices by that learner's prediction. Let U_ij
be the mean external utility at these two ranks, averaging menus
and tests after sorting, with roles held fixed. For independent
uniform subsets of sizes m and k at the two levels,

    V(m,k) = W_m U W_kᵀ.

This follows by conditioning first on the winner at the upper level.
The learner fits from the same examples at every width. The sampled
subset changes only the final choice at each level. No additional
program, test or certificate is generated. This is a substitution
on already observed outcomes, without access to the original
verifier's internal state.

Increasing both widths need not be complementary. Taking differences
in m and k in either order gives the same positive weighted sum of
the mixed differences

    U_{i+1,j+1} − U_{i,j+1} − U_{i+1,j} + U_{i,j},

using the two single-level factors above. A common sign of these
differences suffices for the same sign of every adjacent interaction.
Here k=1 averages the entire solver bank independent of learner,
so every teacher is tied there. Use the rectangle with widths 4 and
36 for a nontrivial check. Also separate an improved teacher from
the benefits of search itself by comparing final, initial and
first-adopted teachers at the same widths.

Check the predicted exercise lift by scoring every pending learner
on the same six teaching menus after all proposals are locked.
This diagnostic tests credit transfer inside the teaching environment.
It cannot stand in for the fresh application. Record these extra
logical lookups separately. The actual live teacher remains blind
to those results.
