# 35A · When a solver can teach itself from single-field tests

Public SQL model of [34F](WRITE.md). A word sets n binary fixtures.
The correct values are shared. A report is a set of k distinct fields.
A report passes iff every included bit is correct. The teacher gets
only the number of **passing** reports among m. A scan buys the score
at its starting word and one trial flip per field, in some order.
Adopt strict gains immediately. A tie supplies no label. A strict
loss certifies the original bit, a gain the replacement. The initial
score may be carried between scans. No incidence or client feedback.

**Two separations.** A stronger starting guess can move a teacher
through a sharp transition in how much it can certify. Even at
fixed starting quality, the order can affect the training data
without changing the expected solver score. These are laws of a
fixed protocol. Recursive gain requires a separate intervention.

[Integer implementation](peel.py) · [exhaustive checks](../../../tests/test_rsi_phase3_peel.py).

## 1. What a differential test actually measures

Let E be the wrong fields and R the reports. For partial credit
sum η to the number of errors per report, with 0 ≤ η < 1 and
0⁰ = 1. The exact pass count uses η = 0. If i occurs in a
report, flipping it changes the term by

    (2·1[i in E] − 1) (1−η) η^|(E minus i) intersect report|.

Sum over all reports containing i. Every nonzero term has the same
sign. A common-base sweep with exact passes therefore counts
k·(#passing) + (#one error) witnesses, allowing repeated fields.
Positive η exposes all included fields in exact arithmetic. Our
counting laws below are for η = 0. They require exact scores on
the same portfolio under both choices. Different unknown fixture
values across reports could cancel signs.

At zero, the teacher can remove an error precisely when some
report contains just that error. Once clean, a report stays clean.
After any fixed number of complete scans, immediate updates have
removed at least all the errors and certified at least the labels
obtained by the same number of simultaneous sweeps. Induct from
the same word. Every report witnessing a correction or a correct
label at the start of a simultaneous sweep still witnesses it
when visited in the serial scan, unless the correction has already
been made and certified.

Call a subset S of E stopped if no report intersects S exactly
once. No tested field of such an S can be the first member
removed. Unions remain stopped since a singleton intersection
of a union would give one in some member. At termination the
remaining errors form the largest stopped subset. It is independent
of order, with at most |E| changing scans and one final scan
without a correction. All and only fields on terminal passing
reports are then certified. Each earlier strict change made its
witness report clean. Each loss already had a clean witness.
An absent field may be correct but uncertified. Multi-field
experiments can defeat this obstruction.

## 2. A sharp order rule and its limit

Condition on arbitrary side information, including a frozen starting
word. Assume independent field errors with known probabilities pᵢ,
and a fresh, independent, permutation-invariant joint collection of
reports and clients. A teacher must visit each field once. It may
adapt the order using its earlier trials and any aggregate scores
(including the initial score) but gets no other observations.
The objective is the number of distinct certified fields.

**Order law.** Test in decreasing pᵢ. This maximizes expected labels
even against adaptive orders. In fact the count first-order
stochastically dominates all alternatives. Every admissible order
has the same
law for the final number of mistakes and for the number of clients
passing. The latter statement concerns counts after one scan,
not which fields were taught. Ties and probabilities 0,1 are allowed.

At any realized history before choosing the next field, first
compare two deterministic suffixes differing by one adjacent swap.
Pair worlds by interchanging the two as yet unvisited field names
in both the error set and all report sets. The prefix, trials,
decisions and aggregate scores in these worlds coincide. The
remaining errors on unvisited fields are their original errors.
Exchangeability and independence give paired relative masses
pᵢ(1−pⱼ) and (1−pᵢ)pⱼ for the two mixed cases. This comparison
does not require posterior independence. A zero prior mass gives
zero weight, without division.

In each mixed world, visiting the wrong field first does not
change its correction, since visiting the correct one cannot
change the word. It weakly increases the chance of certifying
the correct field, then leaves the same state for the fixed
suffix. The paired world reverses the difference under the swap.
Both-correct and both-wrong worlds cancel in relabeled pairs
of equal weight, including when the two errors interact. So sorting
a fixed suffix weakly improves expected labels and leaves the
distribution of terminal counts unchanged. To include adaptive
policies induct backward on the remaining length. After **any**
first choice and observed history the rest can be sorted by the
same original p values. This gives a fixed suffix after each first
choice, to which the swap argument applies. For terminal counts
apply the same induction to indicators of each possible pair
of counts. For labels use any increasing utility of the total
(in particular each upper-tail indicator). Earlier labels have
the same count in the paired histories. The mixed-world comparison
still has equal and opposite changes in utility. This also works
conditional on any given number of initial errors of positive
probability. Relabeling preserves that number. Randomized choices mix these cases.

Without independence of the bits the terminal-count invariance
still holds for **adaptive** orders under independent symmetric
reports. Condition on the full starting error set as well as the
history. In a mixed swap the final word is identical within the
same world. For two wrong fields relabel them within the error set,
which preserves that history and the conditional distribution.
Use the same backward induction. This part applies to client and
error counts. It gives no rule for maximizing the labels under
an arbitrary correlated prior. Without symmetric
reports even the count conclusion can fail. With errors a,b,
correct c, reports {a,c} and {a,b}, order a,b,c fixes both
and b,a,c leaves b. Conditioning on earlier probes from related
service pools is a real reason the symmetry may fail.

## 3. Exact finite transition at closure

Condition on **any** e starting errors, independent of the new
portfolio. Draw m distinct uniform k-sets without replacement from
N = C(n,k), m < N. A client is uniform among the N−m remaining
sets. Write all out-of-range binomial coefficients as zero.

Let A(h,r,t) count portfolios of t edges on h correct and r wrong
fields which remove all r errors by closure. To have residual S of
size s among the r, partition edges into

* P = C(h+r−s,k) edges avoiding S,
* s·C(h+r−s,k−1) forbidden singleton edges,
* B = C(h+r,k) − P − s·C(h+r−s,k−1) edges meeting S at least twice.

Only the first class can ever remove an outside error. The second
must be absent. Edges of the third class cannot pass. Thus the
number ending at residual size s, with j passing reports, is exactly

    D(s,j) = C(r,s) C(B,t−j) A(h,r−s,j).

For s = 0 this gives the unknown A(h,r,t) at j = t. Subtract
the sum over positive s from C(C(h+r,k),t) to get A in order
of increasing r. The base A(h,0,t) = C(C(h,k),t).
Use h = n−e, r = e, t = m. Divide counts by C(N,m). Conditional
on a cell the client passes with probability (P−j)/(N−m),
subtracting already tested successes. Every corrected error has
a clean witness. To count uncertified initially correct fields
outside S, mark one of h and exclude it only from the j clean
edges. Subtract

    h C(r,s) C(B,t−j) A(h−1,r−s,j)

from (n−s)D(s,j) to obtain the total certified fields in that
cell. Omit the subtraction if h = 0. Coupling nested error sets
on the same reports proves client success is nonincreasing in e.
Any stopped subset of the smaller set is also stopped in the larger.

For n=64, k=8, m=32 the expected disjoint client pass probability
after closure falls from .60883 at e=23 to .45548 at e=24. This
brackets the 50% threshold exactly. The 20 and 28 error cases give
.89778 and .04291. This calculation conditions on the number of
initial mistakes. A mean error count alone cannot be substituted.

## 4. Exact one-scan law

Fix the starting flags in visit order before seeing the uniform
portfolio. Generate counts by z to the number of sampled edges,
keeping degrees through m. Start with polynomial U=(1+z)^N.
After i wrong-field visits track separate polynomials per number
r of corrections. At the next wrong visit there are
c=C(h+r,k−1) edges which witness a gain. These are disjoint from
all earlier tested **wrong-field** witness classes. Earlier ones
could not contain this unvisited error. Visits to correct fields
need no constraints, since we marginalize their results. Conditional
on any previous success/failure pattern, these c edges were free.
The failure child receives U(1+z)^(-c), the success child the
difference from U. Add children in the corresponding r and r+1
rows. Sum coefficients of degree m to get counts. Negative powers
use the coefficients from (1+z)F' = −cF, F(0)=1, hence
aⱼ = −(c+j−1)aⱼ₋₁/j. Truncation is exact.

Also propagate the sum W of passing sample edges over these
portfolios. Initially W = C(h,k) z(1+z)^(N−1), by marking one
clean edge. Split the old W as above. A successful correction
adds exactly the sampled edges of this free class. Add
c z U/(1+z) to its child, marking any one such edge. In the
last rows C(h+r,k)U−W then counts unused passing edges.

For a tagged initially correct field, track V, counts with no
clean witness for it so far. Initially exclude C(h−1,k−1) edges.
Failure uses the same factor as U. Success must exclude exactly
the d=C(h+r−1,k−2) edges of this class containing the tag, while
still requiring some witness. Multiply V by

    (1+z)^(-d) − (1+z)^(-c).

If h is zero there is no tag. At each depth i the uncovered
tag count is the sum of degree m coefficients in V. Subtract
from C(N,m) to obtain the number of portfolios certifying a
correct field visited just after i wrong ones. Use the actual
ordered flags. Add expected corrections for the wrong labels.
For the 23-error example one scan gives .06634 disjoint success
and 10.158 to 30.837 expected labels, depending on order. The
extremes put all errors last or first, which would require
knowing their positions. No such knowledge goes to a policy.
