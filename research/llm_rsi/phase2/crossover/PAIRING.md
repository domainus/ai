# Do both panels pick the same wrong draw?

**Pre-run descriptive addition.** No change to the three [registered
tests](PLAN.md), their uncertainty rules or the GPU operator. None of
the following contrasts is a promotion criterion or an additional test.

The partner can accept just as many errors on entirely different
programs. Suppose both students make wrong winners under their own
teacher on the first 192 groups per generator and under their partner
on the next 192. P makes wrong winners under both on the first 192.
The initial policy has none. Take certain admissions or abstentions
throughout. Then $D=T=P=.025$ even though no wrong winner on A or B
is common to both panels. Thus $T$ measures **marginal** risk. The
magnitude of $P$ does not identify a mediated fraction of the effect.
Replacing a worked example can even change the number of tokens in
the loss denominator for the entire optimizer batch.

## A paired diagnostic

For each of 0, A, B, P, share the permutation of the eight draws and
the ternary coin at each draw between the panels. This changes no
panel's marginal law. Let $C_i$ be the probability both select the
**same index** and that index is wrong. Identical program text at
different indices counts as different. Sharing the coins removes one
source of disagreement. It specifies a coupling and has no claim to
be how two independent services behave.

A matching winner must be the first index accepted by **either** panel.
An earlier acceptance by even one would change its winner. The first
such index matches exactly when accepted by both. Write $h,l$ for
the larger and smaller vote counts on each candidate. Define

* $a$ as the count with $h=3$, and $b$ as the count with $h=2$.
* $u$ as the wrong count with $l=3$ plus one third of the wrong count
  with $h=3,l=2$.
* $v$ as the wrong count with $h=l=2$.

Use the [registered sum](PLAN.md#exact-count-and-uncertainty-calculations)
with these four inputs. Indeed, $h=3$ guarantees inclusion in the
union regardless of the coin, so the conditional weights of a wrong
match are $1,1/3,0$ according to $l=3,2,<2$. For $h=2$, survival in
the union determines the coin. Both panels then admit iff $l=2$.
Linearity gives $C_i$. A fractional $u$ requires $a\ge1$ and hence
$b\le7$, so the same integer scale $L$ works.

Report each $C_i$ and the difference $(C_A+C_B)/2-C_0$ alongside
$D$ and $T$. Subtracting this difference from either excess leaves
the change in its own unmatched wrong winners. These differences
can have either sign. Retain the two panels' vote counts and public
correctness for each candidate grouped by policy, seed and arity.
This allows a separate replay without any logits or weights.
