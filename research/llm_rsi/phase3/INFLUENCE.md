# A test for a real change to the update rule

We can remove the solver, the archive and every fitted coefficient
from the [questions experiment](LESSONS.md). The algorithm that
converts future feedback into rankings still remains. Can two versions
of that algorithm actually make different decisions?

Fix support code and a query pair A, B. Stack the answers of the
support programs in the rows of X and put d = answers(A) − answers(B).
For each menu of seven programs let P have block 7I − 11ᵀ, where 1
is the all-ones vector. The update from zero on credit vector y
produces XᵀPy, so the score margin is

    margin(A,B) = dᵀ Xᵀ P y = hᵀ y,     h = P X d.

**h is the change in margin per unit of feedback on each example.**
Its coefficients sum to zero within each menu, and depend on neither
task scores nor weights from previous generations. Permuting questions
or flipping the names of their two moves leaves h unchanged. A zero
vector makes the pair inseparable. Both the integer responses and the
old and new vectors can be reconstructed before collecting any rewards.

Two nonzero vectors give the same weak ranking for every real credit
vector exactly when one is a positive multiple of the other. Sufficiency
follows by scaling. For necessity, divide each by its norm and take
y to be the first normalized vector minus the second. The two margins
have opposite signs unless the normalized vectors coincide. Both
vectors already have zero menu means. For integer h one can check
positive proportionality with a positive dot product and exact equality
of its square and the product of squared norms. A mismatch establishes
the capacity to change a comparison. It does not guarantee a different
winner or a feasible credit vector from actual games.

## How much noise can change the top choice?

For a winner A and alternative B with h ≠ 0 the least uniform bound
on real perturbations of the **36-start aggregate credits** needed to
reach their tie is

    r(A,B) = margin(A,B) / sum_i |h_i|.

Indeed a perturbation bounded by r can lower the margin by at most
r times that sum. Setting each coordinate to −r sign(h_i) attains it.
Take the minimum over separable alternatives for the infimum radius
that can change the chosen program. On the boundary the first-index
tie rule matters. A later alternative may need a strictly larger
change. If all pairs have h = 0 the first program always wins.
One altered start per support program changes each aggregate by at
most 16. Thus radius strictly above 16 guarantees preservation under
any such changes. The converse need not hold for discrete, bounded,
coupled scores. Stability is separate from solving the graph.

[Exact diagnostics](influence.py) distinguish possible changes to the
update, observed changes to the learned choice and their realized
payoff. They do not enter the search or the public advancement gate.
