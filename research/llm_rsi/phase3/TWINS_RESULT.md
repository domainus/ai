# 26B · Independent measurements recovered the sign and scale

**Public grading check passed.** Two independent streams per world
predicted linear alignment with the hidden transformation. The same
score can rank solvers incorrectly. Use the predicted directions
themselves for selection, and fresh solves for transfer.

[Lock](TWINS.md) f9dfa67 · [48 worlds](twin-check-8181.json) ·
[recount and counterexample](../../../tests/test_rsi_phase3_twins.py)

| Grader | Blind scale | Direct scale | Blind fraction | Direct fraction |
|---|---:|---:|---:|---:|
| Valid | .27472 | .27913 | .21613 | .22313 |
| Hand | .65713 | .65776 | .79139 | .79291 |
| Reverse | −.65713 | −.65776 | .79139 | .79291 |

The worst absolute errors were .00441 and .00699. Reusing Valid's
output as its own judge inflated agreement by .27371. Degree gave
positive cross scores for Valid and Hand and a negative one for
Reverse. The reversed score checks sign handling only. It duplicates
Hand's absolute error exactly. Estimates and comparisons share the
same samples and energy. To see why this matters, center each
output at the direct mean scale times $J$. Mean cross score minus
the squared direct scale is exactly the average inner product of
these paired residuals, by expansion. In a secondary split, estimates
from the first 24 worlds (.266, .646) differed more from the direct
values in the last 24 (.290, .669).

On 18,432 measurements per rule, Valid returned 2,417 witnesses and
recovered 1,007 intended assignments. Hand returned 4,713 and recovered
3,174. The raw gaps were 7.65 and 8.35 percentage points. Both used
the same 256-branch caps and computed all four message steps.
Valid used 4,376,049 branches and Hand 3,903,581. No model change,
client test or sealed evaluation. Public simulator diagnostics and
direct scores were in the same process. The estimators ignored them.
Recount tests remove the diagnostic fields and replace the truth
labels in a separate fixture. Run module
`research.llm_rsi.phase3.twins_audit` in a fresh output location
(13.93 s on this M5 Max).

## What the audit changed

An independent GPT-6.3 Astra reviewer found no failure in the
ideal scalar identity and supplied this geometric counterexample.
Let $K$ be another skew orthogonal map anticommuting with $J$.
In blocks of four use $J=I_2\otimes R$, $K=R\otimes
\operatorname{diag}(1,-1)$ for a quarter-turn $R$. Then $x,xJ,xK$
are orthonormal for every unit $x$. For $B=aJ+bK$ its score is $a$,
but its normalized prediction has cosine

$$
\frac{\rho^2+s^2a}{\sqrt{\rho^2+s^2(a^2+b^2)}}.
$$

Changing $(a,b)$ from $(.30,0)$ to $(.31,.60)$ raises the score
and drops cosine from about .899 to .505. Both obey the spectral
cap. By [search monotonicity](FRAME.md) even mean intended recovery
can fall. This is a geometric example, not a fitted candidate.

For a unit prediction $w$, replace the raw matrix comparison by
$\rho w\cdot x+s w\cdot(x B_2)/\tau_{B_2}$. For an independent
grader and a fixed correct nonzero scale, its conditional expectation
is $w\cdot(xQ)$ by the same scalar identity. A plug-in scale adds
error. Even mean cosine can miss changes in the tail of task
difficulty. Evaluate new problems after erasing the learned maps.
