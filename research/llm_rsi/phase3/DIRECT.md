# 31B · Can a static collector buy the same gain?

[31A](CONTRAST_RESULT.md) · [estimator](contrast_static.py).
Follow-up prompted by the independent critic. Keep the public response
law, prior G0, exercise seeds, and the four final Live and Greedy
programs at 8701. Use a fresh reset panel at 8703. No language model
calls. This is a challenge to the mechanism, not a second independent
training trial.

The earlier hand rule with a changing teacher reached 27.93% Blind
pass@1. I predict a fixed teacher with 15 readings and a joint fit,
without knowing the active tests, will beat Blind Greedy at both @1
and @4, even with a cap of 2,880 vector readings.

For $t=5,11,15,23$ vector readings in the **same** bank per exercise,
follow with one diagnostic in an independent bank. The solver keeps
the G0 kernel throughout. Take the first $3456/(1+t)$ worlds or
$\lfloor2880/t\rfloor$ worlds of that roster. The second schedule
never exceeds either the original 2,880 aggregate measurements or 576
diagnostics. At 5 this recovers the original 576-world fit plus jury
tape. Reuse exact prefixes within a schedule.

For a fixed source correlation $c$, current squared alignment $X$,
and G0 step 3, resolve the response along the axis and perpendicular
to it. Expected squared numerator in the next alignment is
$(1+3c)^2X+1.5/d$. Expected squared length is
$2.5+((1+3c)^2-1)X$. This ratio is a heuristic, not the expectation
of the ratio. Near zero the slope ignoring $1/d$ is about 1.82 at
$c=1/\sqrt7$. Longer exercise sequences can raise the diagnostic
signal by more than the sample reduction costs.

Compare the old pooled moment with two joint fits. Estimate strength
as $\sqrt{(\|s_i\|^2-96\sigma^2)_+}$, $\sigma^2=1/(6d)$. Multiply
each world's paper by this estimate before computing the moment and
choosing a test per band. Also report the same method given the active
test identities only. Fit on the original individual papers:

$$\min_{a_i\ge0,w} \sum_i\|s_i-a_i p_i\|^2
   +\sigma^2\sum_j d_j\|w_j\|^2,\qquad p_i=1+H_iw.$$

Here $d_j$ is a band size. Absorb the unknown strength and normalization
into $a_i$. For fixed $p_i$ the minimizer is $(s_i^T p_i)_+/\|p_i\|^2$.
For fixed amplitudes the half-gradient is
$\sum_i a_i H_i^T(a_i p_i-s_i)+\sigma^2 D w$ with diagonal $D$ repeating
the band sizes. Divide by $96\sum_i a_i^2+\sigma^2 D$ elementwise.
Backtrack up to 12 halvings including the unhalved step, reprofile the
strengths at each trial and keep strict decreases. Stop after 24 moves
or a failed line search. This practical fit has no global optimality
claim. It spends extra local computation. Only the observation budgets
and deployment solver are matched. Report every length and comparison.
