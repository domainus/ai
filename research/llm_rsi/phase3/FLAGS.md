# 29D · Count the successes, then decide how to improve

[29C](MIRROR_RESULT.md) omitted a free signal. The student sees
which searches succeeded. Can a self-revising planner do much
better than keeping the signed hit counts balanced?

## Conditioning on observable history

Keep the four doses and the tilted example. Permit a policy to
choose dose and sign from earlier hit flags and private scalar
coins. It may choose arbitrary scalar weights after all flags.
It cannot see directions, residual magnitudes or search costs to
make these decisions. Independent new boards at each step imply
that, conditional on a realizable flag/action path, successful
records are independent with their corresponding conditional
laws. Indeed the likelihood factors into the predictable policy
probabilities and the per-step flag probabilities times each
record law conditional on that flag. For fixed actions and flags
the policy factors are constant in these records.

For each success set $q=\mu/P$, $a_i=q\sqrt r$,
$b_i=\tau q\sqrt{1-r}$, and $v_i=1-q^2>0$. Omitting failures,
the conditional risk is
$(1-t\cdot a)^2+(t\cdot b)^2+\sum v_i t_i^2$.
Put $A=\sum a_i^2/v_i$, $B=\sum b_i^2/v_i$,
$C=\sum a_i b_i/v_i$ and $J=A-C^2/(1+B)$. Substitution gives
$$
 t_i=\frac{a_i-b_i C/(1+B)}{v_i(1+J)},\qquad
 \text{best reduction}=\frac{J}{1+J}.
$$
Indeed $t\cdot b=C/[(1+B)(1+J)]$, $t\cdot a=J/(1+J)$, so the
gradient vanishes and evaluating gives the displayed result.
The positive diagonal makes this the unique minimum on hits.
At fixed dose with $k$ successes only the signed count affects
$C$. The law of $k$ is binomial regardless of sign policy.
Changing sign after each success minimizes $|C|$ for every
possible $k$. This proves optimality at fixed dose in this class.

For an upper bound on **all** flag policies delete the penalty
$C^2/(1+B)$ and keep just cumulative $A$. With $j$ attempts
left and $x$ the current $A$, the relaxed optimal reduction is

$$
 F_0(x)=x/(1+x),\qquad
 F_j(x)=\max_i\{(1-P_i)F_{j-1}(x)+P_i F_{j-1}(x+a_i^2/v_i)\}.
$$

Condition on the next independent hit. The relaxed reward depends
only on the sum, hence conditioning on other prior flags or mixing
actions cannot improve the maximum. This gives the recursion by
induction. Use a count tuple per dose to avoid a floating state
key. Zero information is dominated by trying any nonnegative
increment. A numerical bound using *estimated* moments only applies
to that plug-in model. It is not a confidence limit.

## Forecast and fresh test

[8511 estimates](innovation-8511.json) predict .47803 (single
sign), .61321 (16 attempts per sign), .63003 (switch after a hit)
for 32 attempts at 1/3 novelty. The relaxed upper bound .63232
(round up) differs from the last by less than .0023. This removes
the incentive to train a more complex dose scheduler on this
one setting if the moments are reliable.

Use only the 29C **calibration** statistics to fit the three rules.
Estimate $a^2=(W+C_{\rm cross})/(2P^2)$ and
$b^2=(W-C_{\rm cross})/(2P^2)$, taking positive roots before the
requested sign. The orientation assumption is as in 29C.
Test on 512 new groups at key 8522 and novelty 1/3. Generate two
independent banks per group, each with 32 opportunities, one for
each sign. Every planner sees exactly one outcome per time step
with the sign determined before that step. Each has 32 searches
at cap 64 and the same starting bank. No access to the unused
bank during decisions. Also score fixed-weight balanced classes
from the previous fit. Require the three achieved reductions to
match the forecasts within .05 each, and switching to improve by
at least .08 over one sign and .02 over the fixed-weight balanced
rule. The difference from 16 attempts per sign is descriptive.
No control with raw board access, no private data or LLM call.
