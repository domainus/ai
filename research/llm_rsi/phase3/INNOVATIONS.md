# 42I · Learning which actions deserve credit

A teacher can make a gradient much less noisy while leaving almost
nothing for its successor to learn. This public diagnostic explains
why and measures the cost. It uses a fixed solver. It cannot show a
change in the solver's frontier.

## Why a second fit has no new population target

Fix a task and a stochastic solver. Let $Y$ be the exact binary
program verdict. Given the history before move $t$, the solver draws
$a$ with probability $\pi_t(a)$ and score vector
$S_t(a)=\nabla\log\pi_t(a)$. Allow any bounded teacher prediction
$u_t(a)$ for each possible move, fixed before drawing it. Pad a stopped
trajectory with zeros. Put

$$
d_t=u_t(a)-\sum_b\pi_t(b)u_t(b),\qquad
R_t=Y-\sum_{s>t}d_s,\qquad Z=Y-\sum_t d_t.
$$

Each $d_t$ has conditional mean zero. Thus $Z$ estimates success
without bias and $E[R_t\mid\text{prefix},a]=E[Y\mid\text{prefix},a]$.
With deterministic transitions and no further randomness after the
last move, taking $u^*_t(a)=E[Y\mid\text{prefix},a]$ telescopes to
$Z=E[Y]$. For any other teacher the exact conditional variance is
$\sum_t E[(d_t-d^*_t)^2]$ by orthogonality of the increments.
A bad teacher can increase variance.

For each move, charge the student the vector

$$
S_t(a)(R_t-u_t(a))+\sum_b\pi_t(b)S_t(b)u_t(b).
$$

The two terms involving $u_t$ cancel in conditional expectation.
Summing gives an unbiased pass@1 gradient under the finite softmax
policy. We hold the teacher fixed in this derivative.

Now let a new teacher train by squared error on $R_t$, with any fixed
function class, nonnegative weights measurable through the current
action, and fixed penalty. Every previous teacher induces **the same
population minimizers**. Expanding the square, the quadratic term in
the prediction stays fixed. The linear term uses only the conditional
mean just proved. Only an additive constant changes. This also covers
fitting on actions that survive a fixed proof test. Finite samples can
still improve through lower variance. Reusing a fitted teacher on its
own training draws loses the conditional guarantee there. A fresh
measurement remains valid. Changing the distribution of visited states,
the test that selects the rows or the hypothesis class can move the
population target.

## Public check · [9196](innovations-9196.json)

On 256 training targets per size, one program each, use
[the same solver](retry_check.py) as in 42H. At each move try to
refute **every** next matrix using [mandatory cuts](FENCE.md) with a
cap of 64 states at seven wires or 128 at eight. Set $I(a)=0$ only
for a refuted branch. Timeouts count as survivors, with no claim of
feasibility. Use $u_t(a)=v_t I(a)$. Start $v=0$, fit on the surviving
choices by ridge with penalty $\|w\|^2$, clip $v$ to $[0,1]$ at use.
The predictors are a constant, fractional progress, its square, log
branch count, entropy, collision probability and refuted probability
mass. Fit six times on the same recorded trajectories. The alternative
Unit always predicts 1 on survivors. No student updates or new LM draws.

[Implementation](innovations.py) · [checks](../../../tests/test_rsi_phase3_innovations.py).
For each size measure the average within-task sample variance of $Z$
and the trace for the summed gradient over 96 fresh tasks × 16 starts.
This trace uses the 32 original feature units. Each success passed
independent circuit replay. Comparisons share the draws.

| Wires / gates | Raw | Unit | First fit | Sixth fit |
|---|---:|---:|---:|---:|
| 7 / 23 · success variance | .13954 | .09771 | .07395 | .07403 |
| 7 / 23 · gradient trace | 265.63 | 42.59 | 22.86 | 23.01 |
| 8 / 34 · success variance | .19609 | .26809 | .13784 | .13730 |
| 8 / 34 · gradient trace | 383.25 | 257.93 | 87.43 | 87.33 |

First fit cut gradient variance by factors of 11.6 and 4.4. It cost
4,605,090 and 21,007,832 proof states on top of 34,591 and 49,682
solver states at measurement alone. A proof node and a scored state
cost different amounts. Replaying menus and fitting also cost work.
There is no demonstrated compute advantage or consistent second gain.

This is exploratory. Development included an implicit curriculum over
certified examples, self-weighted policy gradients with Qwen features,
and corrections from move features alone. None gave a reliable reason
to scale. Keys 921101–02 and 921111–12 informed the proof-based design.
Keep 9196 public. To get further gains, give a learned rule authority
to change which *new* lessons the system can construct.
