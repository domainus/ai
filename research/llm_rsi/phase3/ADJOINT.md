# How far back must a teacher assign credit? · 41A

A checker turns a public graph into training examples. The examples
fit a new solver. We can grade the solver on different SQL problems.
If the checker is reused six times, does the derivative of its last
call even point in the right direction? This is about the update
of the *writer*. No deployment answer is available to that update.

## A sharp cutoff, including all fixed linear combinations

Take $d\ge2$ updates $x_i=A x_{i-1}+w$ with fixed initial state,
real Euclidean state and $\|A\|_2<1$. Affine offsets at each use
can vary independently of $w$. More generally these need only be the
Jacobians along the realized path. Write $T=A^\top$, $v=\nabla_{x_d} L$,
$H=1+z+\cdots+z^{d-1}$. The exact gradient is $g=H(T)v$. A cheaper
rule uses $h=P(T)v$ with real coefficients indexed by **lag** and
$\deg P<d$. A strict truncation has $p_{d-1}=0$.

**Theorem.** For a strict truncation normalized by $p_0=1$, the
condition $\langle g,h\rangle\ge0$ for every such problem is
equivalent to

\[
             (1-\zeta)P(\zeta)\in[0,\infty)
                  \quad(\zeta^d=1).
\]

Every passing rule satisfies $\langle g,h\rangle\ge\|g\|^2/2$,
with sharp constant. The smallest number of trailing calls that can
suffice is $\lceil d/2\rceil$. At this length the normalized rule is
unique. Keep the last half with unit weights. For odd $d$, include
the middle call with weight $1/2$. Among *unweighted* proper windows
only exactly half of an even run works.

**Proof.** $H(T)$ is invertible and $h=Q(T)g$ with $Q=P/H$.
Put $N=(1-z)P$. Its degree is below $d$. Interpolation at the roots
of unity gives

\[
 Q(z)=\frac{N(z)}{1-z^d}=\frac1d\sum_{\zeta^d=1}
                    \frac{N(\zeta)}{1-z/\zeta}.
\]

Real two-dimensional multiplication by any $|z|<1$ is allowed. A
negative or nonreal numerator at any pole makes the real part of $Q$
unbounded below by approaching $z=\zeta(1-t e^{i\phi})$ with suitable
$|\phi|<\pi/2$ and $t\downarrow0$. Conversely the nonnegative
weights sum to one. For $X=T/\zeta$, $R=(I-X)^{-1}$ satisfies
$R+R^*-I=R^*(I-X^*X)R\succeq0$. Sum over poles. Approaching
a nonpole on the unit circle gives the sharp constant.

Real samples force the coefficients of $N$ to satisfy $n_j=n_{d-j}$
for $1\le j<d$ by discrete Fourier inversion. With fewer than
$\lceil d/2\rceil$ calls only a constant remains, impossible since
$N(0)=1$ and $N(1)=0$. At minimum length this forces
$N=1-(z^{\lfloor d/2\rfloor}+z^{\lceil d/2\rceil})/2$, which has
nonnegative real samples. For an unweighted length $m<d$, reality
of $1-\zeta^m$ at a primitive root forces $m=d/2$.

At $d=6$ take $z=.4+.9i$ and a unit terminal gradient. Three calls
give inner product $+.29319$, four give $-.18444$, five give
$-.16821$. At $.66+.73i$ one and two both fail. These are strict
contractions. More backward steps can make the update worse.

### Where the guarantee fails

1. **Unequal parameter sensitivity.** For a common injection $Bw$,
   write $u=H(T)v$. The dot product is now
   $\langle u,BB^\top Q(T)u\rangle$. If $BB^\top$ has two unequal
   eigenvalues, *no* normalized proper truncation works universally.
   Restrict to their plane. For a passing polynomial above, approach a
   positive pole tangentially with $z=\zeta(1-t^2+it)$. The real part
   of $Q$ stays bounded and its imaginary part diverges. For the
   quarter turn $J$, $\langle u,BB^\top Ju\rangle$ has either sign
   on the two diagonals. We may choose any $u$ since $H(T)$ is
   invertible. A failing polynomial already fails by taking $u$
   along a positive eigenvalue. A full-row-rank $B$ admits a repair
   by preconditioning the proposed step with $(B^\top B)^\dagger$,
   since $B(B^\top B)^\dagger B^\top=I$. A tall thin injection may
   lack this option.
2. **Changing state derivatives.** With identity injection, let each
   state Jacobian have norm at most $\rho$. For every proper trailing
   window the exact uniform threshold for nonnegative alignment is
   $\sum_{j=1}^{d-1}\rho^j\le1$. The first omitted term has lag $m$.
   The retained sum has norm at least
   $(1-\sum_{j=1}^{m-1}\rho^j)\|v\|$, at least the largest possible
   tail norm. Above threshold choose $r\le\rho$ slightly above the
   equality root. In one dimension take last transition $-r$, all
   earlier ones $+r$. The retained $1-r-\cdots-r^{m-1}$ remains
   positive while the full sum is negative. The threshold is about
   .50866 at six calls.
3. SQL has **both** complications. The theorem does not promise
   descent there. Even a positive dot product is local to the
   measured practice loss. A finite step, momentum and transfer to
   new problems each need testing.

## Public test, keys 9168–72

On development key 9111 the six-call last gradient had a negative
dot product with the total on steps 2 and 6 of one clean trajectory.
The derivatives along the normalized last gradient were −.04076
and −.05259, reproduced by central differences through solver
retraining. The loss fell but new-room greedy accuracy did not
improve from a strong start. These observations set the predictions.

- Start with the 40B Tied teacher on two public rooms, folds 0,1.
  Fit once on 1,152 random SQL pair replies as in 40C, including
  the six intermediate graph fits. The First comparator uses the
  initial fit. Reuse the same public Qwen3-4B word and description
  embeddings throughout. No LLM weight update or new forward pass.
- For each graph independently, issue 64 eight-table practice migrations
  from fold 2 or 3. Three SQL subset bits per new source row cost
  another 3,072 replies. Fix all answers for the entire run. Strong
  is clean, Blind flips each bit independently at .04. Use the known
  channel in the migration likelihood. Match paid data across updates.
- Each checker calls the same 25-parameter row six times as in 40A.
  Replace top-fifth context fitting and final hard lessons by continuous
  weights $p_i=\sigma(z_i-\tau)$ summing to 4,096. With
  $u_i=p_i(1-p_i)$, the exact derivative is
  $\mathrm{diag}(u)-uu^\top/\sum u$. This fixes total mass, not
  effective sample size. Refit both kernels by weighted scatter.
  Train using row log loss of the observed bits under a product of
  two soft alignments, logits $12(W+.5C)$ before deployment scaling.
  This working model ignores the permutation constraint during fitting.
  See [implementation](adjoint.py).
- Average gradients over the two rooms. Six steps of normalized
  descent, momentum .4 on unit gradients, step $.2(1-g/9)$ for
  $g=0,\ldots,5$. Full uses all six partials. Last, Half, Five
  retain the last 1, 3, 5. All four compute every partial to isolate
  the intervention. Static fixes the first five teacher calls at
  their initial row while fitting the sixth, then repeats the fitted
  row at deployment. It has the same forward budget and can skip
  earlier derivatives. First and G0 are cheaper references. Extra
  gives G0 four times the attempts. Time each method. No equal wall
  time claim.
- After fitting, send only the coefficients to folds 5,6. Each new
  teacher produces one training graph for a fresh solver with zero
  further SQL replies. Evaluate complete permutations as in 40C
  on fold 7 with separate fold 4 calibration. Each of 192 vendors
  per width gets 16 draws. Audit each rung and room separately.
  Neither exact labels on the reset graph nor deployment success
  affect any weight.

**Forecasts per condition.** Of the twelve school-step gradients on
the Full path, Last gets at least one sign wrong, Half fewer. Full
lowers mean practice loss by over .03 by the start of step six but
gains under two points over G0 on transfer pass@1. Check the first
Last reversal or last step per school by a retraining secant at
$10^{-6}$, absolute tolerance $10^{-4}$.

**Decision.** Apply the [public screen](adjoint_trial.py) unchanged
to both conditions. Require three new pass@1 records of .2 points
with pass@4 records, one in the last two steps, no retry loss
over a point per step, final margins of 2/1/.5 points at 1/4/16
over every control, a higher 50% rung, each absolute acceptance
gap and false approval rate at most .15, and numerical checks.
One training draw, repeated public vocabulary. Even a pass tests
learning to teach a solver. It would still need a separate test of
whether the *next teacher* learns faster. No sealed evaluation.
