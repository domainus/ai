# 46C · Why a self-trained grader can get steadier and less useful

[Trial](FACTOR_CREDIT.md) · [moment code](factor_risk.py)
· [tests](../../../tests/test_rsi_phase3_factor_risk.py).

Fix a policy. On one random compiler job, let the rows of $X$
be competing vectors of training advice. They can be correlated
arbitrarily within the job. For a mixture $w$, the desired direction
is $w^\top\mu$ where $\mu=E X$. Its noisy version uses a batch of
$m$ independent jobs. Write

$$
 F=\mu\mu^\top,\quad N=E[(X-\mu)(X-\mu)^\top],\quad
 A=F+N/m+\gamma I.
$$

Assume finite second moments, $\gamma\ge0$, $A$ positive definite.
A fixed mixture of policy states also works by averaging their
*conditional* matrices, with the two batches sharing a policy state.
Averaging the means first would be different.

## Replacement

Use the current rule $w$ as the grading standard. Ask which rule
$v$ best predicts its expected direction on a fresh mini-batch.
Expected squared error plus $\gamma\|v\|^2$ is

$$
 v^\top A v-2v^\top Fw+w^\top Fw.
$$

The unique optimum is $Tw$ for $T=A^{-1}F$. If this becomes the new
standard and we keep the task and policy distribution fixed, the
$g$th grade is proportional to $w_g=T^g w_0$. Here $w_0$ is the
initial cost rule. The following two quantities are scale-free.

* Repeatability $S(w)=w^\top Fw/(w^\top Aw)$ is the fraction of
  second moment due to signal, charging ridge as noise. With zero
  ridge the numerator is the expected inner product of two
  independent estimates and the denominator is expected squared norm.
* Fidelity $E(w)=(w^\top Fw_0)^2/(w^\top Aw)$ is improvement over
  predicting zero on the *original* target after optimal scalar
  rescaling, including the same ridge. The best scale is positive on
  this path. $E(w)/(w_0^\top Fw_0)$ is a fraction of target energy,
  distinct from the cosine between two noiseless means.

**Claim.** If $w_0^\top Fw_0>0$, repeatability increases to the
largest excited eigenvalue. Fidelity is maximal at generation one
and decreases thereafter. For $g\ge1$, if the positive excited
eigenvalues lie in $[l,h]$, $0<l\le h$, then sharply

$$
 \frac{E(w_g)}{E(w_1)}\ \ge\
 \frac{4(h/l)^{g-1}}{(1+(h/l)^{g-1})^2}.
$$

For fixed $l<h$, the ratio can be arbitrarily small as $g$ grows,
even with limiting repeatability arbitrarily close to one. The
initial coefficients in the worst case can depend on $g$.

**Proof.** In coordinates $x=A^{1/2}w$ the iteration multiplies
by $C=A^{-1/2}FA^{-1/2}$, with $0\preceq C\preceq I$.
Let $m_j=x_0^\top C^j x_0=\sum_i a_i\lambda_i^j$ where $a_i$
are squared initial coordinates. Then

$$
 S(w_g)=m_{2g+1}/m_{2g},\qquad E(w_g)=m_{g+1}^2/m_{2g}.
$$

The ratios $r_j=m_{j+1}/m_j$ are nondecreasing by Cauchy–Schwarz
and converge to the largest eigenvalue with $a_i>0$. Since
$E(w_{g+1})/E(w_g)=r_{g+1}^2/(r_{2g}r_{2g+1})$, this ratio is
at least one at $g=0$ and at most one for $g\ge1$. Both trends
are strict with at least two distinct positive excited eigenvalues.

Put probability $a_i\lambda_i^2/m_2$ on each positive eigenvalue
and write $Y=\lambda^{g-1}$, $L=l^{g-1},H=h^{g-1}$.
Then $E(w_g)/E(w_1)=(\mathbb E Y)^2/\mathbb E Y^2$.
The chord inequality $Y^2\le(L+H)Y-LH$ gives the bound by
minimizing over the mean. Equality holds at the endpoints with
probability $L/(L+H)$ at $H$. For $l<h$ take $A=I$,
$F=\mathrm{diag}(l,h)$ and $w_0=(1,(l/h)^{(g+1)/2})^\top$.
A realizable job has diagonal entries $\sqrt{\lambda_i}$ plus
independent random signs times $\sqrt{m(1-\lambda_i)}$,
$\gamma=0$. An orthogonal rotation can put the initial rule along
the first axis. $\square$

Thus a better fit **to the previous standard** can destroy the
signal needed for the next application. A fixed rule that fits
the original target once already attains maximal fidelity here.
The experiment changes the distribution as the rule changes.
The only way for that feedback to beat this particular control,
in this particular loss, is to change the evidence, estimation
error or allowed predictor class. Program cost after multiple
Adam updates is a different loss.

## Measuring this without exact gradients

For $n\ge m$ independent jobs at one state, $n\ge2$, let $D$ be
the unbiased sample row covariance, summing over coordinates.
Then $\hat F=\bar X\bar X^\top-D/n$ equals the average cross
product over distinct jobs. It is unbiased but can be indefinite.
$\hat A=\hat F+D/m$ before ridge is unbiased and positive
semidefinite. This also holds conditionally on prior training
for each fresh block. After pooling, add a trace-scaled ridge to
$\hat A$ and drop negative eigenvalues in whitened coordinates
for fitting only. Neither this projection nor selecting a rule
on these samples preserves unbiasedness. Report raw held-out
moments. Their ratios are estimates. The fixed-operator theorem
also applies exactly to the clipped fit with ridge, irrespective
of its accuracy.
