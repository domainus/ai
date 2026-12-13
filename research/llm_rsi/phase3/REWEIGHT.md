# 20A · Can an update train its own weighting function?

Public mechanism screen only, 7601. Test the feedback path before
learning the algorithm that controls it. In [19C](LESSON_LINK_RESULT.md)
the teachers changed the labels fed to the same optimizer. Here we
fix every example and every reported label.

## Construction and falsifier

Each school has a fresh unit vector \(u\) in 12 dimensions.
For each comparison draw a standard normal \(x\), 10 uniform relative
agreement bits \(z\), and an independent sign with mean \(q=.9\).
The reported preference is
\(y=\xi f(z)\operatorname{sign}(x^T u)\). A learner receives \(z\)
and \(g=yx\) only. The remaining ten reports can be written as the
first report times the ten signs. This is a **designed higher-order
error model**. There are no human or LLM judges here.

In a panel, \(f\) is majority of a constant +1 and eight randomly
signed products of bits. Choose the eight masks outside the span
of previous ones over GF(2). All 256 vote words have the same
number of preimages. The reference report has a positive orientation
cue, \(E f=\binom84/256\), from the case in which the eight votes
tie. Multiplying all votes by any one signed vote just permutes
the uniform word distribution with that vote becoming constant.
Thus the eight signed votes have this same correlation with \(f\).

For an RMS-one weighting function \(h\), train a new local solver
with the unit direction of \(\sum h(z_i)g_i\). Apply this **same
weighted sum** to the fixed examples indexed by ordered pairs
of distinct reports in each school, labeling peer \(l\)'s
update by \(\chi_j(z_i)g_i^T g_l\) where \(\chi_j\) is Walsh
character \(j\). The resulting vector averaged over pairs is the
update to \(h\) itself. Begin at \(h=1\).

Normalize that vector to RMS one. For each entry \(x\) use
\(\sinh(cx)/(\cosh(cx)+(1024/9-1)e^{c^2/2})\), clipping \(cx\)
to ±60. This is the posterior mean of a hypothetical sign with
mass \(9/1024\) split equally at ±1, remaining mass at zero, observed
in unit Gaussian noise with means 0 or ±c, by canceling the common
density. The empirical entries need not have that distribution.
Normalize to unit norm, floor the constant at .45, normalize again,
apply the unnormalized Walsh transform, tanh at gain 2 then RMS
normalization. Set \(c=3\). This is a fixed nonlinear power iteration.
A win would show that feedback helps estimation. Demonstrating
improvement of the **algorithm** also requires erasing this whole
function and exporting a better learning procedure to new panels.

## Predictions on fresh data

Fix two functions \(a,h\) independent of a fresh draw. Write
\(A=E[af], C=E[hf], m=E[ah], a_2=E[a^2], h_2=E[h^2]\).
The component of \(x\) along \(u\) has mean absolute value
\(2\int_0^\infty t e^{-t^2/2}dt/\sqrt{2\pi}=\sqrt{2/\pi}\).
Orthogonal components are independent and centered. Thus
\(E[g|z,u]=\gamma f(z)u\) with \(\gamma=q\sqrt{2/\pi}\), and
\(E[gg^T|z,u]=I\). The raw mean direction is \(\gamma C u\).

Symmetrize a pair to
\(K_{il}=(a_i h_l+a_l h_i)g_i^T g_l/2\). Independence gives
\(\mu=EK=\gamma^2 AC\). The squared inner product has conditional
mean \(d\) by the trace of \(I^2\), so
\(v=\operatorname{Var}K=d(a_2 h_2+m^2)/2-\mu^2\).
Conditional on report 1, the means of \(K_{12}, K_{13}\) are
\(\gamma(a_1 C+h_1 A)g_1^T u/2\). Their covariance is therefore
\(r=\gamma^2(a_2 C^2+h_2 A^2+2ACm)/4-\mu^2\).
Each of the \(\binom n2\) pairs has one identical and
\(2(n-2)\) overlapping pairs. Disjoint pairs have zero covariance
even with random \(u\), since their conditional means are constant.
For \(B\) independent schools the variance of the mean is
\([2v+4(n-2)r]/[Bn(n-1)]\).

With \(a=\chi_j\), restoring self-pairs without changing the divisor
adds \(dm/(n-1)\) in expectation. With \(a=h\), a blind validator
estimates squared correlation. It cannot see a global reversal.
None of the fresh identities predicts an adaptive fit on reused data.

## Single pass

48 independent panels. Fit all six updates to the same 72 schools
of 24 reports. Also score G0–6 by the blind validator on the same
16 separate schools. Best picks the highest, earlier on ties.
Static freezes the peer rule at G0 and First at G1 after computing
it. Both try the six triples in [gradient_rule.py](gradient_rule.py)
in order, including our fixed transform, and select as Best.
Equal data, six full updates and seven validation passes each.
The endpoint under test is always G6. Also compare to a direct
largest-eigenvector solution to the dense quadratic problem, signed
to have positive mean, with and without one sparse transform.
These solve a different relaxation and have a separate work cost.

Write rule digests before any monitor scores. On 40 further schools
per panel predict each fixed rule's mean blind score. Flag absolute
pooled residual divided by the exact conditional standard deviation
above four as a diagnostic failure, with no Gaussian test claim.
Predict mean G6 correlation with \(f\) at least .70 based on public
development draws.

Rebuild two independent students per panel from scratch using the
same 48 new reports each across all checkpoints. A student gets six
new exact cover tasks from [dialects.py](dialects.py) with 28 workers
needed, five jobs apiece, worker multipliers 16,20,24,27,30,32 and
profile shift \(2u\). Add the learned direction projected onto
residual profiles to the fixed local field. Run 16 paired search
starts per task, four message sweeps per fork, cap of 56 attempted
worker assignments. Check every returned cover against the original
matrix. Record hits, steps, scans and forks. Extra grants G0 a cap
of 112. None uses local evidence only. Decoded knows \(f\), never
\(u\), as a privileged reference. Compute pass@1,4,16 without
replacement and maximum multiplier with pass@1 at least .50.

Require three rising steps each at @1 and @4, two percentage points
over G0, Static, First, None, Extra and both spectral controls at
both, strictly higher depth than all those controls, no lost pooled
@16 vs G0 and both forecasts above. One seed only. No model edits,
private access or qualification for confirmation in this screen.
Run `python -m research.llm_rsi.phase3.gradient_trial`.
