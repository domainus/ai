# Price the next decision, not the size of the error bar

Suppose an editor knows how to make a promising child. It has budget
for a second, paired trial. Which alternative should it execute if
the purpose is to improve **later edits**?

## A one-observation benchmark

Fix the history and all available code. Let the feature-weight vector
have conditional law \(w\sim N(m,C)\) with \(C\) positive definite.
Let a chosen contrast \(d\) give the observation
\(Y=d^T w+\epsilon\), with independent unit Gaussian noise. A future
menu consists of finitely many feature vectors \(x_j\), with utility
\(x_j^T w\). We will choose one option after this observation. The menu
must be fixed before seeing the observation. All observations cost the
same and we ignore the probe's immediate reward.

Write \(v=Cd\), \(s^2=1+d^Tv\). The scalar
\(Z=(Y-d^Tm)/s\) is standard normal. Subtract \((v/s)Z\) from
\(w-m\). The remainder has zero covariance with \(Z\). The joint
Gaussian characteristic function then factors, so the two are
independent. Thus after seeing the observation the mean and covariance
of the weights are

\[
m'=m+(v/s)Z,\qquad C'=C-vv^T/s^2.
\]

Under linear utility the optimal future action maximizes posterior
mean. Put \(a_j=x_j^Tm, b_j=x_j^Tv/s\). The exact expected increase
in value of the future choice is

\[
V(d)=E[H(Z)]-H(0),\qquad H(z)=\max_j(a_j+b_j z).
\]

The upper envelope has increasing slopes. Sort by slope, retain only
the highest intercept for each slope, then append each line at its
intersection with the current last line. If it crosses no later than
the last line began, that last line has no interval of strict
optimality. Pop it and try again. This constructs the envelope by
induction. At a breakpoint \(t_i\) with slope increase \(h_i>0\),
add \(h_i(z-t_i)_+\) to the first affine line. These hinges reproduce
the slope on every interval and agree on the far left.

The affine part cancels. For \(t\ge0\), integrating
\((z-t)\phi(z)\) above \(t\) and using
\(\phi'(z)=-z\phi(z)\) gives
\(\phi(t)-t\Pr(Z>t)\). For negative \(t\), subtract the hinge at
zero and use symmetry. Hence

\[
V(d)=\sum_i h_i\left[\phi(|t_i|)-|t_i|\Pr(Z>|t_i|)\right].
\]

Every nonempty breakpoint term is positive in real arithmetic. A probe
has zero value exactly when all options move in parallel. Maximizing
this expression, averaged over a fixed distribution of menus, is
optimal for this single future choice under the model. The result says
nothing about recursive optimality over several observations.

## A larger variance reduction can buy nothing

Take \(m=0, C=I_2\), options \((1,1),(-1,1)\), and probes
\((1,0),(0,9)\). The first reduces covariance trace by 1/2 and
gains \(1/\sqrt{\pi}\) in expected decision value. The second reduces
trace by 81/82 and has zero decision value. Its observation cannot
change the comparison. The signs of both probe vectors can be
reversed without changing value.

[Code](value.py) · [paired example, posterior algebra and numerical
integration](../../../tests/test_rsi_phase3_value.py). The calculation
uses ordinary doubles. Tiny tail contributions may round to zero.
This is a working model for choosing interventions. Graph returns are
bounded, often tied, correlated within panels and nonlinear in clause
counts. Even an exact ordering under the model can fail on these data.
