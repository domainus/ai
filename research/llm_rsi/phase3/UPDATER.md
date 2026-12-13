# 21A · Does the improved rule teach a different verifier better?

Public mechanism screen, 7701. Keep [20A's assignments](REWEIGHT.md)
and replace its report law. Teach a new verifier in another dimension,
discard the teacher, then use only the new verifier to train fresh
solvers. This isolates an effect on the next update. It cannot establish
that changing the algorithm is necessary. Here a fixed matrix method
can compete for the same information.

## Three uses of the same update

For unit school direction u in d dimensions and panel direction
\(\theta\) in p dimensions draw independent standard Gaussian vectors
\(x,z\) in those spaces. Observe a preference
\(y=\xi\,\mathrm{sign}(x^\top u)\mathrm{sign}(z^\top\theta)\)
with an independent sign of mean q. This is a deliberately simulated
imperfect judge with known task format. Neither direction is observed
by the ordinary arms. For n fresh observations the update with rule w is

\[
 Xw=\frac{1}{n}\sum_i x_i y_i(z_i^\top w).
\]

1. **Teach yourself.** Generate two independent tapes X,Y per school.
   A proposed rule r produces update Xr. A teacher w scores that update by
   \((Xr)^\top Yw\). Its gradient in r is \(X^\top Yw\). Stop gradients
   through the teacher, average over both orders and the schools in a
   block to get g, replace r by unit(r + unit(g)). The next teacher is
   that new rule. This is exactly iteration of a fixed procedure on
   successive symmetric cross-moment matrices. The learned object is
   a scoring vector. There is no rewrite of this iteration.
2. **Erase and replace.** Draw a new, independent, isotropic verifier
   direction \(\beta\) of width 48. For each new school Y still comes
   from the original panel. X now comes from this other verifier.
   Starting at zero, use a single block of \(X^\top Yw\), averaged
   and normalized. This child receives no parent parameters and no
   orientation prior. Holding X and Y fixed and replacing only w
   changes the gradient on exactly the same proposed edits.
3. **Discard the teacher.** Two new solver directions per child,
   trained from 48 new reports each from the child panel alone using
   X times the fitted child and unit normalization. [Same 16 paired
   searches](gradient_trial.py) for all arms on fresh exact covers.

## Finite-block prediction for the replacement

Resolve x along u. Its signed component has mean
\(2\int_0^\infty t e^{-t^2/2}dt/\sqrt{2\pi}=\sqrt{2/\pi}\);
the orthogonal components average to zero. The same holds for z.
Put \(a=2q/\pi,\ \rho=w^\top\theta\). One term in Yw has mean
\(a\rho u\), second moment I since the signs square away and
\(E[(z^\top w)^2]=1\). Averaging m terms gives second moment
\(I/m+(1-1/m)a^2\rho^2 uu^\top\) by separating equal indices.

For unit t in the child space replace m by n and \(\rho\) by
\(t^\top\beta\) for Xt. Conditional independence implies that
the mean of \(t^\top X^\top Yw\) is
\(a^2\rho(t^\top\beta)\), and the second moment is the trace of
the product of the two second moments by expanding the dot product
twice. Put
\(L=d/(nm)+(1-1/m)a^2\rho^2/n\).
After averaging B independent schools the raw gradient has

* mean \(\mu\beta\), where \(\mu=a^2\rho\),
* variance along \(\beta\) of
  \([L+(1-1/n)a^2/m+((1-1/n)(1-1/m)-1)\mu^2]/B\),
* mean squared orthogonal length \((p-1)L/B\), with p the child width.

These predictions condition on the trained parents, which must be
independent of replacement observations. They concern raw updates.
In particular for positive q the ratio of squared mean to mean
squared orthogonal length increases strictly with squared alignment
for \(p>1\), since it is proportional to \(s/(c+es)\) with \(c>0\)
and \(s=\rho^2\). A reversed teacher still reverses the mean.
The calculation does not give the mean cosine of a normalized update.

## One pass, 96 independent parent panels

At width 96 let \(\theta=.2 e_1+\sqrt{.96}\,v\), v uniform on the
orthogonal unit sphere. Start at \(e_1\). Six blocks, B=16 schools
each, n=m=24, d=12, q=.9, same sizes for replacement. Compare all
six self updates to freezing the upper use at Start or G1 (Fixed
and First), and applying only the Start teacher then normalizing
the sum of six raw block gradients (Pool). Same two directional
products per example in each. **Spectral** takes the top eigenvector
of the sum of the symmetric matrices oriented to a nonnegative
first coordinate. It sees the same observations, with a different
compute bill. Exchange swaps G6 with a panel 48 away for teaching
only. Extra doubles G0's solve budget. Local ignores reports.
Oracle uses true school directions instead of teacher reports during
parent training. Known uses the exact parent. Clean supplies the
school directions during replacement. Given uses the true child.
These four are privileged diagnostics.

Before search save all rule hashes, predictions and replacement
measurements. Expect mean G6 alignment above .70, higher child
alignment by .05 over First and higher parent alignment under
Spectral than G6, based on independent development draws for the
parents. Flag absolute pooled mean errors over four conditional
standard deviations, a diagnostic threshold. Compare @1 and @4
to G0, Fixed, Pool, First, Extra, Exchange and Local by two points,
with at least three rising transitions each. Check Spectral
separately at the same margins. Require strictly greater @1 depth
than all these controls, retained @16 vs G0 and no invalid
acceptance. These checks can falsify the mechanism without a
language model run. No qualification for confirmation, no private
data or access. Run `python -m research.llm_rsi.phase3.updater_trial`.
