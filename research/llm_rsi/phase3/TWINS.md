# 26B · Can a reset learner grade another learner?

The exact direction service from [26A](FRAME.md) is removed. Use
two independent practice streams in the same world. Ask whether
the second can teach the first how to train, even when most of its
own solves time out. This challenge tests a grader. No learned rule
or private exam.

[Practice and updates](twins.py) · [test](twins_audit.py)

## Measurements

Use independent source directions and fresh Gaussian option
descriptors as in 26A. Keep $\rho=1/4$, the same paired-plane law,
minimum-domain search and cap 256. Here $d=40$, $k=m=16$ and the
density is $p=1.015 m^{-2/(k-1)}$. The ideal null count is
$1.015^{120}$, allowing alternative feasible but unhelpful answers.
Use six waves of 32 tasks each. No vector, exact-hit flag or old
calibration enters either learner. The simulator counts exact hits
after the update for reporting only. Floating point is used in the
pilot, with an ideal Gaussian and exact-arithmetic model below.

Start each stream at a zero skew matrix $S$. For its SVD $U h V^T$
form $B=U f(h) V^T$ with $f(z)=.76z/\sqrt{z^2+.15}$ applied to the
singular values. Equivalently $B=.76 S(S^T S+.15 I)^{-1/2}$.
It is skew because $S^TS=-S^2$ commutes with $S$. Remove numerical
symmetric residue. Rank the options by normalized $\rho x+s xB$,
with $s=\sqrt{1-\rho^2}$. At the end of each wave, for each source
$x$ and evidence row $b$ add $x^T b-b^T x$ to $S$.

* **Valid** uses a unit vector along the sum of the chosen
  descriptors minus the sum of site means on every feasible solve.
  Use zero on timeout.
* **Hand** uses the same successes. On timeout start with a softmax
  of .4 times the scores within each site. Four times replace those
  probabilities by a softmax of the same scaled scores plus total
  compatible mass from all other sites divided by $p$. Weight
  descriptors by final minus initial probabilities, sum, normalize
  and multiply by .4. The code C4 repeated four times encodes
  this rule. Direction denominators are floored at $10^{-7}$.
* **Reverse** reports the negative of Hand's final $B$.
  **Degree** below uses raw links with no assignment or search.

These dimensions and Hand were chosen after public scratch screens.
The 25A cost warning matters. On 4,096 earlier 12-site boards
(scratch 81403), just raising plain search to 32,768 branches
returned a valid witness on every board. Twelve message passes
took about 2.1 s vs about .10 s for the plain search itself after
compilation. This speed check is indicative only. The present
question concerns grading. Keep extra search as a client control.

## What the second stream can identify

Use $\langle B,C\rangle=\operatorname{tr}(B^TC)/d$. Each world
has $J^2=-I$ as in 26A. A learner returns a square-integrable skew
matrix $B$. It must be orthogonally equivariant. Rotating all input
rows on the right by $R$ sends its output to $R^T B R$.
This holds here. Scores, edges and discrete choices stay unchanged,
outer products transform by conjugation and so does the spectral
filter. Even the initial zero and singular cases satisfy the identity.

**Scalar reduction.** For any such learner,

$$ E[B\mid J]=\tau_B J,\qquad \tau_B=E\langle B,J\rangle. $$

In a basis paired by $J$, flip both axes of any one plane. This
keeps $J$ and the input law fixed. Equivariance kills all off-block
expectations. Each diagonal skew block is a multiple of the same
two-dimensional turn. Permuting planes forces equality of those
multiples. Every admissible $J$ has such a basis by successively
pairing a unit vector with its image on the invariant complement.
Rotating between bases shows that the multiple is independent of
$J$. Use $\langle J,J\rangle=1$.

Let $C_1$ be **any** candidate matrix computed in the first stream,
possibly using a proposed update. The second stream with learner
$B_2$ must be independent conditional on $J$ (fix the programs in
advance). Then

$$
E[\langle C_1,B_2\rangle\mid J,\text{stream 1}]
=\tau_B \langle C_1,J\rangle .
$$

Likewise for a first-stream row $b$, $E[b\cdot(xB_2)\mid
J,\text{stream 1}]=\tau_B b\cdot(xJ)$. Thus a positive teacher
preserves expected rankings, including comparisons between ways
to extract information from failures. The teacher can change the
noise, the first stream's distribution, or the proposals. **On a
fixed distribution and fixed menu, replacing one positive teacher
by another cannot improve the population ranking.** A winner
selected using the second stream itself escapes this conditional
identity. Use new worlds for transfer.

**The sign problem.** Taking an independent copy of the same
learner gives $E\langle B_1,B_2\rangle=\tau_B^2$. Reversing both
leaves that score identical. To orient it, on each board multiply
each descriptor by the degree of its option minus $(k-1)m p$.
Sum over sites and options to get $b$. Given the descriptors, only
the preferred option at each site has a nonzero mean excess,
$(k-1)(1-p)$. Given a target $y$, the expected descriptor at a
preferred option is $\mu_m y$, since its orthogonal components
are independent of the projections and the maximum of $m>1$
independent standard normals has mean $\mu_m>0$ (strictly greater
than their mean in expectation). So $E[b\mid x,J]=k(k-1)(1-p)\mu_m xQ$.
Form Degree as the average of $x^Tb-b^Tx$. By rotational symmetry
$E[x^Tx]=I/d$, and $Q-Q^T=2sJ$. Hence
$\tau_{\rm Degree}=2s k(k-1)(1-p)\mu_m/d>0$. An independent
Degree cross score orients either sign.

**Noise.** Let $e_B=E\langle B,B\rangle>0$. Reusing one output
instead of two adds exactly $e_B-\tau_B^2=E\|B-\tau_B J\|_F^2/d$.
For $\tau_B\ne0$ the mean squared error per dimension of the
rescaled teacher $B/\tau_B$ is $1/I_B-1$ with $I_B=\tau_B^2/e_B$.
The same quantity is the squared error in expectation on a new
uniform source because $E[x^Tx]=I/d$. It need not predict the
variance of *every* directional comparison. A shared random sign
on the two exact copies of $J$ gives $\tau=0$ and cross score 1,
showing why independent streams matter.

## Public challenge before 8181

One pass, 48 fresh worlds, two streams each. Use the mean of
cross products, symmetrizing the two directions between different
learners. Estimate $\tau$ by the square root of clipped nonnegative
self cross score with the sign from the Degree cross score. Divide
its square by the average within-stream energy to estimate $I$.
Compare to direct means against $J$ and their corresponding
fractions for Valid, Hand and Reverse. These plug-in estimates
are not unbiased or guaranteed correct on a finite panel.

Fail if maximum absolute error exceeds .04 for $\tau$ or .07
for $I$, Valid is not positive, Reverse is not negative, Hand's
estimated $I$ fails to exceed twice Valid's, or reuse optimism for
Valid is below .15. Tolerances fixed after a separate one-world
smoke test. No significance or client improvement claim.
