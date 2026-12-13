# 31A · Can a better calibration procedure teach its successor?

Tier 1. One public law 8701, six revisions, separate reset key 8702.
[Channel](contrast.py) · [programming](contrast_fit.py) · [reset](contrast_reset.py).
No private prompts, oracle or change to Qwen's weights.

## Two feedback loops

Inside one world we have to infer a new undirected solver axis from
noisy tests. The [30D rule](ROUNDS.md) already does this well given a
good measurement. The question is how to generate one. Each bank of 96
reporting channels comes with five examples labeled by fresh fair signs.
Each example and each channel has two independent fair flags at every
coordinate in six bands of sizes 6, 18, 54, 162, 486 and 1458. The
scales span cheap shared patterns and expensive fine patterns. We picked
this range to create room for progressive measurement. There is no
sequence of bands imposed on learning.

For each band a program may choose one of three operations $\phi$,
the first flag, second or product. Write $r$ for example features,
$u$ for channel features, $y$ for labels, and $L$ for the example count.
It fits a new linear diagnostic in that bank by computing

$$
 H_{ji}=\phi(u_{ji}) \sum_{\ell=1}^L y_\ell \phi(r_{\ell i})/\sqrt L.
$$

The program outputs the unit vector along $1+\sum_a H_a w_a$.
The simulator makes a reference program, choosing one operation per
band and a uniform unit coefficient vector independently at each scale.
It maps each new bank to a signed unit response $g$. Only the kernel
code and its parameters persist. Neither the channel identities nor
their fitted contrasts transfer. The planted family and the search
language coincide. This is deliberately favorable to learning.
A fixed assignment of weights to channels cannot represent that law.

Now use any such program to propose a unit challenge $h$. In a new
world $P=vv^\top$ for a fresh uniform unit vector in 8,192 dimensions.
Starting from a random unit $x$, obtain five aggregate responses from
one bank. A response returns only

$$z = (h^\top g) P x+\xi/\sqrt{6d},\qquad x\gets
 \mathrm{unit}(x+3 z).$$

Every Gaussian here is standard with fresh independent coordinates.
A sixth **diagnostic** test on a new bank returns the 96 scalars

$$s= X g+\epsilon/\sqrt{6d},\qquad X=(v^\top x)^2.$$

These are two views of the same measurement family. For a matrix
$Y=g(Px)^\top+W/\sqrt{6d}$ they are $Y^\top h$ and $Yx$ respectively.
We do not give the full matrix to any policy. The terminal challenge
uses the solver's direction to measure each source. This is the
outer feedback path. Better probes can improve the evidence available
for writing the next probe generator. A good solver angle at one visit
is insufficient to establish this effect.

For two proposed generators with outputs differing by $b$ on the
challenge bank, conditional on the worlds, their inputs and candidates
before challenge noise, $b^\top s$ has mean $X b^\top g$ and variance
$\|b\|^2/(6d)$. This gives a falsifiable sign prediction and a direct
measure of power. Across worlds the unweighted Strong comparison can
have a different sign from the Blind expectation conditional on $X$.
Fresh independent challenge banks make the two population signs agree
for fixed candidate pairs if $E X>0$. The maximum on one jury can
overfit. Record both scores and evaluate only on new worlds.

## Who makes the next change?

Each revision draws 48 new fit worlds and 48 new jury worlds. For
each operation compute $r=H^\top s$ across fit worlds, $b=\sum s$
and $V=\sum s^2$. Pooling adds these quantities across revisions.
The crude evidence score $(\|r\|^2/V-p)/\sqrt{2p}$ for a band of
size $p$ is a ranking heuristic. Even pure noise need not give it
variance one because calibration examples are shared within a world.

Qwen3-4B-Instruct-2507 MLX-4bit sees the fresh and pooled scores and
installed predicates. It writes six different proposed tests with one
fitting choice per test. Insert or replace the indicated operation.
Refit every active band on fresh or pooled measurements, normalizing
$r$ either to unit length or to $b_+/\sqrt{b_+^2+pV}$. A six-way
independent public jury installs the best positive gain, with ties
broken in proposal order. Otherwise keep the old program. Keep the fit
moments even on rejection. Strong uses $\sum b^\top g$ for jury gains
with $b$ now the candidate minus incumbent challenge. Blind uses
$\sum b^\top s$. Both use **the same noisy fitting rule**. Strong is
an oracle for selection only. Log both sides, use only the named score.
One draw per generation of 448 padded input and 13 generated tokens.
Equal sampling uniforms per generation across counterfactual prompts.

* Live teaches with its current program. Fixed teaches with G0 while
  revising the learner. First freezes the teacher after the first edit
  opportunity. All three run all six generative revisions.
* At revisions 3–6 replace **only this revision's** teacher by G0 or G1,
  then regenerate proposals with the changed evidence. Repeat holding
  the menu fixed to Live to separate data from proposal effects.
* Greedy uses a live teacher with no language model. Take the six
  highest evidence maxima, shrink with the higher scoring tape.
  This tests whether the model adds anything beyond an adaptive
  algorithm. Its win disallows attributing an advantage to Qwen.
* For both frozen teachers combine all fit **and jury** observations,
  use the strongest operation in each band and shrink. Also give these
  controls the true six operation identities with and without shrinkage.
  No true coefficients are disclosed. These competitors may install
  all six bands in one pass. Include the known law for reference.

## Public frontier test

Close the learning history before reset. Use 192 independent worlds,
15 fresh examples per bank, eight aggregate responses and a blank solver.
No terminal challenge at deployment. Give G0 a separate variant spending
all $6\times96\times6$ offline readings evenly on extra measurements,
18 per world. Also double the 64-assignment search cap for G0 separately.
This matches explicit opportunity caps. A 96-number diagnostic and
8,192-number aggregate count as one visit each, favoring extra G0.
Times and token counts remain separate. No claim of FLOP parity.

For each world use the seven [20-site networks](twins_transfer.py)
at 12–64 choices per site. Plant the highest absolute projection of a
fresh Gaussian feature on $v$ at each site. Order proposals by absolute
projection on the estimated $x$ plus independent .15 Gaussian perturbation.
The absolute value removes the unsigned-axis ambiguity. Draw projections
jointly by rotating into the span of all estimates and the planting.
This is a common feature draw since the omitted orthogonal noise has
zero dot product with every direction. Give search only the resulting
order and constraint network. Sixteen starts, uniform subset pass@1,
4 and 16. Every success must pass [all pair checks](network.py).
An alternative legal answer is a success. Report displacement from the
planting separately, jury sign errors and branch use.

Predict at least three joint @1 and @4 gains per mode. Require at least
two of these at revisions 3–6 beating both regenerated and both fixed-menu
swaps in both metrics. Endpoint margins must be at least .02 on both
against G0, both extra budgets, Fixed, First and all their pooled controls,
with no @16 loss and a larger highest width at half solved @1. Require
this in both modes and no invalid hits. Compare Greedy separately for
model attribution. Public pilots only. A win still needs independent
replication, challenge of stronger static alternatives and review before
any sealed experiment.
