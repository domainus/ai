# 27D · Learn how to train from unlabeled constraints

The transferable object is a six-pass algorithm for learning a
new coordinate law from scratch. A revision changes the algorithm,
its ability to supply labels for the next revision, and the way
it turns its own scores into probability forecasts. Only public
simulations. First test the strong ceiling in each paired round.
No sealed access.

[Layer split and calibration](split_graph.py) · [judge](split_judge.py)
· [outer training](split_fit.py)

## Separate observation from assessment

Keep the 16-site, 16-option, 40-dimensional [26B](TWINS.md) law.
For each unordered pair of sites, write $T_{ia,jb}=1$ if both
options are intended, zero otherwise. Conditional on the latent
scores the observed link is one when $T=1$, and an independent
Bernoulli of rate $p$ otherwise. It is easy for a judge to
recommend a pair on the grounds that it already saw a link.
The same data can give an honest test of that recommendation.

**Sharp constraint on two views.** Use the same randomized kernel
on each bit, with independent coins. Ask for conditionally
independent graphs $X,V$ of the same family with non-target
rates $u,v$. This is possible iff $uv\ge p$. A one must always
give two ones since it might be forced. Thus under the null
$P(X=V=1)\ge p$. Conversely, on a zero output $(1,1),(1,0),
(0,1),(0,0)$ with probabilities

$$
 (uv-p,\ u(1-v),\ (1-u)v,\ (1-u)(1-v))/(1-p).
$$

All masses are nonnegative and sum to one. Adding back the
observed ones gives the product law. At equality the AND
reconstructs the original. The condition concerns a bitwise
kernel that does not know the planting. There is no general
independence without conditioning. For $u=.75,v=p/u$ use one
uniform per undirected link, including the two symmetric entries
only once. A zero maps to $(1,0)$ on $[0,(u-p)/(1-p))$ and to
$(0,1)$ on $[(1-v)/(1-p),1]$, otherwise $(0,0)$.

**Check the teacher.** From the first graph and descriptors,
a teacher produces distributions $q_i$ on each site. For
$Z=(V-v)/(1-v)$ and $P_{ia,jb}=q_{ia}q_{jb}$ use

$$
 \sum_{i<j}\{2\langle Z_{ij},P_{ij}\rangle-\|P_{ij}\|^2\}.
$$

Given latent scores, $X$, and all program inputs independent of
the current $V$ conditional on them, $\mathbb E Z=T$. Thus the
expected score is number of site pairs minus
$\sum_{i<j}\|T_{ij}-P_{ij}\|^2$. Product forecasts are a
restriction. No assumption that preferred options are independent
under the posterior is required. Each quadratic term factors
as $\|q_i\|^2\|q_j\|^2$. Average over boards and pairs.
Use this only to compare a prespecified menu. A winning score
on the same data has no unbiasedness guarantee.

**Teach a student.** Let $f_i$ be any within-site centered vector
of student scores or score differences computed before seeing
$V$. Set

$$
 W_{ij}=f_iq_j^\top+q_i f_j^\top,\quad
 U=\sum_{i<j}\langle W_{ij},Z_{ij}\rangle.
$$

Write $t_i$ for the intended index at site $i$.
Independence and the two-point variance give, conditionally as above,

$$
 S=\mathbb E U=\sum_i f_{i,t_i}\sum_{j\ne i} q_{j,t_j},\qquad
 \operatorname{Var} U=\frac{v}{1-v} L,\quad
 L=\sum_{i<j,a,b:T_{ia,jb}=0}W_{ia,jb}^2.                         \tag{1}
$$

Reusing each undirected edge twice as independent would miss
the cross term in $W^2$. The raw gradient uses $(1-v)U$.
Centering cancels the subtracted constant. Strong replaces
$Z$ by $T$. At a fixed candidate, the same argument applies
to every derivative that exists before clipping because $U$ is
linear in $f$ and the teacher is held fixed. Once one has taken
a step using $V$, a new batch is necessary for that guarantee.
Revisiting $X$ is allowed.

A concentrated accurate teacher can make the gradient much less
noisy. Even high average accuracy can also reverse a comparison.
With three sites take $f_{i,t_i}=(-1,-1,2.01)$, balancing each
with the opposite score on the other option. A uniform teacher
gives $S=.01$ for two options. Giving the intended options
$(.8,.8,1)$ gives $S=-.384$. Repeating the experiment independently
at fixed scores then concentrates on the negative sign by (1).
We must measure downstream performance. Optimizing the teacher's
forecast alone cannot establish it.

## What survives a reset

One world has a fresh skew orthogonal map $J$ as in 26B and
48 independent boards. Start $S=0$. Read
$B=\operatorname{skew}\operatorname{polar}(.1I+S)$ where skew
takes half the difference with the transpose. Revisit the same
48 boards six times. For each row vector $x$ compute option scores
$H$ by projecting the Gaussian descriptors on the unit vector
along $.25x+\sqrt{1-.25^2}xB$.

A pass has ten positive parameters. Start with a site softmax
on $b_1 H$. Four times replace it by a softmax of $b_i H$ plus
$g_i$ times the sum of compatible probability at all other sites
divided by the fixed original $p$, also on split graphs. Use
the final distribution minus the softmax of $a b_4 H$ to weight
descriptors. Normalize their total across all options and sites
to a unit row $e$ (denominator floor $10^{-12}$). Add
$\eta\sum (x^\top e-e^\top x)$ to $S$. Only the sixty log
parameters survive. Start all passes at $b_i=.4$, $g_i=a=1$,
$\eta=.12$. There is no practice DFS.

For differentiation, $.1I+S$ has every singular value at least
.1 since $\|(.1I+S)x\|^2=.01\|x\|^2+\|Sx\|^2$.
For $M=U D V^\top$, write $M=Q R$ where $Q=U V^\top$ is
orthogonal and $R=V D V^\top$ symmetric positive. Differentiating
$Q^\top Q=I$ makes $K=U^\top dQ V$ skew. With $A=U^\top dM V$,
subtracting transposes in $A=K D+V^\top dR V$ gives
$K_{ij}=(A_{ij}-A_{ji})/(D_i+D_j)$. This derivative exists even
at repeated singular values. Indeed the symmetric positive root
of $M^\top M$ varies smoothly by the implicit function theorem,
since the linearization $R X+X R$ has positive eigenvalues
$D_i+D_j$ in that basis. The map taking $A$ to $K$ is self-adjoint
by exchanging indices. Backpropagate through all six passes.

## Six public revisions

In each generation and each arm use fresh 4-world minibatches.
Qwen3-4B-Instruct-2507 proposes six test programs per generation.
The shared model tape fixes prompts before any trial. Each program
has three temperature/gain pairs in the [26C](TWIN_RULES.md)
alphabet. Apply the three voting steps on $X$ with the teacher's
final $B$ on these same boards. Divide votes by $u$. Also offer
the incumbent program, E4 repeated three times, and uniform
forecasts. Retain the highest scored judge on a fresh split
minibatch, first wins ties. Initial program E4 repeated three
times. Calibration is local. The judge changes how the next
candidate is trained.

Starting at the incumbent student, use four new split minibatches,
one per ascent step. Each training world produces a teacher $B$
from a new reset with the frozen teaching recipe for this
revision. Use its selected grader on $X$. A student reset on
that same $X$ produces the final matrix $B'$.
Here $f_i$ is the centered descriptor score on $xB'$ at
site $i$, without normalization or adding back $.25x$.
Take the minibatch-average gradient of the raw score above,
clipped to Euclidean norm one, then Adam ascent with bias
correction, rates .8 and .95, learning rate .05 and stabilizer
$10^{-8}$ after the square root. Retain moments across accepted
revisions. No gradient passes through the assessor.

On four more fresh worlds, reset incumbent and candidate on
unsplit boards. Strong promotes only on strictly positive pooled
$\langle B'-B,J\rangle$ using Frobenius inner product. Blind
substitutes the [independent degree orientation](TWINS.md) from
48 additional public boards in each test world. Apply the
unskewed statistic $\sum x^\top e$ where $e$ is the unnormalized
degree-weighted sum of descriptors after centering degrees at
each site. Its skew part has positive scalar expectation times
$J$ as in 26B. This is a test of calibration, not of final search.
Rejecting retains both previous recipe and previous judge. This
selection set does not enter Adam.

* Self uses the incumbent recipe for teaching and revises the judge.
  In Strong all link grades use the intended pairs. In Blind all
  use the other graph, including judge selection. Calibration
  inputs are identical. Strong runs before Blind at each generation.
* Static and First keep the teaching recipe at G0 and G1
  respectively. They continue choosing among the exact same new
  offers and their own incumbents. Their students keep learning.
* Fixed keeps the E4 judge and updates the teacher's recipe.
  Uniform replaces it by uniform weights. Random replaces
  the six Qwen offers with uniform independent programs.
  Score all their menus to match work. Direct optimizes
  $\langle B',J\rangle$ on the same split inputs without a
  teacher. This privileged reference is diagnostic.
* For G3–6 also replace Self's teaching recipe by G0 or G1
  **for this update only**, starting with the exact student,
  incumbent judge and Adam state of Self. Reselect judges.
  Separately freeze just the judge code at the installed G1
  code, or use G1 as source with Self's current winning code.
  Evaluate the actually installed results, including vetoes.
  Interventions cannot supply further candidates to Self.

## Decision before key 8311

One paired public pass. Lock [fit](split_fit.py) before reset.
Key 8312 gives 64 fresh worlds with 48 boards each and the same
[20-site clients](TWIN_RULES.md) with 16 starts and 64 DFS
branches at each width 12,16,20,24,32,48,64. Only the sixty
numbers transfer. Report exact pass@1,4,16 subset counts,
maximum width D* at mean @1 at least .5, independent feasibility
certificate checks, and difference from planting. No client
output influences training.

Require at least three revisions where both pooled @1 and @4
rise. At least two in G3–6 must also beat both one-step G0
and G1 replacements on both scores. Require G6 to beat G0,
Static, First, Fixed, Uniform, Random and hand controls by
two percentage points on both measures, with no @16 loss
and strictly greater D*. Separately test whether replacing
the judge code matters on productive steps. Without a win
over fixed and random offers no claim for the LLM. Without a
cost win no promotion. Require Strong and Blind before a fresh
public replication.

Hand controls use the same 48 boards six times and default
readout, replacing the four voting pairs by the six schedules
in [Tuned](ASSEMBLER.md) or constant temperatures
.4,.65,1,1.5,2,2.5 by pass with unit gains. The spectral
regularizer and evidence weight stay fixed. Test longer
search from G0 as well, converting elapsed offline cost on
this machine into a competing branch allowance. Detail the
timing conversion before reset. No normalization by a guessed
training FLOP factor.

The paired learning arms each use 36 model proposals or their
random replacements, 18,432 padded prompt and 288 generated
tokens including terminators. They use 6 times (one selection,
four training, one approval) times four calibration worlds,
plus the approval probes. Search caps match exactly. Repeated
offers can share identical computations. Report time and
logical work separately. The direct and hand controls save
work. Earlier public scratch keys 8300, 83002–03 and 83020–21
informed the 48-board size, voter, optimizer and rate. At
.09 an unconstrained privileged fit peaked near .91 weighted
alignment and fell to .58. At .05 a 24-step scratch fit using
its own scores and split views reached .877 against .786 for
uniform votes and .891 with direct targets. Those runs had
no LLM, vetoes, or client comparisons. Key 8331 exercised
a single step before this test. No sealed evidence or claims.
