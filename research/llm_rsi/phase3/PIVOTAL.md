# 20C · When can a better test writer help?

A capacity check after [20B](PROCEDURE_RESULT.md). The aim is to
decide **before training** whether an editor could improve how
the system tests candidate corrections. We allow it any amount
of planning. Only the number of answers is fixed. Even this can
leave almost no margin over a fixed rule. All results are about
identifying a correction, not the downstream solve rate.

## Experiment and estimand

Give the learner all but one vote of the [20A](REWEIGHT.md)
majority. This is a more informed, active experiment. One vote
is constant +1. There are k known independent signed parities
(k odd), one unknown signed parity and d input bits in all.
Each signed parity is $(-1)^{b+a\cdot z}$ over the binary field.
The unknown mask is uniform outside the span of the known masks,
its sign is uniform independently. Write $m=d-k\ge2$.
Choose queries adaptively. A query at z returns the majority
bit with error rate $0\le e\le1/2$. Independently per distinct z
a hidden coin of probability $\rho$ fixes that point's first error
for all repeats. Otherwise errors are independent. The objective
is the probability of returning the **entire correct function**
under the prior. A fixed list can decode optimally after all
answers. A fixed policy can also use the previous answers to
choose each question. A comparison only to a fixed list credits
the editor with the value of ordinary feedback.

### Which questions can teach anything?

Use the k known exponents as coordinates x, completing them
to an invertible affine transformation with m free bits w.
Only $|x|=(k+1)/2$ makes the known votes tie. Else the unknown
vote has no effect and a computer can simulate the answer,
including the copy coin. Replace each such question by any
pivotal one, ignore the reply and simulate the old reply.
This preserves fixed lists as well as adaptive experiments.
An ignored visit does not change the joint law of the retained
replies, by exchangeability within a point. We therefore
optimize over pivotal questions only. On this slice observe an affine
function on $(x,w)$ whose coefficient on w is nonzero.
The rows $(1,x)$ span k dimensions. They satisfy one parity
relation. For $k\ge3$, exchanging a one and a zero gives every
pair difference, hence the full even subspace of dimension
$k-1$ with zero intercept. One original row supplies the
intercept. For $k=1$ there is one row. Adding w supplies m
more dimensions. The slice occurs with probability
$\binom{k}{(k+1)/2}/2^k$ under uniform input. At k=7 it is
35/128. Two signed votes differing by the slice relation give
exactly the same function. Every class has two representatives.
There are $M=2^k(2^m-1)$ equally likely functions.

In the absence of noise a fixed list of pivotal rows of rank
$r+s$ with rank r on $(1,x)$ identifies exactly
$2^{r+s}-{\bf1}_{s=m}2^r$ different answer strings. With
$s<m$ the quotient by the first r columns of information
has a nontrivial kernel on the m free coefficients. Every
answer has a preimage with nonzero free part. With $s=m$ the
$2^r$ answers from zero free coefficients have to be dropped.
Divide the number of strings by M for maximum exact success.

## A bound that includes feedback

Put $p=1-e$. With independent errors, fix the strategy's
randomness. For any one target, answer strings of length t
are in bijection with error strings. Invert one step at a time
using the previous answers. Thus the list of likelihoods over
all pairs of targets and strings contains
$M\binom tj$ copies of $p^{t-j}e^j$ for each j. A decoder selects
one entry per string. The sum of the largest $2^t$ entries
divided by M bounds the success probability. This also bounds
the copy model. Use private coins and independent answers to
simulate it by ignoring fresh replies to sticky repeats.

For $t<d$, the exact optimum is $(2p)^t/M$. Take t independent
pivotal rows with the last free bit zero. They exist by the
same span argument. Every outcome has a noiseless explanation.
At $t=d$ the optimum is $p^d+ep^{d-1}/(2^m-1)$. Use a basis.
The excluded $2^k$ strings form a proper linear subspace.
Flipping any one coordinate outside that subspace gives
a valid string for each excluded one. These fixed designs use
distinct questions. No editor can improve either number.

## First strict advantage, with its exact size

Specialize to $k=1$. The pivotal slice has $d-1$ free bits.
A target is now a nonconstant affine binary function on those
bits. Evaluating at 0 and the $d-1$ unit vectors identifies it
with an arbitrary d-bit word except the two constant words.
Any query is an odd sum of these coordinates, and every such
sum is available. Write $M=2^d-2$.

**Theorem.** Fix an integer $s\ge3$, write $b=2^s$, and take
$b+1\le d\le 2b-2-s$. For all $0<e<1/2$ and any copy probability
the **first** budget with a strict feedback advantage over every
fixed list is $t=d+s$. At this budget the optimum is

$$
 U=p^t+(2^t/M-1)ep^{t-1}.
$$

Write $\ell=2b-1-t$ and let $L=\ell$ except $L=3$ if $\ell=2$.
The gap to the optimal fixed list is exactly

$$
 \Delta = 2L ep^{t-2}(1-2e)/M.
$$

The formulas extend to e equal to zero and one half with no
strict advantage. In this range $M<2^t\le M(1+t)$, since
$t+1\ge b+2$ and $2^{d-1}>t+1$. The same holds at all smaller
redundancies. Hence U selects all noiseless entries, then only
single-error entries. For $0<e<1/2$, equality in the independent
bound requires every noiseless target
to have a distinct transcript, and each leftover transcript to
be explainable with one error.

**Feedback construction.** Ask the d basis questions first.
Call the resulting word y. At most one coordinate i makes
$y+e_i$ constant, since the excluded words are distance d apart.
Choose an s-by-d binary matrix B. Give b columns all s-bit
values once each. Use the all-ones vector as one extra column
and zero for the rest. Permute columns so any exceptional i
gets the extra column. Ask the s row sums of the *target*.
Each row has odd weight $b/2+1$, and all are distinct and
different from basis questions. Take the clean target y if
allowed and the suffix equals By. Otherwise add to y a unit
vector from the complete set of b columns, following those
columns through the permutation, indexed by the difference
between the observed suffix and By. The target is allowed
and one earlier error explains the entire transcript. This
attains U even with copying. The rule does not know e or
$\rho$ and uses no training.

**Static obstruction.** Independent errors upper bound the
copy experiment for the same query list. A rank-deficient
list loses at least $M-2^{d-1}$ noiseless entries, each costing
at least $p^t-ep^{t-1}$ in the unnormalized sum. This is
larger than the claimed loss because $M-2^{d-1}>2L$ and
$p>e$. For full rank, the set C of noiseless replies including
constants is a d-dimensional binary linear code. C contains
the all-ones vector. A parity-check matrix H has s rows,
kernel C and columns summing to zero. Its syndrome $Hy$ is
zero for every clean word and is column i after flipping bit i.

If some nonzero syndrome is absent among the columns, all
$2^d$ words in its coset are distance at least two from C.
Otherwise let a be the number of singleton nonzero syndromes
and z the number of zero columns. Each singleton leaves two
holes, since flipping the only possible bit can give either
excluded constant. With $z=0$ both excluded constants are
also holes. There are at least $2(a+{\bf1}_{z=0})$ words at
distance at least two. Each costs at least
$ep^{t-1}-e^2p^{t-2}$. Counting columns gives
$t\ge 2(b-1)-a+z$, hence $a+{\bf1}_{z=0}\ge\ell$.
When $\ell=2$, equality would require one zero and two
different singletons, or no zeros and one singleton, all
others doubled. Neither XOR is zero. Thus the lower bound
on the weighted loss always holds.

**Static attainment.** When $\ell=1$ double every nonzero
syndrome with no zeros. Otherwise choose L distinct nonzero
syndromes with XOR zero, use those once, double all other
nonzero syndromes, pad with zeros. Such a set exists for every
$3\le L\le b-4$. In dimension 3 use a plane minus zero and its
complement among nonzeros. In dimension 4, sizes 3 through 7
use the same 3 and 4, then $\{1,2,4,8,15\}$ in binary,
two disjoint triples $\{1,2,3\},\{4,8,12\}$, and all seven
nonzeros in a hyperplane. Complement for larger sizes.
For the induction take half the space with n nonzero points.
It supplies every size from 3 through n except $n-2,n-1$.
For those use four points of an affine plane in the other
half plus $n-6,n-5$ points respectively in the first half,
then complement as needed. Here $n\ge15$.

These columns give rank s, zero sum and every nonzero sum
of check rows has weight at least $b/2\ge4$. Choose a basis of
the kernel starting with all ones. Its generator columns give
allowed query points. They are distinct since equal columns
would put a word of weight two in the row space of H.
Every nonzero syndrome with two columns has a valid one-bit
neighbor, since two strings at distance two cannot both be
constant. The two excluded constants have one-bit neighbors
when there is a zero column, otherwise two equal columns
give two-bit neighbors. For each singleton hole, take two
other nonzero syndromes summing to its syndrome. Flipping
those two bits gives a word at distance three from a constant,
hence valid. This realizes exactly the loss claimed.

**Earlier budgets.** For $1\le s'<s$ build H from two copies
of every nonzero $s'$-bit column and at least one zero, using
more zeros to reach $d+s'$. For $s'=1$ use four copies of
the one. There is room since $d\ge2^s+1$. The same construction
gives distinct tests with no holes. Together with the rank
argument this proves the onset statement.

At $d=10,e=1/5$ and 13 queries, the two exact successes are
15.13980% and 15.13375%. This strict separation is far too
small to justify an expensive editor experiment. The theorem
makes no statement about other d ranges, longer budgets, or
choice of auxiliary data.

## A second barrier after allowing a fixed adaptive baseline

At $k=1,d=3$ the six nonconstant affine functions are exactly
the six ways of marking two of four points. Let Split always ask
the question with posterior probability of a **clean** positive
answer closest to one half. Allow optimal tie choices. For an
exact Bayes decoder write A for optimal feedback, F for the
best fixed list, S for the best Split policy. Define
$D=e(1-\rho)p^2(1-2e)/3$.

| Queries | A − F | A − S |
|---|---|---|
| 1–4 | 0 | 0 |
| 5 | $D(2p+\rho e)$ | 0 |
| 6 | $2Dp(p+2\rho e)$ | $Dp\rho e$ |

The largest possible last entry is **9/8192**, or 0.110
percentage points rounded. Maximize $\rho(1-\rho)$ at one half.
The derivative of $e^2p^3(1-2e)$ is $ep^2(2-11e+12e^2)$,
with the only interior maximum at one quarter.

[Exact checker](pivotal.py). Write $u=(1-2e)/e$ and
$v=\rho/(1-\rho)$. For a target, m matches in n visits to a
point give an ordered-history mass with numerator

$$
 (1+u)^m+v{\bf1}_{m\in\{0,n\}}(1+u)^{{\bf1}_{m=n}}(2+u)^{n-1}
$$

and divisor $(1+v)(2+u)^n$ for $n>0$. At zero visits take
numerator and divisor $1+v$. The first term draws independent
errors, the second copies the first answer on unanimous paths.
Multiply over points and keep integer coefficient arrays.
Every terminal state has a target dominating coefficientwise.
Add the two child arrays and maximize over questions. No
probability reweighting is needed because the child arrays
already include the full path. Sorting the four count pairs
preserves the decision value since the prior is invariant under
all point permutations. For fixed lists instead sum terminal
arrays with their binomial multiplicities over count outcomes.
Every maximum is checked to be achieved by one option.
At u=v=1 the sum of all coefficients for a target at any node
is bounded by $16\cdot3^6$. Even summing all six targets and
taking signed differences twice fits signed 64-bit arithmetic.

For Split let $Z_i$ be the signed sum of likelihood polynomials
under answers at point i. Compare $|Z_i|,|Z_j|$ by checking
common coefficient signs of $Z_i+Z_j$ and $Z_i-Z_j$. Exclude
only strictly dominated choices in an outer computation and
allow only certified closest choices in an inner computation.
The optima agree. Finally compare the two gaps at $(t+1)5$
rational points on a product grid. Both sides have degrees
at most t in e and four in $\rho$ after clearing the odds.
Univariate interpolation in each variable proves the displayed
identities. On the boundary, certified interior choices remain
admissible by continuity on positive-mass histories, and
the Split deficit vanishes, so expanded ties cannot change it.

[Design generator](pivotal_design.py) and
[construction tests](../../../tests/test_rsi_phase3_pivotal.py)
exercise rank, syndrome counts, all transcripts at d=10,
and the small exact checker. No new model or sealed run.

An independent GPT-6.3 Astra reviewer recomputed the small
gaps at 54 rational settings, the syndrome obstruction for
213 dimensions over s = 3–7, and the rank count for all 4,112
row subsets in two small cases. The review prompted the explicit
reduction to pivotal questions and the decoding convention after
permutation. A test at larger s found a missing whole-hyperplane
case in the subset generator. The corrected version passes
every admissible dimension through s = 8.
