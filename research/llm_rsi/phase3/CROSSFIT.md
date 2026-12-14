# 38E · Can a verifier improve how it trains its successor?

**Tier 1, public.** One training key. No sealed data. Strong uses clean
SQL, Blind flips a public reply independently with probability .04.
No claim of improved base weights. Same frozen Qwen3-4B layer 12,
compression and code–scope migration as [38A](CARRY.md). Each final
answer must get the entire bijection right.

## When fitting guesses preserves errors

Consider paired unit vectors in dimension $d$. There are $m$ pairs,
partitioned into companies and lists. Each list admits every bijection.
For a hard order $h$, pair $x_i$ with $z_{h(i)}$. Put
$T=d\sum_i(x_ix_i^\top+z_iz_i^\top)/(2m)$ and
$C=d\sum_i(x_i z_{h(i)}^\top+z_{h(i)}x_i^\top)/(2m)$.
Both $S=T+C$ and $D=T-C$ are positive semidefinite by expanding
the outer products of the sums and differences. With $\lambda>0$ let
$U=(D+\lambda I)^{-1}$. Fit $P=USU$. Replace all orders by maximum
weight assignments on $x^\top Pz$. A common positive scale cancels.

**Self-reinforcement.** With the same complete data for scoring and
fitting, each hard replacement increases
$$
F(C)=\operatorname{tr}((2T+\lambda I)U)+\log\det(D+\lambda I)
$$
by at least $\|C'-C\|_F^2/[2(\lambda+2\|T\|_2)^2]$.
Indeed along the segment with derivative $H=C'-C$, differentiating
the inverse gives $U'=UHU$. Differentiating the determinant in its
eigenbasis gives $(\log\det)'=-\operatorname{tr}(UH)$. Thus
$F'=\langle P,H\rangle$. This starts nonnegative by assignment
optimality since $T$ stays fixed and the score is proportional to
$\langle P,C'\rangle$. Now $P'=UHP+PHU+UHU$. The first two terms
paired with $H$ give twice a squared norm since $P,U\succeq0$.
The last gives $\|U^{1/2}HU^{1/2}\|_F^2$. Use $D\preceq 2T$ and
integrate with weight $1-t$. There are finitely many $C$. If one
repeats, the unique deterministic tie rule on that same input gives
the same next order. So the hard full-data loop stops. No implication
for correctness, soft assignments or simultaneous fits on other lists.

**Universal lock.** Suppose $m<d$ and the joint vector law has a density
on the product of unit spheres ($d\ge2$). Almost surely *every* hard
order is fixed for sufficiently small positive ridge. Fix one order,
let $\Pi$ project onto the orthogonal complement of all its differences.
Then $\lambda^2P\to\Pi S\Pi$. Every pair projects to one point and
these points are distinct within each list. To see the last assertion,
condition on the old vectors, which are almost surely distinct.
A specified nonzero old difference lies outside the span of the $m$
pair differences almost surely. Starting from the old difference,
adjoin the differences sequentially. At each step a dependent new
vector would lie on a translated proper subspace of surface measure
zero. This argument uses joint absolute continuity, no independence.
$S$ after projection is positive definite on the span of the projected
points since their doubled vectors generate its scatter. For a competing
order, twice the loss in total score in the limit equals the sum of
squared distances between the distinct projected points in this metric
for all mismatches. The strict margins survive for small ridge, jointly
over finitely many orders. Repeated Qwen aliases need not satisfy the
density assumption. The finite-ridge test below is empirical.

## Public tests and learning rule

**9143.** Sixteen fresh Qwen panels of eight companies, two lists of
sixteen per company. Starting from a random order on three companies
($m=96,d=128$), predict at least 99.5% retention after six hard fits
at ridge $10^{-5}$. Check every ascent bound. On all eight, start
from raw assignment and use ridge .2. Predict full hard accuracy
changes by less than .02 absolute. Training each company on the other
seven at each step gains over .20 against full hard. With soft teaching
predict .735–.875 link accuracy at step six and over .18 gain against
full soft. Exclusion is per step. Paths can carry earlier indirect
information back to a company.

**9144.** At each of six visits, two fresh panels as above, folds 0–3.
Begin each panel with $P=I$. Each of seven states generates nonnegative
pair weights by exponentiating logits then normalizing rows and
performing six column–row normalizations. Normalize each company's
total weight to one. In $T$ use the actual row and column sums. For
each of six updates form $T,C$ on the other seven, use the rule above
at .2 and normalize $P$ to Frobenius norm $\sqrt d$. The terminal
pupil uses all eight and $UCU$ at .15. This last decoder is fixed
throughout. No actual SQL answer enters a panel's internal states.

G0 uses logits $40x^\top Pz$. Subsequent rules use twice a fitted
log odds on 22 scalars and a constant. [Features](crossfit.py) use
raw and transformed similarities, lengths, assignment weights and
gaps to alternatives. Only these 23 coefficients survive. Draw one
proposal per row from the teacher's row distribution at every state.
Ask if the corresponding old column alone triggers the uniqueness
collision. In public practice the old index is the SQL target. Keep
all selected features and bits. Refit from zero after each visit with
penalty $5\|w\|^2$ in standardized coordinates and flip-aware Bernoulli
likelihood $\epsilon+(1-2\epsilon)\sigma(w^\top f)$. This is a working
score for queried pairs, not a calibrated joint posterior. The noisy
objective can be nonconvex.

All six arms use the same 12 panels, 84 decisions per row position,
21,504 bits, six replay fits and one common set of sampling and flip
coins. Live generates both states and questions with its latest rule.
Passive trains on G0 states and questions. Probe changes only question
selection, Path only state generation. Early freezes both at G2.
ColdPassive fixes both to 80. Intervene on visits 3, 5 and 6 by
replacing Live for data generation only with G0, G1 or the preceding
version of that teacher. G1 is that version at visit 3. Refit on the
unchanged earlier history plus the intervened batch. No tuning on
intervention outcomes. These are matched decisions and data volumes.
The number of optimizer iterations, feature evaluations for split
policies and wall time can differ. Extra diagnostics are outside an
arm's budget.

**9145–9146.** Reset twelve times on new companies from folds 5–6,
without SQL, then apply each pupil to sixteen new companies per rung
on fold 7 with [38A scoring](carry_trial.py). G0, Hard, Warm (20)
and Cold (80) are cheaper fixed rules. Extra grants G0 four times
the attempts and compares @4/16/64 against @1/4/16. Direct retains
the actual affirmative examples from Passive, with repeated hits,
and writes a single pooled decoder instead of transferring a rule.
Skip empty companies. Direct and Extra stress different budget
substitutions. Neither establishes exact compute parity.

Predict in each mode that G1 beats G0 by .01 on pass@1, G6 beats
G0 by .015, and G6 stays within .035 of Passive. A **win** requires
all checks in [screen](crossfit_trial.py) in both modes. Require
strictly rising @1 and @4, a higher maximum rung at 50% @1 and
terminal margins of at least .02/.01/0 on @1/4/16 against every
fixed and learned control. Each swap must lose over .005 on @1 and
not win on @4/16. Also beat Direct and Extra on all three. Keep
absolute acceptance gap at most .15 and joint false acceptance at
most .025 throughout. This one training key cannot establish significance.

Earlier exploration on 9111 tried residual metric polynomials after
SQL preprocessing, then hard and soft assignments, kernel choices,
regularizers, classifiers, temperatures and confidence weighting.
A post-fit polynomial did little. Excluding a company during fitting
and soft weighting helped on eight-company panels. A logistic rule
appeared to help mostly in the first two visits. The development
samples and fold 4 readouts are excluded from the checks.
