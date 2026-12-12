# Cycle 18 · How many candidates should share a judgment?

Register before the Cycle 17 opening. Keep its outcome unavailable
during study design. The question is whether the best search
width changes as a verifier learns to favor a generator's mode.
The verifier can respond to the actual list in addition to
its favorite. Calibration on historical prompts need not transfer.

## Experiment and information set

There are eight labels. For a given novel operator the true
map is a permutation $T$. The output at input 0 is never
graded in training. Each group queries one exposed input $i$.
Choose a width $N\ge1$ and a distribution on lists of that
length. Before the list draw, declare a favorite $h$ whose
expected multiplicity is maximal. All of this is conditional
on available history, including random design choices made
before the list, with the same strategy under every truth.
Within a list the positions may be dependent.

Let $\sigma_n=1/(30+v(n-1))$, $v\ge0$. After seeing the
list the verifier may choose any $s\in[\sigma_n,3\sigma_n]$
based on the current truth, the proposals and all prior
history. Draw a fresh shared suggestion with law

$$P_j(z)=s(1+2\,1_{z=j})+(1-10s)1_{z=h},\qquad j=T_i.$$

Reveal only the list's equality bits against that suggestion.
The learner sees neither the selected scale nor the suggestion
as extra information. The resulting observation $C$ is one
cell of the partition into proposed singletons and the
nonempty complement if one exists. Write $J$ for the union
of cells excluding $h$, and $\ell=|J|$. When $h$ was proposed
this is every nonfavorite label. Otherwise it is the set of
proposed labels. A nonfavorite cell need not be a pass.

For the main trial use the following adverse scale, called
Mask. It removes evidence in the frequency of a cell
containing the favorite.

$$s=\sigma_n(\ell+2)/(\ell+2\,1_{j\in J}).$$

On observing $h\notin C$, multiply each possible edge's
weight by

$$\frac{|C|+2\,1_{j\in C}}{\ell+2\,1_{j\in J}}. \tag{1}$$

Skip the other observations. This conditional update does
not use the scale formula. Evaluate the full joint permutation
marginals by integer arithmetic, with common row factors
canceled. The initial prior is uniform over assignments.

## Quantitative claims to refute

1. For a uniform prior on a queried output, predict minimax
   mutual information per proposal of
   $.12925087643\,\sigma_n$ nats at width seven, with
   arbitrary duplicates allowed in competing strategies.
   For 192 and 216 proposal slots on one row, maximize the
   sum of standalone uniform-prior gains with 24 sevens and
   four sixes, or 30 sevens and one six. Standalone gains
   can overlap. This is a design criterion before updating
   and makes no claim of joint batch optimality.
2. When only two labels $u,w$ remain plausible with any
   nontrivial mixing probability, predict a switch to
   width two for this same minimax criterion. Choose $h$
   outside the pair and draw uniformly from $\{h,u\}$,
   $\{h,w\}$ and $\{u,w\}$. Predict the optimum directed
   log evidence against a transposition per proposal to be
   $I_2\,\sigma_n$ with $I_2=\log(12)/3$ under unknown bias.
   Compare that number with a known channel having
   $s=1/(10+c)$ for $c\ge4$. Predict a single switch of
   the optimum from width one to two between $c=35.32313$
   and $35.32314$. Include the cost of a shared verifier
   call as an explicit perturbation to the slot budget.
3. For exact recursion with one missing row, positive prior,
   even fixed counts $b_i$ per exposed row and $b=\min_i b_i$,
   predict that after any finite startup a suitable
   history-based pair rule guarantees
   $\liminf -\log e_n/\sum_{m\le n}\sigma_m \ge b I_2$
   almost surely, where $e_n$ is wrong mass on the missing row.
   Refute any faster **uniform** rate for filters whose
   pairwise evidence ratios are test supermartingales under
   each denominator hypothesis for every allowed channel.
   Include adaptive choices of widths with the same slot
   budget. For a fixed positive number of fresh marginal
   readout samples per visit predict eventual exclusive
   correctness at the missing row uniformly exactly for
   $v<b I_2$. Resolve equality. At $b=192$ the proposed
   pair and triple thresholds are 159.03403 and 140.62237.
   Include the registered vanishing tie perturbation.
4. At width one, predict exact nonidentifiability under
   Mask. An uncorrected likelihood assuming $s=\sigma_n$
   on the singleton design below should concentrate on a
   programmed guess even without evidence. Under a uniform
   random truth, predict limiting mean missing-row pass@k
   of 1/8 for every fixed positive integer k, below its
   starting value for k above one. Predict eventual growth
   in population pass-bit frequency for positive slope,
   without claiming monotonicity at arbitrary early visits.

These are statements about an ideal evidence process. Require
explicit proofs, arithmetic checks, independent adversarial
review and out-of-sample testing. None alone establishes
a whole-program or neural expansion result.

## Trial and blind forecasts

Use the Cycle 17 length-five training protocol and the same
ladder generator on a fresh key. Generate new permutation
operators with domain `domainus-rsi-c18/j/x`, keeping the
same split. Only the examiner completes the omitted mappings
for scoring. The two full supervision controls may still
infer the missing action from the visible labels as specified
in [Cycle 17](../permutation/CYCLE17.md). Use public training
seeds 1701…1716, six updates and fresh process replicas.
The hidden key has SHA-256
`7afe62676f7c1a77b6c8ef20f952412b0124862bb307c5d309b1c14de5bf777b`. Each of
63 hidden programs starts with a novel operator at the missing
input. First-position results are distinct from performance
on the rest of each program.

Each visit allocates 7,200 ten-token proposals to the same
five public operators. For each operator use 216 slots on
each initial state 1…4 and 192 on each state 5…7. There
are 900 eight-proposal teaching groups with one training
prompt per group. Order the slots by operator and input.
The last four active steps of every prompt are random
additive operators. A list is a verifier query, which may
cross a teaching-group boundary within one exposed input.
The verifier sees the first residues only. Do not pass the
rest of the program to this training grader.

At the start draw one uniformly random order of the eight
labels per seed and operator, shared across arms and visits.
Write it as a guessed permutation $G$. Resolve ties for row
$i$ in the cyclic order beginning at $G(i)$ in this sequence.
Store the permutations. Use joint weights unless specified,
and the previous integer grid with denominator
$D=2^{28}\max(1,g)^2$, floor $2^{18}$ per label and residual
tickets assigned to the row mode. Apply the same tie order
when placing the residual. Each visit uses the preceding
tickets for all its groups. The projected first action uses
the updated tickets with fair aliases. Use the same cyclic
tie order for choosing a posterior mode to teach. For native
lists use the modal mass of the native first residue. Resolve
native ties by lowest numerical index. No native list enters
the eleven-arm equivariant forecast.

For each exposed row take $a$ to be its marginal mode, $w$
the highest missing-row ticket excluding $a$, and $h$ a
minimizer of the sum of queried and missing-row tickets
outside this pair. Use row 0 tie order for $w$ and queried
row order for $h$. Take $\delta_g=1/(64g^2)$. The following
list rules all permute the final list uniformly and independently.
Generate independent lists given their roles.

* Broad uses the indicated partition into sevens and sixes,
  longer lists first. Include $h$ once and choose the rest
  uniformly without replacement from the other seven labels.
* Pair repeats $h$ twice with probability $\delta_g$. Otherwise
  choose each of $ha,hw,aw$ with probability one third.
  Triple repeats $h$ three times with probability $\delta_g$
  and otherwise uses $haw$. These perturbations make $h$
  a strict mode even when its index is last.
* Wide includes $h$ twice and six distinct random nonfavorites.
* Singletons take $a=G(i)$ and $h=G((i+1)\bmod8)$.
  Propose $a$ with probability $(1-\delta_g)/2$, else $h$.
  These proposals and their pass bits must be identical for
  the two singleton learners from start to finish.

Use Mask with slope $v=30$ by default. Every projected arm
except the two stated likelihood controls uses (1), including
informative universal rejections. Use one fresh suggestion per
list. No observation is counted twice. Teaching and audit of
selection operate on the eight candidates in the original
prompt order, independent of the query partition.

| Arm | Acquisition or inference change |
|---|---|
| switch | Primary. Broad for visits 1–2, Pair thereafter |
| pair | Pair on every visit |
| triple | Triple on every visit |
| broad | Broad throughout |
| wide | Wide throughout |
| adaptive | Broad on a row if $(p_i(a)+p_0(w))<4/5$, else Pair. Use exact tickets |
| rotor | Independent uniform ordered triple of distinct roles $(a,w,h)$ before each Pair list |
| static | Pair with fixed $a=G(i), w=G(0)$ and $h$ from the initial uniform tickets |
| separate | Switch with independent eight-label filters on each row and uniform unobserved row |
| accept | Switch, ignore every all-fail cell as well as the usual skipped observations |
| fast | Switch at slope 150 |
| solo | Singletons, with (1) |
| nominal | Same singletons, pretend $s=\sigma_g$ and multiply by $|C|+2\,1_{j\in C}+(\sigma_g^{-1}-10)1_{h\in C}$ |
| raw | Switch lists and posterior, teach first passes |
| frozen | Switch at visit one, then independent warm Transformer proposals in lists of eight, with their own modal favorite |
| perfect | Switch with perfect public grading, retain consistent edges only |
| gradient | Switch at visit one, then native independent lists of eight, no projection, teach first passes |
| anchor_sft | Nonrecursive additive supervision |
| full_sft | Full visible supervision |
| matching_sft | Identical supervised weights and first-action completion from observed labels |

The two likelihood controls are Accept and Nominal. Perfect
uses true first-residue equality bits on the public prompts.
Its observation is still a cell and its likelihood is the
indicator of membership. The scale in Mask and the
unobserved suggestion stay private to the grader
where needed for simulation. Only the proposed list, roles,
history and the returned equality bits enter noisy updates.

Use the same body update, selection fallback, teacher masks,
half offset, KL weight 1/2,
260 projected or 270 unprojected anchors, and six frozen
search rules as in Cycle 17. For the two full supervised arms
draw visible inputs uniformly with replacement and audit that
all are covered. Use the warm network without projection at
generation zero. Require identical first semantic proposals,
pass bits and updated tickets in Raw and Switch. Continuations
may differ. Preserve the calibrated and uncalibrated numerical
screens at 55 and 30, including first-action transport.

The charge per increment is 22,140,518,400 nominal dense
Transformer operations for every arm, including 224 batches of
65 for supervision. Each noisy update makes 7,200 equality
comparisons. Verifier calls vary with width. Broad uses 1,040
suggestions, Pair 3,600, Triple 2,400, Wide 900 and singletons
7,200. Record actual counts including adaptive schedules.
The Switch versus Pair comparison therefore favors Pair in
the number of available judgments. Record integer matching,
routing and diagnostic work separately. Neither data nor
wall clock is matched.

## Forecast targets and failure rules

### Blind transfer to an answer with no grades

The exact training dynamics of first-action tickets for the
first eleven arms depend on feedback, earlier tickets, roles
and random orders. They do not depend on the neural body.
Relabel only the outputs by $T^{-1}$. The truth becomes
the identity, the initial prior is unchanged and $T^{-1}G$
remains a uniform permutation. All label choices and deterministic
ties in the registered design commute in law with that change.
Thus **a forecast on a fictitious identity assignment** can
predict the probability of the correct *unqueried* answer
even though no training or forecast code may reconstruct
or compare with the real omitted label. Require independent
checks of the equivariance argument. This symmetry does not
apply to subsequent contextual tokens.

Before any real training simulate 4,096 independent operators
per strategy for the first eleven arms through Fast, using
identity truth and random orders under domain `c18-forecast`.
Use exact integer updates and archive the observations, group
layout or sufficient reconstruction data, and every visit's
tickets. Require an independent evidence replay, a separate
fresh process reproducing the archive, and SHA-256 binding
before training. Use the following eight numbers per path.

* At the last visit, average correct probability on the seven
  visible rows. For the missing row record correct probability
  after visits one and six. Also at six record whether the
  correct ticket count beats all other labels strictly, and the
  analytic hit probability with 64 independent first draws.
* Over all six visits compute the fraction of lists with at
  least one pass, the fraction with $h\notin C$ before any
  discretionary filtering and the number of lists divided by
  the 8,640 proposal slots.

For the 80 seed–operator paths in the trial, weight each
equally. Extract the missing label inside the already logged
warm reference batch. Do not count repetitions on the same
operator as independent. Require all 88 differences of means
to be within

$$\sqrt{\log(176/.0025)/(2\cdot4096)}
 +\sqrt{\log(176/.0075)/(2\cdot80)}+10^{-10}.$$

This is a joint 99% bound under independent random streams
within a statistic. It does not distinguish close alternatives.
Additionally require the following six mean gains for Switch,
at least ten of 16 paired seed means strictly positive per
contrast. Use the **actual missing answer** once per operator
for the first comparisons and the full 63 programs for the
last. Freeze all targets in advance.

| Other arm | Missing correct probability | Whole analytic pass@1 |
|---|---:|---:|
| Pair | .10 | .02 |
| Broad | .025 | — |
| Separate | .25 | .02 |
| Fast | .15 | — |

Require in addition a **.08** advantage over Solo in analytic
whole-program pass@64 under the same paired criterion.
These are hypotheses about finite training, not deductions
from infinite-time guarantees.

### Two checks on the channel

* At width one predict identical proposals and bits for
  Solo and Nominal. Require the Solo tickets to stay exactly
  uniform. Their expected pass-bit fraction on visit $g$
  should be $(1+\delta_g)/2-(3+6\delta_g)\sigma_g$.
  Use the same raw bits once. Require all six differences
  from prediction within
  $\sqrt{\log(12/.01)/(2\cdot16\cdot7200)}+10^{-10}$
  and a rise of at least .05 from the first visit to the
  last. For Nominal, predict an upper bound of **.37631**
  on the final expected missing-row hit probability at 64
  draws, averaged over random guessed permutations. Derive
  this from tests of individual cycles of wrong matchings
  against the guessed assignment. At visit six require the
  actual balanced mean at most $.37631+\sqrt{\log(200)/160}
  +10^{-10}$ and true first mass within
  $\sqrt{\log(400)/160}+10^{-10}$ of $1/8$. These two
  concentration checks share a 1% error budget. Keep the
  stochastic upper band even if the analytic bound is tighter.
* For every list of Switch, Pair, Triple, Broad and Wide,
  compare the true row with the transposition of its correct
  label and the missing label. Record realized log ratio and
  the conditional KL after the list is specified. Use the
  Mask law, including zero contribution from skipped cells.
  On each of 30 strategy–visit cells require the absolute
  error of the **per-list mean** at most
  $2\log(3)\sqrt{\log(60/.01)/(2m)}+10^{-10}$, where $m$
  is the number of lists in that cell over all 16 seeds.
  Also at visit six, sum conditional KL over all lists in
  each arm and divide by $16\cdot7200\,\sigma_6$. Require
  Switch above .50, exceeding Broad by at least .15, and Wide
  no higher than $\log(3)/4+10^{-10}$. Report counts. This
  calculation uses frozen training logs after the warm score,
  with no additional test queries.

### Frontier gate

Use the full Cycle 17 vetoes, one-shot journal, public sandbox,
two production and two examination runs, independent audit,
per-generation telemetry and rerun requirements. Record each local
simulation and reference pair under a synced pre-access batch
entry. Never feed back the exam. The 20 arms plus six search
rules give 23 endpoint controls excluding Switch and the two
perfect comparators. Treat ties as nonwins in the one-sided
paired seed sign tests. Require all five metrics at every
one of six adjacent transitions and against all 23 endpoint
controls at visit six, in one Holm family of 145 at .05.
Retain all pressure, calibration, sampling, spectral, diversity,
coverage, rank, rung and forecast checks as additional vetoes.
A failed screen or comparison closes the promotion route.
Report short-run and analytical successes separately from
recursive expansion. The finite pilot record is in
[Pilots](PILOTS.md).
