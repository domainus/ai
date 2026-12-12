# Cycle 16 audit · what the pass bits identify

[Registration](CYCLE16.md) · [search design](DESIGN.md) ·
[feedback boundary](BOUNDARY.md) · [public forecasts](FORECAST.md)

## Which information reaches training

The public grader generates one suggestion per slate of
eight and returns an equality bit per proposal. The projected
update receives its current weights, proposals, favorite,
channel parameters and these bits. On universal rejection
its sufficient statistic is the complement of the represented
set. The rejected labels still change the likelihood.
The learner never reads the suggestion or validity. The
producer keeps these separately for audit. The training
worker knows the public rule family, is sandboxed away from
the examiner and receives no test data. This is a controlled
synthetic channel with known likelihoods. It is not a
demonstration of learning an unknown verifier.

Downstream of the grades there are two distinct paths.
The body fits the first passing action and 260 additive
anchors per update in projected arms. No pass means no
synthetic action target in that group. The residual offset
fits the projected law on 40 public first contexts and also
affects later occurrences. The integer projection itself
overrides only the first novel action. Hence even Stranded
can learn in the body. Static keeps proposing the initial
law but updates the student and its residual. Frozen uses
independent warm draws after visit one. Gradient uses its
actual unprojected Transformer after visit one. Deployment
at visit zero uses the original warm model for all arms.

One projected increment costs $7200F+(4\cdot1160+40)S$,
where $F=2745600$ and $S=506880$ count dense forward work
for a full rollout and a padded training sequence. This is
$8064F=3\cdot14560S=22140518400$. Gradient uses $4\cdot1170S$
after rollouts. The common warm fit, diagnostics, independent
audit and replicas are separate. The training record counts
900 suggestions and 7,200 comparisons for a noisy visit.
Perfect uses no suggestion coins. Count one integer draw for
Same or Spread, eight for iid and nine for Reveal, plus a
permutation for Spread and Reveal. The eight score terms
per kept group describe likelihood contributions. Vectorized
identity factors, sorting, bit generation, nonlinear work,
arbitrary-precision products and optimizer overhead are
outside the dense budget. Runtime and information differ.
The full supervision arm has far more labeled data.

For a deployed checkpoint each evaluation uses 63 prompts
times 128 fresh trajectories and the independent frozen
selectors. Reference KL, valid and greedy paths, public
probes, warm preference and projection probes are diagnostic.
Each projection check calls the current deployed and body
models once each on 40 one-token inputs. Its previous law
comes from stored tickets. This costs $2K$ such batches per
arm and seed. The previous scheme also evaluated the preceding
model after the first visit. Copying its $3K-1$ formula here
would overcount 41,600 one-token evaluations per replica.
The additional 2,709,504 routing groups use saved first logits
and no grader or new model calls.

## Numerical and evidence checks

* The [training replay](audit.py) reconstructs labels, slates,
  first logits, continuations, masks, grade confusion counts,
  integer likelihoods and calibration. It refits every
  optimizer step against the saved inputs and checks the
  entire state. [Separate decoding](decode.py) solves Reveal
  by bisection and tests all eight possible suggestions against
  the observed bits. Training stores marginal log probabilities
  and actual joint draws separately. Multiplying the marginals
  would give an incorrect slate likelihood.
* Integer tickets can have non-dyadic probabilities. The
  [deployed sampler](deploy.py) uses the same 53-bit uniform
  digits in the same order as ordinary sampling. For projected
  first actions it forms the 16 exact joint masses from tickets
  and the binary64 alias split. If the primary uniform interval
  straddles a cut, it appends independent 64-bit words until
  one cell contains the interval. With a fresh uniform bit
  stream the probability of needing more than $j$ extra words
  is at most $15/2^{53+64j}$, by a union bound over the cuts.
  Half-open intervals assign equality to the next cell.
  An interior midpoint sends the chosen action to the inherited
  prefix sampler. The preflight checks all sixteen midpoints
  for every novel first input at each projected checkpoint,
  requires mass above $10^{-10}$, and verifies every realized
  first token during scoring. Log probabilities, continuations
  and analytic path masses use the usual floating-point model.
* The range limits stay at 55 for span and 30 for alias-pair
  log odds against the other fourteen tokens. Let $w_i$
  include the learned norm scale, $b_i$ the row bias and
  $x$ the normalized vector with $\|x\|\le\sqrt{32}$.
  For each pair and each competitor distribution $q$,
  Jensen applied to $\log\sum_j q_j e^{w_j x+b_j}/q_j$
  bounds the competitor log sum below by
  $\bar w x + C$, where $\bar w=\sum_j q_j w_j$ and
  $C=\sum_j q_j(b_j-\log q_j)$. Thus log odds are at most
  the log sum of the two exponentials with arguments
  $\sqrt{32}\|w_i-\bar w\|+b_i-C$. Take the smallest
  bound for $q$ proportional to $e^{t b_j}$ at
  $t=0,1/4,1$. At zero this is at least as tight as taking
  twice the larger exponential in the previous uniform bound.
  Record both values. This is a numerical screen in ideal
  arithmetic with explicit floating-point replay. It is not
  an interval certification of a hardware kernel.
* Before training and again at freeze, hash the 22 archives
  and check the [support](support.py) of every proposal mask.
  For Spread the set changes only at residue interval starts
  modulo the step. For Reveal check the omitted label and
  permitted fill support, including the branch without a core.
  The archives identify represented sets and cells. Only
  a fresh simulation can check every latent generating coin.
* Scoring begins only from a committed training and source
  freeze. Every test batch is journaled before truth is
  evaluated. Neither the pressure replay nor the public
  forecast check chooses a deployment program. The privileged
  search diagnostic uses the public deterministic checker
  before hidden scoring. The [harness](experiment.py) also
  checks the decoded retired release against the original
  commitment on verification. A local journal cannot rule
  out out-of-band administrator access.

## Independent attacks and repairs

GPT 6.3 Astra reviewers checked 408 complete-list optima,
1,990 information comparisons, 16,320 mask cases and 31,887
conditional configurations. The posterior interpretation
needs predictable lists from retained history. If omitted
bits influence future routes, ignoring those bits can discard
information in the routes themselves. See the explicit
35/86 example in [the proof](BOUNDARY.md). The integer
update now converts NumPy scalar inputs to Python integers
before multiplication to prevent fixed-width overflow.

An independent Gemini 4 Neon review reported running as
`gemini-4-neon-high`. It reproduced the certificate and
tested 2,616 optimization problems. The favorite-mass
assumption matters. With four slots, expected counts
$(2.9,.5,.4,.2)$, favorite in the second position, $c=20$
and $r=2$, the reviewer found an attainable mixture
beating all 24 systematic orders. Our independent
[enumeration](../../../tests/test_rsi_censored_eval.py)
uses lists with counts $(4,0,0,0),(2,1,1,0),(2,1,0,1)$ and
$(3,0,1,0)$ at probabilities $.4,.3,.2,.1$ before a uniform
permutation. Direct information gains over the best order
are .013088 for KL and .005728 for squared Hellinger.
This is outside the registered Spread optimum. At large linear bonus slopes,
ruling out eventually exclusive wrong proposals still
allows probability to concentrate on a wrong answer.

A producer reviewer used an independent random implementation
with 4,096 paths per cell. The maximum absolute difference
was .020417 rounded up, inside the .049316 simultaneous
tolerance. A mutation of $10^{-15}$ in an archived mass
could change a favorite under a tolerance-only check.
The revised replay recomputes the favored label from
integer tickets or native logits and binds the entire mass
array exactly. It also rejects impossible repeated-list
masks. The shared forecast code assumes a registered arm
and a valid perfect-grade mask. The producer validates the
arm and independently reconstructs every kept bit.

A measurement reviewer checked 14,280 loss cases, 124
independent complete-list calculations, 47,616 lists,
the 132 public tests and the 125 sign tests. It found
the diagnostic overcount and the missing independent
commitment check above. Another reviewer exercised 16,080
exact inversions with up to 18 extra words and 7,203,840
mask comparisons. An empty Reveal mask slipped through the
failed branch, and an extreme synthetic alias could send a
midpoint to one. Both now fail closed. The support validator
also checks per-entry bounds before summation to reject
overflowing rows. The reviewer reproduced the corrected
empty-mask and precision checks. These synthetic audits
used no test inputs or real training runs.

## Reproduction

Use the project Python with `./run.sh proof`, `forecast`
and `test`. Keep the matched training receipt and freeze
in separate commits before `score`. Use `verify` on retired
artifacts or `replay` for a separately journaled recomputation.
Do not repeat a primary opening. Twenty-one tests use synthetic
data. In disposable full-run checks, two driver errors first
unpacked a public generator incorrectly and then supplied
only length-five rows to a report that requires all rungs.
The report rejected those rows. The corrected disposable
run uses 21 synthetic inputs per rung and a separate journal.
Neither driver error involved the sealed ladder.
