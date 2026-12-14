# 39B · Can a question writer teach a better question writer?

Public Tier 1. One source permutation and one new generation of pupils.
The test distinguishes a better final matcher from better question
selection. A second test lets fixed collectors keep every answer.

## What the previous audit changes

Gemini 4 Neon High independently recovered the two [search limits](SIEVE.md)
and [corrected intercept](TIED_RANGE.md). It pointed out that the
nonmonotone precision optimum fixes *approvals*. Take positive prior
$l$, fixed sensitivity $a$, and change the false approval rate alone.
The expected number of proposals per approval is $p/(la)$ by the
geometric series. If expected proposals grow as $c_Q\sqrt t$, the
approval coefficient is $c=c_Qla/p$. Substitution into the critical
exponent gives

$$
 \nu_Q=\frac{\pi\rho}{(c_Qla)^2}
 \left(\frac{p}{p+(1-p)\sqrt{1-\rho}}\right)^3.
$$

The inner ratio has derivative $\sqrt{1-\rho}$ divided by the squared
denominator, strictly positive. The same substitution applies to
$\sqrt{\log t}$ under retention. This is an expected cost identity
for fixed precision, with rounding to integral widths asymptotically
negligible. It does not cover a hard query cap or finite-time ordering.

[39A](SIEVE_RESULT.md) used a fixed absolute ridge, duplicate pairs
and a noisy retrieval pool. A fixed nearest-neighbor selector could
explain some of the loss. Raw beat Easy in Strong and lost in Blind.
Raw4 was absent. Replaying the selections and fits did not bind
saved deployment records back to those fits. Here we forbid repeated
pairs, include passive fits and recheck sampled deployment decisions.
The ridge remains fixed and may still interact with pair distance.

## Mechanism

Use the same public [SQL collision bit](SIEVE_TRIAL.md). A new
question costs one bit. The writer has to choose its partner *before*
getting the answer. The learner never gets a role number. Use frozen
Qwen3-4B [descriptions](SCOPE.md) $x$ and the [second view](phrase-encoding-9147.json)
of 322 individual words. The latter uses the centered layer-30 cosine
kernel $H_0$ of the last token of each word prompt. Both caches are
fixed. Reading descriptor text as a bag $z$, drop words whose source
$\log(3072/(1+\mathrm{df}))\le\log 25$. The source vocabulary and
public folds have been used before. The language model weights stay
fixed.

For every approved pair take the difference of the two bags as one
row of $D$. Fit on all retained positives at each visit, starting
from the same prior. Write $H_0=FF^\top$. A direction $b$ of the
latent word features has squared cost
$\|b\|^2+4\|DFb\|^2$. Its associated inverse metric, pulled back
to words, is

$$
 H=F(I+4F^\top D^\top DF)^{-1}F^\top
  =(I+4H_0D^\top D)^{-1}H_0.
$$

Multiply through on the left to check the equality. The first inverse
exists by positive definiteness. For the second, any null vector $w$
has $\|Dw\|^2+4\|F^\top D^\top Dw\|^2=0$ by multiplication
by $w^\top D^\top D$, hence $Dw=0$ and $w=0$. No inverse of the
singular prior is needed. Equivalently the subtraction from the prior
is $H_0D^\top(I/4+DH_0D^\top)^{-1}DH_0$, by the same multiplication.

Also refit the [39A context metric](SIEVE_TRIAL.md) $P$ on the same
pairs. For each new anchor select the unused partner maximizing

    word cosine under H + b × context cosine under P
        − c × starting context dot product − d × plain bag cosine.

Both learned cosines floor the individual quadratic forms at .1.
This rewards connections found by the teacher that raw similarity
misses. Break ties by first shuffled position. Exclude self and every
previous unordered pair, including earlier choices in the same batch.

## Public interventions and costs

Key 9150 permutes 3,072 descriptions from roles on folds 0–3. Use the
first 768 anchors in six batches of 128. Strong replies are exact.
Blind flips .04 independently by anchor, with common flip coins across
methods. All choices use the previous batch's state. Even passive
arms fit both matrices after every batch. Each arm has the same
2,359,296 source score positions per view before exclusions, 768
queries, six fits and the same final readout. Fitting costs also
depend on the number of approved pairs.

Use $(b,c,d)=(.4,1,.75)$ unless specified. Lags affect who writes
the questions. They never freeze the fits being scored.

* Live feeds both fitted matrices into the next batch.
* Second and Fourth freeze the word writer after G2 and G4.
  Stale uses the writer from two batches earlier, clamped at zero.
  Late uses the prior for the first three batches, then the current fit.
* Word uses $(0,.6,.75)$. Context and Context2 use the latest $P$
  and **always** $H_0$. Context2 uses $(.8,1.3,1)$.
* Fixed always uses the full G0 writer. Near uses G0 and $(0,0,0)$.
  Sparse uses G0 and $(0,.5,1)$. Schedule uses G0 with
  $(0,.2+.09g,.25+.15g)$ after $g$ batches.

Score Live at G0 through G6 and every other arm after G6.
For the reset let **only** the source $H$ choose 384 questions on
1,536 fresh descriptions, folds 5–6, key 9151, $(0,.7,.75)$.
There is no adaptation within this batch. Throw away both source
matrices. Fit a new $H,P$ from the prior on these approvals alone.
All pupils have the same 589,824 score positions per view, 384
checks and one fit. A passive collector can transfer its final
learned $H$ too. Reset G0 uses 384 questions written by the prior.

As a separate deployment option retain both sets of examples and refit
once on their union. Include five completely open-loop controls with
all 1,152 queries. One uses Fixed then the G0 reset questions. The
other four use the same Fixed, Near, Sparse or Schedule policy throughout
($g=6$ in batch seven). They may skip unused intermediate fits. Treat
these as cheaper falsifiers. None of the arms buys a second answer
on the same unordered pair. Record elapsed time including feature
matrix assembly, excluding the shared cache load and vendor generation.

## Evaluation after training

Key 9153, fold 7, 192 vendors at each size 4, 6, 8, 12, 16, 20,
24. Each vendor has a fresh random mapping and a paired reference
release. Produce the entire new crosswalk by joining two maximum
weight assignments. In each view use the learned cosine features
with the same norm floor and center the old features across columns.
Add word scores and half the context scores. Scale each score matrix
to the assignment-relevant Frobenius norm of raw context, then add
independent Gumbel noise of scale .01. Share draws. Report greedy
success and unbiased pass@1,4,16 over 16 draws. With $m$ failures
in $R$ tries the chance of missing in a uniform subset of $k$ is
$\binom{m}{k}/\binom{R}{k}$ by counting subsets. Report the highest
size at 50% @1. Extra gives G0 four times the tries, scoring @4,16,64
as logical @1,4,16. This is an inference stress control. Fixed is the
budget-matched G0 collector.

After training, calibrate an observer for each snapshot using one
try on 64 vendors per size from fold 4, key 9152. Use logistic
likelihood with unit quadratic penalty including intercept, log size
relative to 12, and asinh of the smallest two-way exchange margin
on either noisy assignment evaluated with clean scores, divided
by .05 before asinh. Accept at probability .5. The observer cannot
change the solution. Measure signed acceptance minus success, worst
absolute rung gap, joint false acceptance, mean probability bias and
the old row-agreement gap. This audits the confidence of an output.
The feedback verifier is the collision service. Record its actual
and corrupted outcomes separately.

## Predictions and decision

Development used earlier public keys and a smaller reset on the source
roles. The coefficients were chosen after those comparisons. Forecast
in **both** modes before 9150–9153, using absolute fractions.

1. Live G6 improves direct and reset @1 by over .10 against their G0.
2. Live's last two batches average more true partners than its first two.
3. At least one of Context or Context2 finishes within .05 of Live's
   reset @1 or beats it. Expect a weaker feedback advantage after reset.

To advance, require all of the following in *each* of Direct and Reset,
in *both* modes. At least three joint record gains of .002 at @1
and @4 and G6 above G4 at both. G6 at least G0 on all three, no
one-visit @16 loss over .02. Beat the best of G0, Fixed, Near, Sparse,
Schedule, Context, Context2, Word, Stale, Late and Extra by .02 at @1,
.01 at @4 and weakly at @16, with a strictly higher rung. Beat both
Second and Fourth by .005 at @1 and weakly at @4 and @16. Every Live
snapshot must have worst absolute rung gap at most .15 and pooled joint
false approvals at most .12. Also require pooled Live to beat every
pooled control by .02/.01/0. These are screens on a single acquisition
seed. They provide no test across training seeds.

Check every chosen pair using SQLite, replay the cheap updates, check
packed hits, acceptance gaps and gates. Recompute two vendors per
rung and arm using stored calibration coefficients. No repeat language
model run. No sealed work.
