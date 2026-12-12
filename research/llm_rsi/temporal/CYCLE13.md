# Cycle 13 · Can the timing of verification decide which answer survives?

This plan precedes the twelfth opening and all thirteenth trial
draws. It fixes the mathematical target, the simulation and a
new neural trial. The preceding [signed rule](../signed/CYCLE12.md)
gives a pass one point and a rejection minus one. The next
proposal probabilities are proportional to $(65/64)^{S_i}$.
Now suppose a wrong answer already has a lead. A grader can
reduce the advantage of that answer over time. How fast must
it do so to prevent irreversible exclusion of the correct one?

## Mathematical risks

A true type passes at 7/8. One favored wrong type passes at
$f_n$ in [1/8,25/32] at individual draw number $n$. All other
wrong types pass at rates in [1/32,1/8]. Conditional on an
exogenous sequence of rates, the sign draws are independent
given their current types and causal history. Use arbitrary
finite starting scores, fixed positive inverse temperature
and predictable bounded positive batch sizes. Do not allow
the rate at a given absolute draw number to change with
earlier outcomes in this theorem.

1. Prove or refute almost sure eventual sampling of a single
   type. Test the equivalence of possible wrong monopoly with
   convergence of $\sum_n\exp(-\eta U_n)$, where $U_n$ is
   the cumulative score on the forced path of only the favored
   wrong type. Challenge the possibility that the true mass
   approaches zero while the true type keeps reappearing.
2. Try to give an exact deterministic criterion via the sum
   over dyadic time blocks of the probabilities that the
   minimum of $U$ in that block is nonpositive. Handle the
   dependence between blocks. For $f_n\ge1/2$ seek a criterion
   only in terms of $A_n=E U_n$. At
   $A_n=c\sqrt{2n\log\log n}+O(1)$ predict a possible wrong
   monopoly exactly for $c>1$. In the finer family
   $A_n=\sqrt{2n(\log\log n+d\log\log\log n)}+O(1)$
   predict the strict threshold $d>3/2$. Include equality,
   arbitrary finite changes and counterexamples when the
   exogenous schedule assumption fails. Do not claim a finite
   trial can establish these asymptotics.
3. In the eight-type experiment with a static **wrong**
   favorite and independent shifts at rate $l/7$, its pass
   probability is $(25-3l)/32$. The other wrong rates are
   $(7+3l)/224$. Repeating any six-visit schedule summing to
   18 with a fixed batch size per row gives zero average drift
   on the favorite. Predict protection against permanent false
   monopoly for all such periodic schedules despite very
   different finite outcomes. The independent one-query
   formulation does not cover a shared shift across a whole
   batch. The proof must say what, if anything, extends.

## Timing mechanism and controls

Use the [Cycle 12 design](../signed/CYCLE12.md) unless changed
here. Use seeds 1201…1216 and namespace `domainus-rsi-c13/j/x`.
Use the same 40 public inputs, 22/23 slates of eight per row,
six updates, two aliases, 260 anchors, 1/2 body KL weight and
projection of all signed votes. Every challenge slate is sampled
through ten tokens. A row's public additive extrapolation is
$(x+j+1)\bmod 8$. Initialize its **training** score vector
with 90 points on that residue and zero elsewhere. This favors
an extrapolation available without seeing any rule labels.
It multiplies its odds by $(65/64)^{90}$. Hold initial alias
probabilities from the warm model. The original unmodified
warm checkpoint remains generation zero for deployment and
all baseline comparisons. Report its difference from the
initial training proposal law. Keep the evaluator's frozen
195-vote ordinary deployment and six search rules.

A digit gives the probability of applying an independent
uniform shift, in sevenths. Unless a control specifies otherwise,
the preference is the fixed additive extrapolation, the shift is
fresh per query and every grade is signed.

| Arm | Intervention |
|---|---|
| early | 774000, candidate |
| late | 000477 |
| steady | 333333 |
| unshifted | 000000 |
| full | 777777 |
| shared | 774000, a single activation and shift per input and visit, fresh grade coins |
| moving | 774000, favor the largest pre-visit score with ties broken by smallest residue |
| static | 774000, reuse the original biased training proposal on every first decision while fitting the student |
| frozen | 774000, after visit one draw all positions from the frozen warm Transformer |
| gradient | 774000, no projection after the initial proposal intervention, 270 anchors |
| perfect | Public first-action truth, signed projection, no noisy grades |
| anchor_sft | 14,560 labeled sequences on additive tasks per update |
| full_sft | 14,560 labeled sequences including all novel first inputs per update |

Early, late, steady, moving and shared have identical **expected**
shift counts on the fixed schedule. They do not force the same
realized number of shifts. The budget is 22,140,518,400
nominal dense Transformer operations per update or deployment
increment, separately recording labels, actual noise draws,
activated shifts, scoring, diagnostics and times. The first
proposal intervention costs no additional Transformer call.
The projected controls estimate the same student law from their
own evidence even when the teacher is frozen. A change in the
first distribution can affect all subsequent positions.

## Finite predictions

A disposable design calculation used a floating multinomial
model of 16,384 paths per setting with batches of 176, varying
the initial lead over 0, 45, 90 and 135. It suggested that 90
would separate early (about .95) from late (about .36) and
steady (about .71) with a wrong favorite. The pilot used a
different random stream, no networks, no test programs and no
secret. It informs the design. It is not confirmatory evidence.
Keep the [pilot recipe](pilot.py) for inspection.

### Projected students

Before neural draws, fix forecasts for the wrong-favorite
stratum using a fresh domain `c13-forecast`, 32,768 independent
paths per arm and row size. Predict the mean final correct
first-action probability and the fraction of rows with true
score **strictly** above the originally favored wrong score.
Use the first eight arms in the table, separately at 176 and
184. There are 32 measurements. The simulator may aggregate
proposal and grade counts because these suffice to update the
projected student. Keep all sufficient counts, final scores,
stream definitions and hashes, with a fresh-process replay.
Use exact probabilities or give a rigorous bound on any
distributional rounding error below 10⁻⁸ per path.

Use only public rows with a wrong extrapolation, classified
from the public rule after training. Each comparison with $m$
such rows must have absolute deviation at most

$$ \sqrt{\log(64/.0025)/(2\cdot32768)}
    +\sqrt{\log(64/.0075)/(2m)}+10^{-8}. $$

Empty strata fail. There is no independence assumption between
statistics. Require a pooled correct-mass advantage for early
of at least .45 over late and .12 over steady on these rows,
and a strict win frequency over the favored wrong residue above
.97 for early. Compare final **student** probabilities, including
for the static control. Independently reconstruct all first
draws, shifts, grades, initial scores, targets and projections.

### Held-out program test

Use a new single-opening ladder of 63 programs, equally allocated
to lengths 6, 8 and 10. The commitment is
`66baae23f3ef7d422d8b660816d64d34a5e0d019e25afdf3431b534466f7754f`.
Measure whole-program pass@1/4/16/64 and the same coverage,
ranking, spectral, alias, entropy, KL and selected-gap checks
as before. On analytic whole-program pass@1 predict an early
advantage of at least .15 over late and .05 over steady.
On analytic pass@64 predict a gain of at least .10 over the
static proposer. Require ≥12 positive pairs of 16 for each.
These are additional transfer predictions. They cannot replace
the 30 adjacent and 80 endpoint tests on sampled metrics and
coverage. Use exact sign comparisons, ties as nonwins and a
single Holm family at .05. Keep every unprivileged baseline
including full rotation. Require all 110 tests and all prior
registration gates for promotion, including a discovery in
every seed and nonregression on every rung.

### Distinguish earlier risk from terminal score

In the evaluator only, fix the most probable warm first residue
for each prompt before any grading. At each checkpoint 0…6
use the candidate's ordinary 128 saved draws per prompt. For
the auxiliary whole-program judge, a correct program passes
with probability 7/8. On wrong programs use the same display
rules as above on the first semantic residue, with the frozen
warm preference. Retain the five single-shift tests and gap
reports from [Cycle 12](../signed/CYCLE12.md). The auxiliary
grades do not affect selection, training or inference cost.

For a second independent set of diagnostic coins, grade each
saved program six times with shift levels 774000. Reverse
the **same six realized grades** to represent 000477. Keep
all six bits and coins. In the stratum of invalid programs
initially displaying the preferred residue, each sequence of
scores is a path of the forced error. Starting from zero let
$E$ be ever reaching a strictly positive score in the forward
order and $L$ the corresponding reverse-order event. Compute
the four joint cell probabilities exactly before training.
Predict $\Pr(L)-\Pr(E)>.35$ and that neither event contains
the other. Require identical terminal scores on every paired
program. At each of the seven checkpoints require a nonempty
stratum and $n\,\mathrm{KL}(r\Vert p)\le\log(56/.01)$
for each of its four observed cell frequencies against its
forecast. Require the empirical difference above .35 on warm
programs. This pairs grade order on a **fixed program**. In
training the changing scores generate different programs.

Keep the inherited sandbox, preregistration, two deterministic
training and scoring replicas, raw checks, numerical screens,
append-only oracle journal, retirement and adversarial reviews.
A failed prediction ends promotion eligibility and remains
part of the record. Report the other tests even then.
