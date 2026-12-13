# The new recipe got less value from its lessons than the original

**9B failed** · [plan](INSTRUCTION.md) at fde6f5e · [public data](instruction-6501.json)
· [replay](advice.py) · one seed 6501. The final recipe changed how
a fresh student used labels. It bought no advantage over the initial
learner at one start. Two of three forecasts failed.

| Budget and learner | Hits / 21,504 | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Strong, G0 | 7,404 | 34.43 | 41.32 | 45.24 | 18 |
| Strong, Live | 7,363 | 34.24 | 46.07 | 53.79 | 18 |
| Strong, Static | 7,234 | 33.64 | 46.72 | 56.10 | 18 |
| Strong, First | 7,507 | 34.91 | 46.32 | 54.76 | 18 |
| Strong, Flat | 7,633 | 35.50 | 44.34 | 50.22 | 18 |
| Strong, Ridge | 7,201 | 33.49 | 45.82 | 55.13 | 18 |
| Strong, Pool | 13,819 | 64.26 | 71.12 | 75.07 | 27 |
| Short, G0 | 7,419 | 34.50 | 40.91 | 45.01 | 18 |
| Short, Live | 7,378 | 34.31 | 45.75 | 53.50 | 18 |
| Short, Static | 7,244 | 33.69 | 44.42 | 52.23 | 18 |
| Short, First | 7,477 | 34.77 | 45.79 | 54.02 | 18 |
| Short, Flat | 7,643 | 35.54 | 44.05 | 50.00 | 18 |
| Short, Ridge | 7,246 | 33.70 | 47.09 | 56.18 | 18 |
| Short, Pool | 12,083 | 56.19 | 63.72 | 67.56 | 27 |

Strong revised two slots. Its first two transitions were +17 and
−58, then four ties. Short made three changes for −24, −74 and +57,
then three ties. Live and Static disagreed strictly on the sign
of 13 and 11 edits, respectively, relative to their own references.
Neither gained two points. The selected recipe in each budget
was also selected by Plan. Both budgets gained on retries even as
they lost 41 hits each at one start. The client requires two proofs.
D* measures initial order before thinning. Actual mean vertices by
rung ran from 13.84 to 26.70.

## Did the student learn more from evidence?

The independent checker pointed out a problem with attributing
Live minus prepaid entirely to cost information. Even if the
measured difference d is always zero, the update includes
−v(z·w). This changes which examples get purchased. So we also
replayed purchases using a shadow ranker trained on all zero
differences. The real student still fitted the true measured
difference on each selected pair. This planner needs no answers
to plan its purchases.

* **Strong** chose zero different pairs. Its first instruction
  selects on prior predictions and all subsequent instructions
  select by feature distance alone. Later feedback has no path
  back into purchase selection. All 7,363 hits are unchanged.
* **Short** chose 53 different pairs out of 768 with true
  information. It gained 141 successes and lost 165, versus 7,402
  hits with shadow selection. Against the original prepaid control
  the difference was 41 purchases and −35 hits.

Next remove the information from **both** buying and fitting.
Also try all 64 ways to reverse or preserve each cost difference
while allowing later purchases to change. The second control
retains magnitudes. These diagnostics were chosen after scoring.

| Teaching regime | Equal labels | Mean over signs | Actual | Actual − equal |
|---|---:|---:|---:|---:|
| Strong G0 | 6,633 | 6,496.73 | 7,404 | +771 |
| Strong Static | 7,320 | 6,699.97 | 7,234 | −86 |
| Strong Live | 6,983 | 6,594.19 | 7,363 | +380 |
| Short G0 | 6,633 | 6,504.81 | 7,419 | +786 |
| Short Static | 7,191 | 6,694.77 | 7,244 | +53 |
| Short Live | 7,130 | 6,646.16 | 7,378 | +248 |

For Strong the value of truthful differences relative to equal
labels rose by 466 versus Static but **fell by 391 versus G0**.
Relative to randomized signs it rose by 235 versus Static and
fell by 138 versus G0, rounded. A large information effect alone
can reward damage to a control. Require both a better final learner
and a greater return from the evidence.

## When even perfect advice cannot pay for itself

Freeze the four proof trajectories per start. Sort by realized
cost and take the longest prefix within seven splits. This maximizes
the count s, hence also C(s,2) covered pairs. Even splitting work
over unfinished projects cannot do better on these trajectories.
This gives 8,436 successes (39.23%). Sorting by vertices gives
7,461 with seven splits and 9,860 with **eight**. Thus the gate
was impossible here even against a cheaper control than either
Pool. Sorting by realized cost need not maximize pass@4 or pass@16
because those aggregate repeated successes on the same client.

For a uniform draw from these public portfolios, suppose a recipe
costing 12c split allowances is used on m such portfolios. A fixed
planner can buy an eighth split on a fraction min(1,12c/m) at random.
When 12c > m it can ignore the rest. Expected matched-cost superiority
at one start then requires

    975 > 2399 min(1, 12c/m).

For a two-point advantage replace 975 by 975 − 0.02 × 21,504 and
use ≥. Thus m must reach at least 207 for any win under Strong,
370 for two points. For Short the analogous thresholds are 89
and 159. These necessary conditions assume free outer development
and no dependence of this empirical portfolio distribution on m.
The actual workload had 28. This rules out paying for these lessons
from the same proof fund here. It does not constrain a learner that
reduces the cost of a proof or learns directly from work already done.

## Replay and costs

Run `python -m research.llm_rsi.phase3.advice`. All 420 reviews
and all paired hit masks reproduce from the compact cost tables.
The original Pool forecast used standardized vertex counts as
split units. Its **realized order was correct**. The corrected
forecast minus success is −21.18 points Strong and −22.41 Short
using n/6. Live's gaps were −16.82 and −17.97. The checker also
caught that First assumed the first edit would come in slot one.
It did here in both budgets. First now keeps the first accepted
change. The replay verifies the old forecast separately and all
remaining fields exactly. The query interface is trusted local
code. A bounded instruction cannot access the stored label arrays.

The author produced 36 proposals (13,824 padded prompt tokens and
216 outputs, 6.57 s). Each arm used 42 reviews, costing 254,016
Strong or 205,632 Short logical split slots. Reallocating even one
arm's total reviews across 224 one-start portfolios adds 1,134 or
918 splits per portfolio. The 16 starts are for reliability. No
claim of wall-clock or FLOP parity. Physical tape construction cost
59,180 charged splits including timeout caps. All 20,179 returned
proofs passed independent verification. 109 timeouts. Total pilot
40.36 s on M5 Max. No private access or confirmatory run.
