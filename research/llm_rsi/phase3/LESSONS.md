# Can a new set of tests teach an empty editor?

Phase III · Cycle 3A · single public development pass 5601.
[Last result](FEEDBACK.md): later editors helped on their own paths,
but their selected trials taught a worse fresh learner twice.

## Change the update, then throw the fitted editor away

A recipe stores exactly twelve **questions**, each comparing two
moves in an invented local repair situation. It stores neither a
preferred move nor a fitted weight. Run candidate code on each
question and return +1, 0 or −1 according to the sign of the score
difference before breaking ties. Use the same six gated clauses and
eightfold conflict gain as in the graph solver. The inputs are
synthetic unit tests of the scoring function. They need not co-occur
on a reachable graph. No graph search or extra oracle call is allowed
inside a question. A recipe cannot see an ID or the graph planting.

For a new learner give every recipe exactly the same support block.
A block has six fresh solver parents in the three inheritance classes
of [Cycle 2A](OFFSPRING.md), each with the six uniformly spliced
children of [Cycle 2B](EXPERIENCE.md). Qwen3 4B supplies all new
clauses. Measure every program on 36 unshifted public graphs per
menu, one start each. For each menu subtract the mean program credit
from each credit (ten per hit minus clashes clipped at six). From
zero weights take one squared-error gradient step on these centered
targets using the twelve answers as features. The exact integer
score is proportional to

    score(x) = sum_i (7 credit_i − sum_{j in menu(i)} credit_j)
                         × dot(answers(i), answers(x)).

With zero lessons every recipe ties and keeps the parent. Reversing
a question changes nothing because the two answer signs cancel.
Adding the same reward to all entries of one menu changes nothing.
Negating all rewards reverses every strict ranking. Equivalently the
recipe specifies the influence of each observed reward on a future
decision. It can encode prior knowledge about *what matters*, but it
cannot directly recommend a direction before observing rewards.
A fixed trainer still searches over these update rules.

## Learn the questions

Use six new independent public blocks, one per generation. Keep all
trials, including losers. Sample 64 variants per generation. Each
variant replaces three randomly chosen questions of the current
recipe, each with a new test or with a mutated situation built from
a previous test. The alternative search, Scratch, proposes 64 wholly
fresh recipes and can retain its own previous best. Score each
recipe by the **hits earned by choices of freshly trained students**.
Train separately from zero on each past or current block. Use each
learner on every other available block, one choice per menu. In
generation one leave one menu out instead. Promote only on strict
aggregate improvement, incumbent first then draw order on ties.
These repeated public selection scores are optimistic. A recipe
can never supply a proposal to a tournament whose results teach it.

## Double reset and gate

Lock both histories. Discard all solvers, weights and experience.
Generate three fresh support blocks and three fresh query blocks.
Each query menu offers a new parent and six new splices. Each
student learns from one support block and chooses one program per
query with **no** query executions. Freeze the resulting 54 choices
per recipe before computing any shifted scores. Measure all seven
options on six fresh two-community graphs per rung (64 through 192),
16 starts each, one panel per menu. Report pass@1/4/16 and D* for
the selected policies. A query panel is shared by three students.
The hindsight maximum is descriptive. It sees the outcomes.

Compare every generation, the first adopted recipe, Scratch, zero
lessons, reversed lessons and one gradient on the full fixed clause
vocabulary of [the replay](probe.py). The latter is a wider
representation. All receive the same model draws and graph budget.
Record costs in addition to scores. This is a test of the learning
rule under matched deployment, not a lifetime-compute comparison.

Predict that the final recipe earns at least two percentage points
more on **both** pass@1 and pass@4 than initial, first and the fixed
vocabulary, beats Scratch on pass@1, and retains initial pass@16.
Require two or more adoptions, three positive pass@1 steps, gains
over first for at least two of three support blocks and a strict
gain over reversed and zero lessons. Report every miss. A positive
outcome motivates a live test with full budgets. This intermediate
test cannot authorize a sealed exam. No private inputs.
