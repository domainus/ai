# Is a better proof curriculum worth learning?

Public exploration 9A · 6500 · one screen. No archive, hidden
tasks, proposal model or training. The strong preplanner in 8B
never met a failure. Before learning to redirect experiments after
failures, measure how much even perfect scheduling could gain.

A project aims to discover four separate three-color refutations.
Each is an independently generated triangle-free critical graph,
at least one split from closure. Use [the case prover](cases.py)
with the fixed [Hand](foundry.py) tactics and Expert ranking.
For each graph sample independently one of 16 fixed tie streams
uniformly. Working for one split reveals only completion or
non-completion. One may pause and resume. Give seven splits total.
An unseen user requires two uniformly chosen distinct certificates.
With s completed projects the utility is C(s,2)/6. This measures
*availability* of both premises. Another prover could solve a
composition without them. There is no neural or OOD claim here.

Compare a scheduler that knows the marginal costs exactly and can
adapt to every observation with the best of all 24 fixed orders
under the same information. The latter saves time immediately on
completion and spends it on the next project. Also compare a
stationary priority that maximizes conditional chance to finish per
expected split spent, over all possible local timeouts. Neither
control gets to inspect its realized stream. Give a separate
ceiling with every realized cost revealed in advance.

Write x for the vector of spent splits on open projects, using a
star for a completed project. Each open ticket set is restricted
to costs greater than its spend. Conditioned on any realized
action and observation history, the remaining tickets are still
independent and uniform on their restricted sets. Each action was
chosen from the history, so it imposes no further constraint.
Use the sum of terminal pair counts over compatible open tickets
as the value. At zero budget this is C(s,2) times the product of
open ticket counts. When spending on i, multiply the completed
child by the number of tickets costing exactly x_i+1. Add the
value of the still-open child if it has any compatible tickets.
Maximize before revealing that outcome. Induction proves the
recurrence. Dividing at the root by six times the number of ticket
tuples gives the exact probability under this finite experiment.
The clairvoyant takes the shortest projects first. For each target
count no other subset costs less.

Take 24 portfolios, each drawn at initial orders 21, 24, 28, 32,
before critical thinning. Predict the optimal scheduler beats
best fixed order by less than two percentage points pooled. If so,
do not train for this feedback alone. Identify how much value
requires a different information source. Check every returned proof
and cross-check the scheduler on small exact trees.
