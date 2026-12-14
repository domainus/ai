# 44C · What can a successor learn from the winning proof?

[44B](RESCUE_RESULT.md) left a puzzle. The best possible collector
taught the worst replacement. On those same public problems I found
that imitation of the question choice gave 1.247 moves per task,
versus .980 from regressing its reward and 1.235 from random
questions. Drawing uniformly among tied winners did not fix reward
regression. The fit using **all** questions, with each problem
weighted equally, achieved 1.261.

## Before fresh keys 9216–17

Use the same sizes, features, tie order and student as 44B. Rerun
9214–15 as development, then do one fresh public transfer. This
diagnoses a teaching failure. It cannot promote a solver. Hindsight
consumes all replies, an unavailable privilege under the one-question
contract. Log its cost.

1. Compare replacement yields after training on a single random
   question, the best question, a uniformly tied best, and the
   full reply table. Also fit an indicator of which question won
   using every **input** in the menu with total weight one per
   problem. It gets no count. Predict that imitation beats regressing
   the winner's count by .12 move per problem or more on 9217.
2. Rerun the searches from the **same** training roots on a fresh
   tape. Keep the original winners as the questions. Conditional on
   the problem, answer existence is deterministic. Extra move count
   may depend on which continuation the verifier found. Predict
   that rerolling the winner's answer recovers less than half the
   gap from winner to random. Check a fresh answer to the random
   question as well. This leaves covariate selection, unresolved
   root structure and model error together.
3. Use the winning proof itself to derive lower and upper bounds on
   all the rewards. Compare regressing each endpoint and midpoint.
   Report total residual uncertainty and control for the intercept
   and feature-scale changes induced by selecting the inputs.
   These follow-ups and the weighted mixtures are descriptive.

## Exact information in a winner

An m-question problem has a fixed unknown set V of useful questions.
The reply to a useless question is empty. A useful question j gives a
set of useful questions containing j, with reward its cardinality.
This abstraction includes verified deletion on one fixed search tape.
Retain only the first maximizer i and its reply A of size g.

**Proposition.** If g is zero the whole vector is zero. Otherwise
the sharp joint identified set of integer rewards is the box

    y_i = g
    1{j in A} ≤ y_j ≤ g - 1{j < i}      (j ≠ i).

Necessity follows from the definitions and earliest tie rule. For
sufficiency pick any point of the box. Let V consist of its positive
coordinates. It contains A so has size at least g. Give i its observed
reply and each other positive j any subset of V of the specified
size containing j. All other replies are empty. This realizes the
point and selects i. Thus the endpoints for a fixed policy contrast
are attained by using opposite corners according to coefficient
sign, even for mixtures, provided no problem is linked to another.
This is sharp for the abstraction. Actual circuits can impose more
restrictions.

One observation can suffice for an exact **decision** despite missing
counts. For instance a policy using the known winner has zero regret
on the logged rows. Generalization is different. If the winning
question changes across problems with the same observed cues,
even the best fixed question need not be identified. With probability
.6 observe winner 1 returning {1,2} and otherwise winner 3 returning
{2,3}. Both laws can set all hidden coordinates to their lower ends.
This gives means (1.2,1,.8). In the second law raise question 2 to 2
on the first event. Its mean becomes 1.6 with identical logs. Taking
a deterministic winner label as a target can therefore work better
than reward regression and still be inconsistent. Neither fit is
guaranteed optimal.
