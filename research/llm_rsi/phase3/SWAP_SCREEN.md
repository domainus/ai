# 17A · what is an example worth to a new scheduler?

Public development only. Retired 7201 label with new "repair dev"
subkeys. [Screen](swap_screen.py) · [counts](swap-screen.json). One
block, exact durations, no model. These are exploratory choices made
after viewing results. No exam. No evidence for recursive improvement.

## Two ways to spend four dispatches

Generate three noisy critical-path lists as in [16A](SCHEDULING.md).
A fourth independent list, retaining the shortest, is Restart.
An alternative on one [draft](dispatch.py) forces a job to be
first or last when eligible while holding every jitter draw fixed.
On 1,024 practice blocks, fit ridge regression on all active changes
to predict the nonnegative number of ticks saved, separately by
direction. If a job never waits, promotion cannot change the set
of jobs started in its batch. If nobody else remains waiting at
that start, deferral cannot change the set either. Simultaneous
starts can exchange worker IDs with no change to the completion
times. Apply the best three predicted edits to the initial draft on
1,024 other blocks. Total delay above 78 ticks was 776 linear,
747 quadratic vs 694 for Restart. Full knowledge of all 72
alternatives could attain 415. We retired this intervention.

Instead [swap](job_exchange.py) jobs on two workers of any draft.
Move a longer job off a worker finishing last in exchange for a
shorter one. The remaining jobs keep their worker order. Skip any
choice whose revised maximum worker load reaches the best draft
length. Every feasible assignment needs at least that much time.
This is a necessary filter within a restricted move family. It
does not cover all beneficial moves. Compute earliest starts under
the new worker and precedence edges once. If cyclic, positive
durations make the inequalities impossible by summing around a
cycle. Otherwise take maxima of predecessor ends in topological
order. By induction this attains the componentwise lower bounds.
Keep the best draft unless the change is strictly better. With
an empty menu spend the fourth call on a fresh list.

For estimating a swap, shift the two finish times by the duration
difference as if idle gaps stayed constant. Load prioritizes the
estimated improvement, then late starts. Local adds two scores
1/(1+violation) for the worst incoming and outgoing precedence
violations of the two changed jobs at the original starts. Its
other terms are 2.5 times the estimated gain and mean start time
divided by 78. These estimates need not be feasible. The final
check uses the actual schedule. Ranking arithmetic is additional
work, separate from the four schedule constructions.

| Rule | Delay sum | Exactly 78 | ≤79 | Blocks |
|---|---:|---:|---:|---:|
| Restart | 694 | 398 | 961 | 1024 |
| Load | 523 | 580 | 961 | 1024 |
| Local | 310 | 759 | 990 | 1024 |
| Linear, all practice labels | 302 | 740 | 1007 | 1024 |
| Quadratic, all practice labels | 284 | 761 | 1006 | 1024 |
| Best offered swap with hindsight | 225 | 804 | 1019 | 1024 |

The slight advantage over Local in total delay may not translate
to deadline wins at longer horizons. For instance the linear rule
gets 19 fewer perfect blocks than Local. The final row forces a
swap when offered, so it is a ceiling only within that restriction.

## From repairs to teaching

Use one label per nonempty board. The blank solver fits ticks saved
by ridge on 14 features and an intercept, unit penalty on all terms.
In [the learner](swap_panel.py) A=I+∑xxᵀ, H=A⁻¹ and w=H∑xy.
After observing (x,y), multiply out to check

    (A+xxᵀ)(H−HxxᵀH/(1+xᵀHx)) = I,
    w' = w + Hx (y−xᵀw)/(1+xᵀHx).

H is positive definite, so the divisor is positive. This gives
every possible one-observation update without refitting. Choosing
a label by testing all those outcomes is a privileged control.

Across eight overlapping draws from the first 768 blocks, measure each
student on the same 1,024 subsequent blocks as above. Entries are
total ticks lost over 8,192 student-block pairs. Lower is better.

| Query policy | 12 labels | 48 labels | 96 labels |
|---|---:|---:|---:|
| Uniform | 5131 | 3137 | 3006 |
| Best actual saving here | 3474 | 3012 | 2990 |
| Highest prediction xᵀw | 3520 | 2697 | 2614 |
| Prediction plus √(xᵀHx) | 3160 | 2699 | 2520 |
| Rehearse each update on 32 other blocks | 2826 | 2755 | 2745 |

Rehearsal uses one fixed 32-block panel per draw from the intervening
256. It spends extra labels and can overfit. Its advantage over the
fixed bonus vanishes by 48. Even at 12 it loses to direct Local
(2,480). Next test whether an acquisition program can learn from
actual changes in fresh student performance, with one paired budget
and a fixed bonus as an active competitor. Preserve Local as a
direct control. No advancement from a win over Uniform alone.
