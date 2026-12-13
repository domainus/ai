# 28A · Is there room to learn how far to update?

[27G](TUTOR_RESULT.md) improved the training examples while
sometimes making the next learner worse. Instead of changing who
produces its labels, let a program change how far to apply a
proposed revision. Give the same program authority over changes
to its own coefficients. First measure the opportunity and the
strength of fixed controls. Public only. No new model calls in
this measurement.

## Public line bank

Key 8401. Take each of the six actual four-step displacements
from each of the eight 27G histories G0, G1, G3, G6, Live,
First, Independent and Source. For each direction run eight new
worlds, each with its own skew map and 48 new 16-site boards.
These are public optimization tasks. Their starting points are
the previous log parameters and the displacements retain their
recorded lengths. Do not supply the arm name, iteration, parameter
indices or latent state to the controller.

Solve from scratch with each scale in 0, .25, .5, 1, 1.5, 2,
3 and 4 times this update. The intended deployment evaluates
0, 1 and 2 before choosing a scale to run. All eight responses
are computed to measure opportunity, permit exact expectations
over policies on this grid and expose the strongest alternatives.
No partial-query speed claim.

Use the starting procedure's fitted direction to produce
[27G lessons](TUTOR.md) on two disjoint panels of 32 fresh
source vectors per world. Decode with joint scoring only,
without exposing the grading direction. For each source take
the inner product of its four centered label descriptors
(summed) with $xB$ using the candidate matrix $B$. These
are paired costs or benefits. Round the two panels' per-source scores to .0001 in the record
and use these rounded data for the public summaries. The first panel's values are
scout measurements. The second supplies a new noisy reward
that cannot be shown to the controller on that project.
Matrix supervision uses the normalized inner product of $B$
and the true skew map (divide by 40). Also measure true
mean cosine on 128 separate fresh source directions.

## Check before training any controller

Compare unit step, best constant scale in hindsight, largest
mean scout score of the three queries and an interpolated
quadratic through their means. For the quadratic, writing
$d_i=u(i)-u(0)$ gives
$q(a)=ad_1+a(a-1)(d_2-2d_1)/2$. Maximize on the grid,
first scale on ties. Include a controller that always takes
the hindsight best scale on each archived displacement, common
to its eight worlds. This last alternative observes privileged
information. Report the best of all eight true scores per world.
This is an upper bound on selection from this set, not an
attainable deployment method.

Require mean matrix alignment at least .01 higher for the
per-world best than the best constant. If the best three-point
scout method is worse than the best constant, keep that constant
as a control. Measure how much the per-displacement ceiling
explains. The public bank can train the next procedure. It must
never serve as the only evidence for its generalization.
