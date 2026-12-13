# 32A · Can a rule learn to combine its own updates?

Public diagnostic, one law. No private tasks and no LLM in this
headroom check. [31C](TRACKING_RESULT.md) showed that a fixed procedure
can profit from repeated feedback. Here we can independently switch the
two places the learned procedure runs, even after giving a competitor
the same number of revisions.

## What changes

Each new solver starts empty. It gets a batch of signed proposed
parameter changes z, each with an author tag i and a reviewer tag j.
Both tags are independent draws from the same 1,024 sources. A
combiner C_w takes any sequence of tagged vectors to their weighted
sum, multiplying by w[tag]. Apply it within each reviewer and then
across reviewers. This makes a fresh solver

    a(w) = sum_b w[i_b] w[j_b] z_b,   x(w) = a(w) / ||a(w)||.

We start with all weights one. The target rule g is sampled once with
mean .65 and RMS one by centering and scaling independent Gaussian
entries. A world has 512 independent 48-vectors from N(0,I/512).
Generate 16 sites of 24 independent N(0,I) option descriptors each.
At each site plant the maximum along x(g). Force the planted pairs
compatible. Independently allow other pairs with probability
.91 × 24^(-2/15). The ordinary solver orders by x(w) and uses 64
branch attempts with smallest-domain search. The verifier checks
all pairs and accepts any legal assignment.

Only successes teach. Strong returns the exact unit goal for that
world. Blind uses the unit vector s along the sum of chosen option
descriptors after centering within each site. It gets no planting or
goal. [Public calibration](curator-curve-8801.json) motivated this
choice. At ranking cosine .49, 71/1024 practice searches succeeded,
68 recovered the planting, and the mean normalized statistic toward
the target perpendicular to the ranking was 6.7 before unit scaling.
Calibration used a two-dimensional Gaussian projection with an
orthogonal noise axis. The observed signal is descriptive. It need
not persist for a different planting or data policy.

## A second use of exactly the same combiner

For fixed witness s, the derivative of s·x is the sum over reports of

    r_b (w[i_b] e[j_b] + w[j_b] e[i_b]),
    r_b = z_b · (s - x (s·x)) / ||a||.

This follows by differentiating the norm and each occurrence of w,
including twice for a self-pair. This is C_w again, now on sparse
updates to the 1,024-dimensional combiner. Score every past witness at
the current w. Add the gradient of .022 × .65 times the sum of w and
project back to RMS one after a step of 1024/(4 × successes + .022 ×
1024). Repeat four times per revision. Treat the tape as fixed for
differentiation. There is no derivative of the probability of discovery.
A reader intervention changes only the two explicit w multipliers
above. Even the residual and the norm still use the candidate solver.
This is also ordinary projected optimization of a bilinear model.
Positive feedback here would motivate a test of learned edits to the
optimization algorithm. By itself it cannot show the algorithm improved.

## Before running keys 8802 and 8803

Use six rounds of 192 fresh worlds per mode at 8802. Fixed and First
keep collecting with G0 or G1 while still fitting after every round.
Base_read and First_read keep that reader while collecting with their
own latest teacher. First variants share the Live first edit. Redo
each Live revision from round three four ways, replacing either the
current collector or the reader with G0 or G1. Fix incoming weights,
old data, fresh attempts and step counts. Also give Fixed and First
24 optimization steps in one batch from G0 at the end. Report the
same retrospective fit on Live's data as an attribution check. This
last control already requires a changing collector.

Reset on 96 new public clients at 8803, 384 reports in dimension 64,
20 sites, widths 12/16/20/24/32/48/64, same density formula with
exponent -2/19. Use independent .15 Gaussian score noise for 16 starts,
shared across arms. Give G0 an additional doubled branch cap control.
All collectors have the same data and branch caps. Successful tapes
determine actual optimization work, and retrospective fits can process
more examples. Record actual branch counts. No full compute claim.

Look for three strict joint increases in pooled pass@1 and @4,
including two later increases beating all four substitutions at both
budgets. The final rule should beat the best of G0, doubled search,
the four restricted histories and the two static joint fits by .02 at
@1 and @4, hold @16 and increase the maximum width with @1 at least .5.
Use exact combinatorial success counts for strict comparisons. Diagnose
failure separately under each teacher. A pass opens only another public
test against adaptive algorithms. No private evaluation or promotion.
Run `python -m research.llm_rsi.phase3.curator_path` in a clean copy
without the output JSON. Regenerate the prior sweep with
`python -m research.llm_rsi.phase3.curator_curve`.
