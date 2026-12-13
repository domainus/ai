# 19C · Correct answers can make false lessons

Tier 1. Public 7503, one pass. In [19B](PROFILE_RESULT.md) changing
the teacher was almost immaterial once a blank student got the same
answers. Now two valid certificates make **one lesson** only if
they refer to the same market. We remove the correspondence. A
verifier tries to recover it, proposes counterfactual tests, and uses
the most convincing joint explanation as the next training target.
Test whether this improves the ability to teach a blank verifier.

## Where the information comes from

Use the [two profile systems](DIALECTS.md) with d=12 and signal 2.
Given the incidence matrices and the two construction witnesses,
the worker profile sums satisfy a=ρ_A t+√ρ_A e and b=ρ_B Ut+√ρ_B f.
The noises are independent standard normals independent of t, with
Cov(t)=I/3. Divide each sum by √(ρ(1+ρ/3)). The normalized x,y
have unit covariance and E[yxᵀ] = r U with

    r² = ρ_A ρ_B / ((ρ_A+3)(ρ_B+3)).

Indeed only the shared t contributes to cross covariance. Subtract
r Ux from y. The residual has covariance (1−r²)I and zero covariance
with x. The full vector is Gaussian so the two are independent.
This derives a cheap practice generator at fixed r. It does not
model the bias from search or a different valid witness.

Each practice school draws a fresh random orthogonal U. Sample
32 independent standard normal x and residuals, construct y as
above and permute the y list. The learner sees only X and Y with
these rows. No IDs, row matches, answers from the final tasks, maps
or label quality enter the blind loop. For any orthogonal V, the
conditional log density of a proposed permutation D given X,V is

    constant + r/(1−r²) Σ D_ij y_jᵀ V x_i.

Expand the squared residual, observing that norms sum to constants.
Maximum weight assignment therefore tests one map. Choosing V on
these same examples does not give an independent validation score.
Measure the actual fraction of wrong links in the selected lessons.
The mechanical checker still requires every claimed final solution
to cover each job exactly once.

## What evolves

The verifier is a six-step graph matching network. For each step
its 23 coefficients weight nine node similarities, six updates
A P B and six A P² B (elementwise square), P and log(P+.0001).
A and B use the same within-list similarity on the two sides.
[link_model.py](link_model.py) fixes the features. Four alternating
column and row normalizations follow stabilized exponentiation.
At G0 all steps weight the centered length product by 1.5 and the
dot-product graph update by .5. Start P at zero.

Infer V as the partial polar factor of YᵀPᵀX, threshold 1e−9. The
unforced prediction and four new runs compete. Each new run holds a
single proposed link fixed, initializing with it and excluding its
row and column from the normalized remainder. Qwen3-4B-Instruct-2507
writes four bounded tests per round. Each ranks untried links using
a confidence term and a signed diagnostic from [this menu](link_teacher.py).
Script order matters. Test each link alone. The final hard assignment
is free to override it. Two modes rank the five candidates independently.

* Ceiling picks the largest tr(UᵀV)/12 with privileged public U.
* Blind picks the largest hard assignment score divided by 32×12.

Train the student by mean row cross entropy against the chosen hard
assignment. No backpropagation through the teacher or the assignment.
Use Adam at .035. Each of six blocks has four batches of 24 schools.
Block correlations are .90, .88, .86, .85, .84, .83. On 24 separate
schools per block at .85, keep the candidate for deployment only on
a strict improvement in the corresponding mean score without probes.
Student optimization continues across blocks regardless of promotion.

Self uses the latest promoted verifier to label the next block.
Static keeps G0 as teacher but trains, validates and deploys the same
student architecture. First freezes its teacher after block one.
Top replaces all scripts by descending P. Unprobed runs the tests but
keeps the unforced assignment. Top and Unprobed refresh like Self.
Compare Self G0…G6 and final controls, with the following interventions.

1. **Direct** deploys that verifier.
2. **Rebuild** uses it solely to teach a new G0 on the same 96 fresh
   schools at .85 with four shared new scripts. Four new Adam steps,
   no selection. Delete the teacher. Only the hard targets can differ
   between parents within each mode. Fix all weights before transfer.

## Can the verifier teach a solver to use a chain of maps?

Use 96 independent schools with six independent successive links.
Every link has two lists in independent relative order of 32 actual practice cases each
(26 slots, 4 jobs per worker, m=6). Run one search of 52 selections
using local marginal log odds. Summarize the verified answer as above,
zero on failure. The two lists are unpaired at inference. Each
deployed verifier gets one unforced fit per link without feedback.
Report the fraction of correct hard matches and alignment per link.

At depth j form the product V_j … V_1. If the links are independent
and E[U_iᵀV_i]=a_i I, expected normalized alignment is Π a_i.
Conditioning on earlier links replaces the innermost U_jᵀV_j in
the trace by a_j I. Repeat. The scalar identity follows in the
ideal rotation-equivariant case by conjugating with every signed
permutation of source axes. Sign flips kill off-diagonals and
permutations equate diagonals. Here rotations on either side leave
within-list features and the row odds invariant, and partial polar
transforms covariantly. This expectation conditions on the fixed
trained weights and excludes finite precision errors. It predicts
an attenuation of alignment, not a law for solution probabilities.

At each j test a fresh pair with true composed map U_j … U_1,
source (12,4,6) and destination (28,5,25). Use the [19B](PROFILE_TRIAL.md)
G0 downstream rule with the transferred estimate multiplied by .80^j
on every arm. Give the target 16 independent starts with 56 selections
each. Test also zero transfer and the privileged true map. No target
can change the map or be used to make a later decision.

## Matched work and failure conditions

Logical work per route through six blocks is 576 schools × (5 teacher
fits and one student forward/backward) plus 288 validation fits.
Rebuild adds 96 schools × that training unit. Charge all 24 scripts
of 384 padded inputs and five generated tokens each, plus four more
for Rebuild. Fixed inference cache policy throughout. Identical inputs
and models share results. Save elapsed wall time, scripts, log
probabilities, training receipts, weights and per-task counts.

Static and First have the same fit, data, proposal and search budgets
as Self. Also spend the six-block fit allowance on G0 at inference.
Count a student forward/backward as three fits, yielding 4,896.
Give G0 nine extra top-P tests on each of 576 links (5,184 extra)
and select blindly. For Rebuild give this to the G0-taught student.
These are logical allowances. Assignment, neural and solver costs are
distinct. No hardware FLOP equality is assumed.

Require both phases in both modes to clear [the 19B screen](profile_trial.py).
At least three strict increases on each of pass@1 and pass@4.
G6 must exceed every corresponding control including G0, extra,
Static, First, Top, Unprobed and zero transfer by ≥.02 at each,
preserve pass@16, and beat the best pass@1 maximum depth ≥50%.
Known U is a diagnostic only. Report disconnected crossings.
A win still needs public replication and independent review.
No sealed exam. Development used Gaussian lists, fixed pairings,
perturbed maps and a separate miniature integration case (750301).
The practiced correlation schedule and .80 damping are design choices.

Run `python -m research.llm_rsi.phase3.link_trial` on the Phase III
MLX host with PyTorch 2.15.0 and SciPy 1.18.1.
