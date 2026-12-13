# 15A · credit through a fresh student

Public 7101. Can a learned definition of a useful outcome train
a better definition of a useful outcome? Measure on new graphs
after removing the teacher twice. This is a bounded update of the
reward and training procedure. Qwen supplies novel student feature
programs. Its weights stay fixed.

## Inputs with no target outcomes

Keep the [typed retrieval](ASSAY.md) problem and [14A](SELF_UPDATE.md)
search. The common H observation identifies suspect edges by a
singleton partition on both endpoints. No true subset is used for
decisions. Starting with each root, grow a tree. Visit a touched
unassigned type of largest residual degree, breaking ties by the
ordinary plan. When a type is first touched, give it its parent's
label with one distinct bit toggled for the connecting edge if
suspect. A later touch disagrees iff its tree cycle contains a
suspect edge. The shared path cancels under XOR and the remaining
edges have distinct bits. No real domain is pruned. This abstract
trace continues after disagreements. It predicts an opportunity
for conflict. An actual host can still permit a solution.

Fast prefers roots without a suspect link, then the earliest
disagreement, then lower index. Selected post hoc on retired 7003
after trying combinations of arrival times and link counts.
It got 51.90% pass@1, 85.13% pass@4 and D*=9. Retain this control.

Use the twelve [trace features](clash.py), including the first
three arrival times (n if missing), cycle lengths and waiting list
size. Each of six Qwen draws writes two interactions (multiply,
squared difference, min or max of two standardized features).
Standardize within schema before and after adding the interactions.
Qwen's new batch in each course changes the possible student.
The teacher has no access to the textual programs or to a fixed
root ID in the next course.

## Same outcomes at two levels

The response Y has one row per action (a choice of first type).
Give all actions the same public host and shuffle for a paired
attempt. Main probes use q=6,10,14 with d=4. Average success,
fraction of 52 steps saved relative to a miss at 53, pairwise rank,
outright wins, rarity-adjusted wins, success at 35, and success on
the easiest and hardest q separately. Append remaining fractions
at 53 on new P (q=9,d=3) and H (q=10,d=2) hosts. Full uses four
shuffles of each main host and four hosts each for P and H. One
uses the first of each. Rotation shifts outcomes cyclically among
actions within a schema.

For features X, parameters w and temperature T=.75 let p be the
softmax over actions of Xw/T. Write J_j for mean expected channel j
across schools. The directional derivative of p_i along v is
p_i (x_i−p'X)v/T by the quotient rule. Hence each school contributes

    G_j = X' diag(p) (Y_j − 1(p' Y_j)) / T

to the mean gradient column. All data are paired counterfactual
searches. This differentiates a finite stochastic training objective.
Deployment takes the maximum logit. Its success need not move in
the same direction.

* Blank solver. At w=0 precondition G with the inverse of
  .2 I + mean(X'X/n) across eight training schools. Divide the
  resulting matrix by RMS column length (or return zero at ≤1e-10).
  Call this B. Teacher t gives the student weights B t.
* New teacher. On twelve **different** schools, a student trained
  by teacher w has action logits X B w/T. Thus apply the same G
  calculation with features X B. Use two such panels per round.
  From zero the new teacher becomes u(G t) for acting teacher t.
  Discard t. Here u is unit normalization, taking lengths ≤1e-10
  to zero. No starting teacher is copied into that result.
* Revise an existing unit w. With t held fixed let h=(I−ww')G t.
  Try u(w+a u(h)) for a=.8 halved seven times and also try w.
  Use the largest step that improves t'J by more than 1e-12 or
  hold. The derivative of this curve at zero is u(h) since h is
  orthogonal to w. Above the normalization cutoff the initial
  slope of t'J is ||h||. This is a local ascent property only.
  Moving the judge changes the objective. In a two-action example
  let the two rows of X be −e2 and e2 and Y be e1 and e3. From
  t=w=e3, raising the second action's probability improves the
  judge and lowers true wins. Log both changes.

## Interventions

Start w=e1 (wins). Self uses t=w. Static fixes t=e1. First
fixes t at the first Self revision from then on. Mean always
uses normalized ones. Rotated uses Self on shifted labels. Flat
acts with e1 from e1 on all data to date. Identical first update
for Self, Static, Flat and First. First and Self agree through
revision two. Downstream effects can differ after that despite
identical underlying trial tables. All get six rounds and the
same Qwen features, action outcomes and solver limits. The Flat
reuse of stored gradients' input tables adds arithmetic, no
additional search or model call.

Freeze histories before making six new public courses. Each course
has its own Qwen batch. Direct passes on t. Double uses t once
to teach a new teacher from zero on two new panels as above. Each
then fits a blank student on eight fresh practice schemas. Also
include unmodified e1 and equal weights at both resets. Lock all
pupils before 16 new size-23 schemas per course. All practice
uses size parameter 21. As in 14A each school gets six other
target q and sixteen shuffles each. Root chosen once per schema.
Use the same checker, pass@1/4/16, D*, Simple and Extra controls.
Fast uses the same 52 assignments as every learned arm. Extra
again gets two more per start in lieu of H/P training traces.
These traces are computed in the common harness but their search
events are discarded in this study. Count the common 72 model
draws, 27,648 padded prompt tokens and 504 generated tokens.
This matches logical solver opportunities, not elapsed time,
beam widths of arbitrary algorithms or exact FLOPs.

Forecast positive Self6 minus Static on Full Direct pass@1,
at least one Self improvement of its own grade with lost
real win probability across the 12 update steps, and different
Self6 and First root choices on at least ten of 96 Double schools
in each regime. Advance only with three improving pass@1 transitions,
retained G0 pass@16, no false acceptance, two percentage points
on each of pass@1 and pass@4 and a strict D* gain vs **all**
controls in all four settings. A change in the acting teacher
must change an update and a Double decision. No sealed work.
