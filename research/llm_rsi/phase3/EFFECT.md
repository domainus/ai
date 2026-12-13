# 34D · Give an editor credit for the next optimizer

Tier 1 only. In [34C](BREED_RESULT.md) the training score was the
quality of planners. That can select an algorithm that improves others
only by accident. Here the two goals run on **identical trials**.
The prediction is that direct feedback favors policies with good
individual plans, whereas scoring what their students learn favors
policies with higher transfer as editors. Both may lose to fixed ridge.

## One operation at three levels

[Qwen3-4B-Instruct-2507](tutor-menu-9030.json) wrote three panels of
48 distinct statistical programs before the experiment. Each adds
three signed estimates of component effects, with different response
transform, penalty and output shape. The [prompt](tutor_menu.py) and
all probabilities for drawn tokens are public. Three batches of 16
per panel, padded length 384 plus 16 generated, no prefix sharing.
112/144 sums of signed weights were negative. As a fixed convention
chosen after reading the programs, reverse all coefficients when the
sum is negative. A zero sum keeps its signs. No editing arm can insert
a hand rule into its program.

[Interpreter](tutor_effect.py). The input is a table of equal-cost
binary assignments X with scalar rewards y. For each transformation
center X and the response, fit ridge with penalty proportional to
m f (1−f) for m trials at fraction f selected, or use unadjusted
covariance. Standardize over components, apply the chosen shape,
standardize again. Constant outputs give zero. Each program gives
a centered, unit RMS sum or zero. Add the active programs and take the
highest b positions with lower index first. There is no access to
true frequencies or to a component's code identity as a feature.

1. A **planner** gets 69 uniform random calibration trials, as for the
   [34C contrast](breed_contrast.py). The operation returns a test
   schedule. Score it on independent client reports. Keep 34C's
   two-team SQL generator, 32 practice and 32 disjoint client reports.
   Strong averages the exact binary success law. Blind estimates
   each score from eight shared fallback error masks per installation,
   with fresh masks on clients. Both use aggregate scores only.
2. An **editor** receives a new [recipient](effect_panel.py). It has
   eight active routines among 32 random coordinates of the School
   panel. Test those eight and 68 other random sets of eight as
   planners on 12 installations. Estimate a replacement set of eight
   from these scores. Deploy the replacement unconditionally on
   12 fresh installations. Average across eight recipients.
   The post-edit score and gain over the initial recipient rank
   candidate editors identically within that batch. Use post-edit
   scores, including for nonlinear transforms.
3. A **self-edit** starts from eight active routines in the Builder
   panel of 48. Six rounds, training keys 9031/9032. Each round
   scores 69 new random sets of eight from Builder, both as direct
   planners on 96 installations and as editors as above. The trials
   are exogenous. Archive all 69 pairs per round. On the whole
   archive Live applies its **current** eight statistical routines
   to assign the eight positions of its proposed next version.
   A fresh bank of the same size chooses between current and proposed
   by strict gain. All training installations use 36 streams, cost
   14 and reports of size five.

Each full path gets both rewards evaluated on all the same proposed
trial sets, then uses only one of the two goals for all updates and
jury decisions. Compare Live to G0 (Zero), frozen G1 (First), raw
ridge, raw covariance, rank ridge, upper-quartile ridge, best-only
covariance and Pick (offer the best measured set of this round).
Every rule can accumulate the full archive. From G3 also replace
Live's editor for one step using G0, G1, the opposite trajectory at
the same age, or the same teacher reading the other reward column.
Hold incumbent and jury goal fixed. A fresh jury for every round,
common to all arms in that round. Keep the results for both goals.

## Fresh reset and veto

Lock the training file before using public key 9033. Deploy the
resulting procedures both directly and as editors. Replace School
with the separate Exam panel. Sixteen new recipients, each starting
from 12 of 48 routines, one per installation index shared over sizes.
Supply each 69 trials as above using 16 new 40-stream training
installations (cost 16, size six). Erase these planners. Give each
recipient one final 48-stream installation per size 2,3,4,5,6,7,8,9,
cost 20. Sixteen restarts on the same reports per installation with
fresh trials and fresh error masks. One fresh fallback per start at
evaluation. Compare the same nested cases across all arms and both
fits. No private evaluation or claim about independent report counts.

Use 34C's pass@1,4,16, D* and forecast checks. Include the five
fixed statistical procedures as standalone challengers in both
jobs, and unedited recipients. For the primary claim the **editor**
objective must improve on both jobs in both modes. Demand three
fresh @1 records of ≥ .002 each per job, G6 margins ≥ .01 at both
@1 and @4 over G0, every full control, every fixed procedure,
direct-goal Live G6, G6 substitutions and (for recipient) no edit.
Require D* above G0 and every full control, retention of G0 @16,
no false certificate and absolute live forecast gaps ≤ .05. Require
at least two late editor-goal edits beating all four substitutions
by .002 on recipient @1 in each mode. Also report the narrower
paired difference of training goals at G6 even if the screen fails.
A gain from archiving more evidence alone fails the intended test.
The comparison fixes trial and logical token budgets. Arithmetic
cost varies. A pass would still require fresh public replication.
