# Does a teacher learn to choose a more instructive experiment?

Phase III · 5B · one public pass 6101. Fixed before new Qwen calls.
No private key, ladder or labels. After the first update in [5A](REVIEW.md)
the practice jury would reject **every** immediately better direct
replacement. Change the unit of credit. Buy a pair of experiments,
give their measured outcome to a fresh learner and test the resulting
decision against the one caused by reversing the lesson. Use those
measurements to change how the teacher buys its own next experiments.

## Policy and the two feedback paths

A menu consists of 36 [assemblies](assembly.py) from six new frozen
Qwen3-4B drafts. Run the [short instruments](instruments.py) on six
graphs from each of the three starts. Each solver has 33 rank
features x from [5A](reviewer.py), divided by 210. The features
include a weighted saturation start and the number of observed
uphill transitions per move. Keep the same final-scan censoring.
Use an independent seeded permutation per menu for all ties.

A lesson is one of 630 unordered pairs. Let d = x_i − x_j in
permutation order. Buy the two full solver trials on paired public
graphs. Tell a reset student only d and the sign of the difference
in successful starts. Its entire model is sign times d. It chooses
the highest inner product with the solver features on each new
menu, first on ties. A tied lesson gives a zero model.

Before buying the lesson, compute the responses of this student
to **both** possible orientations on the other five menus in a
block of six. Let h be the average of x_plus − x_minus for those
five decisions. A teacher w chooses the pair maximizing

    (w · d) (w · h).

The first factor predicts a difference in source solve rates.
The second predicts the change in downstream solves when the
lesson is reversed. This product is a surrogate for the effect
of the measured lesson. It is exact up to a factor for a
single paired binary trial under calibrated conditional means
and independence of the grading panels. The sign of a many-trial
margin need not have this mean. A fixed teacher has no feedback
on the effectiveness of its chosen demonstration.

**Train the teacher on its own experiments.** Begin with w₀ equal
to 0.12 times the unit vector for original short hits, then fewer
conflicts. On each visit fund one lesson per menu **before seeing
any full results for that block**. Grade the source pair and both
responses on each of the other five menus using separate full-run
public graphs for source and response. Thus one visit supplies
36 paired differences of solver features with measured differences
of solve fractions. Update w by minimizing the sum of squared
prediction errors on all purchased differences plus 5‖w−w₀‖².
The new w decides the next purchases. In particular the consequences
of a choice affect how the system directs later experiments. There
is no winner-takes-all acceptance on the old practice prefix.

Over six visits, Strong buys 18 cases per solver and Noisy the
first six. Compare Self to the following systems for **each** size.
All use the same six blocks, Qwen calls, allowed rows, paired
starts and deployment budgets. All train a new teacher using the
same labels per decision except where specified.

* Static purchases with w₀ throughout. First holds purchasing at w₁
  after visit one. Both still fit and deploy updated w.
* Flat purchases a uniform pair. Wide takes the largest squared
  distance. Gap uses the current w but only the absolute source
  margin. These also fit from both paths.
* Source funds both paths with its evolving policy and omits response
  outcomes from fitting. This is an equal-cost feedback intervention.
* G0 never changes its deployed rule. Charge the same trials as Static.

## Fresh student, then fresh teacher

Freeze all six histories before generating 24 demonstration menus,
24 different relay menus and 24 different application menus. Each
group has blocks of six. On a demonstration menu a snapshot chooses
one lesson using only that block's short features. After the full
source label, the new student solves all 24 application menus. No
weights, earlier solver programs, labels or diagnostic cases from
discovery enter this student. Also score the reverse lesson and
the teacher acting directly. Use the same public menu table for all
interventions. Charge every selected row even on a duplicate.

Next, let the 24 newly taught students each choose the lesson for
another fresh student, on the corresponding relay menu with a fresh
label. Try the raw student as teacher, and try adding one unit of
the fixed G0 direction to the student's unit vector (zero stays
zero before addition). Repeat both interventions with reversed first
lessons. Each grandchild likewise serves all 24 application menus.
All application decisions freeze before constructing two shifted
community graphs per rung per application menu, 16 starts apiece.
Reuse these outcomes. The 576 student–application combinations
are dependent observations. Report measured rates, no p-values.

**Predictions.** For each label budget expect Self G6 to beat G0
in the student test, Self to beat Source and the true lesson to
beat the reverse by at least ten points at G6. Predict exactly zero
changes to raw relay choices under reversal even if student decisions
change. Expect the fixed anchor to restore sensitivity on at least
six of 24 relay choices and to give a positive pass@1 advantage
to the true over the reversed first lesson in both regimes. Test
these separately from the gate.

**Gate.** Use the fresh one-lesson student's pooled pass@1, 4 and
16 and the largest rung reaching 50% at one start. For Strong and
Noisy each require at least three rising steps, initial pass@16
retention, two points on both pass@1 and 4 and a strictly higher
D* against G0, Static and Flat. Require an actual change in purchases
versus First after visit two and at least one point over First
and Source in final student pass@1. Require at least one point
in anchored grandchild pass@1 over both the reversed-first
intervention and the anchored G0 lineage. Any certificate discrepancy
vetoes. A pass still requires public replication and independent
review. No exam is authorized here.

The design used exploratory calculations on the public 6001 practice
table. A teacher predicting its own benefit from moving a copy
toward itself preferred negligible changes. On blocked practice
splits, estimating absolute source margin alone often supplied a
good example. Using a product with predicted response on other menus
sometimes did better. There was no dependable advantage over arbitrary
purchases. These screens motivated the comparisons. No past trial
observations or proposals are carried into the new fit.
