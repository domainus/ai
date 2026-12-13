# Can repeatability replace a second judge?

[5A](CROSS.md) exploratory side test. Written while the public run
was in progress, outside its launch hash. No change to any live
decision. No new model calls or graph starts.

Freeze the 12 sets of 36 programs in the next-reviewer task.
Compare every program with G0 and with the fixed mixture on the
same twelve new teaching menus. These are two separate contests.
Each contender chooses a solver once from each of the two short
panels. Break ties within a panel by a common random order, with
independent orders for the two panels. The first panel keeps the
existing order. Generate the other using the same rule with a
different key, seed("independent", run key). Count cases in which
one contender picks the same solver twice and the other switches.

Separate these wins into cases where they agree on one panel,
and cases where they disagree on both. Count net challenger wins
in each class and overall. A tie in the class gives zero. In a
second test restrict the menu to each of its 630 unordered pairs.
Use the same orders restricted to that pair. Sum all votes by class.
No normalization by number of disagreements. Shared menus, programs
and tasks preclude treating the comparisons as independent.

**Predictions on 6001.** For both references predict positive
association between pairwise net repeatability and the challenger's
advantage in shifted pass@1, but less than 65% directional accuracy.
Measure association by the signed sum of products over the 432
comparisons. Count a tied vote or tied advantage as half correct.
On the unrestricted 36-way menus predict that the sign of votes
from the agreements has higher accuracy than the sign from double
disagreements, for both references. Predict that funding the highest
pairwise advantage per slate, first on ties, beats a uniform choice
but does not beat both final Self teachers. The last two predictions
are evaluated separately per reference. Transfer uses the 24
application menus after freezing. Reread no private data.

Use this to stress the independence and symmetry assumptions of a
two-panel voting law. A positive sign would only justify a new test
of the mechanism. A negative sign falsifies this application forecast.
