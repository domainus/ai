# 40C · The replacement largely erased the direct gain

[Plan](HEIR.md) at 7ebd2688 · [Clean](heir-strong-9163.json)
· [4% flips](heir-blind-9163.json) · [runner](heir_trial.py).
One public source, child and deployment draw, two reset classrooms.
No promotion. Both runs failed growth, margins, cutoffs, width
and acceptance safety. Only the clean lesson-precision gate passed.

After six revisions, the checker taught a matcher **18.78 and 14.74
points** better at pass@1 than the initial checker did. When asked to
train a new checker with fresh SQL feedback, those endpoint gains
fell to **0.32 and 0.60 points**. A child that generated all its own
training views (Local) beat the final child on all three metrics in
both conditions using half the total paid answers. Extra also won.
The predicted attenuation and Local comparison both held. The
greater-than-one-point handoff prediction failed twice.

## Whole-migration results

Each cell gives percent pass@1 / 4 / 16 followed by D*. The first
two rows bypass the child. All other rows deploy a replacement.
Extra uses four physical tries per logical try on G0's child.
Maximum width is 24. Include each of the seven rungs equally.

|Teacher|Clean|4% flips|
|---|---|---|
|G0 direct|49.82 / 56.80 / 60.71 · 12|50.80 / 56.89 / 60.16 · 12|
|G6 direct|68.59 / 74.07 / 76.79 · 16|65.53 / 71.17 / 74.26 · 12|
|G0|65.45 / 70.88 / 73.96 · 16|64.36 / 69.43 / 72.32 · 12|
|G1|68.69 / 73.87 / 76.45 · 16|64.67 / 69.63 / 72.21 · 12|
|G2|67.09 / 73.06 / 76.15 · 16|64.71 / 70.12 / 72.92 · 12|
|G3|66.61 / 72.85 / 76.12 · 16|64.57 / 70.05 / 72.84 · 12|
|G4|66.00 / 72.05 / 75.19 · 16|64.73 / 70.14 / 72.84 · 12|
|G5|65.92 / 72.05 / 75.19 · 16|64.93 / 70.29 / 72.95 · 12|
|G6|65.76 / 71.64 / 74.59 · 16|64.96 / 70.30 / 72.95 · 12|
|Extra|70.71 / 73.54 / 75.37 · 16|69.56 / 72.22 / 74.03 · 16|
|Open|69.36 / 74.76 / 77.60 · 16|63.90 / 69.48 / 72.28 · 12|
|Stop after G2|65.17 / 71.18 / 74.22 · 16|64.87 / 70.24 / 72.88 · 12|
|Stop after G4|65.81 / 71.75 / 74.74 · 16|65.00 / 70.34 / 72.95 · 12|
|Last only|66.22 / 72.04 / 74.96 · 16|65.90 / 70.92 / 73.44 · 16|
|Tied|64.99 / 70.98 / 73.92 · 16|64.63 / 69.94 / 72.51 · 12|
|Batch|69.39 / 74.38 / 77.01 · 16|65.03 / 70.36 / 73.07 · 12|
|Local|69.53 / 74.39 / 77.05 · 16|65.53 / 70.80 / 73.44 · 12|
|Naive|51.71 / 57.98 / 61.20 · 12|53.93 / 60.07 / 63.65 · 12|

## Where transfer broke

The fixed Open schedule beat G6 by 3.60 points clean and lost by
1.06 under flips. Removing changes after G4 cost essentially nothing.
G6 trailed Stop4 by .044 and .047 points. Its two room-level
differences from Local were −1.02 and −6.52 points clean, +.38
and −1.53 noisy. Even the direction can change with the classroom.

Using the [same paired vendor calculation](CASCADE_SHARED.md),
conditional standard errors for G6 relative to G0 were .34 and
.26 points, relative to Open .33 and .15, and relative to Local
.35 and .17. These describe only deployment sampling. Training
and classrooms do not replicate. The gain through the child and
the gain on the direct path start at different levels. Their ratio
is not a causal mediation fraction or proof of a contraction map.
In fact changing G0 to G6 moved clean parent coefficients by 1.49
in Euclidean norm and the child's by 1.54.

Lesson precision for G0 → G6 improved 89.03 → 90.70% clean and
85.07 → 86.54% noisy. Local reached 91.96 and 87.99%. At G6, the
largest absolute acceptance errors at a single school and width
were 16.57 and 19.43 points, with 11.19 and 11.04% false approvals
among all attempts. Averaging over schools hides a direction change.
For example under flips, the G6 decision gap was +13.95 points
at width 12 and −17.55 at 24.

The graph curriculum changes which features the next learner
sees, but its objective still rewards predicting the SQL reply.
No part rewards the quality of that learner's lessons. A student
trained on its own graph trajectory was sufficient here.

Wall times across all arms, both classrooms and checks were 92.5
and 86.2 seconds. The runner checks every practice bit against
SQLite before noise, recomputes each book and observer, verifies
all packed rates and samples two vendors per rung for deployment
replay. All passed. Same public vocabulary and frozen encodings,
no new LM tokens. Ledger 325–326.

## Independent challenge on the same observations

Gemini 4 Neon (High) verified the rescaling and shared observations
at 7ebd2688. It flagged that the first comparison includes an initial
one-to-six expansion in views. At fixed penalty that also reduces
regularization per row by six. We ran [additional controls](heir_challenge.py)
after the registered result, using the exact same public questions,
outcomes, schools and cases ([clean](heir-challenge-strong-9163.json),
[noisy](heir-challenge-blind-9163.json)). Equal repeats the original
first view six times in the initial fit. Stop1 uses the G1 teacher
for every remaining source visit. Local6 runs exactly the same six
curriculum updates in the child school without any parent.

|Additional check|Clean|4% flips|
|---|---|---|
|Direct G1|66.62 / 72.14 / 74.74 · 16|65.59 / 71.03 / 73.77 · 16|
|Direct G0 · equal|47.94 / 54.75 / 58.48 · 8|49.82 / 56.32 / 59.90 · 12|
|G0 · equal|64.50 / 70.12 / 73.14 · 16|64.51 / 69.62 / 72.51 · 12|
|Stop after G1|65.22 / 71.63 / 75.00 · 16|64.67 / 70.16 / 73.07 · 12|
|Local6|68.16 / 73.36 / 75.93 · 16|65.97 / 71.10 / 73.55 · 16|
|Naive · equal|49.03 / 55.40 / 58.97 · 8|51.99 / 58.11 / 61.46 · 12|

**Starting at G1 reverses the attenuation comparison.** From G1 to G6
the direct gain was +1.97 points clean and −.06 noisy. After handoff
the changes were **−2.93 and +.29**. Both absolute changes are larger
after handoff. The earlier comparison starting at G0 measures a
large gain in learning to handle later graphs. Neither comparison
supports a general contraction claim. G6 also lost to Local6 by
2.40 and 1.02 points and to its own direct teacher in both modes,
a test missing from the original gate. The Local forecast correctly
anticipated a veto of the much harder two-point promotion condition.

Only one handoff changed rooms. Source updates aggregate on-policy
examples on a fixed set. Replacing the teacher for the final two
visits changes only one of six blocks because both still use G4
for visit five. In general let F be the mean objective for Live,
w its minimizer and v the minimizer under a last-block substitution.
Strong convexity gives

    3 ||w−v|| ≤ ||∇F(v)|| = ||∇L_live(v)−∇L_swap(v)|| / b.

The inequality follows by taking the inner product of the gradient
difference with v−w. The equality cancels the common terms. This
limits a late swap for bounded gradients but implies no sign or
size for the discrete solver's pass rate.
