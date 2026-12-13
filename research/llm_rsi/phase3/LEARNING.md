# A better student did not make a better teacher

[Public 4B](ABSTRACTION.md) · [record](relearn-5901.json) · 5901 · **failed**.
On a fresh solver menu, G6 made better choices than the initial
learning rule. On a fresh **learning rule** menu, neither G6
beat all three controls by a point. More generations of the same
credit assignment procedure are a poor bet.

## Learn to choose code

Each snapshot must train on five fresh menus and choose one solver
on a sixth. The same 18 queries and 10,368 shifted starts apply
to every row. D* is the largest rung reaching 50% at one start.
Strong and noisy count 18 and six public jury cases respectively.

| Rule | Hits | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| First in tie order, no learning | 2,952 | 28.47 | 54.49 | 76.08 | 64 |
| Starter solver | 4,030 | 38.87 | 69.88 | 91.82 | 88 |
| G0, whole instructions | 4,234 | 40.84 | 69.15 | 86.88 | 88 |
| Strong Self | 4,368 | 42.13 | 71.92 | 90.43 | 88 |
| Strong First | 4,342 | 41.88 | 71.31 | 89.97 | 88 |
| Strong Static | 4,617 | 44.53 | 75.14 | 93.98 | 112 |
| Strong Flat | 4,470 | 43.11 | 73.10 | 91.67 | 88 |
| Noisy Self, First and Static | 4,396 | 42.40 | 72.31 | 91.51 | 88 |
| Noisy Flat | 4,639 | 44.74 | 75.33 | 94.44 | 88 |
| Fixed mixed masks | 4,825 | 46.54 | 77.56 | 94.75 | 112 |

Strong Self hits from G0 to G6 were 4,234, 4,459, 3,989, 4,345,
4,367, 4,368, 4,368. Noisy gave 4,234, 4,234, 4,586, 4,586,
4,605, 4,396, 4,396. Strength of feedback alone explains neither
sequence. Strong passed the rising-step check, including a step
of one hit. Fixed mixed masks beat both. On query menus 7 and 18
alone, Mixed gained 205 and 131 hits over **each** final Self.
These two menus account for most of both contrasts. Pooling starts
does not turn them into independent experiments.

**What changed because of self-modification?** Static always trains
the proposal ranker with G0. It can still upgrade student recipes.
Flat additionally changes the proposal distribution. Noisy Static
and Self installed exactly the same recipes throughout. In a
[post-run intervention](replace.py), use the Self history through
each decision and switch only the proposal ranker for one step.
The initial ranker changed strong winners only at visits 5 and 6.
On a separate 216-start panel the replacements gave 98 and 100
versus Self's 94 and 94. Freezing at the first adoption changed
only visit 6 there, with 93. No noisy winner changed. These are
one-step replacements. The live paths include subsequent feedback.

Replacing five fresh supports with five practice menus, averaged
over 36 practice splits on the same 216 starts, gave 89.53 versus
94 fresh for strong, 84.81 versus 93 fresh for noisy and 81.25
versus 100 fresh for G0. Fresh labels can help the initial learner
too. This diagnostic cannot isolate why the samples differ.

## Learn to choose a learner

In 48 resets the teacher sees 36 scored learning rules. It chooses
one of 36 other rules. Each chosen student starts again, learns on
application menus and returns solvers. Higher scores use 216 starts
per reset. All resets share panels. A pending program is new to its
own teaching set only. The 1,728 pending slots contain 1,388 distinct
rules.

| Teacher | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong | 4,214 | 4,295 | 4,292 | 4,303 | 4,359 | 4,277 | 4,277 |
| Noisy | 4,214 | 4,214 | 4,324 | 4,324 | 4,313 | 4,334 | 4,334 |

Uniform expectation is 4,261 + 1/18. Strong G6 lost 18 to the first
adoption. Noisy gained ten. Both missed the 1 pp condition.
The strongest evidence is against the **transfer of a selection
advantage**. The [two-level search analysis](PRESSURE.md) gave the
following exact conditional expectations, rounded for display,
when each student compares 36 solvers.

| Teacher | 1 learner | 4 | 16 | 36 | Teaching lift, pp | Application lift, pp |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 4,261.06 | 4,235.42 | 4,221.73 | 4,214 | +4.89 | −0.45 |
| Strong G6 | 4,261.06 | 4,252.81 | 4,262.28 | 4,277 | +4.28 | +0.15 |
| Noisy G6 | 4,261.06 | 4,255.42 | 4,285.08 | 4,334 | +4.72 | +0.70 |

Lifts compare 36 to one. The teaching exercise uses 5,184 starts.
Both final teachers showed the predicted positive and attenuated
lifts. **Both search directions were wrong.** The first four
candidates hurt in expectation. Going from four to 36 helped.
Both peaked at 36 within this bank. The gain from widening teacher
search from 4 to 36 was greater with student width 36 than 4
by 63.20 and 125.77 hits, respectively. The interaction is
conditional on these offers. It establishes neither a transferable
advantage nor how to select the next algorithm.

## Check and cost

From the repository root use Python with NumPy and pytest.

```sh
python -B -m research.llm_rsi.phase3.pressure
python -B -m research.llm_rsi.phase3.replace
python -B -m pytest -p no:cacheprovider -q tests/test_rsi_phase3_abstraction.py
```

The M5 Max took 285.8 s with 60 frozen Qwen calls, 360 draws and
176,400 logical token positions. Discovery charged the same solver
table and seven graded learners per visit to each arm. Reusing the
table across arms, physical starts were 46,656 practice, 7,776
teaching, 11,664 application, 61,632 direct and 7,776 higher.
Of 135,504 starts 45,540 yielded valid colorings. Both off-diagonal
counts were zero. The pressure diagnostic charged another 10,368
teaching menu grades from stored outcomes. Neither diagnostic
made a new model or graph call. Separate practice screens are
charged in [the protocol](ABSTRACTION.md).

An independent GPT-6.3 Astra review reconstructed the 672 teacher
decisions, direct and higher scores, width calculations, intervention
effects and recorded cost. It caught use of the current noisy winner
one visit too soon in the exploratory First replay. Using only earlier
winners changed four proposals at visit 2 and no selected winner
or score. Live code already used earlier winners. This public
test did not access a sealed ladder.
