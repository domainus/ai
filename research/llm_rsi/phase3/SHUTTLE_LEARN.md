# 54E · Can a route writer improve the practice it gives its successor?

Public Tier 1, one Strong chain. In development on key 9360 a small
supervised graph network learned from synthetic routes. At H=140 it
reached 39.1% @1 vs 10.8% for the fixed four-round messages on 64
boards. Training only on wins risks an easy-case bias. With one
supervised visit followed by five search visits, on 80 different
development boards at H=142 the numeric model scored 33.59% vs
32.81% freezing its teacher after visit two, 27.97% using a fixed
teacher and 47.34% receiving synthetic witnesses throughout. These
inform design, not validation. A first scratch batcher used different
offsets for the input and output facts of the same board. That run was
interrupted and discarded. Test that batched inference agrees with
separate boards.

## Write a lesson from a failed search

Let p map each **starting site** to its occupant's site at a dead end
after d exchanges. Give the original board new destinations p. Then the
d exchanges are an optimal solution of this new problem. Each token
followed a prefix of a shortest path in the original board, so its
length equals the distance to its new goal. Sum these distances to get
2d. The independent replay checks both the endpoint and the lower bound.

From p take uniformly sampled swaps increasing the distance bound by one
until the original H or a stall. Prepend the reverse of these swaps to
the d exchanges. The resulting word is again optimal, by the same bound.
This can preserve part of the search distribution while restoring
difficulty. It gives no information about the viability of an individual
exchange in the original job. Use the **entire first failed path** on a
timeout, including choices outside its proof. If the search eventually
succeeds, teach the full verified solution instead. Check every word.

## The procedure that changes

[Qwen features](shuttle_model.py) · [recurrent rule](shuttle_net.py) ·
[problem construction](shuttle_school.py) · [training](shuttle_fit.py) ·
[readout](shuttle_learn.py).

Qwen3-4B-Instruct-2507 4-bit reads six counts per participant. These
summarize the path taken, work remaining and alternatives at the two
sites. Compute all 729 prompts once, including impossible combinations,
and share this frozen dictionary across all Qwen arms. The trainable
projection uses the centered final residual, scaled by its global RMS.
Add complementary incoming counts, path multiplicities and fixed path
messages. Six rounds of the same trainable update combine this state
with the partner and sums over predecessor swaps, successor swaps,
competing swaps and same-step alternatives. Score an exchange by the
sum of its two hidden vectors passed through a scalar head. This changes
the procedure for producing the next set of verified examples. Its
outputs only order the [fixed search](SHUTTLE_JUMP.md). No invalid
exchange can be authorized by the network. The frozen language model
is a finite feature map. A gain over a static teacher would need a
separate ablation before crediting pretraining.

## Paired comparison fixed before 9366–67

All trained arms start on 160 solved 8×8 boards at H=98. Strong gives
this first witness to all. At visits 2–6 present 160 fresh boards per
visit at H=104,106,108,110,112. Pay for one search per exercise with
a 2H node cap. Keep earlier lessons. Fit the same network with 64 AdamW
updates per visit, eight graphs per update with replacement, predicting
membership in the supplied solution by binary cross entropy. Do not
condition future practice on the transfer readout. One visit proposes
one new rule by gradient descent and installs it without a tournament.

* Live uses the latest rule to write the next exercises. Early freezes
  the writer at G2, so G3 still matches. Fixed uses double the fixed
  path scores for all searches. Wins drops unsuccessful exercises.
  Numeric runs Live with the exact numerical descriptors replacing Qwen.
* Witness directly generates one valid synthetic route per input. This
  cheap comparator reproduces the generator draw, retaining its path.
  It sees no additional boards and needs no search. It tests whether
  asking the model to construct a lesson is worthwhile at all.

After fitting, use 40 new 9×9 boards per rung H=128,132,…,152, 16
independent searches per board, each capped at 2H. This is **one**
search per attempt, unlike 54D. The readout measures @1, @4, @16,
D* at 50% and false approvals against literal replay. G0 uses the
double path score. BP uses single, Extra two independent G0 searches.
Use 1.5 times learned logits. Also evaluate G1, G6 and Witness at
0.75 and 3. Log total board preparation, fits, wall time and actual
work. Each Qwen arm gets the same 104,976 frozen model tokens and
uses no tokens from trained prefixes. Event and search counts can
differ. No wall-time equality claim.

Require three new @1 records of at least 0.5 points, including one
in the last two transitions. Require G6 to beat G0, BP, G1, Early,
Fixed, Wins and Witness (including the G1 and Witness temperature
checks) by two points @1, one @4, nonnegatively @16 and strictly
on D* at @1, with no false approvals. Extra and Numeric test cost
and language attribution separately. My prediction is that G6 beats
G0 and misses against Witness or Early. If this screen passes, test
the frozen writer alone on fresh pupils, compare at matched time
and remove the initial supplied witnesses. No sealed grading.

## What the larger boards showed

[Paired masks, work and settings](shuttle-learn-9367.json). G6 gained
3.28 ± 0.90 points @1 over Early and 4.06 ± 1.16 over Fixed. But its
advantage over Witness was 0.96 ± 0.96 at @1 and −0.73 ± 1.32 at @4.
G6 lost 4.29 ± 2.54 at @16 to Fixed. Rebuilding failures helped over
Wins at @4 (+4.50 ± 1.60) and @16 (+6.07 ± 2.47), with no gain @1.
Numeric beat Live by 5.87 ± 1.23 on the first attempt. The Qwen arm
loses exact count information in those six fields and has a different
projection, so this does not isolate the value of pretrained weights.
Uncertainties are one paired SE across boards stratified by H. They
omit training variance. All 28,136 successes replayed, including both
parts of Extra. This only checks sound acceptance, not search completeness.

| Method | @1 | @4 | @16 | D* | Seconds |
|---|---:|---:|---:|:---:|---:|
| G0 | 16.54 | 32.85 | 51.07 | –/132/136 | 11.76 |
| Single BP | 15.29 | 32.47 | 52.50 | –/132/140 | 11.94 |
| Two G0 searches | 25.02 | 42.93 | 61.43 | 128/136/140 | 16.68 |
| G1 | 26.34 | 45.28 | 60.71 | 132/132/140 | 13.73 |
| G2 | 31.67 | 49.45 | 64.64 | 132/136/144 | 13.40 |
| G3 | 32.63 | 51.52 | 67.14 | 132/140/148 | 13.75 |
| G4 | 32.72 | 52.38 | 66.79 | 132/140/148 | 14.90 |
| G5 | 34.40 | 52.01 | 66.07 | 132/140/148 | 13.92 |
| G6 | 36.65 | 55.04 | 69.29 | 132/140/148 | 13.80 |
| Early | 33.37 | 53.87 | 68.93 | 132/140/144 | 13.67 |
| Fixed | 32.59 | 54.07 | 73.57 | 132/140/152 | 14.60 |
| Wins | 36.76 | 50.53 | 63.21 | 132/140/144 | 13.82 |
| Witness | 35.69 | 55.77 | 70.00 | 132/140/148 | 14.67 |
| Numeric | 42.52 | 58.65 | 72.50 | 132/140/152 | 14.02 |
| G1 ×0.5 | 20.58 | 41.34 | 62.50 | –/132/140 | 15.11 |
| G1 ×2 | 29.11 | 42.52 | 54.29 | 132/132/136 | 14.26 |
| G6 ×0.5 | 31.16 | 54.02 | 72.86 | 132/140/148 | 14.43 |
| G6 ×2 | 39.98 | 51.60 | 60.71 | 132/140/140 | 13.91 |
| Witness ×0.5 | 26.54 | 49.77 | 70.36 | 132/136/148 | 14.13 |
| Witness ×2 | 39.60 | 55.31 | 67.86 | 132/140/148 | 13.80 |

Scores are percentages. A dash means no rung reached 50%.
Times include building the common boards and graph inputs, inference and
search. Extra shares the first set of G0 keys, then pays for 16 new
tries. It gets two searches per trial. The halves are paired by index.
The two score multipliers are relative to the normal learned scale.

| Writer | Solved | Rebuilt | Lessons | Nodes | Event logits in fit | Writing s | Fitting s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Live | 362 | 438 | 960 | 135218 | 1537743 | 9.76 | 25.06 |
| Early | 331 | 469 | 960 | 139075 | 1536205 | 9.12 | 19.59 |
| Fixed | 226 | 574 | 960 | 150561 | 1536633 | 9.00 | 32.87 |
| Wins | 376 | 0 | 536 | 133803 | 1468336 | 8.88 | 34.16 |
| Witness | 0 | 0 | 960 | 0 | 1563809 | 2.61 | 34.55 |
| Numeric | 381 | 419 | 960 | 133269 | 1536689 | 14.74 | 33.99 |

The last five visits supply the search and rebuilding counts. The other
columns include all six. Every rebuilt lesson recovered the full H.
Elapsed 421.83 s, plus 38.37 s for frozen Qwen extraction.
Each Qwen arm uses the same dictionary. Each fit logit uses two projected
entries, with a fresh projection per update. Common practice preparation
was 8.09 s. Wall time varied substantially under other machine
load during this serial comparison. Use the logical counts for comparisons,
not small differences in runtime. The on-disk Qwen cache stays local.

**Stop this design.** The record check passed but @1, @4, @16 and D*
missed their gates. Every live checkpoint after the first update stayed
at H=132 on @1. The change to how practice is collected helped the
solver in some comparisons. This test leaves ordinary learning from
more routes as a sufficient explanation for much of the gain. A stronger
test transfers only the method of changing weights to new solvers with
identical practice data.

To reproduce on the inventory host, first run
`python -m research.llm_rsi.phase3.shuttle_model` if the cache is
absent. Then run `python -m research.llm_rsi.phase3.shuttle_learn`
in an output copy without the result file. Both refuse to overwrite.
