# 52E · A better solver can still give the same lessons

[Plan and code](ORDER.md) · [public data](order-9354.json)

**Stop after Strong.** On failed starts, a Qwen3-4B solver gained
397 first-try hits in 5,120 attempts. Keeping its teacher uniform
throughout produced seven more hits. In the fresh-pupil test the
G6 teacher gave 78 more successful demonstrations than G0, but its
pupil lost 30 hits. Both pupils solved 274 of the 320 starts in 16
tries. That leaves no evidence of improvement in the teaching loop.

| Direct policy on 9354 | @1 | @4 | @16 | D* @1 | Search s |
|---|---:|---:|---:|---:|---:|
| Uniform G0 | 62.38 | 80.61 | 87.19 | 20 | .41 |
| Live G2 | 68.03 | 76.69 | 82.81 | 22 | .41 |
| Live G6 | 70.14 | 80.01 | 85.31 | 22 | .41 |
| Freeze teacher at G2 | 70.25 | 80.11 | 85.31 | 22 | .40 |
| Train with uniform | 70.27 | 80.70 | 85.63 | 22 | .41 |
| Train with Advance | 71.09 | 79.97 | 84.06 | 22 | .40 |
| Train with Prior | 70.94 | 80.65 | 85.31 | 22 | .40 |
| Linear, self-applied | 71.39 | 81.21 | 86.25 | 22 | .41 |
| Fixed Prior | 69.47 | 79.12 | 84.69 | 22 | .42 |
| Fixed Advance | 67.05 | 74.05 | 79.38 | 20 | .42 |
| Raw Qwen | 63.89 | 71.11 | 74.69 | 20 | .42 |
| Three fresh Air10 attempts | 36.00 | 52.18 | 60.00 | 14 | .40 |
| Wind | 43.65 | 63.74 | 76.88 | 16 | 3.15 |
| Full | 61.54 | 76.92 | 84.69 | 20 | 16.52 |

| Teacher used on 9353 | Successes / 1,870 | Comparisons | Pupil @1 | @4 | @16 |
|---|---:|---:|---:|---:|---:|
| G0 | 1,006 | 345 | 69.86 | 80.41 | 85.63 |
| G1 | 1,033 | 358 | 69.04 | 81.51 | 87.19 |
| G2 | 1,030 | 344 | 70.02 | 81.52 | 86.88 |
| G3 | 1,041 | 347 | 68.85 | 80.04 | 85.94 |
| G4 | 1,067 | 359 | 69.20 | 80.87 | 85.94 |
| G5 | 1,068 | 357 | 69.20 | 79.78 | 84.69 |
| G6 | 1,084 | 363 | 69.28 | 79.48 | 85.63 |
| Freeze at G2 | 1,082 | 364 | 69.34 | 79.88 | 86.25 |
| Trained with uniform | 1,088 | 361 | 69.43 | 79.78 | 85.94 |
| Trained with Advance | 1,093 | 370 | 69.18 | 79.52 | 85.63 |
| Trained with Prior | 1,088 | 373 | 69.94 | 81.21 | 86.88 |
| Linear | 1,083 | 365 | 70.04 | 81.08 | 85.63 |

**The distinction is visible in the labels.** A continuation cannot
reverse a comparison that one branch already won in a single change.
Of 1,024 assignments, 178 had only one possible first question and
187 already had a decisive one-edit result. G6 retained 50 comparisons
G0 had tied, dropped 32, and reversed just five. Sixteen of G6's 363
comparisons even gave the same summary to both questions, hence zero
gradient. A teacher that discovers more valid words can be redundant.

Direct G6 minus uniform-trained @1 was −0.14 ± 0.24 points.
G6 pupil minus G0 pupil was −0.59 ± 0.99 and G6 pupil minus
Early pupil −0.06 ± 0.13. These are descriptive paired standard
errors over 320 starts for one training draw. The direct trajectory
set four qualifying records. The pupils set zero. Both missed the
margin, freeze and frontier tests. All pupils reached the final rung
at all three retry counts. The strict D* gate was saturated and the
@1 sign alone would have rejected this pilot.

**Cost and scope.** Each source answered 5,586 questions. Live took
11,619 scheduler reruns and 2.389M push evaluations, versus 11,660
and 2.384M for uniform teaching. Their measured search plus fitting
took 1.22 and 1.19 s. G6's pupil cost .55 s. Search in the first table
includes native calls and packing, excludes first-failure sampling,
compilation and independent replay, and varies with early exits and
adapter-independent solver costs. The combined run took 63.32 s
excluding compilation and the shared 72.46 s Qwen extraction on
190,080 tokens. The first MLX batch matched the two reference logits.
The FP32 reconstruction of the logit difference deviated by at most
.250. All training used this same reconstruction. The fixed prompts
reduce the LLM to 864 cached decisions. Only 186 summaries
occurred in Live's training comparisons. The linear control suffices.

An Astra review flagged two important limits. The last two trained
controls above teach with the **fitted solvers** from Advance and
Prior. Neither runs the fixed rule itself at handoff. The next
diagnostic should include those fixed teachers and a one-edit teacher.
Also, a distance of zero is grouped with distance one in the prompt,
which calls the bin adjacent. The question is a compressed summary.
The verifier uses the actual cells. For external readers, the stored
cost byte encodes the raw termination step plus one. Zero is absent,
one is a miss, and 2, 3, 4 are successes at steps 1, 2, 3. The
comparison uses cost four for a miss. I separately checked all eight
cached array digests and three extraction source hashes.

Independent schedule replay and order checks found no invalid claims
among 106,927 successful deployment paths including component Air10
wins, with 8,399 distinct job/word pairs. The exact acceptance gap
was zero. Success is physical validity. Missing the budget says
nothing about infeasibility. The comparison is conditional on an
Air10 miss, including its fixed random tape. All panels use the same
8 by 8 construction. The ladder varies loads, pushes and wall count.
Nothing here establishes transfer to a sealed distribution.

The evaluation code and protocol are at f26ff64f. The program started
after the file freeze and before that commit. Development 9351 used
four edits and only win-versus-miss labels. Of 1,792 assignments,
413 were informative. At 20 loads, 58 pushes on 512 other starts
and three attempts each, uniform reached about 55.8%, Advance 58.8%,
an unscaled 16-step adapter 57.2% and the scaled linear rule 60.1%.
Those were informal development checks. The retained 9352–54 data
use the three-edit comparison and fresh keys.
