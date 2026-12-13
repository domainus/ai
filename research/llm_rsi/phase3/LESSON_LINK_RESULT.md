# 19C · The verifier improved, the new solver still lost

[Public design](LESSON_LINKS.md) at 8d250c9 · single pass, key 7503.
**Failed all four screens.** The clearest signal is a better source
of training labels. Its effect depended on the learner and the
number of links it had to compose.

## One path through the experiment

On the **same** 96 fresh practice sets, here is how the Blind
teacher changed. Each checkpoint labeled 3,072 links. Each row then
trained a blank verifier for four Adam steps. Each deployment faced
the same 576 unseen public tasks with 16 starts. The new verifier
retained none of the teacher's weights.

| Teacher | Right labels | Direct pass@1 | Rebuilt pass@1 | Rebuilt pass@4 | Rebuilt pass@16 |
|---|---:|---:|---:|---:|---:|
| G0 | 2,050 | 32.70% | 37.26% | 38.99% | 39.76% |
| G1 | 2,297 | 37.10% | 38.69% | 40.30% | 40.62% |
| G2 | 2,319 | 37.60% | 36.62% | 38.43% | 39.58% |
| G3 | 2,367 | 37.80% | 38.57% | 40.25% | 41.15% |
| G4 | 2,540 | 38.67% | 36.08% | 38.07% | 39.24% |
| G5 | 2,656 | 40.45% | 38.10% | 39.31% | 39.93% |
| G6 | 2,701 | 41.75% | 39.92% | 41.32% | 42.19% |
| Static | 2,498 | 38.99% | 36.66% | 38.22% | 39.24% |
| First | 2,608 | 41.13% | 39.36% | 41.16% | 42.19% |
| Top | 2,680 | 42.25% | 39.16% | 40.66% | 41.67% |
| Unprobed | 2,434 | 39.46% | 38.87% | 40.63% | 41.67% |
| Extra | G0 labels | 40.16% | 47.80% | 49.39% | 50.00% |

G6 improved Direct pass@1 and @4 six times and beat Static by
255 starts. Top used the same feedback with a simple confidence
ranking and won by 46 starts over G6. G6 supplied 93 more correct
labels than First but changed the replacement hit count on just
20 tasks. The new student gained six solved tasks at @16 and lost
six. Its depth at 50% stayed at one vs two for Extra.

## Where the edge went

* **Verification.** Blind G6 taught 371 wrong links. Its average
  matching objective .8555 trailed Top's .8565 despite giving 21
  more right labels. This objective is a fit score, not a probability.
  The exact cover checker saw no false accepted answers. Practice
  solved 36,506/36,864 input cases. The small source for the final
  targets succeeded on 557/576. A failed source contributes zero.
* **Chaining.** Blind G6 Direct averaged .6646 alignment per link.
  Its sixth power is .086. Observed depth-six alignment was .070.
  Across all learned and search controls the largest absolute
  deviation of any observed depth mean from the corresponding
  plug-in power was .0424 rounded up. The power identity concerns
  expectations. The six depth means share prefixes and the fitted
  per-link mean comes from those same chains. No calibration claim.
* **Utility.** Blind G6 Direct got 52.02% at depth one and 32.49%
  at six. Ignoring the map got 45.8% and 35.4%, and 43.60% pooled.
  Knowing the map got 71.29% pooled and passed all six rungs. No
  pass@1 depth threshold had a disconnected crossing.
* **Privileged selection.** Ceiling G6 supplied 2,709 right labels.
  It reached 3,943 Direct hits and 3,679 Rebuilt of 9,216. First
  got 3,800 and 3,759. Rebuilt Extra got 4,680 at depth threshold
  three. All Self endpoints remained at one.

[Weights, scripts and teaching receipts](link-teachers-7503.json) ·
[per-task counts, matching and work](link-scores-7503.json).
275.6 s elapsed including 52.5 s through lock on the M5 Max.
The lock stores Qwen draws and log probabilities. Executing all
four probes costs the same logical matcher calls with Top or
Self. Extra shifts work to deployment as specified. There is no
claim of identical elapsed cost.

Independent GPT-6.3 Astra review checked the conditional composition
argument, target firewall, label counts, hashes, promotion and
teacher paths, and budgets before the final scores existed. It
emphasized that all scripts were fixed in advance and every
replacement used the same optimizer. We independently recomputed
all 45 score rows and checksums after scoring. The reset isolates
changed labels. To isolate changed **learning**, hold the noisy
examples and labels fixed and change only the update procedure.
No sealed access or promotion.
