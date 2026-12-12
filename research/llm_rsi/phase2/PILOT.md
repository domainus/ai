# Public GPU pilot · Phase II Cycle 0

**Exploratory, one policy and one panel.** The policy can solve new
arithmetic tasks. The three judges share mistakes. In the five-update
rehearsal the early schedule lost long-retry coverage. No Phase II
held-out task was generated. None of these results can pass a gate.

## Evidence

Each link contains the configuration with per-module SHA-256 hashes,
a manifest of every archived file and the summary. Raw files are on
Bazzite under `~/Documents/projects/ai/research/llm_rsi/artifacts/phase2/public/`.
The directory names match [pilot0](pilot0). The [CPU recount](pilot0/recount.json)
checks all three initial manifests, public partition membership, labels,
syntax, inverse-CDF choices and token log probabilities. Largest absolute
log-probability difference was $1.78\times10^{-15}$.

| Experiment | Source | Files | Main evidence |
|---|---|---:|---|
| [Generator](pilot0/teacher-2101/summary.json) | `637b08c` | 44 | 1,048,576 worked examples, 473,210 distinct unordered tasks, 4,096 AdamW steps. 18.94% valid per attempt and 76.56% solved in 64 on 192 dev tasks, including arity 3. |
| [Neural panel](pilot0/judges-2201/summary.json) | `c5e5cf7` | 106 | Three independently initialized classifiers, 3,145,728 examples, 786,432 actual generator draws. |
| [Search](pilot0/profile-2301/summary.json) | `4e7f21b` | 42 | 1,280 distinct development tasks, 256 draws each. Arity 4–8, 128 per arity and card class. |
| [Recursive rehearsal](pilot0/rehearsal-2401/summary.json) | `a6b7321` | 223 | 45 full-gradient checkpoints, 160 public development tasks, 64 draws each, common random digits. |

Use each revision in an empty private scratch directory. Stage exactly
the files listed under `runtime.sources` in its config, preserving
`research/llm_rsi/phase2/`. Runtime provenance includes every Python
file there. Use the [recorded environment](CYCLE0.md), single-threaded
CPU libraries and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. In order, with
`P` pointing to an empty output root, run

```sh
python -B -m research.llm_rsi.phase2.pilot "$P/teacher-2101"
python -B -m research.llm_rsi.phase2.teach "$P/judges-2201" "$P/teacher-2101"
python -B -m research.llm_rsi.phase2.profile "$P/profile-2301" "$P"
python -B -m research.llm_rsi.phase2.rehearsal "$P/rehearsal-2401" "$P"
```

All four clean reruns reproduced the original manifests byte for byte
(415 file digests across the four runs). To audit the first
three with [pilot_audit.py](pilot_audit.py), give its module the
directory and the corresponding manifest digest in the recount.
The pilot runs are sequential. Diagnostics and repeated fits are
additional compute.

## The selection signal weakened with more tasks

On the small initial slice, ranking by average neural probability of
correctness raised mean selected confidence from .58562 to .60999 at
widths 16 and 64. Validity fell from .28125 to .25000. On the larger
profile, mean confidence rose from .55669 to .56912 at widths 32
and 64, but validity fell only from .17297 to .17196. These slices
differ in arity and sampling. The larger estimate is weak evidence
for a strict reversal. It uses [all-subset averages](SEARCH.md).

Of 294,183 wrong programs, at cutoff .50 all three judges passed
5.507%. The product of their error rates gives .150%. The mean of
the three pair correlations within the wrong class was .58261 with
the original input order and .58379 with rotated orders. Pooling
mixes inputs of different difficulty. No evidence here that rotation
alone removes shared errors.

The randomized two-vote guard teaches on three passes or one third of
two-pass cases. We **chose .70 after inspecting public thresholds**.
The chance of an admitted wrong winner at width 64 was .42329 at
.50, .11738 at .65 and .07934 at .70 in original order. At .70 with
rotations it was .07739. This risk excludes unaccepted fallbacks.
At .70 the native rule admitted only .03936 of individual proposals,
with precision .65731. Low yield can concentrate repeated mistakes.

## One recursive trajectory

The 56,790,528-parameter generator was optimized in full. All nine
conditions used the same nominal neural GEMM budget. A visit cost
24,576 complete policy forwards. See [accounting](design.py) and
[loop](loop.py). The rehearsal took about 219 seconds after setup
including public evaluation, with peak reserved GPU memory 5.15 GB
and an archive of 5.5 GiB. The early rule accepted 431 out of 3,840
slates across five visits. Only 227 of those winners were valid.

| Final public condition | pass@1 | @4 | @16 | @64 |
|---|---:|---:|---:|---:|
| Initial | .1126 | .2777 | .5419 | .7938 |
| Early, guarded, replay | .1117 | .2567 | .4852 | .7312 |
| Late | .1223 | .2716 | .5114 | .7750 |
| Current only | .1241 | .2742 | .5156 | .7750 |
| Original presentation | .1099 | .2457 | .4871 | .7500 |
| Mean rank | .1131 | .2801 | .5386 | .8125 |
| Frozen proposer | .1237 | .2753 | .5066 | .7562 |
| Public oracle | .1212 | .2877 | .5303 | .7562 |
| Fresh SFT | .0989 | .2493 | .4812 | .7250 |
| Repeated-label SFT | .1032 | .2572 | .5087 | .7938 |

Even the oracle-trained policy increased pass@1 while losing
pass@64 in this sample. The ranking arm had 536 exact targets in
3,840 decisions and the highest estimated pass@64. Neither result
identifies a mechanism from one trajectory. Keep early exploration
as the candidate and all adverse comparisons in the next trial.

Independent GPT-6.3-Astra checks of the public arithmetic and search
laws exposed a finite development-pool bound, checkpoint metadata
and malformed-input issues, and sort and iterator edge cases.
The public harness and estimators now check these cases. Counted
search and gradient checks concern a fixed policy. Transfer to
different problems is an empirical question.

## Review after the four reruns

Gemini 4 Neon (provider's high setting, revision `a6b7321`)
confirmed the search identities and nominal multiply-add counts.
It challenged role overlap, checkpoint rounding, repetition, exposure
timing and the future frozen search. [Archive counts](pilot0/overlap.json)
confirm the training issue. Of 3,840 public rehearsal queries, 2,373
had appeared in generator training, 2,956 in at least one judge,
1,800 in all three, 596 in SFT and 91 in the short anchor banks.
Seven of 160 public development tasks also appeared in the profile.
These were overlapping development exercises. They give no independent
calibration evidence. [Recount script](pilot_overlap.py) needs
`RSI_ROOT` pointing at the Phase II artifact root.

In the rehearsal only temperature timing changed. Rotations were
always active for both timing arms. FP16 boundary storage could erase
small displacements, and filling 1,024 slots from potentially very
few winners amplified errors. The first-admission law counts winners
before replication. The reviewer's numerical example correctly shows
loss of a constant small update. It does not bound every possible
Adam trajectory. The nine training conditions included a frozen
*proposer* with a trained student. The frozen inference-only comparison
requires a larger pool and was reserved for the registered study.

For the trial, assign disjoint public keys by training role, use
FP32 storage, equalize optimizer step counts, restrict each winning
group to one slot and replay a fixed set of earlier public anchors.
Time both temperature and rotations. The admitted count is a measured
response. Keep per-input error data and benchmark actual inference-only
search. These are prospective changes. The original pilot evidence
remains bound to its revisions.
