# Cycle 6 C6-03 independent RTX 5080 audit

**V2 verdict, November 28, 2026 — FAIL — Hold Promotion.** The ordinary inference, concurrency and checkpoint replays passed. Mutating a gate input inside a forward hook still changes the shared result, and standalone validation accepts an impossible fidelity value and a malformed test-access record. [Post-remediation evidence](#post-remediation-live-gpu-re-check-v2)

**Verdict — FAIL. Hold promotion of the shared gate/up implementation.** The exported two-slot API silently used stale or unfinished GPU data in two live probes. Either failure can change every up-projection output. Both affect correctness. The fixed, single-stream transformer benchmark avoids these call patterns. Its selected NLLs, FP4 kernels, speedups and trained-model Pareto frontiers reproduced. The measured experiment can be cited with that scope.

**Release condition.** Make ownership of the mixed tensor local to one MLP invocation. The existing `both(h)` interface provides that operation. If independent gate/up calls remain public, they need safe behavior for mutable inference inputs, interleaved streams and exceptions. Recheck the two failing cases, the 60-to-48 launch reduction and the ordinary trained forward before lifting the hold. Keep the width-2048 accuracy qualification next to its timing numbers.

## Findings

| Severity | Finding | Evidence and effect |
|---|---|---|
| HIGH 1 | An inference tensor's identity cannot detect in-place changes. | Gate, in-place negation, then up returned stale bits in **4,096/4,096** outputs. Maximum absolute error was **2.125**. |
| HIGH 2 | A single stash shared by CUDA streams creates a hidden cross-stream dependency. | Two complete forwards used the same immutable input. Both gates matched. The first up had **4,096/4,096** wrong outputs and the other up matched its reference. |
| MEDIUM 3 | Gate failure leaves the input and mix reachable. | A raised inner gate retained **73,728 bytes** in the small probe. A subsequent up consumed that entry. The module retains at most its last pair, so an unbounded memory leak was not observed. |
| MEDIUM 4 | Checkpoint loading and module census assume the same architecture, wiring and device placement. | Default same-topology load replayed correctly. A different cross matrix passed strict load with 4,096/4,096 gate output elements differing. Cross-layout non-strict load skipped six up buffers. The census accepted an unrelated up port and called FP32 linears BF16. Parameter-only CUDA layers and a missing derived Hadamard buffer also exposed CPU placement. |
| MEDIUM 5 | The wide latency caveat omits the magnitude of the established fidelity loss. | Full Kron and butterfly showed relative logit L2 errors of **0.209078** and **0.253306** against the exact C6-01 path. Shared/unshared fused logits matched. C6-03 labels the preset latency-only and mentions FP32 roundoff, but omits the amplified logit errors. |
| MEDIUM 6 | A successful standalone validation permits impossible records. | Accepted examples included negative shared calls, positive infinite PPL, fractional profiling counts, false fit reductions, inconsistent duration/read history and fictitious parity coverage. A reported GPTQ digest mismatch can pass. The actual artifact passes the stronger checks described below. |
| LOW 7 | The idle gate certifies a median. | Two of five samples at 99% pass. The real run had five 0% samples. Impossible 900% samples and a nonnumeric memory reading can also pass. |
| LOW 8 | The split history and frontier require careful interpretation. | Startup physically inspected test tokens for integrity before the freeze. Recorded model scoring respected the freeze. An adjacent 120m frontier pair is separated by only **1.05 µs**. The JSON gives a general IQR caveat. |

### Shared-input failure reproductions

The probes used a full cross mix at input width 192, two distinct 64-output native NVFP4 adaptive-butterfly layers, and a 64 × 192 BF16 input. Integer views counted differing output elements. These calls exercise `SharedGateUpCrossInput.forward` and `forward_up` in `research/quant_ptq/selective_nvfp4_blackwell.py`. This reproduction uses the reviewed test fixture.

```python
import runpy
import torch
from research.quant_ptq import nvfp4_small_shape_blackwell as fast
from research.quant_ptq import selective_nvfp4_blackwell as selective

fixture = runpy.run_path("tests/test_c6_03_selective_mixed_precision.py")
gate, _, up_layer, cross = fixture["_pair"]("cross_full_butterfly_b16", K=192, N=64)
up = selective.SharedUpPort(gate)
reference = fast.FastCrossInput(up_layer, cross)
with torch.inference_mode():
    x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
    gate(x)
    x.neg_()
    stale = up(x)
    fresh = reference(x)
    print(selective._version(x), (stale.view(torch.int16) != fresh.view(torch.int16)).sum().item())
```

In the seeded audit, the version was `None` and all 4,096 outputs differed. The existing in-place test mutates an ordinary versioned tensor. The inference tests use immutable inputs. In the measured transformer the same normalized activation goes directly into both projections, so this failure does not explain the benchmark's NLL gains.

For the stream test I warmed both streams and synchronized the immutable input before either forward. Stream A launched its gate. Stream B queued a delay with `torch.cuda._sleep(500000000)` and launched its gate, overwriting the stash. A then ran its own up call, and B ran its own up call. I synchronized A before submitting B's up and checked B's gate completion event. An ordinary pair of independent forwards has no application-level dependency between these streams. Reusing the last stashed mix introduced one.

```text
gate stream complete before up False
slow gate complete after fast up False
two complete streams 4096 0 / 4096 gate mismatch 0
```

Two Python threads interleaved **distinct** inputs on one stream with zero mismatches in both outputs. Up before gate, gate twice, and a consumed stash also fell back correctly for distinct or immutable inputs. Repeating the two-stream test with one local mix per call through the existing `both(x)` returned zero differences across both gates and both up results. A second independent process reproduced the original 4,096/0 mismatch.

For the exception test I installed a raising forward pre-hook on the inner gate, caught its error and inspected the outer module. It retained the BF16 input (24,576 bytes) and FP32 mix (49,152 bytes). Negating the same inference tensor and calling up then returned 4,096 wrong elements. A failed gate should leave no valid pair to consume.

### State, conversions and precision

- A complete parent registers both inner layers under its gate. The up port has zero state keys. In a transformer the persistent prefixes are `blocks.i.gate.layer.*` and `blocks.i.gate.up.*`. An unshared checkpoint uses `blocks.i.up.layer.*` for the latter buffers. Strict cross-layout loading raised. Non-strict loading returned six missing keys and six unexpected keys. Acting on a standalone port with `.cpu()` left its owner's buffers on CUDA.
- On the same layout, default `load_state_dict` rebuilt the derived matrices and packed butterfly data. A graph captured through **both slots before loading different weights** matched the new eager reference on every gate and up element. CPU destination/CUDA source and CUDA destination/CPU source both worked. The Hadamard and secondary mix buffers remained FP32 through `.bfloat16()`. The missing secondary mix was also rebuilt on the correct device when the Hadamard buffer was present.
- `assign=True` replaces storage. Eager outputs matched the loaded source, but the old graph differed in 4,091 gate and 4,094 up outputs out of 4,096 each. I kept the previous buffers alive for this check. Recapture after storage replacement or device moves. Likewise, the cross configuration is external to the state dict. Strict loading into an equal-width target with the negative of the original orthogonal secondary matrix reported `<All keys matched successfully>` and changed 4,096/4,096 gate outputs.
- The initial device follows the first inner buffer. CUDA `nn.Linear` layers with parameters only produced CPU `h` and `mix` until the owner was moved to CUDA. When I deliberately removed the CUDA `h` buffer before a load, `_refresh_matrices` rebuilt it on CPU alongside a CUDA secondary mix and CUDA weights. I inspected placement before launching that invalid combination. Normal NVFP4 layers have buffers. Their ordinary conversions passed.
- With FP32 inner linears, exact mode matched `rotated_qat.CrossInput` in both contexts. Outputs were FP32 without autocast and BF16 with CUDA BF16 autocast. Fused mode matched its unshared `FastCrossInput` reference in both contexts. Against the FP32 reference wrapper, it differed at 2,398/4,096 outputs without autocast and zero after BF16 autocast for this input. With native NVFP4 inner layers both paths matched the reference on this small probe. This rounding behavior depends on the shape and downstream quantization.
- The benchmark claims compilation for BF16. The native shared pair ran eagerly and under CUDA graph capture. An exploratory `torch.compile(pair, fullgraph=True)` probe raised Dynamo `Unsupported: Observed exception` on this stack. Default compilation with graph breaks permitted produced zero gate and up mismatches on that probe. Full-graph shared NVFP4 compilation is unqualified.

### Width-2048 fidelity

I used the producer's random seed, RTN layer buffers, 4 × 512 tokens and the same weights across three implementations. For each family, I compared fused shared, fused unshared and exact shared logits with an unshared FP32 `rotated_qat.CrossInput` reference. Each comparison covers 103,022,592 logits.

| Family | Fused shared vs fused unshared | Fused shared vs reference, unequal values | Relative L2 | Exact shared vs reference |
|---|---:|---:|---:|---:|
| Full Kron | Bit-identical | 102,127,503 | 0.2090779240 | Bit-identical |
| Full butterfly | Bit-identical | 102,294,865 | 0.2533058938 | Bit-identical |

The fused kernel changes the FP32 reduction order. FP4 rounding can turn a small activation change into a different code, which later blocks amplify. These values reproduce the pinned C6-02 qualification for the same shape and weights. They are not measurements of trained quality. C6-03 correctly omits this preset from the Pareto table. Its standalone caveat should state the observed fidelity loss of these two full-width timing paths.

## Artifact identity and split discipline

I fetched origin on November 28, 2026. The reviewed head was `a11e0f5b99b8113959808a78f676bc1cf62a5a1f`, its producer parent was `bbbcc0ad287ec85ac522ee24abe0a6b5a5848ccf`, and the producer parent matched `origin/main` at `928471f909ea883170b5eb67109931cd22f2ec5a`. The run records `cycle6_c6_03.v1`, that producer SHA, `git_dirty=false` and configuration hash `e31d91294aff742b`.

```text
$ git diff --name-status bbbcc0a a11e0f5
A  results/cycle6_c6_03_selective_mixed_precision.json
M  tests/test_c6_03_selective_mixed_precision.py

$ sha256sum results/cycle6_c6_03_selective_mixed_precision.json
32d260157a6dc4b9e3ea58116f65b983af1a3a265dc751919ce6e284109b7caa
```

The test diff pins the artifact and producer and changes the canonical idle-sample mutation. The driver and its `SUMMARY_MODULES` are byte-identical across these two commits. The original C5/C6 kernel files match the base commit. Their SHA-256 digests are `2b3a2af2615061d952216fa1691fdbd2f659961a5706f555c76bf35593053192` (inference) and `3f20efed0d4b1199780b655d64d6a63d3166d63c7e8bae01707fdaff2a806f0e` (small shape).

**Physical access occurred before the freeze.** The canonical driver calls `Shards(verify=True)`. Its manifest check hashes every split, scans token ranges, checks the leading EOT token and counts document boundaries. The driver then maps all three shards read-only before entering `splits.forbid("test")`. The result caveat mentions hashing and the model-access lock. It omits the content validation scans. Earlier C6-01 test scores are also available through the pinned reference file. I found no data flow from held-out tokens or those scores into C6-03 layer selection.

**Model selection used validation NLLs.** I inspected all four retained files in the producer worktree read-only. The stdout sequence was six Part A units, both frozen schedules, six Part B validation units, the unlock message and then test results. The timestamped profiler stderr contained 319 start/stop pairs and no traceback. Part A froze the schedules after 744 validation scorings. The test gate opened after 954. There were 234 subsequent test scorings. Ledger reads changed from `train/val/test = 1/13/0` to `1/13/13`. The log has exactly one opening, at `2026-11-28T12:54:13-0700`, between run start `11:12:06` and end `13:37:27`. The schedule digest in that entry is `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216`. There is no separately timestamped schedule-freeze event. The ordering comes from control flow, durations, counters and stdout. I independently rebuilt every trained schedule and the relative-depth wide top-k schedules. The recalculated freeze digest matched the retained entry.

All six retained checkpoint files and the retained access-log record passed the external verifier. The canonical ledger has zero prior recorded C6-03 openings. The shakedown generates synthetic shards in its own work directory and forbids the real shard hashes. The evidence supports a clean logged rehearsal history. It cannot exclude an unlogged rehearsal, another process, or access in an earlier study. The producer's retained pytest output reports 1,097 passed and four warnings in 601.32 s for its broader run.

## Independent reconstruction of the experiment

I used raw per-unit NLLs, raw GPU event arrays and raw wall samples. The calculation used NumPy quantiles, SciPy midrank Spearman and Student t probabilities, exhaustive sign enumeration and pairwise Pareto dominance. It did not call the driver's ranking, contrasts, timing summary or Pareto functions. I joined C6-01 directly on part, arm, seed, family and mode. All **24 reference NLLs** were identical, including the actual C6-01-protocol rescoring. All **18 effective GPTQ weight digests** matched. The SHA-256 of the C6-01 file was `c490a415568244bd1e2489d0004adc025d856e92452cb976c05efc2dcdf66bf9`.

### Part A

For each of the 60 linears per seed I subtracted the single-restore NLL from the all-W4A4 NLL and the BF16 NLL from the single-isolation NLL. Both complete pooled rankings used for placement matched the JSON, including tie ordering. I computed Gini as the mean pairwise absolute difference divided by twice the mean of the clipped nonnegative gains. Additivity uses the signed sum divided by the mean all-W4A4 penalty.

| Model and direction | Gini | Top-12 share | Additivity | Seed-pair Spearman (1–2, 1–3, 2–3) |
|---|---:|---:|---:|---|
| 50m restore | 0.556974 | 0.616069 | 0.879716 | 0.580550, 0.614337, 0.572715 |
| 50m isolate | 0.493717 | 0.580425 | 0.918653 | 0.827897, 0.650847, 0.740984 |
| 120m restore | 0.390866 | 0.489128 | 1.002733 | 0.590609, 0.450903, 0.302640 |
| 120m isolate | 0.378440 | 0.478892 | 0.943609 | 0.842178, 0.832731, 0.685357 |

Restore versus isolate Spearman was 0.495693 at 50m and 0.856071 at 120m. Across presets it was 0.435176 for restore and 0.683523 for isolate. Both restore rankings start with the first block's QKV and output projections. At 120m the 2–3 restore rank correlation of 0.303 limits claims about the precise order of individual layers.

### Part B

I recomputed all 43 contrasts per preset and split (172 total). Each used the three within-checkpoint NLL differences, sample SD, SE, t with two degrees of freedom, two-sided p and a 95% t interval. I enumerated all eight sign vectors and applied a separate monotone step-down Holm adjustment within each group of 43. All stored contrasts matched. Counts with Holm-adjusted t p below 0.05 were 28/43 validation and 26/43 test at 50m, and 34/43 validation and 31/43 test at 120m. The smallest exact two-sided sign-flip p was 0.25. None passed Holm at 0.05.

For example, the 50m dynamic top-two test contrast against uniform was −0.003466817091 nats, 95% interval [−0.003620826200, −0.003312807982], t = −96.854726, raw p = 0.000106583243, Holm p = 0.004050163233 and exact sign-flip p = 0.25. Three training seeds share tokens and calibration windows. The val-based ranking also uses these same checkpoints. The intervals describe the paired training runs under the parametric assumption and do not measure corpus or schedule-selection uncertainty.

Using a single Hadamard ranking across methods is a fair test of a common schedule. It does not establish each rotation's optimal ranking. On held-out data, the top-12 schedule recovers 54.67–56.33% of the uniform penalty across the four methods at 50m and 47.54–50.62% at 120m. The all-down control has the same budget of 12. The first/last control retains 10. The bottom-six control matches the top-six budget. The frozen result discloses the ranking transfer, the common calibration and the different budgets in the contrasts.

### Part C and Pareto frontiers

Each archived preset has 36 methods × 72 rounds × 10 GPU events. All **77,760 events** across the three presets reproduced the per-round means, medians, IQRs, minima, maxima and means. All **15,552 wall samples** reproduced their summaries. Each 36-round Williams square uses each method once in every position and every ordered pair of distinct methods once as adjacent treatments. The recorded anomaly rule flags zero cells. Maximum relative GPU IQR is 0.0089053. IQR here describes variability of round means within this one session. Timing one trained seed at each size does not establish the caveat’s broader claim that latency is independent of weight values.

For both trained models, the comparison uses the same seed-1 BF16-cast checkpoint, BF16 embedding/norms/head, inference mode, no autocast and the same train windows. Batch × sequence length is 16 × 512 for 50m and 8 × 512 for 120m. The wide random preset uses 4 × 512. `torch.compile(base)` uses default Inductor. The compiled callable runs eagerly after warm-up, while the other methods replay CUDA graphs. Clone modules share the original weights with separate module slots. The timing clock excludes compilation and surrounds each warmed call. Each score uses the forward of its own deployment and FP32 cross entropy. Compiled BF16 has its own held-out score. C6-01 used FP32 master weights and BF16 autocast. I measured a maximum BF16 NLL difference of 0.0000943732274 between evaluation protocols across the archived checkpoints and splits.

Here are the strict frontiers from the raw median GPU time and three-seed mean test NLL. Static and dynamic below are `had_b16_gptq_static` and `had_b16_gptq`. Kron and butterfly below use shared full-width mixes.

| Model | Methods on the strict frontier, fastest first |
|---|---|
| 50m | Static uniform, static top-2, static top-4, static top-6, static first/last, static top-12, dynamic top-12, compiled BF16 |
| 120m | Static uniform, static top-2, static top-4, dynamic top-4, static top-6, static first/last, static top-12, Kron first/last, Kron top-12, butterfly top-12, compiled BF16 |
| w2048_6l | Latency only. There is no trained checkpoint or NLL axis. Its fastest median was static uniform at 7.962082 ms. |

On the C6-02 method subset, the frontiers were static uniform and compiled BF16 at 50m, and static uniform, dynamic uniform, unshared Kron, unshared butterfly and compiled BF16 at 120m. All 18 wide methods at 120m beat compiled BF16 on archived median time. At 50m none did. This includes methods that other schedules dominate.

At 120m, dynamic top-4 and static top-6 differ by **0.001051 ms** (8.59250 vs 8.59355 ms). Their IQRs are 0.04191 and 0.03258 ms. The source explicitly qualifies sub-IQR orders, though its printed frontier lists both. At 50m, dynamic top-12 buys just **0.0000001994 nats** versus static top-12, while costing 0.22316 ms. A strict numerical frontier is appropriate as a description of these measurements. These two points provide little evidence for distinct operating choices.

## Adversarial validation

I mutated fresh in-memory copies of the pinned payload and called `validate_results(copy, canonical=True)` for each case. For mutations marked “rebuild” I first recomputed `analysis`, `pareto`, `summary` and `caveats` in that order. This distinguishes a contradictory raw claim from a stale duplicate of a field. Every mutation changes the on-disk SHA if serialized. None of these mutations occurred in the reviewed file.

| Mutation | Validator result | What the result establishes |
|---|---|---|
| Set one or two of five utilization samples to 99 | Accept | `idle` uses the median. Two busy samples preserve median zero. |
| Set three samples to 99, retain claimed median zero | Reject, `meta.idle_gpu_check is inconsistent` | The commit-2 override tests that the median is recomputed. A consistent median of 99 would fail the canonical idle gate. |
| Set two samples to 900% or put a string in `memory_used_mib` | Accept | Telemetry lacks physical bounds and a memory type check. The real five samples were all 0%, 2,185 MiB. |
| Set `test_shared_up_calls=-1` on an unshared grid row (rebuild), or set a complete Part C model's `shared_up_calls=1` | Accept | Divisibility and positivity flags do not enforce the number of calls. |
| Change one seed-2 effective GPTQ digest to 64 zeroes, set `matches_c6_01=false` (rebuild) | Accept | The validator permits an honestly reported mismatch. A successful return alone does not certify all 18 matches. |
| Set one grid test PPL to positive infinity | Accept | The relative-tolerance comparison evaluates infinity ≤ infinity. Python's JSON reader also accepts the standard JSON numeric literal `1e400` as infinity. Finite `1e300` was rejected. |
| Set one butterfly fit's `relative_error_reduction=-1000` | Accept | Fitted and starting errors have a partial check, but the reported reduction does not have to follow from them. |
| Change `meta.total_seconds` to 0.001 or move the final train read count from 1 to 0 (rebuild for the ledger) | Accept | The time budget and monotonic train-access history are weakly checked. |
| Remove the parity reference text, or replace eager/inference case counts 96/96 with 1/191 | Accept | Total case count and positive categories are checked. The stated reference and exact job matrix can be lost. |
| Set the compiled Part C `other` count to 0.125 kernels per replay | Accept | This value cannot arise from three profiled replays. Auxiliary categories escape the integer-total check. |
| Set the first uniform row's FP4 GEMMs to 59 | Reject, `FP4 GEMM launches differ from the W4A4 layer count` | The core per-cell hardware check caught this mutation. |

For a canonical acceptance gate, require finite PPL, enforce the exact shared-call totals, check all 18 digest matches, and validate physical telemetry ranges. Keep the independent file SHA pin. The real rows pass a stronger counter check. For each of the 408 split/cell/seed records, the shared count equals the number of eligible MLP pairs times `ceil(windows / micro_batch)`, plus two probe forwards per pair on validation. The Part B totals were 10,992 FP4 GEMMs, 1,248 BF16 block linears, 771,288 shared up calls, 267 planned C5-03 delegated layer forwards and zero unintended fallbacks. Part C also matches four eager/capture-time calls per eligible pair, giving 672, 712 and 320 shared calls for the three presets. Graph replay does not re-enter the Python counters. Every one of the 1,080 archived matrix decodes was exact. The canonical writer rejects nonfinite JSON on output. The infinite PPL example concerns the standalone validator.

A minimal probe for the idle and PPL cases runs from the reviewed checkout.

```python
import copy
import json
from research.quant_ptq import bench_c6_03_selective_mixed_precision as bench

original = json.loads(bench.CANONICAL_OUTPUT.read_text())
for count in (2, 3):
    result = copy.deepcopy(original)
    for sample in result["meta"]["idle_gpu_check"]["samples"][:count]:
        sample["utilization_pct"] = 99.0
    try:
        bench.validate_results(result, canonical=True)
        print(count, "accepted")
    except ValueError as error:
        print(count, error)

result = copy.deepcopy(original)
result["units"][0]["grid"][0]["test_ppl"] = float("inf")
print(bench.validate_results(result, canonical=True) is result)
```

```text
2 accepted
3 meta.idle_gpu_check is inconsistent
True
```

## Independent RTX 5080 replay

I used the supplied Python 3.13 venv, PyTorch 2.14.1+cu130, CUDA runtime 13.0, Triton 3.8.0 and NVIDIA driver 615.78.08. The RTX 5080 reported compute capability 12.0. The desktop remained active. The suite, model replays and module probes ran serially. Inputs came through the producer worktree's read-only artifact paths. Imports came from the isolated audit checkout. Pytest scratch, Inductor and Triton caches were private to this audit.

```text
PYTHONPATH=. /home/ryan/Documents/projects/ai/.venv/bin/pytest tests/test_c6_03_selective_mixed_precision.py tests/test_c6_02_nvfp4_small_shape_fusion.py tests/test_c6_01_wide_rotated_qat.py -q
721 passed, 83 warnings in 767.16s (0:12:47)
```

I supplied private `--basetemp` and cache directories. The warnings comprised 81 Triton AST deprecations, one prototype sync-debug warning and one expected empty-graph warning. The three pinned suites passed.

For each trained seed-1 checkpoint, I verified the file and model tensor digests on load, regenerated the 128 training calibration windows, rebuilt all three GPTQ families and the static scales, and ran the integer-view weight decode checks. The result was **360/360 exact matrices** and **6/6 matching effective-weight digests**. A single probe used two 512-token training windows. The table shows the identical eager CUPTI counts for both trained models. Ordinary GEMMs include 13 outside the block-linear slots. BF16 block-linears in the table count only retained projections.

| Placement | FP4 GEMMs | BF16 block-linears | Ordinary GEMMs total | Quant | Amax | Cross-mix |
|---|---:|---:|---:|---:|---:|---:|
| All BF16 | 0 | 60 | 73 | 0 | 0 | 0 |
| Isolate first QKV in W4A4 | 1 | 59 | 72 | 1 | 1 | 0 |
| Restore only first QKV to BF16 | 59 | 1 | 14 | 59 | 59 | 0 |
| Dynamic block-16 uniform | 60 | 0 | 13 | 60 | 60 | 0 |
| Static block-16 top-12 | 48 | 12 | 25 | 48 | 0 | 0 |
| Uniform wide, either family, unshared | 60 | 0 | 13 | 60 | 60 | 60 |
| Uniform wide, either family, shared | 60 | 0 | 13 | 60 | 60 | 48 |

No measured eager cell used an emulation or unexpected module, an unshared-up fallback, or a cuBLASLt workspace fallback. The extra scale products on the 120m butterfly path agree with C6-02's specified delegation. The dynamic routes still launched FP4 GEMMs. Shared and unshared uniform logits matched bitwise for **412,090,368 values per family at 50m** and **206,045,184 at 120m**. The compiled-to-eager BF16 relative L2 errors on the timed inputs were 0.002831341937 and 0.003361226259, identical to the archive. Both recompiled seed-1 test NLLs matched exactly. Fresh CUPTI profiles also distinguish the compiled baseline (61 other kernels and 73 GEMMs at both trained sizes) from the eager BF16 graph (290 other kernels, 12 scale products and 73 GEMMs). These checks support the baseline comparison and exclude a mistaken reuse of a W4A4 graph.

### Full-split NLL replay

Seed 1, live values. “Isolate” quantizes only the first QKV projection. “Restore” keeps only that projection in BF16. Uniform wide pairs had identical NLLs. The compiled comparator also ran on the full test split.

| 50m cell | Schedule | Validation NLL | Test NLL | Largest absolute difference from JSON |
|---|---|---:|---:|---:|
| bf16_graph | bf16 | 5.358245604727274 | — | 0 |
| had_b16_gptq | isolate | 5.3602072635270135 | — | 0 |
| had_b16_gptq | restore | 5.368154862347771 | — | 0 |
| had_b16_gptq | uniform | 5.3701686927424666 | 5.405923144120286 | 0 |
| had_b16_gptq_static | top_12_val | 5.363436894526567 | 5.399014972505116 | 0 |
| kron_hadamard_full_gptq | uniform | 5.3696591008959516 | 5.405141740106523 | 0 |
| shared_kron_hadamard_full_gptq | uniform | 5.3696591008959516 | 5.405141740106523 | 0 |
| cross_full_butterfly_b16_gptq | uniform | 5.368616612427069 | 5.404217213651673 | 0 |
| shared_cross_full_butterfly_b16_gptq | uniform | 5.368616612427069 | 5.404217213651673 | 0 |
| bf16_compiled | BF16 | — | 5.393650400656892 | 0 |

| 120m cell | Schedule | Validation NLL | Test NLL | Largest absolute difference from JSON |
|---|---|---:|---:|---:|
| bf16_graph | bf16 | 4.615535950233869 | — | 0 |
| had_b16_gptq | isolate | 4.617337526384826 | — | 0 |
| had_b16_gptq | restore | 4.629348618782999 | — | 0 |
| had_b16_gptq | uniform | 4.6314581556393355 | 4.649679501363087 | 0 |
| had_b16_gptq_static | top_12_val | 4.623879124868251 | 4.6420231795713836 | 0 |
| kron_hadamard_full_gptq | uniform | 4.630561543242705 | 4.648961876577679 | 0 |
| shared_kron_hadamard_full_gptq | uniform | 4.630561543242705 | 4.648961876577679 | 0 |
| cross_full_butterfly_b16_gptq | uniform | 4.629404296289624 | 4.647845692104763 | 0 |
| shared_cross_full_butterfly_b16_gptq | uniform | 4.629404296289624 | 4.647845692104763 | 0 |
| bf16_compiled | BF16 | — | 4.633478261358727 | 0 |

### Independent timing replay

Medians in ms. Each cell shows **GPU / wall**. I warmed the compiled callable three times and captured the other seven methods. I timed two Williams squares of eight methods (16 rounds, five flushed GPU events and two synchronized wall samples per method per round). This shorter replay covers 24 of 108 archived timing cells.

| Method | 50m | 120m | w2048_6l |
|---|---:|---:|---:|
| bf16_compiled | 11.696106 / 11.871040 | 10.755853 / 10.914941 | 16.611338 / 16.802542 |
| bf16_graph | 14.495962 / 14.606102 | 12.803594 / 12.979086 | 17.550483 / 17.650233 |
| had_b16_gptq_static@uniform | 10.380813 / 10.525621 | 8.069002 / 8.215403 | 7.895766 / 7.975755 |
| had_b16_gptq_static@top_12_val | 11.230051 / 11.374252 | 9.072505 / 9.223185 | 11.664240 / 11.728417 |
| kron_hadamard_full_gptq@uniform | 12.473165 / 12.679070 | 9.426179 / 9.610028 | 9.549821 / 9.678553 |
| shared_kron_hadamard_full_gptq@uniform | 12.082406 / 12.275298 | 9.306701 / 9.490946 | 9.452749 / 9.517517 |
| cross_full_butterfly_b16_gptq@uniform | 13.271248 / 13.469085 | 10.059450 / 10.265947 | 10.017395 / 10.157956 |
| shared_cross_full_butterfly_b16_gptq@uniform | 12.868045 / 13.102163 | 9.961827 / 10.182841 | 9.841360 / 9.974029 |

GPU / wall speedups below divide unshared time by shared time.

| Family | 50m | 120m | w2048_6l |
|---|---:|---:|---:|
| kron_hadamard_full_gptq | 1.0323× / 1.0329× | 1.0128× / 1.0125× | 1.0103× / 1.0169× |
| cross_full_butterfly_b16_gptq | 1.0313× / 1.0280× | 1.0098× / 1.0082× | 1.0179× / 1.0184× |

All 24 live CUPTI kernel-category maps matched the corresponding archive maps exactly. All 18 captured W4A4 variants matched their own eager logits bitwise. On the six-block random model, sharing reduced the uniform wide cross-mix count from 30 to 24.

## Reproducing a checkpoint replay

Use the project venv with this checkout first on `PYTHONPATH`. The following reproduces one of the full-split checks. Set `C603_ARTIFACTS` to the directory containing `real_text` and both checkpoint directories. It uses read-only inputs and writes no canonical evidence. The reviewed JSON already contains the frozen schedules.

```python
import json
import os
from pathlib import Path

import torch
from research.quant_ptq import bench_c6_03_selective_mixed_precision as b

result = json.loads(b.CANONICAL_OUTPUT.read_text())
artifacts = Path(os.environ["C603_ARTIFACTS"])
preset = "120m"
unit = next(u for u in result["units"] if u["preset"] == preset and u["seed"] == 1)
protocol = result["protocol"]
spec = protocol["presets"][preset]
config = b.PRESETS[preset]
device = torch.device("cuda")
b.c503.set_numerics()
b.rq.prime_cupti(device)
shards = b.c502.Shards(artifacts / "real_text", verify=True, expected=b.q.EXPECTED_SHA256)
splits = b.c4.SplitLedger(shards.open("train", "val", "test"))
study = b.Study(protocol, splits, device, print)
training = unit["training"]
path = artifacts / Path(spec["checkpoint_dir"]).name / training["checkpoint_file"]
master = b.c503.load_checkpoint(config, device, path, training)
cal = study.calibrate_for(config)["array"]
candidates, scales = b.build_candidates(master, config, cal, protocol, device)
dep = b.Deployed(master.bfloat16().eval(), candidates, scales, device)
method = "had_b16_gptq_static"
schedule = result["schedules"][preset]["top_12_val"]
previous = b.e2e._swap(dep.base, dep.modules(method, schedule))
try:
    print(dep.hardware(config, method, schedule, study.probe(config)))
    study.ledger.freeze()
    print(study.ledger.score(dep.base, "test", config)["nll"])
finally:
    b.e2e._swap(dep.base, previous)
```

For the sensitivity cells, retain only `blocks.0.qkv` or retain every block linear except that projection, then score validation. For the wide pairs, install the same candidate family with and without the shared port, use the same input, and compare contiguous integer views of the logits. For the random preset use `random_deployment(cuda, PRESETS["w2048_6l"], 4, 1)`. Rebuild exact and C6-01 wrappers on the same layer buffers and cross matrices before comparing. To repeat the smaller timing session, preserve the method order in the replay table, use `capture_shared` on each eager variant, and pass those graph replays plus the warmed compiled callable to `williams_timing(squares=2, iters=5, wall_iters=2, flush=flush)`, with a 4×L2 byte buffer. CUPTI counts use three separate replays per method.

## Post-Remediation Live-GPU Re-Check (v2)

**November 28, 2026, bazzite, RTX 5080 (sm_120) — FAIL — Hold Promotion.** The two v1 failures in ordinary inference and concurrent execution are resolved. A mutating hook still violates the requested shared/unshared parity. Two MEDIUM validation findings and two LOW findings also remain. The pinned artifact passed identity and provenance checks. The representative trained NLLs and the disclosed wide errors reproduced.

I ran the C6-03 selective mixed-precision, C6-02 small-shape fusion, and C6-01 wide rotated QAT test files together with the project venv on the live RTX 5080, PyTorch 2.14.1+cu130, and driver 615.78.08. Pytest reported **849 passed, 0 failed, 0 skipped, 78 warnings in 803.62 s**. Tests, Triton, and Inductor used private scratch. The module probes and trained replays ran after pytest. Checkpoints and shards were read-only inputs. All perturbations described below affected temporary objects in the reviewer process.

### Live module findings

| Original finding | Live result |
|---|---|
| HIGH 1, mutable inference input | A stride-two slice and in-place negation **between complete calls** matched the unshared reference for the fused pair, exact pair, and fused block. Two kinds of mutating gate hook still break equivalence **within a call**, as detailed below. |
| HIGH 2, streams | All 15 delayed two-stream trials passed. Each of the three configurations ran eagerly and as two independently captured graphs, with the same input values or distinct values. Eager same-input trials passed the identical tensor object to both streams. Graph tests used private pools and covered both independent static input storage and two captures bound to the very same input tensor. The slow stream was still running after the fast stream finished in every trial. Zero of 204,800 output elements differed across 50 tensors. |
| MEDIUM 3, exception cleanup | Raising from the inner gate pre-hook left zero live input bytes and zero live mixed-tensor bytes in all three configurations. Weak references to the transient tensors expired after the exception frame unwound. A subsequent call after in-place negation had zero differing elements. |
| MEDIUM 4, loading and deployment | Strict and non-strict loads both raised `ValueError` for an incompatible signature. A graph captured before a same-layout load matched the new source weights at 0/4,096 gate and 0/4,096 up differences. Against the old weights, 4,089 gate and 4,094 up outputs changed. Parameter-only CUDA linears rebuilt a deleted `h` on CUDA in FP32. Mixed CPU/CUDA layers raised. Swapping and restoring a two-block model recovered both original block objects, all ten original linears, and the original logits bit for bit. The census counted ten native FP4 layers and two shared pairs when installed, and ten BF16 linears after restoration. A separate damaged-buffer case below still passes the census. |
| MEDIUM 4, compilation | Native full-graph compilation raised `torch._dynamo.exc.Unsupported` on this stack. Default compilation produced 0/4,096 mismatches for each output. The suite also compiled the exact pair around ordinary linears with `fullgraph=True` and compared two inputs bitwise. The documented compilation scope matches these results. |

**MEDIUM — Mutating a gate input changes which values reach the up projection.** I used one full-width, 192-input mix, native butterfly gate and up linears with 64 outputs, and 64 rows. The pair probe used an inference tensor sliced from a 64 × 384 allocation. The block probe used a 64-token, 64-wide residual, also sliced at stride two. Each reference ran the equivalent hook and started from identical input values.

| Gate post-hook | Fused pair gate / up, wrong of 4,096 each | Exact pair gate / up | Fused block, wrong of 4,096 |
|---|---:|---:|---:|
| Observe without changing a tensor | 0 / 0 | 0 / 0 | 0 |
| Negate the gate output | 0 / 0 | 0 / 0 | 0 |
| Negate the original pair input or normalized block activation | 0 / 4,096 | 0 / 4,096 | 1,485 |
| Negate the inner gate’s mixed input | 0 / 4,096 | 0 / 4,096 | 1,485 |

The last case takes one native PyTorch hook. Install it on the inner gate in each implementation, call each model once, and remove it before the next comparison.

```python
def negate_gate_input(module, inputs, output):
    inputs[0].neg_()

handle = inner_gate.register_forward_hook(negate_gate_input)
```

The shared up projection reads the tensor the hook just modified. The unshared up projection computes a fresh mix. Conversely, changing the original activation changes the unshared up’s fresh mix while the shared up still sees its earlier snapshot. All six divergent cases matched again after removing the hook. This is within-call aliasing. The stale cross-call state observed in v1 is gone. The ordinary benchmark installs no mutating gate hook. [Shared pair forward](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/quant_ptq/selective_nvfp4_blackwell.py#L190)

**LOW — The census accepts a full mix with its required secondary matrix missing.** In a correctly wired one-block, width-192 model, setting only `block.gate_up.mix = None` left the census at five NVFP4 linears, four mixing modules, one shared pair, and zero unknown modules. The fused gate and up changed at 24,539 and 24,548 of 24,576 outputs. The signature still describes the intended cross transform, while the kernel now omits its second stage. This required deliberate damage to a derived buffer. Ordinary construction, healthy checkpoint loading, and the archived census all passed. [Census validity check](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/quant_ptq/selective_nvfp4_blackwell.py#L303)

### Fidelity of the timed paths

I constructed an unshared FP32 `rotated_qat.CrossInput` reference and an exact shared model around the same quantized layers. I compared BF16 logit bit patterns and accumulated the wide relative L2 numerator and denominator in FP64. The inputs were the archived seed-1 training windows at the two trained sizes and the seeded 4 × 512 random tokens at width 2048.

| Model | Logits per comparison | Fused Kron unequal | Fused butterfly unequal | Relative L2, Kron / butterfly | Exact shared unequal, each family |
|---|---:|---:|---:|---:|---:|
| 50m | 412,090,368 | 0 | 0 | 0 / 0 | 0 |
| 120m | 206,045,184 | 0 | 0 | 0 / 0 | 0 |
| w2048_6l | 103,022,592 | 102,127,503 | 102,294,865 | 0.2090779240 / 0.2533058938 | 0 |

The maximum absolute differences at width 2048 were 1.4140625 for Kron and 1.3951416015625 for butterfly. The receipt states both counts and relative L2 values alongside the latency-only qualification. MEDIUM 5 is closed.

### Provenance and validation

The fetched result commit `a7419f51b98c1194077b4612f256d133e5957af7` has producer parent `8be081efe658a4c3789a04ff437447e21d19c603`. The result commit adds the JSON and changes exactly two test assignments, `CANONICAL_SHA256` and `CANONICAL_PRODUCER`. The JSON hashes to `8c315212bd1daf2a9a23ac1c0dd39c234539610883974d1559ce4fe9c9cfa4a5`. It records `cycle6_c6_03.v2`, the producer SHA, and `git_dirty=false`. All seven input hashes matched. The model definition in `harness_tier2_lm.py` appears in both the pins and `SUMMARY_MODULES`. The diff from fetched `origin/main` was empty for those seven paths, `state/`, and `README.md`.

The superseded receipt matches the v1 git blob at `a11e0f5` and names producer `bbbcc0a`. I verified all six checkpoint file hashes and compared the two retained access-log lines with the JSON. V1 opened the test split for scoring at 12:54:13 MST and v2 at 16:56:19 MST on November 28. Both used schedule digest `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216`. The caveat distinguishes the startup hash, EOT, range, and document-boundary scans from locked model access. The ledger records the schedule freeze after 744 validation scorings, test unlock after 954, and 234 test scorings. This post-publication audit also read the test shard to score the already frozen schedules. The two timestamps above describe the production log. Both production runs selected identical schedules. All 426 archived comparisons of BF16 and grid validation/test NLLs and compiled BF16 test NLLs had zero difference across the six trained checkpoints.

I applied 36 fresh mutations to independent copies of the canonical JSON and called `validate_results(..., canonical=True)`. It rejected 33. These covered positive infinity, negative infinity and NaN in PPL, NLL, score durations and raw GPU latencies, Boolean seeds and census counts, negative or inconsistent shared counts, cross-mix totals, fractional CUPTI counts, a self-reported GPTQ mismatch, a false fit reduction, elapsed time below the sum of the parts, decreasing split reads, removed or changed openings, a forged receipt, fictitious parity coverage, missing frontier annotations, missing or inconsistent wide fidelity fields, and the model-source pin.

**Three mutations passed standalone validation.**

| Severity | Accepted mutation | Independent check |
|---|---|---|
| MEDIUM | Replaced only the wide butterfly `exact_reference_max_abs_diff` with `1e100`. | The producer computes this maximum in FP32. No finite FP32 value can equal `1e100`. The live maximum was 1.3951416015625. The validator checks finiteness, sign and zero consistency. |
| MEDIUM | Appended a fictitious prior opening with the v1 timestamp, JSON null for the git SHA, false for the configuration hash, and 3 for the schedule digest. Regenerated the caveats to count it. | The validator checks keys and time on additional entries. The separate retained-log verifier rejected the forgery. The authentic log has one prior opening. |
| LOW | Replaced the integer 0 with JSON false in the first BF16 test score’s `span[0]`. | Python list equality treats the endpoints as equal. The expected interval starts at integer token offset 0. |

The external file SHA detects all three modifications. The first two cases matter when a caller relies on the standalone validator for measurement and provenance consistency. [Score span](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/quant_ptq/bench_c6_03_selective_mixed_precision.py#L2249) · [Prior openings](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/quant_ptq/bench_c6_03_selective_mixed_precision.py#L2373) · [Fidelity validation](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/quant_ptq/bench_c6_03_selective_mixed_precision.py#L2643)

For LOW 7, I injected telemetry at the public `idle_gpu_check` entry point. It rejected all 11 five-sample sequences. Only the fourth sample varied. The cases covered utilization of 99%, 900%, −0.1%, NaN, infinity, and false, plus memory readings of a numeric string, true, negative infinity, −1 MiB, and more than the device total. The authentic receipt records five valid 0% utilization samples.

For LOW 8, I derived round means from the individual GPU events, computed their median and quartiles, joined each cell to its three raw test NLLs, and rebuilt both strict frontiers. All 8 points at 50m and 11 at 120m matched. At 50m the static/dynamic top-12 NLL gain is within one paired standard error. At 120m the dynamic top-4/static top-6 latency gap is 0.007282 ms against a 0.047966 ms IQR. The static top-12/shared Kron first-and-last NLL gain is 0.000100606 nats against a paired SE of 0.000187481. These were the only three flagged adjacencies. The caveat correctly restricts trained timings to seed 1 and the wide timings to the random weights and tokens actually used.

### Trained-checkpoint replay

I loaded each seed-1 checkpoint, verified its file and model digests, regenerated the 128 pinned calibration windows, and rebuilt all three GPTQ families and the static activation scales. Each family decoded 60/60 matrices exactly. Across both checkpoints, all 360 integer-view comparisons and all six effective-weight digests matched. I then scored the complete validation and test splits at the supplied schedules. Each of the 24 live NLLs equaled the v2 value and its v1 counterpart at the stored precision. The table rounds the NLLs to nine decimals.

| Cell | 50m val | 50m test | 120m val | 120m test | FP4 GEMMs per eager probe |
|---|---:|---:|---:|---:|---:|
| BF16 eager | 5.358245605 | 5.393672791 | 4.615535950 | 4.633563770 | 0 |
| Dynamic block-16 uniform | 5.370168693 | 5.405923144 | 4.631458156 | 4.649679501 | 60 |
| Static block-16 top-12 | 5.363436895 | 5.399014973 | 4.623879125 | 4.642023180 | 48 |
| Shared Kron uniform | 5.369659101 | 5.405141740 | 4.630561543 | 4.648961877 | 60 |
| Shared butterfly uniform | 5.368616612 | 5.404217214 | 4.629404296 | 4.647845692 | 60 |
| Shared butterfly top-12 | 5.362783796 | 5.398311599 | 4.622503111 | 4.640594537 | 48 |

All 12 eager CUPTI profiles matched the associated archived category maps. BF16 launched 73 ordinary GEMMs. Uniform W4A4 launched 60 FP4 GEMMs and 13 ordinary GEMMs. Top-12 launched 48 and 25, respectively. Both uniform shared families launched 48 cross mixes. Shared butterfly top-12 launched 42 at 50m and 38 at 120m because the two frozen schedules preserve different pairs. All ten W4A4 cells had zero unintended cuBLASLt plan fallbacks across the probe and scoring shapes. The 120m butterfly profiles included the expected C5-03 delegation.

### Part C launch order and sharing speedup

I compared four captured implementations per family using the same weights and tokens. They were the unshared `Block`, the v1 shared implementation loaded from the producer’s git blob, the v2 `SharedMLPBlock`, and a review-only v2 control that applied SiLU in the pair immediately after the gate and returned the activated gate. The control kept the mix local to its call. Its block multiplied that result by the up projection. It reproduced the v1 kernel order without the v1 stash. All 48 graph outputs, across two capture orders, matched their corresponding unshared eager logits bit for bit.

The focused timing session used eight variants, three Williams squares, 24 rounds, ten flushed GPU events and two synchronized wall samples per variant per round. I repeated it after reversing graph capture order. The comparison covers 11,520 timed GPU events across six sessions. A separate trace recorded three graph replays per variant in the first layout, 72 replays in total. I compared full CUDA event names and their order, including copy and fill events. The L2 flush ran outside those traces.

**The smaller saving has a reproducible implementation component.** In both shared versions each uniform trained forward launched 48 cross mixes versus 60 unshared. The six-block model launched 24 versus 30. At every size and in both families, the only event-count difference from unshared was the removed cross mixes. I found zero added kernels and zero memcpy events. Graph replay never re-entered the Python block wrapper.

The v1 block launches SiLU as soon as the gate returns. V2 launches the up projection’s amax, quantization, and FP4 GEMM before SiLU. CUPTI showed the changed order once per block in all six comparisons. The control restored the exact v1 kernel-name sequence in all six. It also ran faster than unmodified v2 in both capture layouts at every size and for both families. Moving SiLU also changes intermediate lifetimes and the graph allocator’s reuse opportunities. These measurements isolate the combined effect of the change. They do not separate individual cache, address-layout or clock effects. [Original block](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/polar_opt/harness_tier2_lm.py#L59) · [Shared block](https://github.com/domainus/ai/blob/8be081efe658a4c3789a04ff437447e21d19c603/research/quant_ptq/selective_nvfp4_blackwell.py#L226)

| Model | Family | Focused v1 speedup A / B | Focused v2 speedup A / B | GPU time recovered by early SiLU A / B |
|---|---|---:|---:|---:|
| 50m | Kron | 1.0216× / 1.0383× | 0.9936× / 1.0115× | 333 / 323 µs |
| 50m | Butterfly | 1.0304× / 1.0325× | 1.0044× / 1.0076× | 327 / 537 µs |
| 120m | Kron | 1.0207× / 1.0136× | 1.0162× / 1.0081× | 21 / 20 µs |
| 120m | Butterfly | 1.0151× / 1.0151× | 1.0123× / 1.0126× | 12 / 22 µs |
| w2048_6l | Kron | 1.0112× / 1.0065× | 1.0069× / 1.0019× | 21 / 85 µs |
| w2048_6l | Butterfly | 1.0237× / 1.0071× | 1.0041× / 1.0007× | 143 / 77 µs |

A and B are the two capture orders. A speedup is unshared median divided by shared median within one session. The recovered time is the v2 median minus the early-SiLU median. The desktop stayed active. SM clock readings at session boundaries ranged from 2,790 to 2,835 MHz. The 50m Kron ratio crossed 1× between captures. The launch saving is exact, while the elapsed-time saving depends on the session and graph layout.

### Replay under the archived 36-method design

I also repeated the complete Part C timing session for each model. Each used the archived 36 methods and their original 72 Williams orders, ten flushed GPU events and two synchronized wall samples per method per round. The comparison covers 77,760 GPU events and 15,552 wall observations. The census, CUPTI category maps, fidelity records, and graph parity checks matched across all 108 methods and model sizes. The table shows uniform GPU medians in milliseconds. The two values in a time column are unshared / shared.

| Model | Family | Archived v1 speedup | Archived v2 ms | Archived v2 speedup | Live v2 ms | Live v2 speedup | Live v2 IQR, ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 50m | Kron | 1.0231× | 12.4916 / 12.3100 | 1.0148× | 12.4805 / 12.3373 | 1.0116× | 0.0284 / 0.0540 |
| 50m | Butterfly | 1.0178× | 13.3097 / 13.1683 | 1.0107× | 13.2701 / 13.1477 | 1.0093× | 0.0852 / 0.0575 |
| 120m | Kron | 1.0136× | 9.4637 / 9.4094 | 1.0058× | 9.4354 / 9.3484 | 1.0093× | 0.0525 / 0.0527 |
| 120m | Butterfly | 1.0122× | 10.1185 / 10.0777 | 1.0040× | 10.0821 / 10.0019 | 1.0080× | 0.0544 / 0.0745 |
| w2048_6l | Kron | 1.0117× | 9.6336 / 9.5871 | 1.0049× | 9.6091 / 9.5271 | 1.0086× | 0.0835 / 0.0777 |
| w2048_6l | Butterfly | 1.0154× | 10.1375 / 10.1113 | 1.0026× | 10.0615 / 10.0457 | 1.0016× | 0.0831 / 0.0837 |

Across the twelve uniform medians, the largest absolute deviation from the archived latency was 0.75%. Sharing was faster in 6/6 matched-design comparisons. The largest absolute change in the unshared/shared ratio was 0.0040. These ratios describe repeated sessions on one desktop GPU. The paired launch-order controls above explain why v2 can save less time even when it removes exactly the expected launches.

**Promotion condition.** Resolve the within-call mutation contract for the exported pair and block, and recheck both mutating-hook cases against the declared semantics. Validate the precision bound of the raw maximum error and the schema of every prior opening. The smaller timing gain can be cited with the shape, weights, and measured dispersion.

## Post-Remediation v3 Final Sign-Off

**FAIL — Hold Promotion.** Three of the four v2 findings closed. The original missing-buffer case now passes, but the census still certifies a fused shared pair or unshared wrapper with an invalid matrix layout. In the live RTX 5080 probe, changing only the storage layout of `mix` changed 32,744 of 32,768 gate outputs while the census reported zero `other_modules`. The ordinary producer models used healthy buffers. The failure concerns the census guarantee and recovery after buffer damage.

### Closure of the four v2 findings

**1. Within-call gate hooks — closed.** I used one `FastCrossInput` per projection and the ordinary `Block` as references. Four post-hooks observed the gate, negated its output, negated the original pair input or normalized block activation, or negated the inner gate’s mixed input. Four further cases mutated the mixed input in a pre-hook, a gate submodule hook, a global forward hook on the gate, or a self-removing hook. Each case ran with fused and exact mixing on a stride-two BF16 inference input. Both pair modes (SiLU off/on) and the block gave **zero bit mismatches in all 48 comparisons**. The following unhooked forwards also matched. `SHARING_CONTRACT` describes the observed behavior. The pair recomputed the mix for up whenever the gate had a hook. The one-mix route assumes a pure gate. For the qualified exact pair around `nn.Linear`, both SiLU settings compiled with `fullgraph=True`, matched the compiled unshared reference, and produced one Dynamo graph with zero breaks. The native NVFP4 qualification covers eager execution and CUDA graphs.

**2. Census of damaged buffers — open.** Setting `block.gate_up.mix = None` now gave two `other_modules` and zero shared pairs. I also tested missing, wrong-dtype, wrong-shape, and wrong-value buffers for shared `h`, `mix`, and `cross_signature`, and unshared `h` and `mix`. All 20 cases were rejected. A different result occurred with a legal PyTorch buffer view. For the two FP32 matrices, I copied the original values into every second column of a zero-filled allocation and assigned that view as the registered buffer. Device, dtype, shape, and every logical value matched the original. All reads stayed within the initialized allocation.

| Buffer replaced | Stride | Shared gate unequal | Shared up unequal | Unshared gate unequal |
|---|---|---:|---:|---:|
| `h` | (8, 2) | 32,713 | 32,717 | 32,713 |
| `mix` | (6, 2) | 32,744 | 32,739 | 32,744 |

Each comparison covered 32,768 BF16 outputs (128 rows × 256 channels). In all four cases, `module_census` reported five NVFP4 modules and zero `other_modules`. It counted one shared pair with four mixes on the shared model and five mixes on the unshared model. Restoring the original tensor restored every output. Reloading the shared pair's own state with `strict=True` preserved the bad strides and reproduced the same mismatch counts.

The cause is visible at both ends. `_buffers_match` compares the logical tensor values. The fused kernel addresses `h` as `h_ptr + a * GH + c` and `mix` as `m_ptr + i * MIXN + j`. It assumes contiguous row-major storage for both matrices. The shared post-load refresh also copies into existing storage when shape, dtype, and device match. A focused release check is to reject these strided matrices in both census paths and ensure the shared refresh restores a kernel-compatible layout. Recheck the census, both projection outputs, and the strict reload with the same padded views. [Census and refresh](https://github.com/domainus/ai/blob/87c607ccbb302e0075ec14caa7f61d49284c342a/research/quant_ptq/selective_nvfp4_blackwell.py#L362) · [Fused matrix loads](https://github.com/domainus/ai/blob/87c607ccbb302e0075ec14caa7f61d49284c342a/research/quant_ptq/nvfp4_small_shape_blackwell.py#L1103)

**3. FP32 fidelity and prior openings — closed.** On independent copies of the canonical result, the standalone validator rejected each replacement of the wide butterfly maximum absolute difference with `1e100`, `1e39`, `0.1`, `true`, and the integer `1`. Each failed the fidelity check. The JSON float `0.1` does not round-trip exactly through FP32. I regenerated the history caveat on every forged opening. The validator rejected the original combined null-SHA/false-hash/integer-digest record and each malformed field in isolation. It also rejected a duplicate entry, an out-of-order entry, a 40-digit SHA with no Git commit, and incorrect lengths for the commit, configuration hash, and schedule digest. An invented, time-ordered entry with a real repository commit and valid hashes passed standalone validation. The retained-log verifier rejected it. External evidence is necessary to authenticate such a line.

**4. Strict types and score keys — closed.** Replacing the first BF16 test score's integer `span[0]` with `false` failed the score check. Replacing each of the four Boolean fields in `meta.numerics` with integer zero failed the numerics check. Adding a field to a BF16 validation score, BF16 test score, or compiled BF16 test score failed the score check in all three cases.

### Receipt, retained evidence, and scores

The reviewed head was `055edffedf23dee1fb4ea4deedbb7d311170178c`. Its parent produced schema `cycle6_c6_03.v3` at `87c607ccbb302e0075ec14caa7f61d49284c342a` with `git_dirty=false`. The JSON SHA-256 was `780da45bb1c2b6022e171d0f4cc69c9fa804a6f97eb6968e5148da234ec3161b`. The result commit added the JSON and changed two assignments in the test file, `CANONICAL_SHA256` and `CANONICAL_PRODUCER`. All 12 `SUMMARY_MODULES` and all 22 files in the transitive module list matched the producer's Git blobs byte for byte. Rebuilding the digest from those blobs gave `8dcba013ba534461a160e6f15fa495e67d5167103fac9639dd5133ad8c629107`. All seven pinned inputs matched their hashes. The diff against fetched `origin/main` at `928471f909ea883170b5eb67109931cd22f2ec5a` was empty for those paths, `state/`, and `README.md`.

Both superseded result blobs matched their receipts. The v1 producer, result, and audit were `bbbcc0a`, `a11e0f5`, and `06c28d2`. The v2 equivalents were `8be081e`, `a7419f5`, and `a804ce9`. The retained production log had exactly three lines. Their producers and opening times on November 28, 2026, were `bbbcc0a` at 12:54:13 MST, `8be081e` at 16:56:19 MST, and `87c607c` at 20:45:50 MST. All three recorded schedule digest `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216`. `verify_external_evidence` verified the entire ordered log and each of the six checkpoint files.

The unmodified receipt passed `validate_results(..., canonical=True)`. The producer recorded five idle samples at 0% utilization and zero unintended fallbacks. Rechecking the raw timing records gave zero flagged cells and a maximum relative round-mean IQR of 0.00927603. Against **each** superseded result, all 732 Part A sensitivity NLLs and all 426 BF16, grid, and compiled NLLs matched exactly across both trained sizes and three seeds. Maximum absolute difference was 0.0 in both comparisons.

I rebuilt all three GPTQ families on the GPU for all six retained checkpoints using the pinned training shard. All **1,080/1,080** decoded matrices matched their quantized weights bit for bit. All **18/18** rebuilt effective-weight SHA-256 digests matched the corresponding pinned C6-01 records. The NLL comparisons above use the stored scores from each run.

### Early SiLU, logit fidelity, and sharing speedup

I rebuilt the trained seed-1 models from their checkpoints and used the Part C training-calibration tokens. For the width-2048 model I used the producer's seed-1 random weights, RTN layers, and 4 × 512 random tokens. On both families and all three models, I compared the full CUDA kernel names in launch order, eagerly and during graph replay. Removing only the cross-mix immediately following each SiLU in the unshared trace gave the shared trace exactly. Cross-mix launches fell from **60 to 48** in both 12-layer models and from **30 to 24** in the six-layer model.

Fused shared and unshared logits matched bit for bit for 412,090,368 values per family at 50m, 206,045,184 at 120m, and 103,022,592 at width 2048. Both captured graphs also matched eager execution. The trained results matched the unshared exact FP32-mix reference. At width 2048, fused Kron differed from that reference at **102,127,503** logits (relative L2 **0.2090779240**, maximum absolute difference **1.4140625**). Fused butterfly differed at **102,294,865** (relative L2 **0.2533058938**, maximum **1.3951416015625**). Shared exact mode matched the exact reference throughout. The width-2048 timings describe a random-weight latency experiment.

I recalculated the archive columns below from the individual GPU events in the 36-method Williams sessions. For the independent live spot check, I timed each shared/unshared pair in 12 balanced rounds of ten L2-flushed GPU events per method. Savings are the differences between the medians of the round means. IQRs are listed in unshared/shared order.

| Model | Family | Archive speedup | Archive saving (µs) | Archive IQRs (µs) | Live speedup | Live saving (µs) | Live IQRs (µs) |
|---|---|---:|---:|---:|---:|---:|---:|
| 50m | Kron | 1.0425× | 509 | 86 / 82 | 1.0212× | 258 | 72 / 20 |
| 50m | Butterfly | 1.0364× | 466 | 52 / 80 | 1.0172× | 224 | 79 / 29 |
| 120m | Kron | 1.0073× | 68 | 55 / 55 | 1.0073× | 68 | 79 / 110 |
| 120m | Butterfly | 1.0091× | 91 | 65 / 65 | 1.0110× | 110 | 99 / 102 |
| w2048_6l | Kron | 1.0152× | 143 | 79 / 77 | 1.0136× | 128 | 69 / 27 |
| w2048_6l | Butterfly | 1.0127× | 126 | 82 / 83 | 1.0189× | 187 | 42 / 81 |

All six independent medians favored sharing. The shorter session reproduced about half of the archived 50m savings. The 120m savings are weakly resolved relative to round-to-round dispersion in both sessions. The kernel counts and launch order reproduced exactly. The latency gains varied.

### Live regression suites

On the RTX 5080 (`sm_120`), PyTorch 2.14.1+cu130, driver 615.78.08, I ran the requested C6-03, C6-02, and C6-01 test files together with `PYTHONPATH=.` and the project venv. Pytest reported **1,016 passed, 0 failed, 0 skipped, 78 warnings in 832.97 seconds**. The independent padded-buffer probe above exercises a case outside those suites.

## Post-Remediation v4 Final Sign-Off

**FAIL — Hold Promotion.** The v3 buffer-layout finding is closed on the RTX 5080. One v4 checklist item remains open. The maximum relative IQR is **0.009610828464034465**, above the specified ceiling of **0.0096**. This occurred in one of 108 Part C cells, the 120m uniform static block-16 GPTQ cell. Its IQR was 0.07771537303924525 ms and its median was 8.08623037338257 ms. The producer’s four-decimal display of 0.0096 is correctly rounded. The canonical benchmark uses a separate 0.05 relative-IQR threshold and a stall-event rule. Zero cells triggered either rule.

### Receipt and retained evidence

The reviewed head `500bbf786aaa59a3dfbccc25cf2078b8ee31f22a` has parent `71b369a72892b4c888862b565094682e6f51ef5a` and grandparent `1f0b3a20dc2cb18b172f6ebf3a6a3c13ddeddcd7`. The head added the canonical JSON and changed only the two test assignments `CANONICAL_SHA256` and `CANONICAL_PRODUCER`. The JSON SHA-256 is `d40bd8951808d29e7a0f042072e1d04d2b032f5aeac40a324e20fb6264721458`. It passed `validate_results(..., canonical=True)` with schema `cycle6_c6_03.v4`, the parent as producer, and `git_dirty=false`.

All 12 summary modules and all 22 files in the transitive module list matched their producer blobs. Rebuilding the code digest from Git gave `603291ea269a5a0b26c79582d68f804a389c64e46874df3a81d2a9a49af0ff1c`. All seven pinned inputs matched. The small-shape kernel module retained SHA-256 `3f20efed0d4b1199780b655d64d6a63d3166d63c7e8bae01707fdaff2a806f0e`. The diff against fetched `origin/main` at `928471f` was empty on the pinned paths, `state/` and `README.md`. The reviewed head and the v3 audit base had identical `audits/` trees.

`verify_external_evidence` verified all six checkpoint files and the retained log. The log had exactly four lines, in producer order `bbbcc0a`, `8be081e`, `87c607c`, `71b369a`. Each recorded schedule digest `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216`. `verify_superseded_receipts` verified all three result blobs. I checked each producer → result → audit parent chain.

| Schema | Producer | Result | Audit | Stored NLLs compared with v4 | Maximum absolute difference |
|---|---|---|---|---:|---:|
| v1 | `bbbcc0a` | `a11e0f5` | `06c28d2` | 732 Part A + 426 Part B | 0.0 |
| v2 | `8be081e` | `a7419f5` | `a804ce9` | 732 Part A + 426 Part B | 0.0 |
| v3 | `87c607c` | `055edff` | `1f0b3a2` | 732 Part A + 426 Part B | 0.0 |

All five producer idle samples showed 0% GPU utilization. The receipt recorded zero unintended fallbacks across 204 grid rows and zero parity failures in 288 cases. For the live weight check, I loaded all six checkpoints, verified their file and tensor digests, and regenerated the 128 calibration windows from the pinned training shard. All **1,080/1,080** NVFP4 matrices decoded bit for bit to the GPTQ weights. All **18/18** effective-weight digests matched the pinned C6-01 results.

### Closure of the v3 layout finding

I installed shared and unshared full-butterfly models at width 192. I kept the unshared gate and up outputs as the reference for 128 inputs × 256 channels. Each damaged matrix had the original logical values. I tested padded columns with strides `(8, 2)` for `h` and `(6, 2)` for `mix`, transposes of both matrices, and negative views of both matrices.

- The census rejected all six layouts in each wrapper. It assigned both shared slots or the one damaged unshared slot to `other_modules`. On the shared fused path, each invalid matrix raised `RuntimeError` before the launch helper ran.
- I crossed the six matrix cases with strict and non-strict loads and both values of `assign`. All **24/24** loads restored contiguous row-major matrices, a healthy census, and **0/32,768** unequal outputs on each projection.
- A stride-two `cross_signature` failed the shared census and recovered under all four load combinations. The signature identifies the saved mix. The kernel reads only `h` and `mix`, so signature damage alone left the projection outputs bit-identical. The pinned unshared wrapper registers only the two matrices and relies on the census for layout checks.
- On a valid warmed call, guarded and pinned `mixed` each launched one `_cross_mix_kernel` and allocated one 98,304-byte FP32 output. Both succeeded with CUDA synchronization debugging set to raise. The guard reads tensor metadata. For two ordinary in-place loads, I corrupted the values of a row-major matrix after graph capture, observed changed replay outputs, then reloaded. All three buffer addresses stayed fixed and the same graph replayed both projections bit for bit. Storage-replacing loads require a new capture.

**External aliasing is an accepted scope caveat for this layout fix.** I explicitly rebound `mix` to the first nine elements of `h` as a contiguous 3 × 3 matrix. The census rejected both shared slots before and after a strict reload. The load preserved the common pointer, so writing `mix` also changed `h`. The gate then differed in 32,677 of 32,768 outputs and up in 32,687. Restoring separate storage and reloading restored both outputs. Neither derived matrix appears in the state dict, and ordinary construction on this GPU gives them separate storage. The census detects incompatible values or layout. Merely holding another reference to a correct buffer leaves the census healthy. A successful reload alone cannot certify a pair whose buffers a caller has made to overlap.

### Early SiLU, fidelity and Part C timing

I compared eager and captured forwards on the seed-1 trained checkpoints and on the producer’s seed-1 random width-2048 model. For each family and model, removing the unshared cross-mix immediately after each SiLU gave the shared CUDA kernel sequence exactly. SiLU followed the gate GEMM. The graph and eager logits matched bit for bit, as did shared and unshared logits. The speedups below use the original 77,760 GPU events. For each cell I took the mean of ten events per round and the median over 72 rounds, then divided the unshared median by the shared median.

| Model | Cross-mix launches per forward | Logits compared per family | Kron speedup | Butterfly speedup |
|---|---:|---:|---:|---:|
| 50m | 60 → 48 | 412,090,368 | 1.0199× | 1.0210× |
| 120m | 60 → 48 | 206,045,184 | 1.0102× | 1.0091× |
| w2048_6l | 30 → 24 | 103,022,592 | 1.0140× | 1.0165× |

At width 2048 the fused Kron path differed from the exact FP32-mix reference on 102,127,503 logits (relative L2 0.2090779240, maximum absolute error 1.4140625). Fused butterfly differed on 102,294,865 (relative L2 0.2533058938, maximum 1.3951416015625). The shared exact mode had zero unequal logits in both families. The wide speedups apply to the random weights and tokens used for this latency experiment.

### Live regression result

On the RTX 5080, PyTorch 2.14.1+cu130, driver 615.78.08, the C6-03, C6-02 and C6-01 suites ran together with the project venv and `PYTHONPATH=.`. Pytest reported **1,038 passed, 0 failed, 0 skipped**, with four warnings in 384.52 seconds. I used the tracked C6-02 suite, `tests/test_c6_02_nvfp4_small_shape_fusion.py`. The shorter checklist filename does not exist at the reviewed commit.

After the probes exited, five consecutive one-second samples showed 0% utilization. Only pre-existing desktop and streaming processes held GPU contexts.

## Post-Remediation v4 Sign-Off Clarification

**PASS — HOLD LIFTED** for C6-03 at `500bbf786aaa59a3dfbccc25cf2078b8ee31f22a`. The v4 checklist used the rounded maximum as a ceiling. The benchmark sets `STALL_REL_IQR = 0.05` at line 218 of `research/quant_ptq/bench_c6_03_selective_mixed_precision.py`. Line 1396 flags a cell if its relative IQR exceeds that threshold or the cell meets the stall-round rule. Line 1567 formats the observed maximum with `:.4f`.

The CPU replay of the 77,760 archived events reproduced the median and IQR in all 108 cells. **0/108 cells** triggered either rule. The maximum was **0.009610828464034465** at `120m / had_b16_gptq_static@uniform`. It satisfies `rel_iqr <= 0.05` and displays as `0.0096`.

This closes the sole open v4 finding. The scientific, provenance, layout, external-evidence, decode, digest, NLL and launch checks stand as recorded in the v4 audit at `2ab73a9bcd9a32c3d232d55fb4107345387c89ea`. Its RTX 5080 regression run passed all 1,038 tests, including the tracked C6-02 suite `tests/test_c6_02_nvfp4_small_shape_fusion.py`. This clarification used the archived results on CPU.

**External aliasing is an accepted scope caveat for this layout fix.** I explicitly rebound `mix` to the first nine elements of `h` as a contiguous 3 × 3 matrix. The census rejected both shared slots before and after a strict reload. The load preserved the common pointer, so writing `mix` also changed `h`. The gate then differed in 32,677 of 32,768 outputs and up in 32,687. Restoring separate storage and reloading restored both outputs. Neither derived matrix appears in the state dict, and ordinary construction on this GPU gives them separate storage. The census detects incompatible values or layout. Merely holding another reference to a correct buffer leaves the census healthy. A successful reload alone cannot certify a pair whose buffers a caller has made to overlap.

Part C latencies come from one session per model on a GPU that also drives the desktop. They are the latencies of the weights that were timed: the seed-1 trained checkpoint and its GPTQ NVFP4 layers on train.bin windows for 50m, 120m, and random weights with random tokens for w2048_6l. No other seed or weight set was timed, so this run does not show that latency is independent of the weight values. The NLL axis of the Pareto is the three-seed test mean. Differences between cells that are smaller than their round-mean IQR do not order them. Timing anomalies: 0 stall-affected cells (relative IQR of round means above 0.05, or 5+ rounds with an event above 3x the event median and 0.100 ms); maximum relative IQR 0.0096.

Latency only, w2048_6l: random weights with round-to-nearest NVFP4 layers; its schedules map the 120m ranking to the same relative depth and projection type (no trained ranking and no NLL exist for this model). Fidelity of its shared full-width timing paths against the exact reference mix: w2048_6l (random_rtn): shared_kron_hadamard_full_gptq 102127503 of 103022592 logits differ, relative L2 0.2090779240, shared_cross_full_butterfly_b16_gptq 102294865 of 103022592 logits differ, relative L2 0.2533058938.
