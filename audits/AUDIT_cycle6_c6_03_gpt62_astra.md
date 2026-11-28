# Cycle 6 C6-03 independent RTX 5080 audit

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
