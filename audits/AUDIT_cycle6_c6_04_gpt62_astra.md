## Post-Remediation v3 Final Signoff

**PASS — HOLD LIFTED** · 2026-11-30 · `d6567082aa12519a5400eb3f4878ae13185043f2` · GeForce RTX 5080 (sm_120) · PyTorch 2.14.1+cu130

- **Blocker 1 closed.** On CPU and CUDA, a dense copy into sparse COO (`zeros(3).to_sparse()`), sparse CSR, meta, or custom Tensor-subclass buffers raised under both strict settings. All 16 rejections preserved the FP8 buffers, earlier marker, auxiliary buffer and caller tensors. Their identities, storage pointers where present, values and version counters held. Each pre-captured CUDA graph and eager call still returned +1 across the full 17 × 64 output. All 16 `assign=True` controls loaded cleanly and produced −1. CPU outputs used FP8 emulation.
- **Blocker 2 closed.** After a first `assign=True` load left assignment metadata in the source dictionary, all 16 subsequent copy loads kept every destination buffer pointer. Tests covered explicit and default `assign=False`, plain and nested sequential modules, both strict settings, and both devices. CUDA eager inference and pre-captured replay changed from +1 to −1 in every case. Direct `_load_from_state_dict` calls honored the assignment flag in local metadata on both devices.
- **Producer integrity.** Of 24 modules compared with `8dfb276`, 22 matched byte for byte. Independent AST comparison found changes only in loader and provenance code, apart from docstrings. `_matches_current_summary_code(PRESERVED_V3_PRODUCER_SHA)` passed and rejected eight separate mutations covering quantization, GEMM, forward, calibration, census, scoring, timing and summary.
- **Release evidence.** The validator returned `valid (canonical)`. The result matched its published bytes and SHA-256 `681f3fdb9e495247d350f4fb66284f97f3c031a2aa1512ed7614e6b4e27a32e6`. The read-only ledger remained 4 lines and 1,052 bytes with SHA-256 `04fb3ba2f56d8cb960784e69caaf945cd1daa6b605af2a31ef99819b28c373e5`. The separate run transcript matched the full digest in the prior audit, `663df712efc7ad651f18119bc18940326e9506a128225fbf895ec40e5c319cb8`. The supplied shorthand omitted two hex digits.

**Full live suite** · 729 passed, 0 failed, 0 skipped, 6 warnings in 289.29 seconds. The RTX 5080 returned to 0% utilization with only the pre-existing desktop processes present.

## Post-Remediation v3 Live RTX 5080 Final Audit

**FAIL — HOLD RETAINED** · 2026-11-30 · RTX 5080 (sm_120), PyTorch 2.14.1+cu130 · snapshot `1f9fe5fb62c6b97976797b1e8841f098332d643e`

Both v2 reproducers are closed. The numerical result and its external evidence verified. Two other public `load_state_dict` sequences violate the published layer-local guarantees on CPU and CUDA.

### Promotion blockers

1. **A rejected copy load changes a running graph.** Use an ordinary FP8Linear subclass with static weights `+eye(64)` at the destination and `-eye(64)` at the source, input scale 0.1. Register two buffers in order. Give `marker` zeros at the destination and ones at the source. Give `aux` a sparse COO `zeros(3).to_sparse()` at the destination and a dense `ones(3)` at the source. Capture the destination on ones of shape `(17, 64)`. Under either strict setting, `dst.load_state_dict(src.state_dict(), assign=False)` raises “copy_() between dense and sparse Tensors is not implemented”. The weight pointer survives, the marker changes, and eager and captured outputs both flip from +1 to −1. Caller tensors keep their values. The assignment control succeeds. The sparse destination passes through `_clone_isolated` unchanged (line 469), skips the dry run (893), and fails its copy (912) after the FP8 commit (826). Reject unsupported destinations or validate their copies before the first write. [Load implementation](../research/quant_ptq/fp8_blackwell.py#L819)
2. **An explicit copy load can leave a graph on old weights.** On plain FP8Linear layers, save `sd = src.state_dict()`, call `first.load_state_dict(sd, assign=True)`, then call `dst.load_state_dict(sd, assign=False)` on a separately captured destination. With either strict setting, the second load adopts the source pointer. Eager output becomes −1 while the graph stays at +1 with its buffers held alive. A fresh state dictionary keeps the pointer and updates the graph to −1. A native `nn.Linear` control confirmed that PyTorch retains `assign_to_params_buffers=True` in the reused dictionary’s metadata. To honor the in-place graph reload guarantee, FP8Linear must use the current caller’s copy request. [Assignment decision](../research/quant_ptq/fp8_blackwell.py#L780)

### Closed v2 findings

- **HIGH 1.** New or duplicate error diagnostics veto both strict settings. Added missing or unexpected keys veto a strict load and are returned by a non-strict load. Removing or reordering sibling entries allows the layer to load. Successful key migrations still work. An independent 48-case CUDA matrix combined key migration with sibling-list edits and verified pointers, caller values and graph replay.
- **MEDIUM 2.** Subclass extra-state methods raise `TypeError` at definition. Class, instance and pre-hook patches raise before a write. Rejections preserved pointers, strides, caller tensors and replay. A plain layer reports a prefixed `_extra_state` as unexpected, atomically under strict loading. The non-strict load returns the key and installs the weights. Parent-owned extra state works on CPU and CUDA. Expanded and inference buffers, failing casts, and parameter gradient rules passed their dry-run and control cases.

### Reproduction and evidence

| Independent calculation | Result |
|---|---|
| Part A, 8 shapes × 8 methods | Raw GPU events and wall samples reproduced the timings. Geometric-mean BF16 speedups were 1.316× rowwise FP8, 1.494× tensor dynamic, 1.584× tensor static, 2.069× NVFP4 and 2.277× NVFP4 static global scale. |
| Part B, 3 seeds per model | Rebuilt NLL means, sample SDs and deltas from 714 validation and 378 test grid scores. All 224 paired contrasts, 95% intervals, sign-flip tests and Holm adjustments matched. Rowwise won the validation fallback. Ranked retention was 87.79% / 88.29% on validation and **89.40% / 88.46% on test** for 50m / 120m. Each model had **0/16** ranked test cells at 95%. |
| Part C, 66 methods × 3 models | BF16 graph medians were 14.5573, 12.8744 and 17.5872 ms for 50m, 120m and the wide proxy. A/A differences were 0.1155%, 0.3191% and 0.0981%. No cell met the stall rule. Maximum relative IQR was 0.00960057. Pairwise dominance over 65 candidates reproduced all 13 frontier members in order for each trained model. |

The live 16×4096×4096 replay matched all 11 quantizer and graph checks. CUPTI reproduced every kernel name, count and kind across 20 replays of each of eight methods. For the seed-1 rowwise `had_b16_gptq@top_12_val` cell, hardware and emulation each reproduced the archived NLL exactly over 2,001,920 validation tokens per model. Test NLLs were reconstructed from archived scores. The audit mapped only the real train and validation shards.

The canonical validator accepted schema `cycle6_c6_04.v3` and result SHA-256 `681f3fdb9e495247d350f4fb66284f97f3c031a2aa1512ed7614e6b4e27a32e6`. The clean producer was `8dfb27673e07cdec162562794d27a2a474d691ab`, with code SHA-256 `e2710cb1765c0dd65787ec509ae313fb540fa17eb331d9f972861adede6b6042`. All ten input pins and the frozen schedule digest `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216` matched.

`external_evidence_complete` returned true for the six checkpoints, both superseded receipts (`db60660`, `1c8ab9a`), the aborted transcript (`55b784a`) and the ledger. The three-line prefix hashed to `591b040aecd202b662face6a941419f8af87167f4663a62c421137b9fb3547da`. The read-only ledger retained four lines, 1,052 bytes and SHA-256 `04fb3ba2f56d8cb960784e69caaf945cd1daa6b605af2a31ef99819b28c373e5` before and after verification. The separate v3 run transcript hashed to `663df712efc7ad651f18119bc18940326e9506a128225fbf895ec40e5c319cb8`. Its supplied reference omitted two hex digits. The external verifier authenticates the aborted transcript through its own pin.

**Full live suite** · 701 passed, 0 failed, 0 skipped. The first invocation passed 700 and skipped the checkout-relative artifact check. The complete rerun mounted the retained directory read-only at both paths. After the last probe, the GPU returned to its initial 0% utilization and 2,189 MiB desktop baseline.

# C6-04 independent RTX 5080 audit

**FAIL — HOLD RETAINED** · 2026-11-30 · GPT-6.2 Astra · bazzite, RTX 5080, sm_120

The canonical result reproduced. Promotion of the reusable FP8 layer still fails the atomic-load gate. A public PyTorch pre-hook that reports an error can leave rejected checkpoint weights live. A failing subclass setter can also leave the destination weight with invalid strides. Both failures occurred on this GPU. The complete 2026-11-29 v1 report follows the v2 re-check.

## Post-Remediation v2 Live RTX 5080 Re-Check

### Findings that retain the hold

1. **HIGH · A rejected checkpoint changes live inference.** A load pre-hook added a diagnostic to PyTorch’s `error_msgs`. The hook neither wrote a tensor nor changed the layer. PyTorch raised the requested exception, but `FP8Linear._load_from_state_dict` had already committed the checkpoint. With `assign=False`, the destination kept its pointer and its previously captured graph changed from **+1 to −1**. With `assign=True`, the layer acquired another pointer and eager inference returned **−1**, while the held graph still returned **+1**. Both strict settings reproduced both outcomes on a static-to-dynamic migration. A diagnostic-only hook on an exact-schema dynamic load also reproduced both assignment failures. At producer lines 685, 726 and 742, the layer calls the hooks, checks only its own computed key lists and proceeds to commit. **Release condition:** respect a rejection newly reported by this layer’s pre-hook before changing its state. Check both assignment settings, old graph replay, eager output and pointers. Keep successful key migrations working.
2. **MEDIUM · Failed extra-state rollback leaves a live weight transposed.** A subclass setter called `self.weight_bytes.t_()` and raised `ValueError`. Under the default copy load, the original tensor object and pointer survived, but its stride changed from `(64, 1)` to `(1, 64)`. The layer then failed `buffers_valid()`. The assignment control preserved the destination layout. The snapshot at line 780 saves byte spans. The restore at line 817 copies bytes and restores registrations and gradient flags, but does not restore the tensor’s view metadata. **Release condition:** preserve the destination’s shape, strides and storage binding across this failure, or isolate the setter’s changes before it can alter a live tensor. Check the actual layer after the exception.

### Closure against the seven v1 entries

| v1 finding | v2 result on sm_120 |
|---|---|
| HIGH · Unaligned GEMM weights | Closed. In all three modes, offset-one weights failed the metadata check before a GEMM. Assignment refused the incoming buffer. A copy load rebuilt aligned storage and restored bit-exact output. |
| HIGH · Rejected state loads change live weights | **Open for hook rejection and extra-state rollback.** Ordinary strict cross-mode schema mismatches preserved values, pointers and graph replay for both assignment settings. Non-strict loads consumed shared keys and returned the incompatibilities. The two cases above still violate layer-local failure atomicity. |
| HIGH · Lazy negative views | Closed. Quantizer codes, scales and forward outputs matched materialized negative inputs in all modes. The static quantizer also matched with a logically positive scale backed by a lazy negative view. |
| HIGH · GPTQ and CUPTI provenance | Closed. Canonical validation rejected a forged seed-2 digest, a deleted profile, a negative raw count and a false kernel kind. All 18 weight digests matched C6-03. |
| MEDIUM · Norm, calibration and split-read mutations | Closed. The validator rejected a negative relative L2 norm, empty calibration and matching falsified final test-read counts in both ledger copies. |
| MEDIUM · Assigned layouts, aliased scales and missing buffers | Closed for the reported inputs. Transposed assigned bytes were rejected. Reload separated overlapping writable scales, restored their respective values and kept the surviving CUDA placement when bytes were missing. Dtype and device round trips preserved FP32 scales, byte weights and output. |
| LOW · Guard order, shadowed scale and empty K | Closed. A damaged layer rejected a noncontiguous 3-D input before a copying reshape. Both dynamic modes rejected and repaired a plain-attribute scale shadow. Empty-K outputs and quantizer scales matched the reference. |

The CUDA checks also passed six subclass rollback cases covering inference buffers, expanded views, assignment and incoming inference parameters’ gradient flags. Four threads on four streams made 64 calls per mode. All **192** matched their reference outputs. Each mode recorded zero host synchronizations and zero device-to-host copies in the profiled forward region. The successful cases and the two failures above use ordinary module entry points.

### Provenance and external evidence

| Item | Measured identity |
|---|---|
| Result commit | `1c8ab9a5e37ae3158effb7769e85164ddb332dd5` |
| Immediate parent and recorded producer | `f36cb609f914939111aaa673a45cc855ec9b71fd` |
| Producer code SHA-256, rebuilt from 24 Git blobs | `d86c66907b3a82805fbd72a07f4454b4f463a5e74c8ac95438c9feb4dd0ee000` |
| Canonical JSON, 6,763,265 bytes | `64270f0f7da2cf1484929ecf557869caa8b49d5215127b533e447af7b2565c16` |
| Pinned C6-03 JSON, one of ten verified inputs | `d40bd8951808d29e7a0f042072e1d04d2b032f5aeac40a324e20fb6264721458` |
| Access log, 3 lines, 789 bytes, before and after audit | `591b040aecd202b662face6a941419f8af87167f4663a62c421137b9fb3547da` |
| Access-log prefix, 2 lines, 526 bytes | `aea9b74824d26f08ab274079458561811a0598c4f5ffe05465374abe7a639f66` |
| Aborted transcript, 1,866 lines, 170,696 bytes | `4f4266a6ee1807096d5d20a4aee4af47c4fe861f267e1ef1d325567d74f478fe` |
| Canonical transcript, 5,227 lines, 482,332 bytes | `ee491cf28edcde2cb5791cfdd7cf82707abd71042a0b1c526154b6ba106bc332` |
| Verified external claims SHA-256 | `de7f3298f890fec8d12a83dea210fc38ed2eb71645e6af60cf8344f54cf6828c` |

Commit #2 changed only the result JSON and its focused test. It pinned the producer and result hash. Three calls in the log-prefix test now direct each preset to an explicitly absent temporary checkpoint directory. The prefix, malformed-log, incomplete-evidence and missing-transcript assertions remain in place. A separate release test reads the real log and checkpoints. All ten input digests matched both the working files and their producer Git blobs.

The third receipt matches run `cf9824a7974f9375`, its producer, `fp8_rowwise_dyn`, and schedules SHA-256 `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216`. The explicit external report verified all six authoritative checkpoints, the test-access log, the superseded result blob and the aborted transcript. `external_evidence_complete` returned true. A forged claims hash and reusing the report after changing the opening timestamp each returned false. A pair of scratch symlink aliases failed the distinct-path check. Hardlink aliases failed the distinct-inode check. Separate in-memory mutations of idle samples, telemetry, part duration and Part C checkpoint seed were rejected.

**Run chronology (MST).** The aborted PID 615596 produced 920 paired profiler start/stop records, from Nov 29 06:38:16 to 08:38:02. Its log has one freeze and no result write. The canonical result started Nov 29 23:32:29, unlocked scoring Nov 30 00:54:29, and ended at 02:04:56 after 9,147.447 s. PID 1323855 produced 2,598 paired profiler records in timestamp order, one launch header, one freeze and one write. Its log includes eight Part A shapes, six val and six test units, and three Part C sessions. The known launches did not overlap. The retained logs cannot exclude a separate unlogged process. All five canonical preflight samples showed 0% utilization and 2,189 MiB. Start, post-B and end telemetry are ordered within the run. The recorded parts total 9,146.545 s.

The scoring ledger reconstructs to 756 validation scores before freeze and 402 subsequent test scores. Logical train/val/test reads were 1/1/0 at freeze and 1/1/1 at completion. The historical driver also verified and mapped shards before scoring. The v1 result and aborted attempt had already exposed test scores for these checkpoints. Removing everything except unit identity, method keys and validation NLLs from the selector input reproduced the selection record. The independent audit replays mapped only train and validation from the real data directory.

### Independent reconstruction and live replays

The calculations below read the raw JSON files without importing the benchmark driver. GPU event means, quartiles, medians, extrema, means and wall-clock summaries matched. The Williams orders were complete and balanced for both position and ordered predecessor.

**Part A.** Eight methods ran in two 8-round squares for each of eight shapes. The reconstructed geometric-mean GPU speedups over BF16 were 1.309591× rowwise dynamic FP8, 1.485918× tensor dynamic and 1.570313× tensor static. The isolated tensor and rowwise GEMMs gave 1.800804× and 1.502551×. The two NVFP4 controls gave 2.056244× and 2.261001×. The BF16 control was 1.000000×. All 24 archived quantizer checks passed. Live quantization on the same eight shapes matched the reference code and scale bits in all 24 cases.

Independent full-name classification found 16 distinct kernel names across 1,280 profiled replays. Raw launches totaled 800 FP8 GEMM, 480 FP8 quantization, 160 FP8 amax, 320 FP4 GEMM, 320 NVFP4 quantization, 160 NVFP4 amax, 160 BF16 GEMM and 80 device-to-device copies. No L2 flush kernel appeared. The producer flushes and synchronizes before opening each replay’s CUPTI session, then compares each fixed graph’s full kernel-name/count map before aggregation. The stored JSON retains the aggregates. Source inspection, the session-boundary tests and the live replay supply the per-session check.

The live 16×4096×4096 spot replay started after five 1% utilization samples at 2,189 MiB with only the desktop baseline on the GPU. It reproduced every kernel name, count and kind for all eight methods, and all 11 bitwise checks passed. Live GPU medians (IQR), in µs, were BF16 **45.97 (0.56)**, rowwise FP8 **34.68 (0.28)**, tensor dynamic **31.64 (0.59)**, tensor static **30.88 (0.48)**, isolated tensor **31.19 (1.04)**, isolated rowwise **34.37 (0.27)**, NVFP4 **26.78 (0.09)** and NVFP4 static global scale **25.92 (0.32)**. These are graph replay latencies for one input shape. Profiling ran separately from timing.

**Part B.** No mode reached the 95% validation retention target on both models. The declared rule selected rowwise dynamic FP8 because it had the highest minimum retention across models. The archived test figures below were recomputed from per-seed rows.

| Model | Ranked validation retention | Ranked test retention | All-selective test retention | Live seed-1 hardware / emulation val NLL |
|---|---:|---:|---:|---|
| 50m | 87.7885% | 89.3953% | 88.9844% | 5.3641342846024065 / 5.3641615474925315 |
| 120m | 88.2856% | 88.4624% | 88.2671% | 4.6248953675370075 / 4.62466786816297 |

All **224** three-seed paired contrasts reproduced, including the three raw differences, mean, sample SD, SE, paired t, two-sided p, 95% CI, all eight sign assignments, and both Holm adjustments within each 28-test family. The primary test families had 1 and 8 Holm-adjusted paired-t results below .05 on 50m and 120m. The minimum exact sign-flip p was .25. All **396/396** C6-03 BF16 and BF16-tier NLLs matched exactly (maximum difference 0.0), as did **18/18** effective-weight digests and **6/6** static global scale ranges. The largest archived hardware/emulation difference was **0.00022749937403787612 nats**. The grid contained 4,824 FP8 GEMMs and 36,768 FP4 GEMMs across its per-row probes. Unintended fallback, emulated-module and other-module counts were all zero.

Each live seed-1 replay scored all **2,001,920 validation tokens** for `had_b16_gptq@top_12_val@fp8_rowwise_dyn` and exactly matched the archived hardware NLL, emulation NLL, all three family weight digests and the complete kernel-count map. Both maps contained 12 FP8 GEMMs and 48 FP4 GEMMs. The 290 launches classified as other are supporting GPU operations in the full forward. The module census separately contained zero other modules.

**Part C.** Each model supplied one balanced 66-method square. All 198 method medians and IQRs matched the raw event means. Zero methods crossed the 0.05 relative-IQR threshold or had five stall rounds. Maximum relative IQR was **0.00953836495828604**. A five-round injected stall with consistently recomputed derived fields produced a visible stall flag, as designed.

| Model | BF16 A / A repeat (ms) | Relative A/A gap | Same-schedule FP8 speedups | Range of median ratios |
|---|---:|---:|---:|---:|
| 50m | 14.56830 / 14.56729 | 0.0069% | 28/28 | 1.0046–1.0371× |
| 120m | 12.79518 / 12.79912 | 0.0308% | 28/28 | 1.0070–1.0619× |
| w2048_6l | 17.59281 / 17.62412 | 0.1780% | 28/28 | 1.0298–1.2205× |

All 56 trained-model matched comparisons had higher mean test NLL under FP8. Both 13-member strict frontiers matched the archived lists in exact order. Of the old BF16-hybrid frontier points, FP8 hybrids strictly dominated 1/6 on 50m and 5/9 on 120m. Both `fp8_dominates_c6_03_hybrid_frontier` values are false. Eight adjacent frontier pairs on 50m and two on 120m were unresolved by the reported IQR/SE rule. The wide model supplied latency only. These frontiers use seed-1 timing and three-seed mean NLL.

Strict frontier members in order of increasing median latency

| Rank | 50m | 120m |
|---:|---|---|
| 1 | `had_b16_gptq_static@uniform` | `had_b16_gptq_static@uniform` |
| 2 | `had_b16_gptq_static@top_2_val@fp8_rowwise_dyn` | `had_b16_gptq_static@top_2_val@fp8_rowwise_dyn` |
| 3 | `had_b16_gptq_static@top_2_val` | `had_b16_gptq_static@top_2_val` |
| 4 | `had_b16_gptq_static@top_4_val@fp8_rowwise_dyn` | `had_b16_gptq_static@top_4_val@fp8_rowwise_dyn` |
| 5 | `had_b16_gptq_static@top_6_val@fp8_rowwise_dyn` | `had_b16_gptq_static@top_6_val@fp8_rowwise_dyn` |
| 6 | `had_b16_gptq_static@top_4_val` | `had_b16_gptq_static@first_last_blocks_bf16@fp8_rowwise_dyn` |
| 7 | `had_b16_gptq_static@first_last_blocks_bf16@fp8_rowwise_dyn` | `had_b16_gptq_static@top_12_val@fp8_rowwise_dyn` |
| 8 | `had_b16_gptq_static@top_6_val` | `had_b16_gptq@top_12_val@fp8_rowwise_dyn` |
| 9 | `had_b16_gptq_static@top_12_val@fp8_rowwise_dyn` | `had_b16_gptq_static@top_12_val` |
| 10 | `had_b16_gptq@top_12_val@fp8_rowwise_dyn` | `all_fp8@fp8_tensor_static` |
| 11 | `had_b16_gptq_static@top_12_val` | `all_fp8@fp8_tensor_dyn` |
| 12 | `had_b16_gptq@top_12_val` | `all_fp8@fp8_rowwise_dyn` |
| 13 | `bf16_compiled` | `bf16_compiled` |

### Test execution and reproduction

The unstaged clone passed 501 tests and skipped the checkout-local external-evidence test. That test uses driver defaults even when the explicit release-test environment variables are set. After staging private copies of the two receipts and six checkpoint files, the full suite returned **502 passed, 0 failed, 0 skipped** in 242.35 s, with two PyTorch warnings. Canonical CLI validation passed. An independent CLI synthetic shakedown ran against generated shards under private scratch and passed CLI validation (run `fb4ac9367c88a283`, 30 module probes, no failures). All GPU work ran serially on driver 615.78.08. Five final samples showed 0% utilization and 2,189 MiB with no audit process on the GPU.

These commands reproduce the checks in a fresh checkout on bazzite. The only copy of the two retained receipts needed by default-path tests is inside the disposable clone. The release test and explicit verifier still use the authoritative paths. The hook script prints the observed post-exception state so the same command can check the fix.

```bash
set -eu
umask 077
task_tmp=$(mktemp -d "$HOME/tmp/pi-c604-audit.XXXXXX")
trap 'cd "$HOME"; test ! -d "$task_tmp" || rm -r -- "$task_tmp"' EXIT
export TMPDIR="$task_tmp" TMP="$task_tmp" TEMP="$task_tmp"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor" TRITON_CACHE_DIR="$task_tmp/triton"
export XDG_CACHE_HOME="$task_tmp/cache" CUDA_CACHE_PATH="$task_tmp/cuda" TORCH_EXTENSIONS_DIR="$task_tmp/extensions"
export C6_04_RETAINED_ARTIFACTS=/var/home/ryan/.t3/worktrees/ai/t3-4e36c92c-d4727c495bad7fad/artifacts
export C6_04_CHECKPOINT_ROOT=/home/ryan/Documents/projects/ai/artifacts
P=/home/ryan/Documents/projects/ai/.venv/bin/python
driver=research/quant_ptq/bench_c6_04_selective_fp8_hybrid.py
result=results/cycle6_c6_04_selective_fp8_hybrid.json
audit=audits/AUDIT_cycle6_c6_04_gpt62_astra.md
git -c http.userAgent='OpenAI File Downloader, XaiImageApiFetch/1.0' clone --no-checkout https://github.com/domainus/ai.git "$task_tmp/repo"
cd "$task_tmp/repo"
git switch --detach 1c8ab9a5e37ae3158effb7769e85164ddb332dd5
test "$(git rev-parse HEAD~1)" = f36cb609f914939111aaa673a45cc855ec9b71fd
git diff --name-only HEAD~1 HEAD
git show "origin/exp/c6-04-audit-v2-astra:$audit" >"$task_tmp/audit.md"
sha256sum "$result" "$C6_04_RETAINED_ARTIFACTS"/c6_04_{canonical_55b784a.log,canonical_v2_run.log,test_access_log.jsonl}

"$P" - "$task_tmp" "$result" <<'PY'
import json, os, re, subprocess, sys
from pathlib import Path
tmp = Path(sys.argv[1])
j = json.loads(Path(sys.argv[2]).read_bytes())
for u in j["units"]:
    d = Path(j["protocol"]["presets"][u["preset"]]["checkpoint_dir"])
    d.mkdir(parents=True, exist_ok=True)
    f = u["training"]["checkpoint_file"]
    subprocess.run(["cp", "--reflink=auto", "--", Path(os.environ["C6_04_CHECKPOINT_ROOT"]) / d.name / f, d / f], check=True)
for f in ("c6_04_canonical_55b784a.log", "c6_04_test_access_log.jsonl"):
    subprocess.run(["cp", "--reflink=auto", "--", Path(os.environ["C6_04_RETAINED_ARTIFACTS"]) / f, Path("artifacts") / f], check=True)
for name, code in re.findall(r'<summary>(\w+\.py)</summary>\n\n```python\n(.*?)\n```', (tmp / "audit.md").read_text(), re.S):
    if name == "reconstruct.py":
        code = code.replace("ded3730:", j["meta"]["git_sha"] + ":")
    (tmp / name).write_text(code + "\n")
PY

/home/ryan/Documents/projects/ai/.venv/bin/pytest -q -p no:cacheprovider tests/test_c6_04_selective_fp8_hybrid.py
"$P" "$driver" --validate "$result"
"$P" "$task_tmp/reconstruct.py"
"$P" "$task_tmp/crosscheck_v2.py" "$C6_04_RETAINED_ARTIFACTS"
for probe in external_v2 negatives_v2 claims shapes guards_v2 lifecycle_v2 hooks_v2 replay_v2; do
    "$P" "$task_tmp/$probe.py"
done
"$P" "$driver" --synthetic-shakedown --output "$task_tmp/independent.json"
"$P" "$driver" --validate "$task_tmp/independent.json"
wc -lc "$C6_04_RETAINED_ARTIFACTS/c6_04_test_access_log.jsonl"
sha256sum "$C6_04_RETAINED_ARTIFACTS/c6_04_test_access_log.jsonl"
```

<details>
<summary>hooks_v2.py</summary>

```python
import itertools
import torch
from research.quant_ptq import fp8_blackwell as f
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b

def veto(module, state, prefix, meta, strict, missing, unexpected, errors):
    errors.append("checkpoint version rejected")
    # Migrate the old static checkpoint's shared weights into the dynamic schema.
    state.pop(prefix + "input_scale", None)

w = torch.eye(64, device="cuda")
x = torch.ones(17, 64, device="cuda")
for strict, assign in itertools.product([True, False], repeat=2):
    dst = f.FP8Linear.from_weight(w, f.TENSOR_DYN)
    src = f.FP8Linear.from_weight(-w, f.TENSOR_STATIC, torch.tensor(0.1, device="cuda"))
    dst(x)
    out = {}
    replay = b.e2e.capture(lambda: out.update(y=dst(x)))
    replay()
    before = out["y"][0,0].item()
    held = dst.weight_bytes  # retain the old allocation through graph replay
    dst.register_load_state_dict_pre_hook(veto)
    try:
        dst.load_state_dict(src.state_dict(), strict=strict, assign=assign)
    except RuntimeError as error:
        assert "checkpoint version rejected" in str(error)
    else:
        raise AssertionError("pre-hook veto was ignored")
    replay()
    print("veto", strict, assign, "sameptr", held.data_ptr()==dst.weight_bytes.data_ptr(),
          "before", before, "graph", out["y"][0,0].item(), "eager", dst(x)[0,0].item())

# A diagnostic-only hook on an exact-schema load.
for assign in (False, True):
    dst=f.FP8Linear.from_weight(w, f.TENSOR_DYN)
    src=f.FP8Linear.from_weight(-w,f.TENSOR_DYN)
    held=dst.weight_bytes
    dst.register_load_state_dict_pre_hook(lambda *args: args[-1].append("calibration version mismatch"))
    try: dst.load_state_dict(src.state_dict(), assign=assign)
    except RuntimeError as e: assert "calibration version mismatch" in str(e)
    else: raise AssertionError("missing veto")
    print('plain veto',assign,'sameptr',held.data_ptr()==dst.weight_bytes.data_ptr(),'eager',dst(x)[0,0].item())

class Extra(f.FP8Linear):
    def get_extra_state(self):
        return "format A"
    def set_extra_state(self, state):
        self.weight_bytes.t_()
        raise ValueError("unknown orientation")

for assign in (False,True):
    dst=Extra.from_weight(w, f.TENSOR_DYN)
    src=Extra.from_weight(-w,f.TENSOR_DYN)
    before=dst.weight_bytes.stride()
    pointer=dst.weight_bytes.data_ptr()
    try: dst.load_state_dict(src.state_dict(), assign=assign)
    except ValueError as e: assert "unknown orientation" in str(e)
    else: raise AssertionError("missing orientation error")
    print('extra transpose',assign,before,dst.weight_bytes.stride(),'sameptr',dst.weight_bytes.data_ptr()==pointer,
          'valid',dst.buffers_valid(), 'source_valid',src.buffers_valid())
```

</details>

<details>
<summary>guards_v2.py</summary>

```python
import torch
from research.quant_ptq import fp8_blackwell as f
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b

def refused(fn, error):
    try: fn()
    except error: return
    raise AssertionError('expected rejection')

def eq(a,b):
    return torch.equal(a.view(torch.uint8).reshape(-1),b.view(torch.uint8).reshape(-1)) if a.ndim and b.ndim else torch.equal(a,b)

x=torch.randn(17,64,device='cuda'); w=torch.eye(64,device='cuda')
for mode in f.MODES:
    scale=torch.tensor(.125,device='cuda') if mode==f.TENSOR_STATIC else None
    layer=f.FP8Linear.from_weight(w,mode,scale)
    want=layer(x)
    good={k:v.clone() for k,v in layer.state_dict().items()}
    raw=torch.empty(w.numel()+1,dtype=torch.uint8,device='cuda')
    offset=raw[1:].view(64,64).copy_(good['weight_bytes'])
    assert offset.data_ptr()%16==1 and offset.storage_offset()==1
    for bad in (offset,good['weight_bytes'].t()):
        ptr=layer.weight_bytes.data_ptr()
        refused(lambda:layer.load_state_dict({**good,'weight_bytes':bad},assign=True),ValueError)
        assert layer.weight_bytes.data_ptr()==ptr and eq(layer(x),want)
    layer._buffers['weight_bytes']=offset
    assert not layer.buffers_valid()
    refused(lambda:layer(x),RuntimeError)
    layer.load_state_dict(good)
    assert layer.weight_bytes.data_ptr()%16==0 and eq(want,layer(x))
    codes,scales=f.quantize_activation(torch._neg_view(x),mode,torch._neg_view(-scale) if scale is not None else None)
    ref,refsc=f.quantize_activation_ref(-x,mode,scale)
    assert eq(codes,ref) and eq(scales,refsc) and eq(layer(torch._neg_view(x)),layer(-x))
    layer._buffers['weight_bytes']=None
    layer.load_state_dict({k:v.cpu() for k,v in good.items()})
    assert layer.weight_bytes.is_cuda and eq(layer(x),want)
    if scale is not None:
        layer._buffers['input_scale']=layer.weight_scale
        assert not layer.buffers_valid()
        layer.load_state_dict(good)
        assert layer.buffers_valid() and eq(layer.input_scale,good['input_scale']) and eq(layer.weight_scale,good['weight_scale'])
    else:
        layer.__dict__['input_scale']=.1
        assert not layer.buffers_valid()
        layer.load_state_dict(good)
        assert 'input_scale' not in layer.__dict__
    layer.cpu().half().cuda().bfloat16()
    assert layer.weight_bytes.dtype==torch.uint8 and layer.weight_scale.dtype==torch.float32 and eq(want,layer(x))
    z=x[:,:0].contiguous()
    a,s=f.quantize_activation(z,mode,scale); ar,sr=f.quantize_activation_ref(z,mode,scale)
    assert eq(a,ar) and eq(s,sr)
    empty=f.FP8Linear(torch.empty(64,0,device='cuda',dtype=torch.uint8),good['weight_scale'],mode=mode,input_scale=scale)
    assert eq(empty(z),torch.zeros(17,64,device='cuda',dtype=torch.bfloat16))
    print(mode,'offset, assignment, repair, negative views, missing bytes, scale registration, conversion, empty-K passed')
```

</details>

<details>
<summary>lifecycle_v2.py</summary>

```python
import itertools, runpy, threading
from concurrent.futures import ThreadPoolExecutor
import torch
from research.quant_ptq import fp8_blackwell as f
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b

t=runpy.run_path('tests/test_c6_04_selective_fp8_hybrid.py')
with torch.device('cuda'):
    for assign, inside in itertools.product((False,True),repeat=2):
        t['test_cpu_failed_set_extra_state_rolls_back_expand_and_inference_buffers'](assign,inside)
    for inside in (False,True):
        t['test_cpu_failed_set_extra_state_rolls_back_incoming_inference_parameter'](inside)
print('extra_state CUDA 6/6 passed',flush=True)
for mode in f.MODES:
    w=torch.eye(64,device='cuda')
    x=torch.randn(17,64,device='cuda')
    m=f.FP8Linear.from_weight(w,mode,torch.tensor(.1,device='cuda') if mode==f.TENSOR_STATIC else None)
    xx=[x,x*.7,x*1.3,-x]; want=[m(z) for z in xx]; torch.cuda.synchronize()
    streams=[torch.cuda.Stream() for _ in xx]; barrier=threading.Barrier(4)
    def worker(i):
        with torch.cuda.stream(streams[i]):
            barrier.wait()
            ys=[m(xx[i]) for _ in range(16)]
            streams[i].synchronize()
            return all(torch.equal(y,want[i]) for y in ys)
    with ThreadPoolExecutor(4) as pool: assert all(pool.map(worker,range(4)))
    print(mode,'64 threaded calls',b._sync_free(lambda:m(x)),flush=True)
```

</details>

<details>
<summary>negatives_v2.py</summary>

```python
import copy,json
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
j=json.loads(b.CANONICAL_OUTPUT.read_bytes()); b.validate_results(j,canonical=True)
def changes(p):
    u=p['units'][1]; a=p['part_a']['shapes'][0]; mode='fp8_rowwise_dyn'
    profile=a['kernel_profile'][mode]
    gemm=next(v for v in profile.values() if v['kind']=='fp8_gemm')
    yield 'forged GPTQ',next(iter(u['candidates'].values())),'effective_weights_sha256','0'*64
    yield 'profile erased',a,'kernel_profile',{}
    yield 'negative raw count',gemm,'count',-50000
    yield 'wrong kernel role',gemm,'kind','gemm'
    yield 'negative L2',a['errors'][mode],'rel_l2_vs_fp32_emulation',-1.
    yield 'empty calibration',p,'calibration',{}
    yield 'idle',p['meta']['idle_gpu_check']['samples'][2],'utilization_pct',99.
    yield 'telemetry out of range',p['meta']['gpu_telemetry']['end'],'utilization.gpu',110.
    yield 'duration exceeds total',p['meta']['part_seconds'],'part_b_val',p['meta']['total_seconds']+1
    yield 'timed weights wrong seed',p['part_c']['models']['50m']['weights'],'seed',2
p=copy.deepcopy(j)
for label,obj,key,new in changes(p):
    old=obj[key];obj[key]=new
    try:b.validate_results(p,canonical=True)
    except ValueError as e: print(label,'REJECT',str(e)[:150])
    else:raise AssertionError(label)
    finally:obj[key]=old
for l in (p['summary']['scoring_ledger'],p['scoring_ledger']): l['split_reads_end']['test']=-111
try:b.validate_results(p,canonical=True)
except ValueError as e: print('forged matching ledger copies REJECT',e)
else: raise AssertionError('split ledger')
```

</details>

<details>
<summary>external_v2.py</summary>

```python
from pathlib import Path
import copy, hashlib, json, os
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
j=json.loads(b.CANONICAL_OUTPUT.read_bytes())
r=Path(os.environ['C6_04_RETAINED_ARTIFACTS']); c=Path(os.environ['C6_04_CHECKPOINT_ROOT'])
dirs={k:c/Path(v['checkpoint_dir']).name for k,v in j['protocol']['presets'].items()}
kwargs=dict(log_path=r/'c6_04_test_access_log.jsonl',checkpoint_dirs=dirs,transcript_path=r/'c6_04_canonical_55b784a.log')
report=b.verify_external_evidence(j,**kwargs)
assert b.external_evidence_complete(report,j)
print('external',report,flush=True)
assert not b.external_evidence_complete({**report,'claims_sha256':'f'*64},j)
alt=copy.deepcopy(j); alt['data']['test_access']['this_opening']['timestamp']=j['meta']['timestamp_start']
assert not b.external_evidence_complete(report,alt)
print('altered claim and stale report refused')
for kind in ('symlink','hardlink'):
    p=Path(os.environ['TMPDIR'])/kind; p.mkdir()
    names=[p/u['training']['checkpoint_file'] for u in j['units'] if u['preset']=='50m']
    names[0].touch()
    if kind=='symlink': names[1].symlink_to(names[0])
    else: names[1].hardlink_to(names[0])
    try: b.verify_external_evidence(j,**{**kwargs,'checkpoint_dirs':{**dirs,'50m':p}})
    except ValueError as e: print(kind,str(e));assert 'distinct' in str(e)
    else: raise AssertionError(kind)
for u in j['units']:
    p=dirs[u['preset']]/u['training']['checkpoint_file']
    with p.open('rb') as f: d=hashlib.file_digest(f,'sha256').hexdigest()
    assert d==u['training']['checkpoint_file_sha256']
    print(u['preset'],u['seed'],d)
```

</details>

<details>
<summary>crosscheck_v2.py</summary>

```python
from collections import Counter
from pathlib import Path
import hashlib,json,statistics as st,subprocess,sys,re
j,old=[json.loads(next(Path('results').glob('*c6_'+k+'*.json')).read_bytes()) for k in ('04','03')]
def digest(data): return hashlib.sha256(data).hexdigest()
h=hashlib.sha256()
for m in j['meta']['code_modules']:
    path=m.replace('.','/')+'.py'
    blob=subprocess.check_output(['git','show',j['meta']['git_sha']+':'+path])
    assert blob==Path(path).read_bytes()
    h.update(m.encode()+b'\0'+blob)
assert h.hexdigest()==j['meta']['code_sha256']=='d86c66907b3a82805fbd72a07f4454b4f463a5e74c8ac95438c9feb4dd0ee000'
print('code modules',len(j['meta']['code_modules']),h.hexdigest())
kinds={'_fp8_amax_kernel':'fp8_amax','_fp8_row_kernel':'fp8_quant','_fp8_tensor_kernel':'fp8_quant',
       '_quant_kernel':'quant','_amax_kernel':'amax','Memcpy DtoD (Device -> Device)':'memcpy'}
profiles=Counter(); names=set()
for a in j['part_a']['shapes']:
    assert len(a['williams_orders'])==16 and all(a['checks'].values())
    for method,entries in a['kernel_profile'].items():
        per=Counter()
        for n,v in entries.items():
            if n in kinds: k=kinds[n]
            elif 'block_scaled' in n and 'e2m1' in n: k='fp4_gemm'
            elif n.startswith('nvjet_sm120_qq') or ('cutlass' in n and 'e4m3' in n): k='fp8_gemm'
            else: assert 'gemm' in n and 'bf16' in n;k='gemm'
            assert k==v['kind'] and type(v['count']) is int and v['count']>0 and v['count']%20==0 and v['us']>0
            per[k]+=v['count']//20;profiles[k]+=v['count'];names.add(n)
        assert dict(per)==a['kernel_kinds'][method]
print('Part A full-name classes',len(names),profiles)
for u in j['units']:
    v=next(v for v in old['units'] if (v['preset'],v['seed'])==(u['preset'],u['seed']))
    assert u['static_global_scale_range']==v['static_global_scale_range']
for split in ('val','test'):
    total=sum(sum(row.get(split+'_nll') is not None for row in u['grid'])+len(u['emulation'][split])+
              sum(split in u[k] for k in ('bf16','bf16_compiled')) for u in j['units'])
    assert total==j['scoring_ledger'][split+'_scorings'];print(split,total)
l=j['scoring_ledger'];assert l['split_reads_at_freeze']=={'train':1,'val':1,'test':0} and l['split_reads_end']=={'train':1,'val':1,'test':1}
assert l['test_scored_only_after_freeze'] and l['val_scorings']==l['frozen_after_val_scorings']
for m,c in j['part_c']['models'].items():
    assert len(c['williams_orders'])==len(c['timing'])==66
    ms={k:st.median(st.mean(r) for r in v['gpu']['event_samples_ms']) for k,v in c['timing'].items()}
    mode='@fp8_rowwise_dyn'
    hybrids={k:k[:-len(mode)] for k in ms if k.endswith(mode) and '@' in k[:-len(mode)]}
    gains=[ms[v]/ms[k] for k,v in hybrids.items()]
    print('matched latency',m,len(gains),sum(v>1 for v in gains),min(gains),max(gains))
    if m not in j['pareto']: continue
    us=[u for u in j['units'] if u['preset']==m]
    nll={k:st.mean(next(r['test_nll'] for r in u['grid'] if r['key']==k) for u in us) for k in ms if k not in ('bf16_compiled','bf16_graph','bf16_graph_repeat')}
    for k,field in [('bf16_compiled','bf16_compiled'),('bf16_graph','bf16')]: nll[k]=st.mean(u[field]['test']['nll'] for u in us)
    def dominates(a,b): return ms[a]<=ms[b] and nll[a]<=nll[b] and (ms[a]<ms[b] or nll[a]<nll[b])
    oldkeys=[k for k in nll if 'fp8' not in k]
    oldfront=[k for k in sorted(oldkeys,key=ms.get) if not any(dominates(kk,k) for kk in oldkeys)]
    assert oldfront==j['pareto'][m]['frontier_c6_03_set']
    dominated={k:[f for f in sorted(hybrids,key=ms.get) if dominates(f,k)] for k in oldfront if '@' in k and not k.endswith('@uniform')}
    assert dominated==j['pareto'][m]['c6_03_hybrid_frontier_points_dominated_by_fp8']
    assert all(dominated.values())==j['pareto'][m]['fp8_dominates_c6_03_hybrid_frontier']==False
    print('FP8 dominates old hybrid frontier points',m,sum(bool(v) for v in dominated.values()),len(dominated))
root=Path(sys.argv[1]);times=[]
for fn in ('c6_04_canonical_55b784a.log','c6_04_canonical_v2_run.log'):
    log=(root/fn).read_text(); ev=re.findall(r'^USDT:([\d-]+ [\d:]+) (\d+):(\d+) .*profiler_(start|stop)$',log,re.M)
    assert ev and len({e[1] for e in ev})==1 and [e[0] for e in ev]==sorted(e[0] for e in ev)
    assert [e[3] for e in ev]==['start','stop']*(len(ev)//2)
    assert log.count('[c6-04] git ')==1
    print(fn,len(ev)//2,'paired sessions',ev[0],ev[-1], 'freezes',log.count('primary FP8 mode frozen'), 'writes',log.count('\nwrote '))
    times.append((ev[0][0],ev[-1][0]))
assert times[0][1]<times[1][0]
```

</details>

<details>
<summary>replay_v2.py</summary>

```python
import json
from pathlib import Path
import torch
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b

root = Path('/home/ryan/Documents/projects/ai')
j = json.loads(b.CANONICAL_OUTPUT.read_text())
p = j['protocol']
device = torch.device('cuda')
b.c503.set_numerics()
idle = b.c603.idle_gpu_check(device,p['idle_gpu'])
print('idle',idle,flush=True)
assert idle['idle'] and max(v['utilization_pct'] for v in idle['samples']) < 10
b.rq.prime_cupti(device)
flush = torch.empty(4 * torch.cuda.get_device_properties(0).L2_cache_size, device=device, dtype=torch.uint8)
a = b.part_a_shape(device, 16, 4096, 4096, p['timing'], 2, flush, 1, print)
print("A", a['kernel_kinds'], "checks", all(a['checks'].values()), flush=True)
arch=j['part_a']['shapes'][0]
assert a['checks']==arch['checks'] and a['kernel_kinds']==arch['kernel_kinds']
names=lambda a: {k:{n:(v['count'],v['kind']) for n,v in d.items()} for k,d in a['kernel_profile'].items()}
assert names(a)==names(arch)
print('live gpu median/iqr us', {k:[v['gpu'][f]*1000 for f in ('median_ms','iqr_ms')] for k,v in a['cuda_graph'].items()},flush=True)
del flush
shards = b.c603.c502.Shards(root / b.DATA_REPO_PATH, verify=False, expected=b.q.EXPECTED_SHA256)
splits = b.c4.SplitLedger(shards.open('train', 'val'))
study = b.Study(p, splits, device, print, j['schedules'])
cell = ('had_b16_gptq','top_12_val','fp8_rowwise_dyn')
key = b.cell_key(*cell)
for u in j['units']:
    if u['seed'] != 1:
        continue
    name = u['preset']
    training = u['training']
    path = root / p['presets'][name]['checkpoint_dir'] / training['checkpoint_file']
    unit = b.Unit(name, 1, b.PRESETS[name], training, path, b.c6_03_unit(name, 1))
    probe = study.probe(unit.config)
    hyb = study._start(unit, 'val')
    study._score(unit, hyb, cell, 'val', probe)
    study._emulate(unit, hyb, cell, 'val')
    row = unit.rows[key]
    old = next(r for r in u['grid'] if r['key'] == key)
    e = unit.rec['emulation']['val'][0]
    other = next(r for r in u['emulation']['val'] if r['key'] == key)
    print(name, 'tokens',row['val_tokens'],'bf16',unit.rec['bf16']['val']['nll'],'hw',row['val_nll'],
          'emu',e['emulated_nll'],'diff',e['abs_diff'],'kernels',row['kernels'],'matches',
          row['val_nll'] == old['val_nll'], e['emulated_nll'] == other['emulated_nll'],
          row['kernels'] == old['kernels'], 'weights', [c['matches_c6_03'] for c in unit.rec['candidates'].values()], flush=True)
    assert row['val_tokens']==2001920 and row['val_nll']==old['val_nll'] and e['emulated_nll']==other['emulated_nll'] and row['kernels']==old['kernels']
    assert all(v['effective_weights_sha256']==u['candidates'][k]['effective_weights_sha256'] for k,v in unit.rec['candidates'].items())
    print('digests',name,{k:v['effective_weights_sha256'] for k,v in unit.rec['candidates'].items()},flush=True)
    assert shards.opened==['train','val']
    del hyb, unit
    torch.cuda.empty_cache()
```

</details>

---

## Historical v1 audit, reproduced verbatim

# C6-04 independent RTX 5080 audit

**FAIL — Hold Promotion** · 2026-11-29 · GPT-6.2 Astra · bazzite, RTX 5080, sm_120

The pinned experiment supports its scientific conclusion. Selective rowwise FP8 kept **89.40%** of the ranked BF16 gain on 50m and **88.46%** on 120m. All 28 same-schedule FP8 hybrids per trained model ran faster and had higher mean test NLL. Both tiers still contribute points to the frontier. Two live checkpoint replays matched the stored NLLs and kernel counts exactly.

Promotion is blocked by defects in the reusable FP8 layer and in the offline evidence checks. A strict load that raises can change the output of a previously captured graph. A buffer accepted as healthy can fail inside the GEMM. The offline validator also accepts records that contradict the claimed GPTQ identity and hardware evidence. The pinned file itself passed independent checks for each of those claims.

## Findings and release conditions

| Severity | Reproduced behavior at the audited commit | Release condition |
|---|---|---|
| **HIGH** | **Unaligned weight bytes pass the layout guard.** A dense, correctly shaped uint8 weight with its first byte at address 1 modulo 16 passed `buffers_valid()` in every mode, including after a normal `load_state_dict(..., assign=True)`. The rowwise path reported “Failed to initialize the TMA descriptor 1” and a CUDA illegal instruction. Both tensor modes reported `CUBLAS_STATUS_NOT_SUPPORTED`. The default repair path regards this storage as healthy. See `fp8_blackwell.py` lines 360–382. | Check GEMM operand alignment in validation and repair. Exercise assigned and pre-existing offset buffers. Reject or rebuild the layout before any GEMM. The appendix includes a metadata-only check. |
| **HIGH** | **A rejected mode change updates live weights.** Strict loads between static and dynamic tensor modes in either direction raised for the missing or extra `input_scale`, after copying weight bytes and scales. With `assign=False` the pointer survived and a captured identity-layer graph changed output **+1.0 → −1.0** after the exception. With `assign=True` the failed load replaced storage. Non-strict loads consumed the shared keys and returned the incompatible-key list. Wrong incoming dtype or shape on expected keys took the earlier rejection path. See `_load_from_state_dict`, line 414. | Detect incompatible mode schemas before copying, repairing or replacing buffers. Define non-strict cross-mode behavior explicitly. Check the exception, bytes, pointers and pre-existing graph replay together. Preserve standard partial loading when it is deliberately supported. |
| **HIGH** | **Finite negative views produce the wrong output in all three modes.** A contiguous CUDA float tensor with PyTorch's lazy negative bit passed the activation guard. Scales matched the reference but E4M3 codes differed. `layer(torch._neg_view(x))` differed from `layer(-x)`. A logically positive static scale backed by a lazy negative view also produced wrong codes through the public quantizer. The launch reads the storage values. See `quantize_activation`, line 201. | Resolve or reject unsupported logical tensor views before raw-pointer access in both APIs. Check codes, FP32 scale bits and layer output against materialized inputs. |
| **HIGH** | **GPTQ and hardware provenance can contradict their raw records.** On 50m seed 2, changing only the measured Hadamard effective-weight SHA-256 to 64 zeroes passed canonical validation. The archived C6-03 digest still differed and `matches_c6_03` still said true. Erasing a Part A shape's entire raw CUPTI profile, setting its raw GEMM count to −50,000, or adding ten BF16 GEMMs to an FP8 GEMM-only aggregate each passed separately. Both validator modes accepted the CUPTI mutations. See driver lines 1994 and 2043. | Compare both digest strings with the pinned comparator for every seed and family. Rebuild Part A kernel totals from positive raw counts and repetition counts. Check method-specific allowed kinds, including the GEMM-only and BF16 controls. Keep sufficient kernel-name evidence to classify unambiguously. |
| **MEDIUM** | **Further accepted evidence mutations.** Both modes accepted a relative L2 norm of −1. Canonical validation accepted an empty calibration record. It also accepted −111 final test split reads when the same value appeared in the summary. A single changed copy failed the summary consistency check. | Enforce domains of non-negative metrics, calibration identity and coverage, and the logical split-read invariants at source records. Test contradictory raw evidence even when summaries agree. |
| **MEDIUM** | **Other state-load repairs can return an unusable layer or wrong values.** Assigning a transposed, shape-compatible byte tensor returned success with `buffers_valid()==False`. If both static scales share the same scalar, an ordinary load copied the input scale over the weight scale and still returned valid. Removing the byte buffer before reload made the other live CUDA buffers follow a CPU replacement. | Reject or normalize unsupported assigned layouts. Detect overlapping writable state. Recover placement from surviving buffers or the load contract when the byte buffer is missing. Verify the loaded values, devices and ability to run. |
| **LOW** | **Guard and empty-axis boundaries.** A transposed 3-D activation caused one CUDA copy before rejection of a damaged scale because `reshape` precedes `_check`. A dynamic layer with a plain `__dict__['input_scale']` shadow passed validation; the dynamic kernel ignored it. A nonempty batch with K=0 failed Triton compilation in the row quantizer, although the reference defines a result. Both tensor quantizers handled it. | Move metadata checks ahead of potentially copying reshapes. Align the inactive-buffer guard and the empty-K contract with the documentation and reference. |

Recheck the failed probes on the remediation commit and repeat the focused suite and both checkpoint spot replays. Preserve the current result and access receipt as historical evidence. If the reported producer or a measured execution path changes, identify the new producer and evidence explicitly. The 95% retention threshold is a scientific endpoint. Missing it is an experimental result.

## Identity, timings of the two launches, and data access

| Item | Verified value |
|---|---|
| Result / code / base | `db6066012d90d460c549fb393d772757fba4dc8a` / `70f438b0f270ad5c2124bf121df8fa059fa3da0d` / `ded3730f1c2564f7782e8edc6f11545c0a55d893` |
| Result SHA-256 | `6e97e11abd2bef7a3bca6ea9c367a1f13487defa0595eac93077f3d551424dd9` |
| Run / schedules | `3c833b219b224516` / `17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216` |
| Producer stdout/stderr SHA-256 | `da9f3e5bf0ab5fe35997acc955e608a01cadccf93a79070f3448bcc4653c3b1e` |
| Refused launch stderr SHA-256 | `97b4757ade420688ec5fb7864168d9109cfb12a362c6db9e7c5098ea0498809a` |
| Test-access JSONL SHA-256 | `610ea95e886b2637424adfb18d6cc0b822a413039f85c300f7581872a281a540` |

Fetching origin established the stated three-commit chain and `origin/main` at the base. The last commit adds the JSON and changes two test constants from `None` to the result hash and producer SHA. All ten pinned input files matched both their SHA-256 and the base commit's blob contents. The input check includes the independent C6-03 result.

The canonical PID 550118 started at 03:05:59 MST. Its last Part A profiler events were at 03:06:18. Its Part B profiler events include 03:06:52, :56 and 03:07:01. The duplicate's retained stderr file was created at 03:06:55.029 and last written at 03:06:58.930. Its five telemetry samples all showed 100% GPU utilization and 9,630 MiB in use. The traceback ends at driver line 1635, ahead of shard verification, test logging, scoring and result publication. **The duplicate did write its redirected diagnostic log.** Its executed driver path did not open `test.bin`, append an access record, launch a timed model workload or write a result. It overlapped the canonical validation workload in wall time. The available timestamps place its gate samples outside the Part A and C timing sessions. Neither log is an OS-wide file or GPU trace, so they cannot bound startup or telemetry overhead on an individual validation call.

The canonical process did physically read `test.bin` before the freeze. `Shards(verify=True)` hashes the file and scans its read-only mapping for token range and document boundaries. The driver also maps train, validation and test before constructing the split ledger. The test-access receipt means *scoring was unlocked*. Its literal “before test.bin opens” wording is inaccurate for filesystem access. The ledger records **756** validation scorings, **0** test lookups at freeze and **402** subsequent test scorings. It caches the split, which explains the single final logical test lookup. The C6-03 comparator contains pre-existing test scores in memory during validation. Removing every test field, comparator and baseline from the selector input while retaining grid keys and validation NLLs produced the identical full selection record. Calibration and scoring call paths agree with the recorded split roles. I found no evidence that test scores influenced selection. Four earlier C6-03 openings are disclosed separately.

There is one C6-04 receipt, at 04:27:37 MST. It names the producer, configuration, schedule digest and rowwise mode. The canonical run ended at 05:38:35. The receipt exists in the retained producer artifacts and is absent in the main checkout's artifacts. `verify_external_evidence` resolves defaults under the validating checkout's `ROOT`, reads the ledger prefix through this run and hashes each training file. Later lines are permissible. A clean checkout reported seven absent items. The main artifacts verified six checkpoints and lacked the receipt. The producer artifacts verified all seven. Explicitly pairing the producer receipt with the authoritative main checkpoint directories also verified all seven. All three authoritative shard hashes matched. The audit used a separate Git checkout because the supplied linked worktree's Git database lives under the read-only main checkout.

## Independent reconstruction

The script in the appendix uses per-seed NLLs, the separate pinned C6-03 JSON, individual CUDA events, raw wall samples and Part A kernel records. It imports no driver or driver statistics helpers. It checks each Williams square for position balance and ordered carryover balance. For each method it averages the ten GPU events within each round, then recomputes the median and IQR across rounds. It also checks min, max, mean and wall statistics.

**Part A.** The eight-shape geometric means of BF16 cuBLAS latency divided by method latency were as follows.

| BF16 | FP8 rowwise | FP8 tensor dynamic | FP8 tensor static | Tensor GEMM only | Rowwise GEMM only | W4A4 Hadamard | W4A4 static scale |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0000 | 1.3004 | 1.4765 | 1.5707 | 1.7906 | 1.5018 | 2.0579 | 2.2465 |

The raw profiles across all 20 repetitions per method and shape contained 800 FP8 GEMMs, 480 FP8 quantizer launches, 160 FP8 amax launches, 320 FP4 GEMMs, 320 FP4 quantizer launches, 160 FP4 amax launches, 160 BF16 GEMMs and 80 device copies. Per-method raw totals agreed with the published kind maps. The archive stores parity booleans. I regenerated all eight seeded input shapes on the GPU and compared both code bytes and scale bits in all three modes. **24/24 pairs matched.** Applying the earlier C6-02 single-layer 15% relative-IQR threshold and five-round event rule gave zero flagged cells. The worst relative IQR was 6.155%; one method had one round with an event above both time thresholds. C6-04's published 5% stall diagnostic applies to Part C.

**Part B.** No FP8 mode met 0.95 in both models. The predeclared fallback picks the mode with the largest minimum validation retention. That selects `fp8_rowwise_dyn`.

| Ranked schedule pool | 50m | 120m |
|---|---:|---:|
| Validation, rowwise dynamic | 0.877885 | 0.882856 |
| Validation, tensor dynamic | 0.889728 | 0.867964 |
| Validation, tensor static | 0.885188 | 0.868893 |
| Test, primary, all four methods | **0.893953** | **0.884624** |
| Test, Hadamard GPTQ | 0.899864 | 0.885170 |
| Test, Hadamard GPTQ static | 0.895298 | 0.886378 |
| Test, shared Kronecker–Hadamard | 0.893121 | 0.886850 |
| Test, shared cross-butterfly | 0.886380 | 0.879783 |

Retention is the sum of within-seed improvements from each method's uniform W4A4 baseline divided by the corresponding sum for the BF16 tier. The ranked pool uses the four top budgets. The two models' primary test retentions across all seven schedules are 0.889844 and 0.882671. A retention above one is possible when FP8 improves more than BF16; the validator must recompute the ratio from its operands.

I reconstructed **224** three-seed paired contrasts, including all **28 primary test contrasts per model**. Differences, paired t statistics, 95% intervals, two-sided p-values, eight-assignment sign-flip p-values and both Holm adjustments agreed. At 0.05, the paired-t Holm result flagged higher FP8 test NLL for 1/28 cells at 50m and 8/28 at 120m. The exact two-sided sign-flip floor is **0.25**, so none reach 0.05 by that test. Mean all-FP8 test ΔNLL above BF16 in rowwise / tensor dynamic / tensor static order was +0.001359 / +0.001517 / +0.001552 at 50m and +0.001771 / +0.001888 / +0.001950 at 120m.

All **396/396** eager BF16 and BF16-tier NLLs matched the independent C6-03 file exactly, as did **18/18** measured effective-weight digests. Across 714 validation grid cells, the recorded single-probe launches summed to **4,824 FP8 GEMMs and 36,768 FP4 GEMMs**, with zero reported emulated, unknown or plan-fallback layers. These are counts from probe forwards. The worst of 48 hardware/emulation NLL comparisons was **0.000227499374 nats**, below the 0.001 tolerance.

**Part C.** Each of the three models has 66 methods in one balanced session. For every method the 66 round means and wall samples reproduce the stored timing statistics. The event diagnostic flags a cell if IQR/median exceeds 5% or at least five rounds contain an event exceeding both 3× the event median and 0.100 ms.

| Model | BF16 graph / repeat, ms | A/A relative difference | Maximum relative IQR | Flagged cells | Unified frontier / unresolved adjacent pairs |
|---|---:|---:|---:|---:|---:|
| 50m | 14.561864 / 14.569890 | 0.0551% | 0.7701% | 0/66 | 13 points / 6 of 12 |
| 120m | 12.844957 / 12.861976 | 0.1325% | 0.8867% | 0/66 | 13 points / 2 of 12 |
| w2048_6l | 17.626542 / 17.625981 | 0.00318% | 0.9735% | 0/66 | Latency only |

I computed strict Pareto domination for all 65 candidate points per trained model from seed-1 GPU latency and three-seed mean test NLL. Both ordered frontiers matched. Six FP8 hybrids appear on each, alongside five BF16 hybrids at 50m and two at 120m. Adjacent pairs are unresolved when the latency gap is smaller than the larger IQR or the paired NLL gain is within one standard error. The appendix lists the pairs and which criterion fired. The seed-1 random RTN `w2048_6l` uses random tokens and the 120m ranking mapped by depth. Its two fast shared paths had relative logits errors of **0.209078** and **0.253306** against the exact reference. Their exact variants reproduced the reference. Its timings support no trained-quality or NLL frontier claim.

## Live GPU and lifecycle checks

On the audited commit, the focused pytest run reported **182 passed, 8 warnings in 130.06 s**. It exercised the synthetic end-to-end run, canonical and synthetic validators, metadata guards, strict and non-strict loads, healthy pointer preservation and bit-exact CUDA graph replay after weight replacement. No additional full historical suite was necessary for the current module. The new probes use the same torch 2.14.1+cu130 and Triton 3.8.0 environment.

For Part A I reran the production timing and CUPTI schedule at M=16, N=K=4096. BF16 / rowwise / dynamic tensor / static tensor medians were **46.11 / 35.59 / 32.68 / 31.95 µs**, against **45.74 / 35.39 / 32.97 / 32.39 µs** archived. Every parity and graph check passed. Both tensor modes used one FP8 GEMM with their expected quantizer launches. Rowwise added one DtoD copy. An independent M sweep saw that copy at M=1, 17 and 128 and none at 256.

For Part B I rebuilt all candidate families from train calibration and the original seed-1 checkpoint at each size. I scored `had_b16_gptq@top_12_val@fp8_rowwise_dyn` in hardware and FP32 emulation on the full validation split, **2,001,920 scored tokens per cell**. This exercises the checkpoint and deployment path without another scored test opening.

| Seed 1 | BF16 validation NLL | Hybrid hardware NLL | Hybrid emulation NLL | Absolute difference | FP8 / FP4 GEMMs per probe |
|---|---:|---:|---:|---:|---:|
| 50m | 5.358245604727274 | 5.3641342846024065 | 5.3641615474925315 | 0.0000272628901 | 12 / 48 |
| 120m | 4.615535950233869 | 4.6248953675370075 | 4.6246678681629700 | 0.0002274993740 | 12 / 48 |

Both hardware and emulation NLLs, all six reconstructed GPTQ digests and both complete kernel maps matched. Live replay coverage was two full-validation cells and one Part A timing shape. The full remaining score/timing grid was audited from retained data.

Additional CUDA probes established the following boundaries.

- All 54 finite shape/dtype/mode combinations in the appendix matched for both code and scale. These include non-power-of-two K, masked last rows, K=8201/8193, 2,105,601 elements (over 256 base 1,024-element blocks), all-zero rows, signed zero, subnormal and maximum finite magnitudes. Empty M worked. Finite negative views and rowwise K=0 are the exceptions described above. NaN/Inf produced mode-dependent differences outside the documented finite-input contract.
- The public quantizer rejected strided, transposed and 3-D inputs. The layer handled noncontiguous 3-D activations by copying. PyTorch rejected constructing a negative-stride CUDA tensor. A lazy negative view is a separate case. Non-multiple-of-16 N or K was rejected at construction. All three output dtypes worked on the tested aligned shape.
- Buffer checks rejected wrong dtype, shape, stride, mixed device, missing active scale, a negative scale view, a Tensor subclass, a shadowed active scale and a complex conjugate buffer. Real floating-point `conj()` has no conjugate bit. Ordinary reload repaired the tested strided, inference, subclass, missing-scale, shadowed-scale and wrong-scale-device cases. Existing and new checks confirmed FP32 scales and uint8 weights through dtype/device conversions.
- For ordinary buffers, a grad-enabled activation produced an output without an activation gradient. Making the weight scale require a gradient produced a grad-tracked result, then backward reported `derivative for aten::_scaled_mm is not implemented`. Inference mode and CUDA BF16 autocast gave bit-identical forward outputs. Treat this as an inference layer.
- Four host threads, each with its own CUDA stream, shared one warmed layer. Two received the same activation and two received distinct activations. All 192 calls matched serial output bits. CUPTI plus the sync-debug check found zero forward-region host syncs and zero D2H copies in all modes. These observations apply to the profiled warmed shapes.
- Default `torch.compile` produced bit-exact outputs on the tested shape with graph breaks permitted. `fullgraph=True` raised `Unsupported: torch.* op returned non-Tensor` for all modes. The canonical compiled comparator is BF16. A mixed census counted one FP8 emulator, seven BF16 block linears, and two other modules for a damaged FP8 layer and a plain FP32 linear. The offset-buffer defect above also affects census because it trusts `buffers_valid()`.

## Offline negative controls

On the unchanged canonical file, both the hash pin and validator passed. I then changed deep copies in memory. The source files stayed intact.

| Perturbation | Observed result |
|---|---|
| Changed pooled retention to 10²⁰, inserted NaN/Inf, changed primary mode, corrupted receipt timestamp or removed caveats | Rejected in canonical and synthetic modes |
| Changed a pinned C6-03 comparator NLL | Rejected in canonical mode |
| Doubled the canonical FP8 launch count | Rejected separately in Parts A, B and C |
| Validated the canonical payload with `canonical=False` | Rejected at the canonical flags |
| Doubled a synthetic launch count | Parts A and C accepted the synthetic ceiling. Part B rejected the single-field mutation at the derived hardware summary. The synthetic exception did not transfer to canonical data. |
| Changed the stall threshold in the protocol or forged the derived maximum relative IQR | Rejected |
| Inserted large events into five Part C rounds and correctly regenerated the dependent records | Accepted **with a visible five-round stall flag and caveat**. The rule diagnoses contaminated cells. It does not veto publication. |
| Removed raw CUPTI, falsified a GPTQ digest, inserted a negative norm, removed calibration or made both final-read copies negative | Accepted as detailed in the findings |

The canonical SHA-256 distinguishes all of these altered copies. The pin detects byte changes after publication. The producer also relies on the validator before that pin exists.

## Reproduction

Run the following in a checkout of the audited result on bazzite. The Python blocks below are standalone scripts. The shell extracts them into private scratch. Execute GPU scripts serially. The checks use the authoritative paths and producer receipt read-only. The alignment regression checks acceptance using metadata only. Results of the earlier isolated GEMM calls are recorded in the findings.

```bash
set -eu
umask 077
task_tmp=$(mktemp -d "$HOME/tmp/pi-c604-recheck.XXXXXX")
trap 'test ! -d "$task_tmp" || rm -r -- "$task_tmp"' EXIT
export TMPDIR="$task_tmp" TMP="$task_tmp" TEMP="$task_tmp" PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor" MPLCONFIGDIR="$task_tmp/mpl"
P=/home/ryan/Documents/projects/ai/.venv/bin/python
git log -3 --format=%H db60660
git diff --name-only 70f438b db60660
sha256sum results/cycle6_c6_04_selective_fp8_hybrid.json
"$P" - "$task_tmp" <<'PY'
import re,sys
from pathlib import Path
report=Path('audits/AUDIT_cycle6_c6_04_gpt62_astra.md').read_text()
for name,code in re.findall(r'<summary>(\w+\.py)</summary>\n\n```python\n(.*?)\n```',report,re.S):
    (Path(sys.argv[1])/name).write_text(code+'\n')
PY
/home/ryan/Documents/projects/ai/.venv/bin/pytest -q tests/test_c6_04_selective_fp8_hybrid.py
for script in reconstruct validate claims replay shapes edges guard compile_probe; do
    "$P" "$task_tmp/$script.py"
done
```

When reproducing from the code/result commit, supply this audit report from the audit branch for extraction. The synthetic validator test reads the shakedown produced by pytest under the fresh scratch root. Reproduce with the default pytest temporary naming on this host.

<details>
<summary>reconstruct.py</summary>

```python
import hashlib, itertools, json, math, subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from statistics import geometric_mean, mean, stdev

def read(pattern):
    return json.loads(next(Path('results').glob(pattern)).read_text())

j, prev = read('*c6_04*.json'), read('*c6_03*.json')
for path, pin in j['pinned_inputs'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == pin
    assert hashlib.sha256(subprocess.check_output(['git','show','ded3730:'+path])).hexdigest() == pin
print('pins',len(j['pinned_inputs']))
def eq(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-11)

def timings(label,rows,orders,limit):
    methods=list(rows)
    n=len(methods); reps=len(orders)//n
    assert all(sorted(o)==sorted(methods) for o in orders)
    assert all(set(Counter(col).values())=={reps} for col in zip(*orders))
    carry=Counter(pair for o in orders for pair in zip(o,o[1:]))
    assert len(carry)==n*(n-1) and set(carry.values())=={reps}
    stats={}; flags=[]; maxrel=maxround=0
    for name,rec in rows.items():
        events=np.array(rec['gpu']['event_samples_ms'])
        means=events.mean(axis=1)
        eq(means,rec['gpu']['samples_ms'])
        for arr,record in [(means,rec['gpu']), (rec['wall']['samples_ms'],rec['wall'])]:
            q=np.percentile(arr,[25,50,75])
            eq([q[1],q[2]-q[0],np.min(arr),np.max(arr),np.mean(arr)],
               [record[k] for k in ['median_ms','iqr_ms','min_ms','max_ms','mean_ms']])
        med=float(np.median(means)); iqr=float(np.ptp(np.percentile(means,[25,75])))
        hits=int((events>max(.100,3*np.median(events))).any(axis=1).sum())
        maxrel=max(maxrel,iqr/med); maxround=max(maxround,hits)
        if iqr/med>limit or hits>=5: flags.append(name)
        stats[name]=(med,iqr)
    print('timing',label,'max rel IQR',round(maxrel,6),'max stall rounds',maxround,'flags',flags)
    return stats

speed={}; checks=0; counts=Counter()
for r in j['part_a']['shapes']:
    ss=timings((r['m'],r['n'],r['k']),r['cuda_graph'],r['williams_orders'],.15)
    for name,(ms,_) in ss.items():
        speed.setdefault(name,[]).append(ss['bf16_cublas'][0]/ms)
        profile=Counter()
        for v in r['kernel_profile'][name].values():
            profile[v['kind']]+=v['count']; eq(v['count']/20,v['launches'])
        assert {k:v/20 for k,v in profile.items()}==r['kernel_kinds'][name]
        counts.update(profile)
    checks+=sum(v for k,v in r['checks'].items() if 'quantizer' in k)
print('A speed', {m:round(geometric_mean(v),6) for m,v in speed.items()},'recorded quantizer checks',checks,'raw counts',counts)
for m,v in speed.items(): eq(geometric_mean(v),j['part_a']['summary'][m]['geomean_speedup_vs_bf16'])
modes=j['protocol']['fp8_modes']; validation={m:[] for m in modes}
exact=weights=fallback=0; kernels=Counter(); maxdiff=0
for u in j['units']:
    old=next(v for v in prev['units'] if (v['preset'],v['seed'])==(u['preset'],u['seed']))
    orig={(r['method'],r['schedule']):r for r in old['grid']}
    for f,c in u['candidates'].items():
        assert c['effective_weights_sha256']==old['candidates'][f]['effective_weights_sha256']; weights+=1
    for split in ['val','test']:
        assert u['bf16'][split]['nll']==old['bf16'][split]['nll']; exact+=1
        for e in u['emulation'][split]:
            score=next(r[split+'_nll'] for r in u['grid'] if r['key']==e['key'])
            eq(score,e['hw_nll']); maxdiff=max(maxdiff,abs(score-e['emulated_nll']))
    for r in u['grid']:
        if r['tier']=='bf16':
            for split in ['val','test']:
                k=split+'_nll'; assert r[k]==orig[r['method'],r['schedule']][k]; exact+=1
        kernels.update(r['kernels'])
        fallback+=r['lt_fallback_layers']+sum(r['census'][k] for k in ['fp8_emulated_modules','emulated_modules','other_modules'])
print('B exact/digests/fp8/fp4/fallback/max gap',exact,weights,kernels['fp8_gemm'],kernels['fp4_gemm'],fallback,maxdiff)

for model,c in j['part_c']['models'].items():
    stats=timings(model,c['timing'],c['williams_orders'],.05)
    g,rep=[stats[n][0] for n in ('bf16_graph','bf16_graph_repeat')]
    eq(abs(g-rep)/g,c['summary']['aa_control']['rel_diff'])
    print('A/A',model,g,rep,abs(g-rep)/g)
    units=[u for u in j['units'] if u['preset']==model]
    if not units:
        assert c['weights']['kind']=='random_rtn' and model not in j['pareto']
        continue
    grids=[{r['key']:r for r in u['grid']} for u in units]
    def nll(key,split):
        if key=='bf16_graph': return np.array([u['bf16'][split]['nll'] for u in units])
        if key=='bf16_compiled': return np.array([u['bf16_compiled'][split]['nll'] for u in units])
        return np.array([r[key][split+'_nll'] for r in grids])
    methods=sorted({r['method'] for r in units[0]['grid'] if r['schedule'] and r['schedule'].startswith('top_')})
    ranked=['top_'+str(k)+'_val' for k in [2,4,6,12]]
    for split in ['val','test']:
        for mode in (modes if split=='val' else ['fp8_rowwise_dyn']):
            sums=[]; by={}
            for method in methods:
                base=nll(method+'@uniform',split)
                den=sum((base-nll(method+'@'+s,split)).sum() for s in ranked)
                num=sum((base-nll(method+'@'+s+'@'+mode,split)).sum() for s in ranked)
                sums.append([num,den]); by[method]=float(num/den)
            num,den=np.sum(sums,axis=0); pool=num/den
            eq(pool,j['analysis']['retention'][model][split][mode]['pooled']['ranked']['retention'])
            if split=='val': validation[mode].append(float(pool))
            else:
                for k,v in by.items(): eq(v,j['summary']['part_b'][model]['test_retention_by_method'][k])
                print('test retention',model,pool,by)
            family=[r for r in units[0]['grid'] if r['tier']==mode and r['schedule'] is not None]
            assert len(family)==28
            entries={e['x']:e[split] for e in j['analysis']['contrasts'][model][split][mode]}
            probs=[]; flips=[]; keys=[]
            for r in family:
                k=r['key']; d=nll(k,split)-nll(k.rsplit('@',1)[0],split)
                mu=d.mean(); sd=d.std(ddof=1); se=sd/math.sqrt(3); t=mu/se
                p=1-abs(t)/math.hypot(t,math.sqrt(2))
                pf=sum(abs(np.dot(d,v))>=abs(sum(d))-1e-14 for v in itertools.product([-1,1],repeat=3))/8
                a=entries[k]
                eq(d,a['diffs']); eq([mu,sd,se,t,p,pf],[a[x] for x in ['mean','sd','se','t','p_two_sided','p_sign_flip']])
                eq([mu-4.30265272975*se,mu+4.30265272975*se],a['ci95'])
                probs.append(p); flips.append(pf); keys.append(k)
            for pp,field in [(probs,'p_holm'),(flips,'p_sign_flip_holm')]:
                idx=np.argsort(pp); adj=np.minimum(1,np.maximum.accumulate(np.array(pp)[idx]*np.arange(28,0,-1)))
                eq(adj,[entries[keys[i]][field] for i in idx])
            if split=='test': print('paired tests',model,sum(e['p_holm']<.05 for e in entries.values()),'min flip',min(flips))
    delta={m:float(np.mean(nll('all_fp8@'+m,'test')-nll('bf16_graph','test'))) for m in modes}
    keys=[r['key'] for r in units[0]['grid'] if r['tier']=='fp8_rowwise_dyn' and r['schedule']]
    base=lambda k:nll(k.split('@')[0]+'@uniform','test')
    ratio=sum((base(k)-nll(k,'test')).sum() for k in keys)/sum((base(k)-nll(k.rsplit('@',1)[0],'test')).sum() for k in keys)
    eq(ratio,j['summary']['part_b'][model]['test_retention_pooled_all_selective'])
    assert all(stats[k][0]<stats[k.rsplit('@',1)[0]][0] and nll(k,'test').mean()>nll(k.rsplit('@',1)[0],'test').mean() for k in keys)
    print('all schedules retention',model,ratio,'FP8 faster with higher NLL',len(keys))
    print('all_fp8 delta',model,delta)
    for k,v in delta.items(): eq(v,j['summary']['part_b'][model]['all_fp8_test_delta_nll'][k])
    keys=[k for k in stats if k!='bf16_graph_repeat']; ys={k:nll(k,'test') for k in keys}
    front=[k for k in sorted(keys,key=lambda k:stats[k][0]) if not any(i!=k and stats[i][0]<=stats[k][0] and ys[i].mean()<=ys[k].mean() and (stats[i][0]<stats[k][0] or ys[i].mean()<ys[k].mean()) for i in keys)]
    assert front==j['pareto'][model]['frontier']
    unresolved=[]
    for fast,slow in zip(front,front[1:]):
        diff=ys[fast]-ys[slow]; se=diff.std(ddof=1)/math.sqrt(3)
        lag=stats[slow][0]-stats[fast][0]<max(stats[slow][1],stats[fast][1])
        nll_tie=abs(diff.mean())<=se
        if lag or nll_tie: unresolved.append((fast,slow,bool(lag),bool(nll_tie)))
    assert unresolved==[(e['faster'],e['slower'],e['latency_sub_iqr'],e['nll_gain_within_se']) for e in j['pareto'][model]['frontier_unresolved_pairs']]
    print('frontier',model,len(front),front,'unresolved',unresolved)
assert max(validation,key=lambda m:min(validation[m]))=='fp8_rowwise_dyn'
print('validation retentions',validation)
```

</details>

<details>
<summary>replay.py</summary>

```python
import json
from pathlib import Path
import torch
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b

root = Path('/home/ryan/Documents/projects/ai')
j = json.loads(b.CANONICAL_OUTPUT.read_text())
p = j['protocol']
device = torch.device('cuda')
b.c503.set_numerics()
b.rq.prime_cupti(device)
flush = torch.empty(4 * torch.cuda.get_device_properties(0).L2_cache_size, device=device, dtype=torch.uint8)
a = b.part_a_shape(device, 16, 4096, 4096, p['timing'], 2, flush, 1, print)
print("A", a['kernel_kinds'], "checks", all(a['checks'].values()), flush=True)
del flush
shards = b.c603.c502.Shards(root / b.DATA_REPO_PATH, verify=False, expected=b.q.EXPECTED_SHA256)
splits = b.c4.SplitLedger(shards.open('train', 'val'))
study = b.Study(p, splits, device, print, j['schedules'])
cell = ('had_b16_gptq','top_12_val','fp8_rowwise_dyn')
key = b.cell_key(*cell)
for u in j['units']:
    if u['seed'] != 1:
        continue
    name = u['preset']
    training = u['training']
    path = root / p['presets'][name]['checkpoint_dir'] / training['checkpoint_file']
    unit = b.Unit(name, 1, b.PRESETS[name], training, path, b.c6_03_unit(name, 1))
    probe = study.probe(unit.config)
    hyb = study._start(unit, 'val')
    study._score(unit, hyb, cell, 'val', probe)
    study._emulate(unit, hyb, cell, 'val')
    row = unit.rows[key]
    old = next(r for r in u['grid'] if r['key'] == key)
    e = unit.rec['emulation']['val'][0]
    other = next(r for r in u['emulation']['val'] if r['key'] == key)
    print(name, 'tokens',row['val_tokens'],'bf16',unit.rec['bf16']['val']['nll'],'hw',row['val_nll'],
          'emu',e['emulated_nll'],'diff',e['abs_diff'],'kernels',row['kernels'],'matches',
          row['val_nll'] == old['val_nll'], e['emulated_nll'] == other['emulated_nll'],
          row['kernels'] == old['kernels'], 'weights', [c['matches_c6_03'] for c in unit.rec['candidates'].values()], flush=True)
    del hyb, unit
    torch.cuda.empty_cache()
```

</details>

<details>
<summary>shapes.py</summary>

```python
import torch
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b, fp8_blackwell as f
device=torch.device('cuda'); b.c503.set_numerics(); b.rq.prime_cupti(device)
for M,N,K in b.CANONICAL['part_a']['shapes']:
    x,w,_=b.c602._inputs(device,M,N,K,1)
    del w,_
    out=[]
    for mode in f.MODES:
        scale=f.static_scale(x.float().abs().amax()) if mode==f.TENSOR_STATIC else None
        a,s=f.quantize_activation(x,mode,scale); v,t=f.quantize_activation_ref(x,mode,scale)
        out.append((torch.equal(a.view(torch.uint8),v.view(torch.uint8)),torch.equal(s.view(torch.int32),t.view(torch.int32))))
    print(M,N,K,out,flush=True)
m=f.FP8Linear.from_weight(torch.randn(64,64,device=device),f.ROWWISE)
for M in [1,17,128,256]:
    x=torch.randn(M,64,device=device)
    try:
        y=m(x)
        print('rowwise',M,tuple(y.shape),b.kernel_counts(m,x),flush=True)
    except RuntimeError as e: print('rowwise',M,type(e).__name__,str(e).splitlines()[0])
```

</details>

<details>
<summary>edges.py</summary>

```python
import copy, itertools, threading, warnings
from concurrent.futures import ThreadPoolExecutor
import torch
from research.quant_ptq import fp8_blackwell as f
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b

torch.manual_seed(13)
dev='cuda'
def make(mode):
    w=torch.randn(64,64,device=dev)
    return f.FP8Linear.from_weight(w,mode,torch.tensor(.02,device=dev) if mode==f.TENSOR_STATIC else None)
def parity(x,mode,scale=None):
    a,s=f.quantize_activation(x,mode,scale)
    v,t=f.quantize_activation_ref(x,mode,scale)
    return torch.equal(a.view(torch.uint8),v.view(torch.uint8)),torch.equal(s.view(torch.int32),t.view(torch.int32))
def attempt(label,fn):
    try: print(label,fn(),flush=True)
    except Exception as e: print(label,type(e).__name__,str(e).splitlines()[0][:170],flush=True)

for dtype in [torch.float16,torch.bfloat16,torch.float32]:
    for shape in [(1,19),(7,97),(9,8201),(257,8193),(0,64),(0,0)]:
        x=torch.randn(*shape,device=dev,dtype=dtype)
        if x.numel():
            x[0]=0
            if x.shape[0]>1:
                x[1,:6]=torch.tensor([torch.finfo(dtype).max, -torch.finfo(dtype).max,torch.finfo(dtype).tiny,
                                      -torch.finfo(dtype).tiny/2, -0., 0.],device=dev,dtype=dtype)
        for m in f.MODES:
            s=torch.tensor(.01,device=dev) if m==f.TENSOR_STATIC else None
            a,v=parity(x,m,s)
            if not a or not v: print('FINITE MISMATCH',dtype,shape,m,a,v)
print('finite matrix completed',flush=True)
x=torch.randn(17,64,device=dev)
for m in f.MODES:
    layer=make(m); s=layer.input_scale
    for label,xx in [('neg_view',torch._neg_view(x)),('inf',x.clone().fill_(float('inf'))),('nan',x.clone().fill_(float('nan'))),
                     ('empty K',x[:,:0].contiguous()),('transpose',x.T),('3D',x[None]),('strided',x[:,::2])]:
        attempt((m,label),lambda:parity(xx,m,s))
    attempt((m,'forward neg'),lambda:torch.equal(layer(torch._neg_view(x)),layer(-x)))
    attempt((m,'3D'),lambda:torch.equal(layer(x[None])[0],layer(x)))
    attempt((m,'non-contiguous 3D'),lambda:torch.equal(layer(x.repeat(2,1,1).transpose(0,1)),layer(x.repeat(2,1,1).transpose(0,1).contiguous())))
    attempt((m,'empty'),lambda:tuple(layer(x[:0]).shape))
    attempt((m,'requires grad x'),lambda:layer(x.detach().requires_grad_()).requires_grad)
    with torch.amp.autocast('cuda',dtype=torch.bfloat16): y=layer(x)
    print(m,'autocast exact',torch.equal(y,layer(x)))
    with torch.inference_mode(): y=layer(x)
    print(m,'inference exact',torch.equal(y,layer(x)))
    for conv in [lambda l:l.bfloat16(), lambda l:l.half(), lambda l:l.float(), lambda l:l.cpu(), lambda l:l.cuda()]:
        conv(layer); assert layer.weight_scale.dtype==torch.float32 and layer.weight_scale.device==layer.weight_bytes.device
    attempt((m,'post moves'),lambda:torch.equal(layer(x),y))
attempt('negative stride',lambda:x.as_strided(x.shape,(-64,1)))
for n,k in [(64,63),(63,64)]:
    attempt(('alignment',n,k),lambda:f.FP8Linear.from_weight(torch.ones(n,k,device=dev),f.ROWWISE))
for dstmode,srcmode in itertools.product([f.TENSOR_DYN,f.TENSOR_STATIC],repeat=2):
    for strict,assign in itertools.product([True,False],repeat=2):
        dst=make(dstmode); src=make(srcmode)
        snap={k:v.clone() for k,v in dst.named_buffers()}; ptr=dst.weight_bytes.data_ptr()
        try: msg=str(dst.load_state_dict(src.state_dict(),strict=strict,assign=assign))
        except Exception as e: msg=type(e).__name__
        print('reload',dstmode,srcmode,strict,assign,msg,'changed',[k for k,v in dst.named_buffers() if not torch.equal(snap[k],v)],'sameptr',ptr==dst.weight_bytes.data_ptr())
for strict,assign in itertools.product([True,False],repeat=2):
    dst=make(f.TENSOR_STATIC); src=make(f.TENSOR_STATIC); sd=src.state_dict(); sd['input_scale']=sd['input_scale'].half()
    before={k:t.clone() for k,t in dst.named_buffers()}
    try: dst.load_state_dict(sd,strict=strict,assign=assign)
    except ValueError: assert all(torch.equal(before[k],v) for k,v in dst.named_buffers())
    else: raise AssertionError('wrong dtype accepted')
for label,damage in [('neg',lambda t:torch._neg_view(t)),('none',lambda t:None),('subclass',lambda t:torch.nn.Parameter(t)),('cpu',lambda t:t.cpu()),('shape',lambda t:t[:2])]:
    l=make(f.ROWWISE); sd={k:v.clone() for k,v in l.state_dict().items()}
    l._buffers['weight_scale']=damage(l.weight_scale)
    print('buffer',label,l.buffers_valid())
    l.load_state_dict(sd); print('repaired',l.buffers_valid())
l=make(f.ROWWISE); sd=copy.deepcopy(l.state_dict())
del l._buffers['weight_scale']; l.__dict__['weight_scale']=sd['weight_scale']
print('missing+shadow',l.buffers_valid()); l.load_state_dict(sd); print('repaired',l.buffers_valid())
print('real conjugate is_conj',l.weight_scale.conj().is_conj())
l._buffers['weight_scale']=l.weight_scale.to(torch.complex64).conj(); print('complex conjugate valid',l.buffers_valid()); l.load_state_dict(sd)
l.weight_scale.requires_grad_(); attempt('grad scale',lambda:(l.buffers_valid(),l(x).requires_grad))
l=make(f.ROWWISE); s=make(f.ROWWISE).state_dict(); s['weight_bytes']=s['weight_bytes'].t()
l.load_state_dict(s,assign=True); print('assigned transpose valid',l.buffers_valid())
l=make(f.TENSOR_DYN); l.__dict__['input_scale']=torch.tensor(.5); print('dynamic shadow',l.buffers_valid())
l=make(f.TENSOR_STATIC); sd=copy.deepcopy(l.state_dict()); sd['input_scale'].fill_(.125)
l._buffers['input_scale']=l.weight_scale
l.load_state_dict(sd)
print('aliased static',l.buffers_valid(),l.weight_scale.item(),sd['weight_scale'].item(),l.input_scale.item())
# A 3-D reshape can allocate before the buffer guard.
l=make(f.ROWWISE); z=torch.rand(3,5,64,device=dev).transpose(0,1); l._buffers['weight_scale']=None
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
    try: l(z)
    except RuntimeError: pass
    torch.cuda.synchronize()
print('launches before rejection',[e.name[:100] for e in p.events() if e.device_type.name=='CUDA'])
for m in f.MODES:
    l=make(m); xs=[x,x,x*.7,x*1.1]; expected=[l(z) for z in xs]
    streams=[torch.cuda.Stream() for _ in xs]; torch.cuda.synchronize()
    barrier=threading.Barrier(len(xs))
    def worker(i):
        with torch.cuda.stream(streams[i]):
            barrier.wait(); out=[l(xs[i]) for _ in range(16)]
            streams[i].synchronize()
            return all(torch.equal(v,expected[i]) for v in out)
    with ThreadPoolExecutor(4) as pool: print('threads',m,list(pool.map(worker,range(4))))
    print('sync',m,b._sync_free(lambda:l(x)))
```

</details>

<details>
<summary>guard.py</summary>

```python
import torch
from research.quant_ptq import fp8_blackwell as f
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
w=torch.eye(64,device='cuda'); x=torch.ones(17,64,device='cuda')
m=f.FP8Linear.from_weight(w,f.TENSOR_DYN)
s=f.FP8Linear.from_weight(-w,f.TENSOR_STATIC,torch.tensor(.1,device='cuda'))
m(x); out={}
g=b.e2e.capture(lambda:out.update(y=m(x)))
g(); before=out['y'].clone(); p=m.weight_bytes.data_ptr()
try: m.load_state_dict(s.state_dict(),strict=True)
except RuntimeError as e: print('rejected',str(e).splitlines()[-1])
g(); print('sameptr',m.weight_bytes.data_ptr()==p,'captured value',before[0,0].item(),'->',out['y'][0,0].item())
# Check this layout using metadata only, without calling the GEMM.
for mode in f.MODES:
    m=f.FP8Linear.from_weight(w,mode,torch.tensor(.1,device='cuda') if mode==f.TENSOR_STATIC else None)
    state=m.state_dict()
    raw=torch.empty(w.numel()+1,dtype=torch.uint8,device='cuda')
    state['weight_bytes']=raw[1:].view(w.shape).copy_(state['weight_bytes'])
    m.load_state_dict(state,assign=True)
    print(mode,'assigned offset',m.weight_bytes.data_ptr()%16,'valid',m.buffers_valid())
```

</details>

<details>
<summary>compile_probe.py</summary>

```python
import torch
from research.quant_ptq import fp8_blackwell as f
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
from research.polar_opt import harness_tier2_real as h
from research.quant_ptq import micro_rotated_ptq as q
import runpy
helpers=runpy.run_path('tests/test_c6_04_selective_fp8_hybrid.py')
model,_=helpers['_model']()
mods=q.quantized_linears(model); names=sorted(mods)
bad=f.FP8Linear.from_linear(mods[names[0]],f.ROWWISE); bad._buffers['weight_scale']=None
f32=mods[names[1]].float()
emu=f.EmulatedFP8Linear(f.FP8Linear.from_linear(mods[names[2]],f.TENSOR_DYN))
b.e2e._swap(model,{names[0]:bad,names[1]:f32,names[2]:emu})
print('census',f.module_census(model),flush=True)
x=torch.randn(17,64,device='cuda')
for mode in f.MODES:
    scale=torch.tensor(.01,device='cuda') if mode==f.TENSOR_STATIC else None
    layer=f.FP8Linear.from_weight(torch.randn(64,64,device='cuda'),mode,scale)
    with torch.inference_mode():
        ref=layer(x)
        for full in [True,False]:
            torch._dynamo.reset()
            try:
                out=torch.compile(layer,fullgraph=full)(x)
                print('compile',mode,full,'exact',torch.equal(out,ref),flush=True)
            except Exception as e: print('compile',mode,full,type(e).__name__,str(e).splitlines()[0][:240],flush=True)
```

</details>

<details>
<summary>validate.py</summary>

```python
import copy, json, os, hashlib
from pathlib import Path
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
j=json.loads(b.CANONICAL_OUTPUT.read_text())
root=Path('/home/ryan/Documents/projects/ai')
producer=Path('/home/ryan/.t3/worktrees/ai/t3-4ddfa866-5865feb1f3a90166/artifacts')
for f in sorted(producer.glob('c6_04*')): print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
dirs={k:root/v['checkpoint_dir'] for k,v in j['protocol']['presets'].items()}
print('external default',b.verify_external_evidence(j))
print('external explicit',b.verify_external_evidence(j,log_path=producer/'c6_04_test_access_log.jsonl',checkpoint_dirs=dirs))
for k,v in j['data']['splits'].items():
    data=root/j['data']['directory']/(k+'.bin')
    with data.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==v['sha256']
print('external shards match')
shake=json.loads(next(Path(os.environ['TMPDIR']).glob('pytest-of-*/pytest-0/c6_040/shakedown.json')).read_text())
def mutations(p):
    a=p['part_a']['shapes'][0]; mode='fp8_rowwise_dyn'
    c=next(iter(p['part_c']['models'].values()))
    name=next(iter(p['protocol']['presets'])); row=next(r for r in p['units'][0]['grid'] if r['tier']==mode)
    raw=a['kernel_profile'][mode]; gemm=next(k for k in raw if raw[k]['kind']=='fp8_gemm')
    yield 'retention',p['summary']['part_b'][name],'test_retention_pooled_ranked',1e20
    for v in [float('nan'),float('inf'),-1.0]:
        yield 'rel_l2 '+str(v),a['errors'][mode],'rel_l2_vs_fp32_emulation',v
    yield 'stall flag',p['summary']['timing_anomalies'],'max_rel_iqr',-1
    yield 'stall threshold injection',p['protocol'],'STALL_REL_IQR',1e20
    yield 'A twice',a['kernel_kinds'][mode],'fp8_gemm',2.0
    yield 'B twice',row['kernels'],'fp8_gemm',2*row['kernels']['fp8_gemm']
    yield 'C twice',c['kernel_kinds_per_forward'][row['key']],'fp8_gemm',2*c['kernel_kinds_per_forward'][row['key']]['fp8_gemm']
    yield 'A raw count',raw[gemm],'count',-50000
    yield 'A raw profile erased',a,'kernel_profile',{}
    yield 'A GEMM extra BF16',a['kernel_kinds']['fp8_gemm_only_tensor'],'gemm',10
    yield 'primary',p['fp8_mode_selection'],'primary','fp8_tensor_dyn'
    yield 'malformed opening',p['data']['test_access']['this_opening'],'timestamp','bad'
    yield 'invalid end ledger',p['scoring_ledger']['split_reads_end'],'test',-111
    if p['canonical']:
        comp=p['units'][0]['c6_03']['rows']
        yield 'C6-03',next(iter(comp.values())),'test',5
    yield 'missing caveats',p,'caveats',[]
for original,canonical in [(j,True),(shake,False),(j,False)]:
    print('payload',original['canonical'],'argument',canonical,flush=True)
    p=copy.deepcopy(original)
    for name,target,key,value in mutations(p):
        sentinel=object(); old=target.get(key,sentinel); target[key]=value
        try: b.validate_results(p,canonical=canonical)
        except ValueError as e: print(name,'REJECT',str(e)[:100])
        else: print(name,'ACCEPT')
        finally:
            if old is sentinel: del target[key]
            else: target[key]=old
```

</details>

<details>
<summary>claims.py</summary>

```python
import copy,json,numpy as np
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
j=json.loads(b.CANONICAL_OUTPUT.read_text())
def removed_scores():
    us=[{'preset':u['preset'],'seed':u['seed'],'grid':[{k:r[k] for k in ['key','val_nll']} for r in u['grid']]} for u in j['units']]
    print('selector only val+keys',b.select_primary(us,j['protocol'],j['part_a']['summary'])==j['fp8_mode_selection'])
removed_scores()
def probe(name,fn):
    p=copy.deepcopy(j)
    fn(p)
    try: b.validate_results(p,canonical=True)
    except ValueError as e: print(name,'REJECT',e)
    else: print(name,'ACCEPT')
def digest(p):
    u=p['units'][1]
    c=next(iter(u['candidates'].values()))
    c['effective_weights_sha256']='0'*64
    print('candidate',u['preset'],u['seed'],'prior',c['c6_03_effective_weights_sha256'])
probe('wrong GPTQ digest non-timed seed',digest)
def ledger(p):
    for r in [p['scoring_ledger'],p['summary']['scoring_ledger']]:
        r['split_reads_end']['test']=-111
probe('negative test reads both copies',ledger)
def cal(p): p['calibration'].clear()
probe('calibration records removed',cal)
def stall(p):
    c=p['part_c']['models']['50m']['timing']['bf16_graph_repeat']
    for row in c['gpu']['event_samples_ms'][:5]: row[0]*=5
    ev=c['gpu']['event_samples_ms']; vals=[float(np.mean(x)) for x in ev]
    rec=c['gpu']
    rec.update(samples_ms=vals,median_ms=float(np.median(vals)),mean_ms=float(np.mean(vals)),
               min_ms=min(vals),max_ms=max(vals),iqr_ms=float(np.ptp(np.percentile(vals,[25,75]))))
    p['part_c']['models']['50m']['summary']=b.summarize_part_c_model(p['part_c']['models']['50m'],p['protocol'])
    p['pareto']=b.pareto(p); p['summary']=b.summarize(p); p['caveats']=b.caveats(p)
    print('flagged after five injected stalls',p['summary']['timing_anomalies']['flagged'])
probe('declared stall after honest recomputation',stall)
```

</details>

<details>
<summary>Additional dtype, missing-buffer and autograd probes</summary>

```python
import torch
from research.quant_ptq import fp8_blackwell as f
torch.manual_seed(41)
w=torch.randn(64,64,device="cuda")
x=torch.randn(17,64,device="cuda")
for mode in f.MODES:
    s=torch.tensor(.1,device='cuda') if mode==f.TENSOR_STATIC else None
    for dtype in f.INPUT_DTYPES:
        try:
            m=f.FP8Linear.from_weight(w,mode,s,out_dtype=dtype); y=m(x); print(mode,dtype,y.dtype,flush=True)
        except RuntimeError as e: print(mode,dtype,type(e).__name__,str(e).splitlines()[0],flush=True)
m=f.FP8Linear.from_weight(w,f.ROWWISE)
sd={k:t.clone() for k,t in m.state_dict().items()}; m._buffers['weight_bytes']=None
m.load_state_dict(sd); print('missing byte buffer reload device',m.weight_bytes.device,m.weight_scale.device)
m=f.FP8Linear.from_weight(w,f.TENSOR_STATIC,torch.tensor(.1,device='cuda'))
y=m(x); zs=torch._neg_view(-m.input_scale)
a,s=f.quantize_activation(x,f.TENSOR_STATIC,zs); v,_=f.quantize_activation_ref(x,f.TENSOR_STATIC,zs)
print('logically positive static scale lazy neg codes equal',torch.equal(a.view(torch.uint8),v.view(torch.uint8)))
m.weight_scale.requires_grad_()
try: m(x).sum().backward(); print('scale grad',m.weight_scale.grad)
except Exception as e: print('backward',type(e).__name__,str(e).splitlines()[0])
```

</details>

<details>
<summary>Independent calculation output</summary>

```text
pins 10
timing (16, 4096, 4096) max rel IQR 0.042955 max stall rounds 0 flags []
timing (128, 4096, 4096) max rel IQR 0.036548 max stall rounds 0 flags []
timing (1024, 512, 1408) max rel IQR 0.061549 max stall rounds 1 flags []
timing (1024, 1408, 512) max rel IQR 0.02975 max stall rounds 0 flags []
timing (1024, 768, 2048) max rel IQR 0.021228 max stall rounds 0 flags []
timing (1024, 2048, 768) max rel IQR 0.022324 max stall rounds 0 flags []
timing (1024, 4096, 4096) max rel IQR 0.007845 max stall rounds 0 flags []
timing (2048, 8192, 8192) max rel IQR 0.009189 max stall rounds 0 flags []
A speed {'bf16_cublas': 1.0, 'fp8_rowwise_dyn': 1.300351, 'fp8_tensor_dyn': 1.476466, 'fp8_tensor_static': 1.57072, 'fp8_gemm_only_tensor': 1.790643, 'fp8_gemm_only_rowwise': 1.501752, 'nvfp4_had_b16': 2.057893, 'nvfp4_had_b16_static_gs': 2.246521} recorded quantizer checks 24 raw counts Counter({'fp8_gemm': 800, 'fp8_quant': 480, 'quant': 320, 'fp4_gemm': 320, 'gemm': 160, 'fp8_amax': 160, 'amax': 160, 'memcpy': 80})
B exact/digests/fp8/fp4/fallback/max gap 396 18 4824 36768 0 0.00022749937403787612
timing 50m max rel IQR 0.007701 max stall rounds 0 flags []
A/A 50m 14.56186408996582 14.569889640808107 0.0005511348542126193
test retention 50m 0.8939529931836763 {'had_b16_gptq': 0.8998640534658717, 'had_b16_gptq_static': 0.8952977689618974, 'shared_cross_full_butterfly_b16_gptq': 0.8863804225609851, 'shared_kron_hadamard_full_gptq': 0.8931209974485462}
paired tests 50m 1 min flip 0.25
all schedules retention 50m 0.8898442460684363 FP8 faster with higher NLL 28
all_fp8 delta 50m {'fp8_rowwise_dyn': 0.001358529735616602, 'fp8_tensor_dyn': 0.0015173357162566365, 'fp8_tensor_static': 0.0015519373773775769}
frontier 50m 13 ['had_b16_gptq_static@uniform', 'had_b16_gptq_static@top_2_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_2_val', 'had_b16_gptq_static@top_4_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_6_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_4_val', 'had_b16_gptq_static@first_last_blocks_bf16@fp8_rowwise_dyn', 'had_b16_gptq_static@top_6_val', 'had_b16_gptq_static@top_12_val@fp8_rowwise_dyn', 'had_b16_gptq@top_12_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_12_val', 'had_b16_gptq@top_12_val', 'bf16_compiled'] unresolved [('had_b16_gptq_static@top_2_val', 'had_b16_gptq_static@top_4_val@fp8_rowwise_dyn', True, False), ('had_b16_gptq_static@top_6_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_4_val', False, True), ('had_b16_gptq_static@first_last_blocks_bf16@fp8_rowwise_dyn', 'had_b16_gptq_static@top_6_val', True, False), ('had_b16_gptq_static@top_6_val', 'had_b16_gptq_static@top_12_val@fp8_rowwise_dyn', True, False), ('had_b16_gptq_static@top_12_val@fp8_rowwise_dyn', 'had_b16_gptq@top_12_val@fp8_rowwise_dyn', False, True), ('had_b16_gptq_static@top_12_val', 'had_b16_gptq@top_12_val', False, True)]
timing 120m max rel IQR 0.008867 max stall rounds 0 flags []
A/A 120m 12.844956731796266 12.861975908279419 0.0013249695455200554
test retention 120m 0.8846241287475006 {'had_b16_gptq': 0.8851695938342843, 'had_b16_gptq_static': 0.8863777175252596, 'shared_cross_full_butterfly_b16_gptq': 0.8797826922224934, 'shared_kron_hadamard_full_gptq': 0.8868496881781803}
paired tests 120m 8 min flip 0.25
all schedules retention 120m 0.8826710862527299 FP8 faster with higher NLL 28
all_fp8 delta 120m {'fp8_rowwise_dyn': 0.0017713682503804524, 'fp8_tensor_dyn': 0.0018877384910442885, 'fp8_tensor_static': 0.0019503518733010594}
frontier 120m 13 ['had_b16_gptq_static@uniform', 'had_b16_gptq_static@top_2_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_2_val', 'had_b16_gptq_static@top_4_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_6_val@fp8_rowwise_dyn', 'had_b16_gptq_static@first_last_blocks_bf16@fp8_rowwise_dyn', 'had_b16_gptq_static@top_12_val@fp8_rowwise_dyn', 'had_b16_gptq@top_12_val@fp8_rowwise_dyn', 'had_b16_gptq_static@top_12_val', 'all_fp8@fp8_tensor_static', 'all_fp8@fp8_tensor_dyn', 'all_fp8@fp8_rowwise_dyn', 'bf16_compiled'] unresolved [('had_b16_gptq_static@top_2_val', 'had_b16_gptq_static@top_4_val@fp8_rowwise_dyn', True, False), ('all_fp8@fp8_tensor_dyn', 'all_fp8@fp8_rowwise_dyn', False, True)]
timing w2048_6l max rel IQR 0.009735 max stall rounds 0 flags []
A/A w2048_6l 17.626542282104495 17.625981044769286 3.1840466849725375e-05
validation retentions {'fp8_rowwise_dyn': [0.8778851223760513, 0.8828560863586309], 'fp8_tensor_dyn': [0.8897277079386053, 0.867964008326857], 'fp8_tensor_static': [0.8851879493435589, 0.8688932515030304]}
```

</details>

<details>
<summary>Live replay output</summary>

```text
  A (   16, 4096, 4096) graph us: bf16_cublas 46.11 fp8_rowwise_dyn 35.59 fp8_tensor_dyn 32.68 fp8_tensor_static 31.95 fp8_gemm_only_tensor 31.57 fp8_gemm_only_rowwise 35.13 nvfp4_had_b16 27.80 nvfp4_had_b16_static_gs 26.73
A {'bf16_cublas': {'gemm': 1.0}, 'fp8_rowwise_dyn': {'fp8_gemm': 1.0, 'fp8_quant': 1.0, 'memcpy': 1.0}, 'fp8_tensor_dyn': {'fp8_amax': 1.0, 'fp8_gemm': 1.0, 'fp8_quant': 1.0}, 'fp8_tensor_static': {'fp8_gemm': 1.0, 'fp8_quant': 1.0}, 'fp8_gemm_only_tensor': {'fp8_gemm': 1.0}, 'fp8_gemm_only_rowwise': {'fp8_gemm': 1.0, 'memcpy': 1.0}, 'nvfp4_had_b16': {'amax': 1.0, 'fp4_gemm': 1.0, 'quant': 1.0}, 'nvfp4_had_b16_static_gs': {'fp4_gemm': 1.0, 'quant': 1.0}} checks True
50m tokens 2001920 bf16 5.358245604727274 hw 5.3641342846024065 emu 5.3641615474925315 diff 2.7262890125001604e-05 kernels {'amax': 48, 'fp4_gemm': 48, 'fp8_gemm': 12, 'fp8_quant': 12, 'gemm': 13, 'other': 290, 'quant': 48, 'scale_product': 12} matches True True True weights [True, True, True]
120m tokens 2001920 bf16 4.615535950233869 hw 4.6248953675370075 emu 4.62466786816297 diff 0.00022749937403787612 kernels {'amax': 48, 'fp4_gemm': 48, 'fp8_gemm': 12, 'fp8_quant': 12, 'gemm': 13, 'other': 290, 'quant': 48, 'scale_product': 12} matches True True True weights [True, True, True]
```

</details>

<details>
<summary>Captured graph and metadata checks</summary>

```text
rejected 	Unexpected key(s) in state_dict: "input_scale".
sameptr True captured value 1.0 -> -1.0
fp8_rowwise_dyn assigned offset 1 valid True
fp8_tensor_dyn assigned offset 1 valid True
fp8_tensor_static assigned offset 1 valid True
```

</details>

<details>
<summary>Additional validator results</summary>

```text
selector only val+keys True
candidate 50m 2 prior bc1e1b44fcfca14a72170161328e832f45ba2a70c548d83edfbbe9bc5fbbe7b8
wrong GPTQ digest non-timed seed ACCEPT
negative test reads both copies ACCEPT
calibration records removed ACCEPT
flagged after five injected stalls [{'model': '50m', 'method': 'bf16_graph_repeat', 'median_ms': 14.5708447933197, 'iqr_ms': 0.0949201345443722, 'rel_iqr': 0.00651438786774328, 'event_median_ms': 14.490800380706787, 'stall_rounds': 5}]
declared stall after honest recomputation ACCEPT
```

</details>

At the end of the GPU work, five successive samples returned 0% GPU utilization. The GPU process list matched the desktop workload present at the start. No audit, pytest, checkpoint or compiler process retained a GPU context.
