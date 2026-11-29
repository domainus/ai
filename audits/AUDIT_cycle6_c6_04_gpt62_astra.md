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
