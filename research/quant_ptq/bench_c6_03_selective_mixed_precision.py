"""Cycle 6 C6-03: selective mixed-precision NVFP4 W4A4 layer placement and a shared gate/up cross-block mix (RTX 5080).

Part A  Per-layer hardware W4A4 sensitivity on val.bin, for six trained checkpoints (50m: the three C6-01
        ``ab/muon_ss3_54`` seeds; 120m: the three preserved C5-03 baselines). Weights are ``hadamard_b16_gptq``
        (FP64 Hessians, damp 0.01, the C6-01 calibration draw) in ``FastNVFP4Linear``. For each of the 60 block
        linears: the NLL with only that layer left in BF16 (from all-W4A4) and with only that layer in W4A4
        (from BF16). The pooled three-seed gain of keeping a layer in BF16 ranks the layers per model.
Part B  Schedules frozen from that ranking before any test.bin token is read: BF16-retention budgets
        (top-k by val gain), two structural baselines (every ``down``; the first and last block) and a negative
        control (the k least sensitive layers). Every schedule is scored for ``had_b16_gptq`` (dynamic and static
        activation scale) and for the two C6-01 wide rotations with one shared cross-block mix for ``gate`` and
        ``up`` (``SharedGateUpCrossInput`` in a ``SharedMLPBlock``), on val.bin and, after the freeze, on the
        full test.bin, with CUPTI kernel counts, module counts, weight-decode checks, a
        hardware-against-emulation row and paired three-seed contrasts.
Part C  CUDA-graph latency of every scored cell against ``bf16_compiled`` (``torch.compile`` default) and
        ``bf16_graph`` in one Williams-balanced session per model: the seed-1 trained 50m and 120m checkpoints
        with their scored NVFP4 layers, and ``w2048_6l`` with random weights (latency only). Each session also
        measures the logits of the two shared fused wide paths against the unshared FP32 ``rotated_qat.CrossInput``
        reference mix. The Pareto analysis joins the latencies with the three-seed test NLL means of Part B.

Scoring. The scored forward is the timed forward: the BF16-cast model (``model.to(torch.bfloat16)``) with the
NVFP4 modules of the cell, under inference mode and without autocast; the NLL is the FP32 cross entropy of its
logits. The BF16 baseline and the uniform ``hadamard_b16_gptq`` model are also scored with the C6-01 protocol
(FP32 master weights under BF16 autocast) and compared with the pinned C6-01 result.

Data. train.bin gives the calibration windows and the timing tokens; val.bin gives the sensitivity ranking and
every schedule; test.bin is locked in a ``SplitLedger`` until the schedules are frozen, and each opening is
appended to ``artifacts/c6_03_run_evidence/test_access_log.jsonl``. That log is cumulative over canonical
attempts: a canonical run starts only when the log holds the opening of every superseded run
(``SUPERSEDED_RECEIPTS``), so the result counts them as earlier openings.

Schema v2 supersedes the v1 result after the GPT 6.2 Astra audit (``SUPERSEDED_RECEIPTS``): the shared mix is
local to one call, Part C quantifies the fused wide-path fidelity, the idle gate checks every sample, and the
validator closes the gaps that the audit listed.

Schema v3 supersedes the v2 result after the Astra re-check of v2: the shared pair mixes again for ``up`` when
a forward hook can run in ``gate`` (``sel.SHARING_CONTRACT``), ``SharedMLPBlock`` launches SiLU in the order of
``Block.forward``, the module census checks every derived mix buffer, and the validator checks the FP32 range of
the maximum logit errors, the schema of every earlier test.bin opening and the type of every compared value.

Schema v4 supersedes the v3 result after the Astra re-check of v3 (one open finding): the fused mix kernel reads
``h`` and ``mix`` through raw pointers as contiguous row-major matrices, and a padded view with equal logical
values passed the module census. The census now requires that layout for every derived buffer of a shared pair
and of an unshared ``FastCrossInput``, the shared pair raises before the kernel launch on another layout, and
its refresh after ``load_state_dict`` replaces such a buffer (``selective_nvfp4_blackwell``, "Buffer layout").
The measurement protocol and the validator rules are those of v3.

``cycle6_c6_03*.json`` is reserved: only the canonical protocol, on an idle sm_120+ device, from a clean
committed tree, in this checkout, without ``..`` or a symlink, may write it, and it is written once (atomic
no-replace publication). The producer commit must not contain the result file.

Run (canonical, alone on the GPU, from a clean commit):
    PYTHONPATH=. .venv/bin/python research/quant_ptq/bench_c6_03_selective_mixed_precision.py
Shakedown (synthetic shards, small models trained in the run; never the canonical file):
    PYTHONPATH=. .venv/bin/python research/quant_ptq/bench_c6_03_selective_mixed_precision.py \\
        --synthetic-shakedown --output /tmp/c6_03_shakedown.json
Validate a result:
    PYTHONPATH=. .venv/bin/python research/quant_ptq/bench_c6_03_selective_mixed_precision.py --validate PATH
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fnmatch
import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from research.polar_opt import harness_tier2_real as h
from research.polar_opt.harness_tier2_lm import Transformer
from research.quant_ptq import bench_c5_02_isoloss_ptq_mitigation as c502
from research.quant_ptq import bench_c5_03_nvfp4_120m_fusion as c503
from research.quant_ptq import bench_c6_02_nvfp4_small_shape_fusion as c602
from research.quant_ptq import bench_isoloss_ptq as c4
from research.quant_ptq import bench_nvfp4_e2e as e2e
from research.quant_ptq import micro_rotated_ptq as q
from research.quant_ptq import nvfp4_inference_blackwell as nb
from research.quant_ptq import nvfp4_small_shape_blackwell as fs
from research.quant_ptq import rotated_qat as rq
from research.quant_ptq import selective_nvfp4_blackwell as sel

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "cycle6_c6_03.v4"
TASK = ("Cycle 6 C6-03: selective mixed-precision NVFP4 W4A4 layer placement and a shared gate/up cross-block mix "
        "against compiled BF16, on trained checkpoints")
DRIVER_MODULE = "research.quant_ptq.bench_c6_03_selective_mixed_precision"
SCRIPT_REPO_PATH = "/".join(DRIVER_MODULE.split(".")) + ".py"
RESULT_REPO_PATH = "results/cycle6_c6_03_selective_mixed_precision.json"
CANONICAL_OUTPUT = ROOT / RESULT_REPO_PATH
RESERVED_PATTERN = "cycle6_c6_03*.json"
# The modules that measure, summarize and validate. The producer commit ``meta.git_sha`` must hold these bytes.
SUMMARY_MODULES = (
    DRIVER_MODULE,
    "research.quant_ptq.selective_nvfp4_blackwell",
    "research.quant_ptq.nvfp4_small_shape_blackwell",
    "research.quant_ptq.nvfp4_inference_blackwell",
    "research.quant_ptq.rotated_qat",
    "research.quant_ptq.bench_c6_02_nvfp4_small_shape_fusion",
    "research.quant_ptq.bench_c5_03_nvfp4_120m_fusion",
    "research.quant_ptq.bench_c5_02_isoloss_ptq_mitigation",
    "research.quant_ptq.bench_isoloss_ptq",
    "research.quant_ptq.bench_nvfp4_e2e",
    "research.quant_ptq.micro_rotated_ptq",
    "research.polar_opt.harness_tier2_lm",
)
# Read-only inputs: the kernel modules that the earlier validators pin, the model whose ``Block.forward`` the
# ``SharedMLPBlock`` repeats, and the three earlier canonical results.
C5_03_RESULT = "results/cycle5_c5_03_nvfp4_120m_fusion.json"
C6_01_RESULT = "results/cycle6_c6_01_wide_rotated_qat.json"
C6_02_RESULT = "results/cycle6_c6_02_nvfp4_small_shape_fusion.json"
PINNED_INPUTS = {
    "research/quant_ptq/nvfp4_inference_blackwell.py":
        "2b3a2af2615061d952216fa1691fdbd2f659961a5706f555c76bf35593053192",
    "research/quant_ptq/nvfp4_small_shape_blackwell.py":
        "3f20efed0d4b1199780b655d64d6a63d3166d63c7e8bae01707fdaff2a806f0e",
    "research/quant_ptq/rotated_qat.py": "8b8f22183c7263c1a90976bb292f579a42b705b0ecd50fb7da898ce1eb7fbb21",
    "research/polar_opt/harness_tier2_lm.py": "97134d9a5745f3071b565b3652776f569777a4e039e9c31f21743fee8c17f0b4",
    C5_03_RESULT: "e0e435ef2ea8598df22bace95ab76fd10c43b2ff394bf635ab8d1548d8bcad82",
    C6_01_RESULT: "c490a415568244bd1e2489d0004adc025d856e92452cb976c05efc2dcdf66bf9",
    C6_02_RESULT: "eefdda21cb9caff0660b52e2fe94bb4a99b690fcff70a1c1d874009df368bcbc",
}
# The earlier canonical results of this study (schema v1, v2, then v3) and why each was superseded.
# ``test_opening`` is its line of the test-access log: that run scored the same test.bin, so a canonical v4 result
# lists all three as prior openings.
SUPERSEDED_RECEIPTS = (
    {"schema_version": "cycle6_c6_03.v1",
     "producer_sha": "bbbcc0ad287ec85ac522ee24abe0a6b5a5848ccf",
     "result_commit": "a11e0f5b99b8113959808a78f676bc1cf62a5a1f",
     "result_sha256": "32d260157a6dc4b9e3ea58116f65b983af1a3a265dc751919ce6e284109b7caa",
     "audit_commit": "06c28d27dde6b93cfd54b9545f3385c9973d5eff",
     "audit_report": "audits/AUDIT_cycle6_c6_03_gpt62_astra.md",
     "test_opening": {"git_sha": "bbbcc0ad287ec85ac522ee24abe0a6b5a5848ccf", "run_config_hash": "e31d91294aff742b",
                      "timestamp": "2026-11-28T12:54:13-0700",
                      "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216"},
     "reason": "Failed the independent GPT 6.2 Astra RTX 5080 audit (verdict FAIL, hold on the shared gate/up "
               "implementation). SharedGateUpCrossInput kept (x, C x) between its gate slot and its up slot: after "
               "an in-place change of an inference tensor (HIGH 1) or with a second CUDA stream (HIGH 2) the up "
               "projection read a stale or unfinished mix (4096 of 4096 outputs wrong in each probe), and a failed "
               "gate left the pair reachable (MEDIUM 3). State-dict, device-placement, census and compile gaps "
               "(MEDIUM 4), an unquantified w2048_6l fused full-mix fidelity loss (MEDIUM 5), validator gaps "
               "(MEDIUM 6), a median idle gate (LOW 7) and split-history, sub-IQR frontier and timing-scope caveats "
               "(LOW 8). The audit reproduced the v1 NLLs, kernel counts and frontiers of the fixed single-stream "
               "benchmark. Schema v2 makes the mix local to one call (SharedMLPBlock) and repeats the run."},
    {"schema_version": "cycle6_c6_03.v2",
     "producer_sha": "8be081efe658a4c3789a04ff437447e21d19c603",
     "result_commit": "a7419f51b98c1194077b4612f256d133e5957af7",
     "result_sha256": "8c315212bd1daf2a9a23ac1c0dd39c234539610883974d1559ce4fe9c9cfa4a5",
     "audit_commit": "a804ce9cc4436dee9d43bb2150c4fd9e988fdc9b",
     "audit_report": "audits/AUDIT_cycle6_c6_03_gpt62_astra.md",
     "test_opening": {"git_sha": "8be081efe658a4c3789a04ff437447e21d19c603", "run_config_hash": "c1ce83568ebfe400",
                      "timestamp": "2026-11-28T16:56:19-0700",
                      "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216"},
     "reason": "Failed the post-remediation GPT 6.2 Astra RTX 5080 re-check of v2 (verdict FAIL, hold promotion). A "
               "forward hook on the inner gate that changed the mixed tensor or the pair input in place changed the "
               "up projection of the shared pair inside one call (4096 of 4096 up outputs of the fused and the exact "
               "pair, 1485 of 4096 outputs of the fused block) (MEDIUM). The standalone validator accepted an "
               "exact_reference_max_abs_diff of 1e100 and an earlier test.bin opening with a null, a Boolean and an "
               "integer field (MEDIUM), and a Boolean span endpoint (LOW). The module census accepted a full mix "
               "whose mix buffer was None (LOW). The v2 SharedMLPBlock also launched SiLU after the up projection, "
               "which cost part of the sharing speedup. The re-check reproduced the v2 NLLs, kernel counts, fidelity "
               "records and frontiers. Schema v3 mixes again for up when a hook can run in gate, restores the SiLU "
               "launch order of Block.forward, checks every derived buffer in the census, closes the three "
               "validator gaps and repeats the run."},
    {"schema_version": "cycle6_c6_03.v3",
     "producer_sha": "87c607ccbb302e0075ec14caa7f61d49284c342a",
     "result_commit": "055edffedf23dee1fb4ea4deedbb7d311170178c",
     "result_sha256": "780da45bb1c2b6022e171d0f4cc69c9fa804a6f97eb6968e5148da234ec3161b",
     "audit_commit": "1f0b3a20dc2cb18b172f6ebf3a6a3c13ddeddcd7",
     "audit_report": "audits/AUDIT_cycle6_c6_03_gpt62_astra.md",
     "test_opening": {"git_sha": "87c607ccbb302e0075ec14caa7f61d49284c342a", "run_config_hash": "111d10c7d5095749",
                      "timestamp": "2026-11-28T20:45:50-0700",
                      "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216"},
     "reason": "Failed the GPT 6.2 Astra RTX 5080 re-check of v3 (verdict FAIL, hold promotion; one finding open, "
               "three of the four v2 findings closed). The module census compared the logical values of the "
               "derived mix buffers only. The fused kernel reads h and mix through raw pointers as contiguous "
               "row-major matrices. A strided view with equal values (h with stride (8, 2), mix with stride "
               "(6, 2)) passed both census paths (shared pair and unshared FastCrossInput: zero other_modules) "
               "while 32,713 to 32,744 of 32,768 gate and up outputs changed, and a strict load_state_dict kept "
               "the bad strides because the post-load refresh copied into the existing storage. The producer "
               "models of v3 used healthy contiguous buffers; the re-check reproduced the v3 NLLs, kernel counts, "
               "launch order and fidelity records. Schema v4 requires the contiguous row-major layout in both "
               "census paths, raises in the shared pair before the kernel launch on another layout, replaces such "
               "a buffer in the refresh after every load_state_dict and repeats the run."},
)
DATA_REPO_PATH = "artifacts/real_text"
EVIDENCE_REPO_DIR = "artifacts/c6_03_run_evidence"
TEST_ACCESS_LOG_NAME = "test_access_log.jsonl"
TEST_ACCESS_LOG_REPO_PATH = f"{EVIDENCE_REPO_DIR}/{TEST_ACCESS_LOG_NAME}"
SHAKEDOWN_TEST_ACCESS_LOG = "<output>.work/run_evidence/test_access_log.jsonl"  # the synthetic test.bin only
ROLES = {"calibration": "train", "static_scales": "train", "timing_tokens": "train",
         "sensitivity_ranking": "val", "schedule_selection": "val", "evaluation": "test"}
TOL = 1e-9
N_SEEDS = 3
SIGN_FLIP_MIN_P = 2 / 2 ** N_SEEDS  # 0.25: the smallest two-sided sign-flip p-value of three seeds
SPLITS = ("val", "test")
PROFILE_REPS_C = 3
VALID_KERNEL_KINDS = c602.VALID_KERNEL_KINDS
# Timing-stall detector (``timing_anomalies``; the C6-02 rule for full-model CUDA graphs).
STALL_REL_IQR = 0.05
STALL_EVENT_FACTOR = 3.0
STALL_EVENT_MIN_MS = 0.100
STALL_MIN_ROUNDS = 5


PART_C_DESIGN = (
    "Every scored cell as one CUDA graph of the BF16-cast model with its NVFP4 modules (shared memory pool), "
    "bf16_graph (the same model without NVFP4 modules) and bf16_compiled (torch.compile default Inductor, inference "
    "mode, timed eagerly) in one Williams-balanced session per model; CUDA events around every call, 4x L2 flush "
    "before every sample, median over rounds of the mean of `iters` samples. Trained models: the scored seed-1 "
    "checkpoint and its scored GPTQ NVFP4 layers on train.bin windows. Embedding, norms, attention and the tied head "
    "stay BF16. Fidelity: the eager logits of each shared fused wide path (uniform schedule) and of the shared "
    "exact mix against one FP32 rotated_qat.CrossInput per wide layer, on the timed tokens.")
TIMING_TOKENS = {"trained_gptq": "train.bin calibration windows", "random_rtn": "random"}
# ``shared_cross_parity``: (K, N, M) of the layer pairs, the input dtypes, and the two-stream probe.
PARITY_SHAPES = ((64, 192, 128), (512, 1408, 1024), (768, 2048, 512), (192, 64, 96))
PARITY_DTYPES = ("torch.bfloat16", "torch.float16", "torch.float32")
PARITY_STREAM_SHAPE = (192, 64, 64)
PARITY_STREAM_DELAY_CYCLES = 100_000_000  # ``torch.cuda._sleep`` on the second stream before its forward
# ``gate_hook`` cases: a hook on the inner gate layer (or a global one) during one call of the shared pair.
PARITY_GATE_HOOKS = ("observe", "negate_gate_output", "negate_pair_input", "negate_mixed_input",
                     "pre_hook_negate_mixed_input", "global_hook_negate_mixed_input")
PARITY_REFERENCE = ("fs.FastCrossInput(gate, cross, exact)(x) and fs.FastCrossInput(up, cross, exact)(x), compared "
                    "bit for bit with the pair SharedGateUpCrossInput(gate, up, cross, exact)(x)")
FIDELITY_REFERENCE = ("logits of the same model and NVFP4 layers with one FP32 rotated_qat.CrossInput per wide "
                      "layer (the C6-01 reference mix, unshared), uniform schedule, on the timed tokens")


class Method(NamedTuple):
    family: str  # rotation family of ``rotated_qat``
    static: bool  # calibrated FP32 activation tensor scale (one quantizer launch)
    shared: bool  # one cross-block mix for gate and up


FAMILIES = ("hadamard_b16", "kron_hadamard_full", "cross_full_butterfly_b16")
SENSITIVITY_METHOD = "had_b16_gptq"
METHODS = {
    "had_b16_gptq": Method("hadamard_b16", False, False),
    "had_b16_gptq_static": Method("hadamard_b16", True, False),
    "kron_hadamard_full_gptq": Method("kron_hadamard_full", False, False),
    "cross_full_butterfly_b16_gptq": Method("cross_full_butterfly_b16", False, False),
    "shared_kron_hadamard_full_gptq": Method("kron_hadamard_full", False, True),
    "shared_cross_full_butterfly_b16_gptq": Method("cross_full_butterfly_b16", False, True),
}
# Every schedule is scored and timed for these; the unshared wide methods only as uniform W4A4 (the C6-02 paths).
SELECTIVE_METHODS = ("had_b16_gptq", "had_b16_gptq_static", "shared_kron_hadamard_full_gptq",
                     "shared_cross_full_butterfly_b16_gptq")
UNIFORM_ONLY_METHODS = ("kron_hadamard_full_gptq", "cross_full_butterfly_b16_gptq")
UNSHARED_OF = {"shared_kron_hadamard_full_gptq": "kron_hadamard_full_gptq",
               "shared_cross_full_butterfly_b16_gptq": "cross_full_butterfly_b16_gptq"}
WIDE_METHODS = tuple(m for m, spec in METHODS.items() if spec.family in rq.WIDE_FAMILIES)
UNIFORM = "uniform"
ALL_DOWN = "all_down_bf16"
FIRST_LAST = "first_last_blocks_bf16"
BF16_METHODS = ("bf16_compiled", "bf16_graph")
DIRECTIONS = ("restore_bf16", "isolate_w4a4")

PRESETS = {
    "50m": h.PRESETS["50m"],
    "120m": h.PRESETS["120m"],
    "w2048_6l": c503.PART_B_CONFIGS["w2048_6l"],
    # Shakedown: widths 64 / 128 and hidden 192 (= 3 x 64, the DCT-IV factor) / 256 exercise every rotation path.
    "shake_a": h.ModelConfig(vocab_size=512, width=64, layers=3, heads=4, hidden=192, sequence_length=64,
                             micro_batch=8, grad_accum=2),
    "shake_b": h.ModelConfig(vocab_size=512, width=128, layers=3, heads=4, hidden=256, sequence_length=64,
                             micro_batch=8, grad_accum=2),
    "shake_wide": h.ModelConfig(vocab_size=512, width=256, layers=2, heads=4, hidden=512, sequence_length=64,
                                micro_batch=4, grad_accum=2),
}
CANONICAL = {
    "device": "cuda", "seed": 1, "seeds": [1, 2, 3], "data": "real_text",
    "presets": {"50m": {"c6_01_cell": "ab/muon_ss3_54", "checkpoint_dir": "artifacts/c6_01_checkpoints"},
                "120m": {"c6_01_cell": "c/c5_03_baseline", "checkpoint_dir": "artifacts/c5_03_checkpoints"}},
    "training": None,
    "gptq_damp": c4.GPTQ_DAMP, "calibration_sequences": 128, "calibration_seed": 20261126, "butterfly_steps": 150,
    "max_eval_windows": None, "probe_windows": 2,
    "budgets": [0, 2, 4, 6, 12], "negative_control_k": 6, "top_k_shares": [1, 2, 4, 6, 12],
    "emulated_cell": ["had_b16_gptq", "top_12_val"], "emulation_parity_nats": 1e-3,
    "reproduction_tolerance_nats": 1e-3,
    "timing": {"squares": 2, "iters": 10, "l2_flush_multiple": 4, "wall_iters": 2, "compiled_warmup": 3},
    "part_c": {"models": {"50m": 16, "120m": 8, "w2048_6l": 4}, "trained_seed": 1,
               "proxy_ranking": {"w2048_6l": "120m"}},
    "idle_gpu": {"samples": 5, "interval_seconds": 0.5, "max_utilization_pct": 10.0},
}
SHAKEDOWN = {
    **CANONICAL, "data": "synthetic",
    "presets": {"shake_a": {"c6_01_cell": None, "checkpoint_dir": None},
                "shake_b": {"c6_01_cell": None, "checkpoint_dir": None}},
    "training": {"optimizer": "muon_ps3_blackwell", "steps": 30, "warmup_steps": 6, "lr": 0.02, "auxiliary_lr": 0.001,
                 "weight_decay": c4.WEIGHT_DECAY, "min_lr_ratio": c4.MIN_LR_RATIO},
    "calibration_sequences": 16, "butterfly_steps": 5, "max_eval_windows": 48,
    "budgets": [0, 1, 2, 3, 6], "negative_control_k": 3, "top_k_shares": [1, 2, 3, 6],
    "emulated_cell": ["had_b16_gptq", "top_6_val"],
    "timing": {"squares": 1, "iters": 3, "l2_flush_multiple": 4, "wall_iters": 1, "compiled_warmup": 3},
    "part_c": {"models": {"shake_a": 2, "shake_wide": 2}, "trained_seed": 1, "proxy_ranking": {"shake_wide": "shake_a"}},
    "idle_gpu": {"samples": 2, "interval_seconds": 0.05, "max_utilization_pct": 10.0},
}
SYNTHETIC_SHARDS = {"seed": 0, "vocab": 512, "branching": 6, "document_tokens": 400,
                    "documents": {"train": 1200, "val": 120, "test": 120}}


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


_bitwise_equal = c503._bitwise_equal
_is_count = c602._is_count
_finite_positive = c602._finite_positive
_finite_nonneg = c602._finite_nonneg
_strict_equal = c602._strict_equal
_close = c602._close


# ======================================================================================
# Schedules (pure functions of the val.bin sensitivity ranking)
# ======================================================================================
def schedule_names(budgets: list[int], negative_k: int) -> list[str]:
    """``uniform`` (k = 0), the val-ranked budgets, the two structural baselines and the negative control."""
    _require(budgets[0] == 0 and budgets == sorted(set(budgets)) and negative_k in budgets[1:],
             "budgets start at 0, increase, and hold the negative-control budget")
    return [UNIFORM, *(f"top_{k}_val" for k in budgets[1:]), ALL_DOWN, FIRST_LAST, f"bottom_{negative_k}_val"]


def make_schedules(ranking: list[str], layers: int, budgets: list[int], negative_k: int) -> dict[str, list[str]]:
    """Schedule -> the block linears that stay BF16 (forward order), from a ranking (most sensitive first)."""
    names = sel.layer_names(layers)
    _require(sorted(ranking) == sorted(names), "the ranking must hold every block linear once")
    _require(budgets[-1] <= len(names), "a budget exceeds the number of block linears")
    order = {n: i for i, n in enumerate(names)}

    def ordered(chosen) -> list[str]:
        return sorted(chosen, key=order.__getitem__)

    out = {UNIFORM: []}
    for k in budgets[1:]:
        out[f"top_{k}_val"] = ordered(ranking[:k])
    out[ALL_DOWN] = [f"blocks.{i}.down" for i in range(layers)]
    out[FIRST_LAST] = ordered({f"blocks.{i}.{kind}" for i in (0, layers - 1) for kind in sel.LINEAR_KINDS})
    out[f"bottom_{negative_k}_val"] = ordered(ranking[-negative_k:])
    _require(list(out) == schedule_names(budgets, negative_k), "schedule names differ")
    return out


def proxy_ranking(ranking: list[str], source_layers: int, layers: int) -> list[str]:
    """A ranking for a model without trained checkpoints: each ranked layer moves to the block at the same
    relative depth (nearest, halves up) and keeps its projection type; the first occurrence ranks it."""
    out = []
    for name in ranking:
        _, i, kind = name.split(".")
        j = (2 * int(i) * (layers - 1) + (source_layers - 1)) // (2 * (source_layers - 1)) if source_layers > 1 else 0
        mapped = f"blocks.{j}.{kind}"
        if mapped not in out:
            out.append(mapped)
    _require(sorted(out) == sorted(sel.layer_names(layers)), "the proxy ranking does not cover the model")
    return out


def grid_cells(protocol: dict) -> list[tuple[str, str]]:
    """(method, schedule) of every scored and timed cell."""
    names = schedule_names(protocol["budgets"], protocol["negative_control_k"])
    return [*((m, s) for m in SELECTIVE_METHODS for s in names), *((m, UNIFORM) for m in UNIFORM_ONLY_METHODS)]


def cell_key(method: str, schedule: str) -> str:
    return f"{method}@{schedule}"


def part_c_methods(protocol: dict) -> list[str]:
    return [*BF16_METHODS, *(cell_key(m, s) for m, s in grid_cells(protocol))]


def schedules_sha256(rankings: dict, schedules: dict) -> str:
    return hashlib.sha256(json.dumps({"rankings": rankings, "schedules": schedules}, sort_keys=True).encode()).hexdigest()


# ======================================================================================
# Sensitivity statistics (pure functions of the stored per-layer NLLs)
# ======================================================================================
def gini(values: list[float]) -> float | None:
    """Gini coefficient of non-negative values (0 = equal shares, 1 - 1/n = one layer holds everything)."""
    x = sorted(values)
    total = math.fsum(x)
    if total <= 0:
        return None
    n = len(x)
    return 2 * math.fsum((i + 1) * v for i, v in enumerate(x)) / (n * total) - (n + 1) / n


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    """Spearman rank correlation (average ranks for ties); None when a side is constant."""
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = math.fsum(ra) / len(ra), math.fsum(rb) / len(rb)
    va, vb = math.fsum((x - ma) ** 2 for x in ra), math.fsum((y - mb) ** 2 for y in rb)
    if va <= 0 or vb <= 0:
        return None
    return math.fsum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / math.sqrt(va * vb)


def layer_deltas(sensitivity: dict) -> dict[str, list[float]]:
    """Per layer: the NLL gain of keeping it BF16 in the all-W4A4 model, and the NLL cost of quantizing it alone."""
    return {"restore_bf16": [sensitivity["all_w4a4_nll"] - x for x in sensitivity["restore_bf16_nll"]],
            "isolate_w4a4": [x - sensitivity["bf16_nll"] for x in sensitivity["isolate_w4a4_nll"]]}


def rank_layers(pooled: list[float], names: list[str]) -> list[str]:
    """Most sensitive first; equal gains keep the forward order."""
    return [names[i] for i in sorted(range(len(names)), key=lambda i: (-pooled[i], i))]


def _concentration(values: list[float], names: list[str], layers: int, top_ks: list[int]) -> dict:
    clipped = [max(v, 0.0) for v in values]
    positive = math.fsum(clipped)
    ordered = sorted(clipped, reverse=True)

    def share(part: float) -> float | None:
        return part / positive if positive > 0 else None

    by_kind = {kind: math.fsum(c for c, n in zip(clipped, names) if n.endswith("." + kind)) for kind in sel.LINEAR_KINDS}
    by_block = [math.fsum(c for c, n in zip(clipped, names) if n.split(".")[1] == str(i)) for i in range(layers)]
    return {"sum": math.fsum(values), "positive_sum": positive, "negative_layers": sum(v < 0 for v in values),
            "max": max(values), "min": min(values), "gini": gini(clipped),
            "top_k_share": {str(k): share(math.fsum(ordered[:k])) for k in top_ks},
            "by_kind": {kind: {"positive_sum": v, "share": share(v)} for kind, v in by_kind.items()},
            "by_block": [{"block": i, "positive_sum": v, "share": share(v)} for i, v in enumerate(by_block)]}


def sensitivity_profile(units: list[dict], layers: int, top_ks: list[int]) -> dict:
    """Pooled per-layer sensitivity of one model (its seeds), its ranking and concentration."""
    names = sel.layer_names(layers)
    per_seed = [layer_deltas(u["sensitivity"]) for u in units]
    pooled = {d: [math.fsum(s[d][i] for s in per_seed) / len(per_seed) for i in range(len(names))] for d in DIRECTIONS}
    ranking = rank_layers(pooled["restore_bf16"], names)
    w4a4_delta = c4.mean_sd([u["sensitivity"]["all_w4a4_nll"] - u["sensitivity"]["bf16_nll"] for u in units])
    pairs = [(i, j) for i in range(len(units)) for j in range(i + 1, len(units))]
    seed_rankings = [rank_layers(s["restore_bf16"], names) for s in per_seed]
    return {
        "layers": names, "seeds": [u["seed"] for u in units],
        "pooled": pooled, "ranking": ranking,
        "ranking_gain": [pooled["restore_bf16"][names.index(n)] for n in ranking],
        "concentration": {d: _concentration(pooled[d], names, layers, top_ks) for d in DIRECTIONS},
        "w4a4_delta_nll": w4a4_delta,
        "additivity": {d: (math.fsum(pooled[d]) / w4a4_delta["mean"] if w4a4_delta["mean"] != 0 else None)
                       for d in DIRECTIONS},
        "agreement": {
            "seed_pairs": [[units[i]["seed"], units[j]["seed"]] for i, j in pairs],
            "seed_spearman": {d: [spearman(per_seed[i][d], per_seed[j][d]) for i, j in pairs] for d in DIRECTIONS},
            "restore_vs_isolate_spearman": spearman(pooled["restore_bf16"], pooled["isolate_w4a4"]),
            "seed_top_k_overlap": {str(k): [len(set(r[:k]) & set(ranking[:k])) for r in seed_rankings] for k in top_ks},
        },
    }


# ======================================================================================
# Scoring: one ledger for both splits, test.bin only after the freeze
# ======================================================================================
class Ledger:
    """Counts every scoring in order. Test scoring is refused before ``freeze`` and val scoring after it; the
    tokens come from a ``SplitLedger``, whose lock on test.bin makes an early read raise as well."""

    def __init__(self, splits: c4.SplitLedger, device, max_windows):
        self.splits, self.device, self.max_windows = splits, device, max_windows
        self.counts = {"val": 0, "test": 0}
        self.frozen_after_val_scorings = None
        self.val_scorings_at_schedule_freeze = None
        self.first_test_after_freeze = None
        self.split_reads_at_freeze = None
        self._windows: dict = {}

    def _admit(self, split: str) -> None:
        if split == "test" and self.frozen_after_val_scorings is None:
            raise RuntimeError("test.bin may be scored only after every schedule is frozen")
        if split == "val" and self.frozen_after_val_scorings is not None:
            raise RuntimeError("val.bin scoring after the freeze is not part of the protocol")

    def _count(self, split: str) -> None:
        """One admitted scoring whose tokens were read (a refused or locked attempt is not a scoring)."""
        self.counts[split] += 1
        if split == "test" and self.first_test_after_freeze is None:
            self.first_test_after_freeze = True

    def score_reference(self, model, split: str, config) -> dict:
        """The C6-01 protocol: ``q.evaluate_split`` (FP32 master weights under BF16 autocast)."""
        self._admit(split)
        tokens = self.splits[split]  # raises while the split is locked
        self._count(split)
        return q.evaluate_split(model, tokens, config.sequence_length, config.micro_batch, self.device, self.max_windows)

    def _chunks(self, split: str, config) -> tuple[Tensor, int]:
        key = (split, config.sequence_length)
        if key not in self._windows:
            tokens = self.splits[split]  # raises while the split is locked
            seq = config.sequence_length
            windows = (len(tokens) - 1) // seq
            if self.max_windows is not None:
                windows = min(windows, self.max_windows)
            starts = np.arange(windows) * seq
            chunk = torch.from_numpy(tokens[starts[:, None] + np.arange(seq + 1)].astype(np.int64)).to(self.device)
            self._windows[key] = (chunk, int(len(tokens)))
        return self._windows[key]

    def score(self, forward, split: str, config) -> dict:
        """NLL of ``forward`` as it is timed: inference mode, no autocast, FP32 cross entropy of its logits,
        over the windows of ``q.evaluate_split`` (disjoint, from token 0)."""
        self._admit(split)
        chunk, split_tokens = self._chunks(split, config)
        self._count(split)
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        with torch.inference_mode():
            for first in range(0, len(chunk), config.micro_batch):
                part = chunk[first:first + config.micro_batch]
                logits = forward(part[:, :-1])
                total += F.cross_entropy(logits.float().flatten(0, 1), part[:, 1:].flatten(), reduction="sum").double()
        count = len(chunk) * config.sequence_length
        nll = (total / count).item()
        return {"nll": nll, "ppl": math.exp(nll), "tokens": count, "windows": len(chunk), "span": [0, count + 1],
                "split_tokens": split_tokens}

    def schedule_freeze(self) -> None:
        self.val_scorings_at_schedule_freeze = self.counts["val"]

    def freeze(self) -> None:
        self.frozen_after_val_scorings = self.counts["val"]
        self.split_reads_at_freeze = dict(self.splits.reads)

    def record(self) -> dict:
        return {"val_scorings": self.counts["val"], "test_scorings": self.counts["test"],
                "val_scorings_at_schedule_freeze": self.val_scorings_at_schedule_freeze,
                "frozen_after_val_scorings": self.frozen_after_val_scorings,
                "test_scored_only_after_freeze": bool(self.first_test_after_freeze),
                "split_reads_at_freeze": self.split_reads_at_freeze, "split_reads_end": dict(self.splits.reads)}


def expected_scorings(protocol: dict) -> dict:
    """Scorings per split of the whole study (the ledger counts must equal these)."""
    units = len(protocol["presets"]) * len(protocol["seeds"])
    cells = len(grid_cells(protocol))
    per_unit_a = sum(4 + 2 * 5 * PRESETS[p].layers for p in protocol["presets"]) * len(protocol["seeds"])
    return {"val_at_schedule_freeze": per_unit_a, "val": per_unit_a + units * (cells + 1), "test": units * (cells + 5)}


# ======================================================================================
# Hardware evidence
# ======================================================================================
def kernel_counts(forward, tokens: Tensor) -> dict:
    """CUPTI kernel launches of one eager forward by kind (after one warm-up forward)."""
    with torch.inference_mode():
        forward(tokens)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.inference_mode():
            forward(tokens)
        torch.cuda.synchronize()
    counts = defaultdict(int)
    for event in prof.events():
        if event.device_type.name == "CUDA":
            counts[c602.kernel_kind(event.name[:160])] += 1  # the name prefix that ``c602.kernel_profile`` classifies
    if not counts:
        raise RuntimeError("CUPTI recorded no CUDA kernel (prime CUPTI before any CPU-only profiler session)")
    return dict(sorted(counts.items()))


def lt_fallback_layers(config, rows: int, rotation: str, bf16: list[str], device) -> int:
    """W4A4 layers whose cuBLASLt plan needs a workspace at ``rows`` tokens per forward (``FastNVFP4Linear`` then
    falls back to ``torch._scaled_mm_v2``; none seen on sm_120). Layers that C6-02 delegates to the C5-03 path by
    design (``fs.delegated``) are not counted: ``sel.expected_kernels`` predicts them from the model shape."""
    bf16, count = set(bf16), 0
    for name in sel.layer_names(config.layers):
        kind = name.rsplit(".", 1)[1]
        K = config.hidden if kind == "down" else config.width
        if name in bf16 or fs.delegated(rows, K, rotation):
            continue
        count += not fs.lt_plan(rows, getattr_out(config, kind), K, torch.bfloat16, device).direct
    return count


def getattr_out(config, kind: str) -> int:
    """Output features of a block linear."""
    return {"qkv": 3 * config.width, "out": config.width, "gate": config.hidden, "up": config.hidden,
            "down": config.width}[kind]


# ======================================================================================
# Candidates: GPTQ NVFP4 layers of one checkpoint (the C6-01 construction, no activation-aware scaling)
# ======================================================================================
def _kinds(config) -> dict[str, list[str]]:
    return {k: [f"blocks.{i}.{k}" for i in range(config.layers)] for k in q.LINEAR_KINDS}


def build_candidates(master, config, calibration: np.ndarray, protocol: dict, device) -> tuple[dict, dict]:
    """Per family: the NVFP4 layers of every block linear, their cross-block mix and the build record; and the
    static activation scales of ``hadamard_b16`` (train.bin windows through the BF16 model, as C6-01)."""
    _require(protocol["gptq_damp"] == c4.GPTQ_DAMP, "the GPTQ damping of the protocol is the C4 constant")
    hessians, _, _ = c502.collect_calibration_statistics(master, calibration, config.micro_batch, device)
    linears, kinds = q.quantized_linears(master), _kinds(config)
    W = {k: torch.stack([linears[n].weight.detach().float().clone() for n in ns]) for k, ns in kinds.items()}
    Hc = {k: torch.stack([hessians[n] for n in ns]) for k, ns in kinds.items()}
    del hessians
    out, maps = {}, {}
    for family in FAMILIES:
        began = time.perf_counter()
        layers, crosses, effective, fits, damping, checked, exact = {}, {}, {}, {}, [], 0, 0
        for kind, names in kinds.items():
            rot, fit = rq.make_rotation(family, W[kind], butterfly_steps=protocol["butterfly_steps"])
            if fit:
                fits[kind] = fit
            Qr, enc, lam = c4._quantize(rot.forward(W[kind]), rot.rotate_hessian(Hc[kind]), rq.FMT, "gptq")
            effective[kind] = rot.inverse(Qr)
            damping += lam
            cross = rq.cross_of(rot)
            for i, name in enumerate(names):
                layer = nb.NVFP4Linear.from_encoding(
                    enc["codes"][i], enc["block_scale"][i], enc["global_scale"][i],
                    rotation=rq.kernel_rotation(family), angles=rot.angles[i] if hasattr(rot, "angles") else None)
                checked += 1
                exact += bool(torch.equal(nb.dequantized_weight(layer).view(torch.int32),
                                          Qr[i].contiguous().view(torch.int32)))
                layers[name], crosses[name] = layer, cross
                if family == "hadamard_b16":
                    maps[name] = rq.layer_rotation(rot, i)
            del Qr, enc
        out[family] = {"layers": layers, "crosses": crosses, "info": {
            "quantize_seconds": time.perf_counter() - began, "gptq_damping_max": max(damping),
            "hw_weights_checked_matrices": checked, "hw_weights_decode_exact_matrices": exact,
            "effective_weights_sha256": c503._stack_sha256(effective), "butterfly_fits": fits or None}}
        del effective
    static = c503.calibrate(master, list(maps), maps, calibration, config.micro_batch, device)
    del W, Hc
    torch.cuda.empty_cache()
    return out, static


def static_layer(layer: nb.NVFP4Linear, scale: Tensor) -> fs.FastNVFP4Linear:
    """A fast layer on the buffers of ``layer`` with a static activation scale of its own."""
    fast = fs.FastNVFP4Linear.from_layer(layer)
    fast.act_global_scale = scale.float().reshape(()).clone().to(layer.w_packed_bytes.device)
    return fast


class Deployed:
    """The BF16-cast model of one checkpoint and its NVFP4 layers on the device (the scored and timed modules)."""

    def __init__(self, base, candidates: dict, static: dict, device):
        self.base, self.device = base, device
        for cand in candidates.values():
            for name in cand["layers"]:
                cand["layers"][name] = cand["layers"][name].to(device)
        self.fast = {family: {name: fs.FastNVFP4Linear.from_layer(layer) for name, layer in cand["layers"].items()}
                     for family, cand in candidates.items()}
        self.fast_static = {name: static_layer(candidates["hadamard_b16"]["layers"][name], scale)
                            for name, scale in static.items()}
        self.crosses = {family: cand["crosses"] for family, cand in candidates.items()}
        self.linears = dict(q.quantized_linears(base))  # the BF16 ``nn.Linear`` of every slot

    def layers(self, method: str) -> dict:
        spec = METHODS[method]
        return self.fast_static if spec.static else self.fast[spec.family]

    def install(self, model, method: str, bf16: list[str], emulate: bool = False, exact: bool = False) -> dict:
        """Install the modules of a cell in ``model`` (``self.base`` or a ``clone_shared`` of it); the result
        goes to ``sel.selective_restore``. ``emulate``: FP32 emulation of the W4A4 layers (block-16 rotation)."""
        spec = METHODS[method]
        layers = self.layers(method)
        if emulate:
            _require(spec.family == "hadamard_b16", "the emulated row uses a block-16 rotation")
            emulated = {n: e2e.EmulatedW4A4Linear(m) for n, m in layers.items() if n not in set(bf16)}
            return {"linears": e2e._swap(model, emulated), "blocks": {}}
        return sel.selective_swap(model, layers, self.crosses[spec.family], bf16, shared=spec.shared, exact=exact)

    def install_reference(self, model, method: str) -> dict:
        """Uniform W4A4 with one FP32 ``rotated_qat.CrossInput`` per mixed layer (the C6-01 reference mix)."""
        crosses = self.crosses[METHODS[method].family]
        modules = {n: layer if crosses.get(n) is None else rq.CrossInput(layer, crosses[n])
                   for n, layer in self.layers(method).items()}
        return {"linears": e2e._swap(model, modules), "blocks": {}}

    def hardware(self, config, method: str, bf16: list[str], probe: Tensor) -> dict:
        """Module census, CUPTI kernel launches of one probe forward and plan fallbacks of the installed cell."""
        return {"census": sel.module_census(self.base), "kernels": kernel_counts(self.base, probe),
                "lt_fallback_layers": sum(lt_fallback_layers(config, rows, rq.kernel_rotation(METHODS[method].family),
                                                             bf16, self.device)
                                          for rows in (probe.numel(), config.micro_batch * config.sequence_length))}


def candidates_to_cpu(candidates: dict) -> None:
    for cand in candidates.values():
        for name in cand["layers"]:
            cand["layers"][name] = cand["layers"][name].to("cpu")


# ======================================================================================
# The pinned C6-01 result: checkpoint identities and reference NLLs
# ======================================================================================
@functools.cache
def _c6_01_result_cached(root: str) -> dict:
    data = (Path(root) / C6_01_RESULT).read_bytes()
    _require(hashlib.sha256(data).hexdigest() == PINNED_INPUTS[C6_01_RESULT], f"{C6_01_RESULT} is not the pinned file")
    return json.loads(data)


def _c6_01_result() -> dict:
    return _c6_01_result_cached(str(ROOT))


def c6_01_reference(cell: str, seed: int) -> dict:
    """Checkpoint identity, BF16 and uniform hardware ``hadamard_b16_gptq`` NLLs, and the effective-weight
    digests of the three families, of one C6-01 unit (from the SHA-256-pinned result)."""
    part, arm = cell.split("/")
    result = _c6_01_result()
    found = [u for u in result["units"] if (u["part"], u["seed"], u["arm"]) == (part, seed, arm)]
    _require(len(found) == 1, f"C6-01 has no unique unit {cell} seed {seed}")
    unit = found[0]
    rows = {(r["method"], r["mode"]): r for r in unit["grid"]}
    hw = rows[("hadamard_b16_gptq", "w4a4_hw_dynamic")]
    return {"training": {k: unit["training"][k] for k in ("checkpoint_file", "checkpoint_sha256",
                                                          "checkpoint_file_sha256")},
            "config": result["configs"][part],
            "bf16_nll": {s: unit[f"baseline_{s}"]["nll"] for s in SPLITS},
            "w4a4_nll": {s: hw[f"{s}_nll"] for s in SPLITS},
            "effective_weights_sha256": {f: rows[(f"{f}_gptq", "w4a16_fakequant")]["effective_weights_sha256"]
                                         for f in FAMILIES}}


def c6_01_calibration(seq_len: int) -> dict:
    return _c6_01_result()["calibration"][str(seq_len)]


# ======================================================================================
# The study: Part A (val), schedule freeze, Part B (val), freeze, Part B (test) and Part C
# ======================================================================================
class Unit:
    """One checkpoint (preset, seed): its identity, NVFP4 candidates (kept on the CPU between passes) and records."""

    def __init__(self, preset: str, seed: int, config, training: dict, path: Path, reference: dict | None):
        self.preset, self.seed, self.config, self.training, self.path = preset, seed, config, training, Path(path)
        self.c6_01 = reference
        self.candidates = self.static = None
        self.rec = {"preset": preset, "seed": seed, "config": asdict(config), "training": training,
                    "reference": {}, "bf16": {}, "bf16_compiled": {}, "emulation": {}, "seconds": {}}
        self.rows: dict[tuple[str, str], dict] = {}

    @property
    def label(self) -> str:
        return f"{self.preset} seed {self.seed}"

    def record(self, cells) -> dict:
        return {**self.rec, "grid": [self.rows[c] for c in cells]}


class Study:
    def __init__(self, protocol: dict, splits: c4.SplitLedger, device, log):
        self.protocol, self.splits, self.device, self.log = protocol, splits, device, log
        self.ledger = Ledger(splits, device, protocol["max_eval_windows"])
        self.calibration: dict = {}
        self.units: list[Unit] = []
        self.cells = grid_cells(protocol)

    def calibrate_for(self, config) -> dict:
        key = config.sequence_length
        if key not in self.calibration:
            self.calibration[key] = q.calibration_windows(
                SimpleNamespace(splits={"train": self.splits["train"]}), self.protocol["calibration_sequences"], key,
                self.protocol["calibration_seed"])
        return self.calibration[key]

    def probe(self, config) -> Tensor:
        array = self.calibrate_for(config)["array"][:self.protocol["probe_windows"]]
        return torch.from_numpy(array).to(self.device)

    def _reference(self, unit: Unit, master, split: str, fast: dict | None) -> None:
        """BF16 and uniform hardware ``hadamard_b16_gptq`` under the C6-01 protocol, against the pinned C6-01 NLLs."""
        bf16 = self.ledger.score_reference(master, split, unit.config)
        if fast is None:
            fast = {n: fs.FastNVFP4Linear.from_layer(layer.to(self.device))
                    for n, layer in unit.candidates["hadamard_b16"]["layers"].items()}
        previous = e2e._swap(master, fast)
        try:
            w4a4 = self.ledger.score_reference(master, split, unit.config)
        finally:
            e2e._swap(master, previous)
        ref = unit.c6_01
        unit.rec["reference"][split] = {
            "bf16_nll": bf16["nll"], "w4a4_nll": w4a4["nll"], "tokens": bf16["tokens"], "windows": bf16["windows"],
            "split_tokens": bf16["split_tokens"],
            "c6_01_bf16_nll": ref["bf16_nll"][split] if ref else None,
            "c6_01_w4a4_nll": ref["w4a4_nll"][split] if ref else None}

    def _deploy(self, unit: Unit, master) -> Deployed:
        return Deployed(master.to(torch.bfloat16).eval(), unit.candidates, unit.static, self.device)

    # ---------------------------------------------------------------- Part A (val.bin)
    def part_a(self, unit: Unit) -> None:
        began = time.perf_counter()
        config, ledger = unit.config, self.ledger
        master = c503.load_checkpoint(config, self.device, unit.path, unit.training)
        calibration = self.calibrate_for(config)["array"]
        unit.candidates, unit.static = build_candidates(master, config, calibration, self.protocol, self.device)
        info = {}
        for family, cand in unit.candidates.items():
            theirs = unit.c6_01["effective_weights_sha256"][family] if unit.c6_01 else None
            info[family] = {**cand["info"], "c6_01_effective_weights_sha256": theirs,
                            "matches_c6_01": None if theirs is None else cand["info"]["effective_weights_sha256"] == theirs}
        values = [v.item() for v in unit.static.values()]
        unit.rec.update(candidates=info, static_global_scale_range=[min(values), max(values)])
        self._reference(unit, master, "val", None)
        dep = self._deploy(unit, master)
        del master
        probe = self.probe(config)
        fast, names = dep.fast["hadamard_b16"], sel.layer_names(config.layers)
        unit.rec.update(probe_rows=probe.numel(), score_rows=config.micro_batch * config.sequence_length,
                        bf16_kernels=kernel_counts(dep.base, probe))
        unit.rec["bf16"]["val"] = ledger.score(dep.base, "val", config)
        restore, isolate = [], []
        for name in names:  # one layer in W4A4, the rest BF16
            e2e._swap(dep.base, {name: fast[name]})
            isolate.append(ledger.score(dep.base, "val", config)["nll"])
            e2e._swap(dep.base, {name: dep.linears[name]})
        e2e._swap(dep.base, fast)
        all_w4a4 = ledger.score(dep.base, "val", config)["nll"]
        for name in names:  # one layer in BF16, the rest W4A4
            e2e._swap(dep.base, {name: dep.linears[name]})
            restore.append(ledger.score(dep.base, "val", config)["nll"])
            e2e._swap(dep.base, {name: fast[name]})
        e2e._swap(dep.base, dep.linears)
        unit.rec["sensitivity"] = {"method": SENSITIVITY_METHOD, "split": "val", "bf16_nll": unit.rec["bf16"]["val"]["nll"],
                                   "all_w4a4_nll": all_w4a4, "restore_bf16_nll": restore, "isolate_w4a4_nll": isolate}
        del dep
        candidates_to_cpu(unit.candidates)
        torch.cuda.empty_cache()
        unit.rec["seconds"]["part_a"] = time.perf_counter() - began
        deltas = layer_deltas(unit.rec["sensitivity"])
        top = max(range(len(names)), key=deltas["restore_bf16"].__getitem__)
        self.log(f"  A {unit.label}: val BF16 {unit.rec['bf16']['val']['nll']:.5f} all-W4A4 {all_w4a4:.5f} "
                 f"(+{all_w4a4 - unit.rec['bf16']['val']['nll']:.5f}); largest BF16 gain {names[top]} "
                 f"{deltas['restore_bf16'][top]:+.6f} ({unit.rec['seconds']['part_a']:.0f}s)")
        self.units.append(unit)

    # ---------------------------------------------------------------- Part B
    def _score_cell(self, unit: Unit, dep: Deployed, method: str, schedule: str, bf16: list[str], split: str,
                    probe: Tensor | None) -> None:
        began = time.perf_counter()
        previous = dep.install(dep.base, method, bf16)
        try:
            census = sel.module_census(dep.base)
            if split == "val":
                unit.rows[(method, schedule)] = {"method": method, "schedule": schedule, "bf16_layer_count": len(bf16),
                                                 **dep.hardware(unit.config, method, bf16, probe)}
            row = unit.rows[(method, schedule)]
            _require(row["census"] == census, f"{unit.label} {method}@{schedule}: module census changed between splits")
            result = self.ledger.score(dep.base, split, unit.config)
        finally:
            sel.selective_restore(dep.base, previous)
        _require(sel.module_census(dep.base) == self._bf16_census(unit.config),
                 f"{unit.label} {method}@{schedule}: the BF16 model was not restored")
        base = unit.rec["bf16"][split]
        _require(result["tokens"] == base["tokens"], "evaluation token count changed between runs")
        row.update({f"{split}_nll": result["nll"], f"{split}_ppl": result["ppl"], f"{split}_tokens": result["tokens"],
                    f"{split}_delta_nll": result["nll"] - base["nll"],
                    f"seconds_{split}": time.perf_counter() - began})

    @staticmethod
    def _bf16_census(config) -> dict:
        return {**dict.fromkeys(sel.CENSUS_KEYS, 0), "bf16_block_linears": len(sel.LINEAR_KINDS) * config.layers}

    def _emulation(self, unit: Unit, dep: Deployed, schedules: dict, split: str) -> None:
        method, schedule = self.protocol["emulated_cell"]
        previous = dep.install(dep.base, method, schedules[schedule], emulate=True)
        try:
            census = sel.module_census(dep.base)
            emulated = self.ledger.score(dep.base, split, unit.config)["nll"]
        finally:
            sel.selective_restore(dep.base, previous)
        hw = unit.rows[(method, schedule)][f"{split}_nll"]
        unit.rec["emulation"].update({"method": method, "schedule": schedule, "census": census})
        unit.rec["emulation"][split] = {"hw_nll": hw, "emulated_nll": emulated, "abs_diff": abs(hw - emulated)}

    def part_b_val(self, unit: Unit, schedules: dict) -> None:
        began = time.perf_counter()
        master = c503.load_checkpoint(unit.config, self.device, unit.path, unit.training)
        dep = self._deploy(unit, master)
        del master
        probe = self.probe(unit.config)
        for method, schedule in self.cells:
            self._score_cell(unit, dep, method, schedule, schedules[schedule], "val", probe)
        self._emulation(unit, dep, schedules, "val")
        del dep
        candidates_to_cpu(unit.candidates)
        torch.cuda.empty_cache()
        unit.rec["seconds"]["part_b_val"] = time.perf_counter() - began
        self.log(f"  B {unit.label} val dNLL: " + "  ".join(
            f"{m.removesuffix('_gptq')}: " + " ".join(f"{unit.rows[(m, s)]['val_delta_nll']:+.4f}"
                                                      for s in schedules if (m, s) in unit.rows)
            for m in SELECTIVE_METHODS) + f" ({unit.rec['seconds']['part_b_val']:.0f}s)")

    def part_b_test(self, unit: Unit, schedules: dict, part_c) -> None:
        began = time.perf_counter()
        config = unit.config
        master = c503.load_checkpoint(config, self.device, unit.path, unit.training)
        self._reference(unit, master, "test", None)
        dep = self._deploy(unit, master)
        del master
        unit.rec["bf16"]["test"] = self.ledger.score(dep.base, "test", config)
        t0 = time.perf_counter()
        compiled = torch.compile(dep.base)  # default Inductor settings, the primary BF16 comparator
        unit.rec["bf16_compiled"]["test"] = {**self.ledger.score(compiled, "test", config),
                                             "seconds": time.perf_counter() - t0}
        del compiled
        torch._dynamo.reset()
        for method, schedule in self.cells:
            self._score_cell(unit, dep, method, schedule, schedules[schedule], "test", None)
        self._emulation(unit, dep, schedules, "test")
        unit.rec["seconds"]["test"] = time.perf_counter() - began
        self.log(f"  B {unit.label} test: BF16 {unit.rec['bf16']['test']['nll']:.5f} compiled "
                 f"{unit.rec['bf16_compiled']['test']['nll']:.5f} | dNLL " + "  ".join(
                     f"{m.removesuffix('_gptq')}: " + " ".join(f"{unit.rows[(m, s)]['test_delta_nll']:+.4f}"
                                                               for s in schedules if (m, s) in unit.rows)
                     for m in SELECTIVE_METHODS) + f" ({unit.rec['seconds']['test']:.0f}s)")
        part_c(unit, dep)
        del dep
        unit.candidates = unit.static = None
        torch._dynamo.reset()
        torch.cuda.empty_cache()


# ======================================================================================
# Part C: one Williams-balanced CUDA-graph session per model
# ======================================================================================
def _rel(a: Tensor, b: Tensor) -> float:
    """Relative L2 difference ``||a - b|| / ||b||`` of FP32 values with FP64 sums, one leading row at a time
    (``e2e._rel`` makes three FP32 copies of the logits: 5 GB for the 50m model)."""
    num = torch.zeros((), dtype=torch.float64, device=a.device)
    den = torch.zeros((), dtype=torch.float64, device=a.device)
    for x, y in zip(a, b):
        y32 = y.float()
        num += (x.float() - y32).double().square().sum()
        den += y32.double().square().sum()
    return (num.sqrt() / den.sqrt().clamp_min(1e-30)).item()


def clone_shared(model):
    """A copy of ``model`` whose parameters and buffers are the same tensors (module slots can then differ)."""
    memo = {id(t): t for t in (*model.parameters(), *model.buffers())}
    return copy.deepcopy(model, memo)


def random_deployment(device, config, batch: int, seed: int) -> tuple[Deployed, Tensor]:
    """A random-weight BF16 model with round-to-nearest NVFP4 layers of every family (latency only), as C6-02."""
    torch.manual_seed(seed)
    with torch.device(device):
        model = Transformer(config).to(torch.bfloat16).eval()
    tokens = torch.randint(0, config.vocab_size, (batch, config.sequence_length), device=device)
    linears = q.quantized_linears(model)
    g = torch.Generator(device=device).manual_seed(seed + 5)
    angles = {n: torch.rand(m.in_features // 16, 4, 8, generator=g, device=device) * 2 * math.pi
              for n, m in linears.items()}
    candidates = {}
    for family in FAMILIES:
        rot, layers, crosses = rq.kernel_rotation(family), {}, {}
        for n, m in linears.items():
            cross = rq.make_cross(rq.FAMILIES[family][0], m.in_features)
            cross = None if cross is None or cross.identity else cross
            weight = m.weight.float() if cross is None else cross.forward(m.weight.float())
            layers[n] = nb.NVFP4Linear.from_weight(weight, rot, angles[n] if rot == "adaptive_butterfly_b16" else None)
            crosses[n] = cross
        candidates[family] = {"layers": layers, "crosses": crosses}
    static = c503.calibrate(model, list(linears), {n: q.BlockHadamard(16) for n in linears}, tokens.cpu().numpy(),
                            batch, device)
    return Deployed(model, candidates, static, device), tokens


def exact_reference_fidelity(base, dep: Deployed, method: str, fused: Tensor, tokens: Tensor) -> dict:
    """The fused shared wide path against the unshared FP32 reference mix, on the logits of one forward.

    ``fused``: the logits of the uniform shared cell of ``method`` (the timed path). The reference model holds
    one ``rotated_qat.CrossInput`` per wide layer around the same NVFP4 layers. ``exact_shared``: the shared
    module with ``exact=True``, which must equal the reference bit for bit.
    """
    def logits(install) -> Tensor:
        model = clone_shared(base)
        install(model)
        with torch.inference_mode():
            return model(tokens)

    reference = logits(lambda m: dep.install_reference(m, method))
    out = {"total_logits": fused.numel(), "unequal_logits": c602._mismatches(fused, reference),
           "exact_reference_rel_l2": _rel(fused, reference),
           "exact_reference_max_abs_diff": c602._max_abs_diff(fused, reference)}
    exact = logits(lambda m: dep.install(m, method, [], exact=True))
    out["exact_shared_unequal_logits"] = c602._mismatches(exact, reference)
    return out


def summarize_part_c_model(row: dict, protocol: dict) -> dict:
    """Median GPU ms of every method, its speedups against both BF16 references, the shared-mix savings and
    the fidelity of the fused shared wide paths against the exact reference mix."""
    t, methods = row["timing"], part_c_methods(protocol)
    graph, comp = t["bf16_graph"]["gpu"]["median_ms"], t["bf16_compiled"]["gpu"]["median_ms"]
    table = {n: {"ms": t[n]["gpu"]["median_ms"], "iqr_ms": t[n]["gpu"]["iqr_ms"], "wall_ms": t[n]["wall"]["median_ms"],
                 "tokens_per_s": row["tokens_per_call"] / (t[n]["gpu"]["median_ms"] * 1e-3),
                 "speedup_vs_bf16_graph": graph / t[n]["gpu"]["median_ms"],
                 "speedup_vs_bf16_compiled": comp / t[n]["gpu"]["median_ms"]} for n in methods}
    kinds = row["kernel_kinds_per_forward"]
    shared = {}
    for method, unshared in UNSHARED_OF.items():
        a, b = cell_key(method, UNIFORM), cell_key(unshared, UNIFORM)
        shared[method] = {"shared_ms": table[a]["ms"], "unshared_ms": table[b]["ms"],
                          "speedup_vs_unshared": table[b]["ms"] / table[a]["ms"],
                          "saved_ms": table[b]["ms"] - table[a]["ms"],
                          "cross_mix_launches": [kinds[a].get("cross_mix", 0), kinds[b].get("cross_mix", 0)],
                          "cross_mix_launches_saved": kinds[b].get("cross_mix", 0) - kinds[a].get("cross_mix", 0)}
    selective = {}
    for method in SELECTIVE_METHODS:
        uniform = table[cell_key(method, UNIFORM)]["ms"]
        selective[method] = {s: {"ms": table[cell_key(method, s)]["ms"], "bf16_layers": len(row["schedules"][s]),
                                 "overhead_vs_uniform_ms": table[cell_key(method, s)]["ms"] - uniform,
                                 "speedup_vs_bf16_compiled": comp / table[cell_key(method, s)]["ms"]}
                             for s in row["schedules"]}
    fidelity = {m: {"exact_reference_rel_l2": f["exact_reference_rel_l2"],
                    "unequal_logits_fraction": f["unequal_logits"] / f["total_logits"],
                    "bit_identical_to_exact_reference": f["unequal_logits"] == 0,
                    "exact_shared_bit_identical_to_exact_reference": f["exact_shared_unequal_logits"] == 0}
                for m, f in row["exact_reference_fidelity"].items()}
    return {"bf16_graph_ms": graph, "bf16_compiled_ms": comp, "methods": table, "shared_gate_up": shared,
            "selective": selective, "exact_reference_fidelity": fidelity}


def timing_session(device, name: str, config, dep: Deployed, tokens: Tensor, schedules: dict, protocol: dict,
                   flush: Tensor, log, weights: dict) -> dict:
    """Every scored cell as a CUDA graph, compiled BF16 and the BF16 graph in one Williams-balanced session."""
    t, cells, methods = protocol["timing"], grid_cells(protocol), part_c_methods(protocol)
    base, rows = dep.base, tokens.numel()

    def forward(m):
        def run():
            with torch.inference_mode():
                return m(tokens)
        return run

    torch.cuda.empty_cache()  # graph captures use a private pool: cached blocks of the scoring would stay unused
    compiled = torch.compile(base)  # default Inductor settings, as the C5-03 / C6-02 primary BF16 comparator
    began = time.perf_counter()
    with torch.inference_mode():
        for _ in range(t["compiled_warmup"]):
            compiled(tokens)
    torch.cuda.synchronize()
    compile_seconds = time.perf_counter() - began
    with torch.inference_mode():
        reference, compiled_logits = base(tokens), compiled(tokens)
    pool, holder = torch.cuda.graph_pool_handle(), {}
    functions = {"bf16_compiled": forward(compiled),
                 "bf16_graph": c503.capture_shared(lambda: holder.__setitem__("y", forward(base)()), pool)}
    functions["bf16_graph"]()
    torch.cuda.synchronize()
    checks = {"bf16_graph_logits_equal_eager_bitwise": _bitwise_equal(holder["y"], reference)}
    compiled_parity = {"logits_finite": bool(torch.isfinite(compiled_logits).all()),
                       "logits_numel": compiled_logits.numel(),
                       "logits_rel_diff_vs_bf16_graph": _rel(compiled_logits, holder["y"]),
                       "logits_max_abs_diff_vs_bf16_graph": c602._max_abs_diff(compiled_logits, holder["y"])}
    rel = {"bf16_compiled": compiled_parity["logits_rel_diff_vs_bf16_graph"]}
    del compiled_logits
    holder.clear()
    variants, census, fallbacks, fidelity = {}, {}, {}, {}
    for method, schedule in cells:
        key, bf16 = cell_key(method, schedule), schedules[schedule]
        variant = clone_shared(base)
        dep.install(variant, method, bf16)
        variants[key], census[key] = variant, sel.module_census(variant)
        fallbacks[key] = lt_fallback_layers(config, rows, rq.kernel_rotation(METHODS[method].family), bf16, device)
        with torch.inference_mode():
            eager = variant(tokens)
        rel[key] = _rel(eager, reference)
        if method in UNSHARED_OF:  # the same schedule with one mix per layer
            scratch = clone_shared(base)
            dep.install(scratch, UNSHARED_OF[method], bf16)
            with torch.inference_mode():
                checks[f"{key}_logits_equal_unshared_bitwise"] = _bitwise_equal(eager, scratch(tokens))
            del scratch
            if schedule == UNIFORM:
                fidelity[method] = exact_reference_fidelity(base, dep, method, eager, tokens)
        functions[key] = c503.capture_shared(lambda v=variant: holder.__setitem__("y", forward(v)()), pool)
        functions[key]()
        torch.cuda.synchronize()
        checks[f"{key}_graph_logits_equal_eager_bitwise"] = _bitwise_equal(holder["y"], eager)
        holder.clear()
        del eager
    del reference
    torch.cuda.empty_cache()
    functions = {k: functions[k] for k in methods}
    profile = {k: c602._kinds(p) for k, p in c602.kernel_profile(functions, flush, reps=PROFILE_REPS_C).items()}
    timed, orders = c602.timing(functions, t, t["squares"], flush)
    row = {"config": asdict(config), "batch": tokens.shape[0], "tokens_per_call": rows, "weights": weights,
           "schedules": schedules, "compile_seconds": compile_seconds, "checks": checks,
           "bf16_compiled_parity": compiled_parity, "logits_rel_diff_vs_bf16": rel, "census": census,
           "lt_fallback_layers": fallbacks, "exact_reference_fidelity": fidelity,
           "shared_gate_up_modules": sum(len(sel.shared_modules(v)) for v in variants.values()),
           "kernel_kinds_per_forward": profile, "williams_orders": orders, "timing": timed}
    row["summary"] = summarize_part_c_model(row, protocol)
    s = row["summary"]
    log(f"  C {name}: bf16 graph {s['bf16_graph_ms']:.3f} compiled {s['bf16_compiled_ms']:.3f} ms | " + "  ".join(
        f"{m.removesuffix('_gptq')} " + "/".join(f"{s['methods'][cell_key(m, sch)]['ms']:.3f}"
                                               for mm, sch in cells if mm == m) for m in METHODS))
    del functions, variants, pool, compiled
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    return row


# ======================================================================================
# Analysis (pure functions of the stored records; the validator recomputes them)
# ======================================================================================
def _preset_units(units: list[dict], preset: str) -> list[dict]:
    return [u for u in units if u["preset"] == preset]


def _rows(unit: dict) -> dict:
    return {cell_key(r["method"], r["schedule"]): r for r in unit["grid"]}


def contrast_specs(protocol: dict, layers: int) -> list[dict]:
    """Pre-declared paired contrasts x - y of the NLL at the same checkpoints (lower is better)."""
    budgets, neg = protocol["budgets"], protocol["negative_control_k"]
    tops = [(k, UNIFORM if k == 0 else f"top_{k}_val") for k in budgets]
    out = []
    for m in SELECTIVE_METHODS:
        for k, s in tops[1:]:
            out.append({"kind": "budget_vs_uniform", "x": cell_key(m, s), "y": cell_key(m, UNIFORM), "k": [k, 0]})
        if layers in budgets:  # the val-ranked budget of the same size as "every down projection"
            out.append({"kind": "val_ranked_vs_all_down", "x": cell_key(m, f"top_{layers}_val"),
                        "y": cell_key(m, ALL_DOWN), "k": [layers, layers]})
        out.append({"kind": "val_ranked_vs_first_last_blocks", "x": cell_key(m, tops[-1][1]),
                    "y": cell_key(m, FIRST_LAST), "k": [budgets[-1], 2 * len(sel.LINEAR_KINDS)]})
        out.append({"kind": "val_ranked_vs_negative_control", "x": cell_key(m, f"top_{neg}_val"),
                    "y": cell_key(m, f"bottom_{neg}_val"), "k": [neg, neg]})
    for m in SELECTIVE_METHODS[1:]:  # the static scale and the shared wide rotations against dynamic block-16
        for k, s in tops:
            out.append({"kind": "method_vs_had_b16", "x": cell_key(m, s), "y": cell_key(SELECTIVE_METHODS[0], s),
                        "k": [k, k]})
    return out


def verdict(stats: dict) -> str:
    """Pre-declared reading of x - y of an NLL: lower is better; 'significant' is Holm t-test p < 0.05."""
    if stats["mean"] == 0:
        return "ties (no difference)"
    side = "helps" if stats["mean"] < 0 else "loses"
    return f"{side} (significant)" if stats["p_holm"] < 0.05 else f"ties ({side} direction, not significant)"


def analyze(payload: dict) -> dict:
    protocol, units = payload["protocol"], payload["units"]
    sensitivity, cells, contrasts = {}, {}, {}
    for preset in protocol["presets"]:
        group = _preset_units(units, preset)
        layers = PRESETS[preset].layers
        sensitivity[preset] = sensitivity_profile(group, layers, protocol["top_k_shares"])
        rows = [_rows(u) for u in group]
        table = {}
        for key in rows[0]:
            entry = {"bf16_layers": rows[0][key]["bf16_layer_count"]}
            for split in SPLITS:
                entry[split] = {"nll": c4.mean_sd([r[key][f"{split}_nll"] for r in rows]),
                                "delta_nll": c4.mean_sd([r[key][f"{split}_delta_nll"] for r in rows])}
            table[key] = entry
        for key, entry in table.items():  # the share of the uniform W4A4 loss of the same method that the schedule removes
            uniform = table[cell_key(key.split("@")[0], UNIFORM)]
            for split in SPLITS:
                base = uniform[split]["delta_nll"]["mean"]
                entry[split]["recovered_fraction"] = 1.0 - entry[split]["delta_nll"]["mean"] / base if base > 0 else None
        cells[preset] = {
            "bf16": {split: c4.mean_sd([u["bf16"][split]["nll"] for u in group]) for split in SPLITS},
            "bf16_compiled": {"test": c4.mean_sd([u["bf16_compiled"]["test"]["nll"] for u in group])},
            "cells": table}
        entries = []
        for spec in contrast_specs(protocol, layers):
            entry = dict(spec)
            for split in SPLITS:
                diffs = [r[spec["x"]][f"{split}_nll"] - r[spec["y"]][f"{split}_nll"] for r in rows]
                entry[split] = {**c4.paired_t_df2(diffs), "p_sign_flip": c502.sign_flip_p(diffs)}
            entries.append(entry)
        for split in SPLITS:  # Holm-Bonferroni inside one model and split
            for key, src in (("p_holm", "p_two_sided"), ("p_sign_flip_holm", "p_sign_flip")):
                for e, p in zip(entries, c4.holm_bonferroni([e[split][src] for e in entries])):
                    e[split][key] = p
            for e in entries:
                e[split]["verdict"] = verdict(e[split])
        contrasts[preset] = entries
    presets = list(protocol["presets"])
    cross = None
    if len(presets) == 2 and len({PRESETS[p].layers for p in presets}) == 1:
        a, b = (sensitivity[p] for p in presets)
        cross = {"presets": presets,
                 "spearman": {d: spearman(a["pooled"][d], b["pooled"][d]) for d in DIRECTIONS},
                 "top_k_overlap": {str(k): len(set(a["ranking"][:k]) & set(b["ranking"][:k]))
                                   for k in protocol["top_k_shares"]}}
    grid = [r for u in units for r in u["grid"]]
    expected = [_expected(u["config"], u["probe_rows"], r["method"], payload["schedules"][u["preset"]][r["schedule"]])
                for u in units for r in u["grid"]]
    delegated = sum(e["delegated"] for e in expected)
    # one mix per W4A4 layer of a wide method without sharing; the measured launches are fewer by the shared pairs
    unshared_mixes = sum(e["cross_mix"] + e["shared_pairs"] for e in expected)
    cross_mix = sum(r["kernels"].get("cross_mix", 0) for r in grid)
    emulation = [{"preset": u["preset"], "seed": u["seed"], "split": split, **u["emulation"][split]}
                 for u in units for split in SPLITS]
    reproduction = []
    for u in units:
        for split in SPLITS:
            ref = u["reference"][split]
            for row in ("bf16", "w4a4"):
                theirs = ref[f"c6_01_{row}_nll"]
                reproduction.append({"preset": u["preset"], "seed": u["seed"], "split": split, "row": row,
                                     "nll": ref[f"{row}_nll"], "c6_01_nll": theirs,
                                     "abs_diff": None if theirs is None else abs(ref[f"{row}_nll"] - theirs)})
    diffs = [r["abs_diff"] for r in reproduction if r["abs_diff"] is not None]
    families = [c for u in units for c in u["candidates"].values()]
    matches = [c["matches_c6_01"] for c in families if c["matches_c6_01"] is not None]
    max_emulation = max(e["abs_diff"] for e in emulation)
    return {
        "n_seeds": N_SEEDS, "df": N_SEEDS - 1, "sign_flip_min_p": SIGN_FLIP_MIN_P,
        "endpoint": "NLL of the scored (timed) forward. Contrast differences are x - y at the same checkpoints; "
                    "lower is better. delta_nll is the cell minus the BF16 forward of the same checkpoint.",
        "sensitivity": sensitivity, "cross_preset_sensitivity": cross, "cells": cells, "contrasts": contrasts,
        "hardware": {
            "rows": len(grid),
            "fp4_gemm_kernels": sum(r["kernels"].get("fp4_gemm", 0) for r in grid),
            "nvfp4_modules": sum(r["census"]["nvfp4_modules"] for r in grid),
            "bf16_block_linears": sum(r["census"]["bf16_block_linears"] for r in grid),
            "emulated_modules": sum(r["census"]["emulated_modules"] for r in grid),
            "other_modules": sum(r["census"]["other_modules"] for r in grid),
            "lt_fallback_layers": sum(r["lt_fallback_layers"] for r in grid),
            "shared_gate_up_modules": sum(r["census"]["shared_gate_up_modules"] for r in grid),
            "cross_mix_kernels": cross_mix,
            "cross_mix_kernels_without_sharing": unshared_mixes,
            "cross_mix_launches_saved_by_sharing": unshared_mixes - cross_mix,
            "unintended_fallbacks": sum(r["census"]["emulated_modules"] + r["census"]["other_modules"]
                                        + r["lt_fallback_layers"] for r in grid),
            "layers_delegated_to_c5_03_by_design": delegated,
            "decode_checked_matrices": sum(c["hw_weights_checked_matrices"] for c in families),
            "decode_exact_matrices": sum(c["hw_weights_decode_exact_matrices"] for c in families)},
        "hardware_vs_emulation": {"rows": emulation, "max_abs_nll_difference": max_emulation,
                                  "tolerance_nats": protocol["emulation_parity_nats"],
                                  "passed": max_emulation <= protocol["emulation_parity_nats"]},
        "c6_01_reproduction": {"rows": reproduction, "max_abs_nll_difference": max(diffs) if diffs else None,
                               "tolerance_nats": protocol["reproduction_tolerance_nats"],
                               "effective_weights_matching_c6_01": [sum(matches), len(matches)]},
    }


def _dominates(a: dict, b: dict) -> bool:
    return (a["latency_ms"] <= b["latency_ms"] and a["test_nll"] <= b["test_nll"]
            and (a["latency_ms"] < b["latency_ms"] or a["test_nll"] < b["test_nll"]))


def _group(method: str, schedule: str | None) -> str:
    if schedule is None:
        return "bf16"
    if schedule == UNIFORM:
        return "shared_uniform" if METHODS[method].shared else "uniform_w4a4"
    if schedule.startswith("top_"):
        return "selective"
    return "negative_control" if schedule.startswith("bottom_") else "structural"


def _seed_test_nlls(units: list[dict], method: str) -> list[float]:
    """Test NLL of a Pareto point at every seed of its model."""
    if method == "bf16_compiled":
        return [u["bf16_compiled"]["test"]["nll"] for u in units]
    if method == "bf16_graph":
        return [u["bf16"]["test"]["nll"] for u in units]
    return [_rows(u)[method]["test_nll"] for u in units]


def frontier_unresolved_pairs(frontier: list[str], by_name: dict, units: list[dict]) -> list[dict]:
    """Adjacent points of the strict frontier (fastest first) that these measurements do not tell apart.

    ``latency_sub_iqr``: the median latency gap is below the larger round-mean IQR of the two cells.
    ``nll_gain_within_se``: the mean test NLL gain of the slower cell over the seeds is at most its standard
    error (paired differences at the same checkpoints).
    """
    out = []
    for fast, slow in zip(frontier, frontier[1:]):
        a, b = by_name[fast], by_name[slow]
        gap, limit = b["latency_ms"] - a["latency_ms"], max(a["latency_iqr_ms"], b["latency_iqr_ms"])
        gain = c4.mean_sd([x - y for x, y in zip(_seed_test_nlls(units, fast), _seed_test_nlls(units, slow))])
        se = gain["sd"] / math.sqrt(len(gain["values"]))
        flags = {"latency_sub_iqr": gap < limit, "nll_gain_within_se": abs(gain["mean"]) <= se}
        if any(flags.values()):
            out.append({"faster": fast, "slower": slow, "latency_gap_ms": gap, "max_iqr_ms": limit,
                        "test_nll_gain": gain["mean"], "test_nll_gain_se": se, **flags})
    return out


def pareto(payload: dict) -> dict:
    """Latency (Part C GPU median ms, trained seed) against test NLL (three-seed mean of the scored forward).

    ``frontier`` holds every measured point. ``frontier_c6_02_methods`` uses the C6-02 method set only (both BF16
    references and the four uniform W4A4 paths with one mix per layer), so the two differ by what C6-03 adds.
    ``frontier_unresolved_pairs`` marks the adjacent frontier points whose order is inside the timing spread or
    the seed spread (``frontier_unresolved_pairs``): the strict frontier lists them, the data do not separate them.
    """
    protocol, out = payload["protocol"], {}
    cells = grid_cells(protocol)
    for preset in protocol["presets"]:
        row = payload["part_c"]["models"].get(preset)
        if row is None:
            continue
        table, c = row["summary"]["methods"], payload["analysis"]["cells"][preset]
        bf16 = c["bf16"]["test"]["mean"]
        points = [{"method": "bf16_compiled", "schedule": None, "group": "bf16", "bf16_layers": None,
                   "test_nll": c["bf16_compiled"]["test"]["mean"], "nll_source": "live_compiled_bf16"},
                  {"method": "bf16_graph", "schedule": None, "group": "bf16", "bf16_layers": None,
                   "test_nll": bf16, "nll_source": "live_bf16"}]
        for method, schedule in cells:
            key = cell_key(method, schedule)
            points.append({"method": key, "schedule": schedule, "group": _group(method, schedule),
                           "bf16_layers": c["cells"][key]["bf16_layers"],
                           "test_nll": c["cells"][key]["test"]["nll"]["mean"], "nll_source": "live_w4a4"})
        for p in points:
            p.update(latency_ms=table[p["method"]]["ms"], latency_iqr_ms=table[p["method"]]["iqr_ms"],
                     test_delta_nll=p["test_nll"] - bf16, wide=p["method"].split("@")[0] in WIDE_METHODS)
        points.sort(key=lambda p: (p["latency_ms"], p["test_nll"]))
        frontier = c602._frontier(points)
        old = [p for p in points if p["group"] in ("bf16", "uniform_w4a4")]
        old_frontier = c602._frontier(old)
        new = [p for p in points if p["group"] not in ("bf16", "uniform_w4a4")]
        comp = next(p for p in points if p["method"] == "bf16_compiled")
        for p in points:
            p["on_frontier"] = p["method"] in frontier
            p["dominated_by_bf16_compiled"] = p is not comp and _dominates(comp, p)
            p["faster_than_bf16_compiled"] = p["latency_ms"] < comp["latency_ms"]
        by_name = {p["method"]: p for p in points}
        dominated = {m: [n["method"] for n in new if _dominates(n, by_name[m])] for m in old_frontier}
        uniform = {p["method"]: [n["method"] for n in new if _dominates(n, p)] for p in old
                   if p["group"] == "uniform_w4a4"}
        wide_fast = [p["method"] for p in points if p["wide"] and p["faster_than_bf16_compiled"]]
        out[preset] = {
            "points": points, "frontier": frontier, "frontier_c6_02_methods": old_frontier,
            "new_frontier_points": [m for m in frontier if by_name[m]["group"] not in ("bf16", "uniform_w4a4")],
            "c6_02_frontier_points_dominated": {m: d for m, d in dominated.items() if d},
            "uniform_w4a4_dominated": uniform,
            "uniform_w4a4_all_dominated": all(uniform.values()),
            "dominated_by_bf16_compiled": [p["method"] for p in points if p["dominated_by_bf16_compiled"]],
            "faster_than_bf16_compiled": [p["method"] for p in points if p is not comp and p["faster_than_bf16_compiled"]],
            "wide_faster_than_bf16_compiled": wide_fast,
            "wide_on_frontier": [m for m in frontier if by_name[m]["wide"]],
            "wide_on_frontier_faster_than_bf16_compiled": [m for m in frontier if m in wide_fast],
            "frontier_strengthened": any(by_name[m]["group"] not in ("bf16", "uniform_w4a4") for m in frontier),
            "frontier_unresolved_pairs": frontier_unresolved_pairs(frontier, by_name,
                                                                   _preset_units(payload["units"], preset)),
        }
    return out


def timing_anomalies(payload: dict) -> dict:
    """Stall-affected timed cells of Part C from the raw events (the C6-02 rule). Deterministic in the payload."""
    flagged, max_rel = [], 0.0
    for name, row in payload["part_c"]["models"].items():
        for method, rec in row["timing"].items():
            gpu = rec["gpu"]
            events = gpu["event_samples_ms"]
            event_median = float(np.median([x for r in events for x in r]))
            limit = max(STALL_EVENT_FACTOR * event_median, STALL_EVENT_MIN_MS)
            stalls = sum(any(x > limit for x in r) for r in events)
            rel = gpu["iqr_ms"] / gpu["median_ms"]
            max_rel = max(max_rel, rel)
            if rel > STALL_REL_IQR or stalls >= STALL_MIN_ROUNDS:
                flagged.append({"model": name, "method": method, "median_ms": gpu["median_ms"], "iqr_ms": gpu["iqr_ms"],
                                "rel_iqr": rel, "event_median_ms": event_median, "stall_rounds": stalls})
    return {"flagged": flagged, "max_rel_iqr": max_rel}


def summarize(payload: dict) -> dict:
    protocol, a = payload["protocol"], payload["analysis"]
    part_a = {}
    for preset, s in a["sensitivity"].items():
        c = s["concentration"]["restore_bf16"]
        part_a[preset] = {
            "w4a4_val_delta_nll": s["w4a4_delta_nll"]["mean"],
            "top_layers": [[n, g] for n, g in zip(s["ranking"][:protocol["budgets"][-1]], s["ranking_gain"])],
            "gini": c["gini"], "top_k_share": c["top_k_share"], "negative_layers": c["negative_layers"],
            "share_by_kind": {k: v["share"] for k, v in c["by_kind"].items()},
            "share_by_block": [v["share"] for v in c["by_block"]],
            "additivity": s["additivity"], "seed_spearman": s["agreement"]["seed_spearman"]["restore_bf16"],
            "restore_vs_isolate_spearman": s["agreement"]["restore_vs_isolate_spearman"]}
    part_b = {}
    for preset, c in a["cells"].items():
        part_b[preset] = {
            "bf16_test_nll": c["bf16"]["test"]["mean"], "bf16_compiled_test_nll": c["bf16_compiled"]["test"]["mean"],
            "schedules": payload["schedules"][preset],
            "test": {k: {"bf16_layers": v["bf16_layers"], "nll": v["test"]["nll"]["mean"],
                         "delta_nll": v["test"]["delta_nll"]["mean"], "delta_nll_sd": v["test"]["delta_nll"]["sd"],
                         "recovered_fraction": v["test"]["recovered_fraction"]} for k, v in c["cells"].items()},
            "contrasts_test": [{"kind": e["kind"], "x": e["x"], "y": e["y"], "k": e["k"], "mean": e["test"]["mean"],
                                "ci95": e["test"]["ci95"], "p_holm": e["test"]["p_holm"],
                                "p_sign_flip": e["test"]["p_sign_flip"], "verdict": e["test"]["verdict"]}
                               for e in a["contrasts"][preset]]}
    part_c = {name: {"weights": row["weights"]["kind"], "bf16_graph_ms": row["summary"]["bf16_graph_ms"],
                     "bf16_compiled_ms": row["summary"]["bf16_compiled_ms"],
                     "ms": {k: v["ms"] for k, v in row["summary"]["methods"].items()},
                     "speedup_vs_bf16_compiled": {k: v["speedup_vs_bf16_compiled"]
                                                  for k, v in row["summary"]["methods"].items()},
                     "shared_gate_up": row["summary"]["shared_gate_up"],
                     "exact_reference_fidelity": row["summary"]["exact_reference_fidelity"]}
              for name, row in payload["part_c"]["models"].items()}
    conclusions = {preset: {k: p[k] for k in (
        "frontier", "frontier_c6_02_methods", "new_frontier_points", "c6_02_frontier_points_dominated",
        "uniform_w4a4_dominated", "uniform_w4a4_all_dominated", "wide_faster_than_bf16_compiled", "wide_on_frontier",
        "wide_on_frontier_faster_than_bf16_compiled", "frontier_strengthened", "frontier_unresolved_pairs")}
        for preset, p in payload["pareto"].items()}
    return {"part_a": part_a, "cross_preset_sensitivity": a["cross_preset_sensitivity"], "part_b": part_b,
            "hardware": a["hardware"], "hardware_vs_emulation_max_abs_nll": a["hardware_vs_emulation"]["max_abs_nll_difference"],
            "c6_01_reproduction_max_abs_nll": a["c6_01_reproduction"]["max_abs_nll_difference"],
            "effective_weights_matching_c6_01": a["c6_01_reproduction"]["effective_weights_matching_c6_01"],
            "part_c": part_c, "pareto_conclusions": conclusions, "timing_anomalies": timing_anomalies(payload),
            "scoring_ledger": payload["scoring_ledger"]}


def _fmt(x, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def caveats(payload: dict) -> list[str]:
    protocol, a, s = payload["protocol"], payload["analysis"], payload["summary"]
    seeds = len(protocol["seeds"])
    out = [
        f"Statistics use {seeds} seeds per model (df = {a['df']}): the paired t-test p-values rest on a normality "
        f"assumption that three differences cannot check, and the exact two-sided sign-flip p-value cannot fall "
        f"below {a['sign_flip_min_p']} (so no sign-flip result survives a Holm adjustment). 'significant' in a "
        "verdict is the Holm-adjusted t-test at 0.05 inside one model and split.",
        "The seeds of a model share the calibration draw and the evaluation tokens; they differ in the training "
        "run. The checkpoints are short training runs (BF16 test NLL " + ", ".join(
            f"{p} {v['bf16_test_nll']:.4f}" for p, v in s["part_b"].items()) + "): sensitivity rankings of "
        "longer-trained models may differ.",
        "The ranking score is the pooled val.bin NLL gain of keeping one layer in BF16 inside the all-W4A4 "
        "hadamard_b16_gptq model. The same frozen schedules are applied to the static-scale and the wide-rotation "
        "methods (no per-method ranking). Layer effects are not additive: the additivity ratios compare the sum of "
        "the single-layer effects with the full W4A4 loss, per direction: " + "; ".join(
            f"{p} restore {_fmt(v['additivity']['restore_bf16'], 3)}, isolate {_fmt(v['additivity']['isolate_w4a4'], 3)}"
            for p, v in s["part_a"].items()) + ".",
        "A retained layer keeps its trained BF16 weights; the W4A4 layers keep the GPTQ weights that were fitted "
        "for the all-W4A4 model with BF16-model Hessians (no re-calibration per schedule).",
        "The scored forward is the timed forward (BF16-cast model, inference mode, no autocast). Its BF16 NLL "
        "differs slightly from the C6-01 protocol (FP32 master weights under autocast); both are recorded per "
        "checkpoint, and the C6-01 protocol rows are compared with the pinned C6-01 result: maximum absolute NLL "
        f"difference {_fmt(s['c6_01_reproduction_max_abs_nll'], 9)} nats, effective-weight digests equal to C6-01 for "
        f"{s['effective_weights_matching_c6_01'][0]} of {s['effective_weights_matching_c6_01'][1]} family builds.",
        "Hardware evidence per scored cell: the module census and the CUPTI kernel launches of one probe forward "
        f"(train.bin windows). Over {a['hardware']['rows']} cells: {a['hardware']['fp4_gemm_kernels']} FP4 GEMM "
        f"launches for {a['hardware']['nvfp4_modules']} NVFP4 modules, {a['hardware']['bf16_block_linears']} BF16 "
        f"block linears, {a['hardware']['emulated_modules']} emulated modules, "
        f"{a['hardware']['other_modules']} other modules, "
        f"{a['hardware']['lt_fallback_layers']} cuBLASLt workspace fallbacks "
        f"({a['hardware']['unintended_fallbacks']} unintended fallbacks in total). "
        f"{a['hardware']['shared_gate_up_modules']} shared gate/up modules launched "
        f"{a['hardware']['cross_mix_kernels']} cross-mix kernels where one mix per layer needs "
        f"{a['hardware']['cross_mix_kernels_without_sharing']} "
        f"({a['hardware']['cross_mix_launches_saved_by_sharing']} saved, one per shared module). "
        f"{a['hardware']['layers_delegated_to_c5_03_by_design']} layer forwards use the C5-03 quantizer and "
        "torch._scaled_mm_v2 by the C6-02 routing (fs.delegated): they still run FP4 GEMMs and are predicted from the "
        "model shape.",
        f"Hardware against FP32 emulation ({protocol['emulated_cell'][0]}@{protocol['emulated_cell'][1]}, both "
        f"splits, every checkpoint): maximum absolute NLL difference "
        f"{_fmt(s['hardware_vs_emulation_max_abs_nll'], 9)} nats (tolerance {protocol['emulation_parity_nats']}).",
        "The shared gate/up module computes the FP32 mix once per call and gives it to both layers; the mix is "
        "local to that call (no state between calls). Its outputs equal one FastCrossInput per layer bit for bit "
        "(checked on the logits of every shared cell in Part C, by equal uniform-schedule NLLs in Part B, and by "
        f"{payload['shared_cross_parity']['cases']} module cases that include an in-place change of the input "
        "between calls, two CUDA streams, a failing gate and hooks on the gate that change the mixed tensor or the "
        "input in place). Sharing contract inside one call: " + sel.SHARING_CONTRACT + " Deployment scope: "
        + sel.COMPILE_QUALIFICATION + ".",
        "The fused cross-mix kernel is the C6-02 latency path: where cuBLAS picks another summation order its mixed "
        "values differ from rotated_qat.CrossInput by FP32 rounding, a difference can change an FP4 code, and later "
        "blocks amplify it. The wide NLLs here are those of the timed fused path, not of the C6-01 reference mix. "
        "Measured against the " + FIDELITY_REFERENCE + ": " + "; ".join(
            _fidelity_text(name, row) for name, row in payload["part_c"]["models"].items()) + ". The shared module "
        "with exact=True equals that reference bit for bit in every one of these comparisons.",
        "Part C latencies come from one session per model on a GPU that also drives the desktop. They are the "
        "latencies of the weights that were timed: the seed-"
        f"{protocol['part_c']['trained_seed']} trained checkpoint and its GPTQ NVFP4 layers on train.bin windows for "
        + ", ".join(n for n in payload["part_c"]["models"] if n in protocol["presets"]) + ", and random weights with "
        "random tokens for " + (", ".join(protocol["part_c"]["proxy_ranking"]) or "no model") + ". No other seed or "
        "weight set was timed, so this run does not show that latency is independent of the weight values. The NLL "
        "axis of the Pareto is the three-seed test mean. Differences between cells that are smaller than their "
        "round-mean IQR do not order them. " + _timing_caveat(payload),
        *(f"Latency only, {name}: random weights with round-to-nearest NVFP4 layers; its schedules map the "
          f"{protocol['part_c']['proxy_ranking'][name]} ranking to the same relative depth and projection type "
          "(no trained ranking and no NLL exist for this model). Fidelity of its shared full-width timing paths "
          "against the exact reference mix: " + _fidelity_text(name, payload["part_c"]["models"][name]) + "."
          for name in payload["part_c"]["models"] if name in protocol["part_c"]["proxy_ranking"]),
        *_pareto_caveats(payload),
        ("test.bin: at startup Shards(verify=True) reads all three shards, test.bin included. It hashes each file "
         "(SHA-256) and scans the tokens for the token range, the leading EOT token and the document boundaries. "
         "Then the shards are mapped read-only and splits.forbid('test') locks test.bin. No model scoring and no "
         "schedule selection reads test.bin before the freeze: it stays" if payload["data"]["sha256_verified"]
         else "test.bin (synthetic, generated by this run, not verified at startup): it stays") + " locked in the "
        f"SplitLedger with {payload['scoring_ledger']['split_reads_at_freeze']['test']} reads until the freeze after "
        f"{payload['scoring_ledger']['frozen_after_val_scorings']} val.bin scorings; "
        f"the access log holds {len(payload['data']['test_access']['prior_openings'])} earlier opening(s) of "
        "test.bin (verify_external_evidence compares this record with the retained log file).",
        *_history_caveats(payload),
    ]
    return out


def _fidelity_text(name: str, row: dict) -> str:
    parts = []
    for method, f in row["exact_reference_fidelity"].items():
        parts.append(f"{method} " + ("bit-identical logits" if f["unequal_logits"] == 0 else
                                     f"{f['unequal_logits']} of {f['total_logits']} logits differ, relative L2 "
                                     f"{f['exact_reference_rel_l2']:.10f}"))
    return f"{name} ({row['weights']['kind']}): " + ", ".join(parts)


def _history_caveats(payload: dict) -> list[str]:
    """The superseded canonical results, and whether this run selected the same schedules from val.bin."""
    if not payload["canonical"]:
        return []
    out = []
    for r in payload["meta"]["superseded_receipts"]:
        same = payload["schedules_sha256"] == r["test_opening"]["schedules_sha256"]
        out.append(
            f"Study history: the {r['schema_version']} canonical result (producer {r['producer_sha'][:7]}, result "
            f"commit {r['result_commit'][:7]}, SHA-256 {r['result_sha256'][:12]}) scored the same test.bin at "
            f"{r['test_opening']['timestamp']} and is superseded after the audit at commit {r['audit_commit'][:7]} "
            f"({r['audit_report']}). This run selected its schedules again from val.bin with the same pre-declared "
            f"rule; their digest {'equals' if same else 'differs from'} the superseded one "
            f"({payload['schedules_sha256'][:16]} / {r['test_opening']['schedules_sha256'][:16]}). The test.bin "
            "scores of the superseded run were known before this run; no rule or schedule was changed from them.")
    return out


def _timing_caveat(payload: dict) -> str:
    t = payload["summary"]["timing_anomalies"]
    rule = (f"relative IQR of round means above {STALL_REL_IQR}, or {STALL_MIN_ROUNDS}+ rounds with an event above "
            f"{STALL_EVENT_FACTOR:g}x the event median and {STALL_EVENT_MIN_MS:.3f} ms")
    if not t["flagged"]:
        return f"Timing anomalies: 0 stall-affected cells ({rule}); maximum relative IQR {t['max_rel_iqr']:.4f}."
    cells = "; ".join(f"{x['model']} {x['method']}: median {x['median_ms']:.6f} ms, IQR {x['iqr_ms']:.6f} ms, "
                      f"{x['stall_rounds']} stall rounds" for x in t["flagged"])
    return (f"Timing anomalies: {len(t['flagged'])} stall-affected cells ({rule}): {cells}. Ratios of these cells "
            f"reflect an affected session; maximum relative IQR {t['max_rel_iqr']:.4f}.")


def _pareto_caveats(payload: dict) -> list[str]:
    out = []
    for preset, p in payload["summary"]["pareto_conclusions"].items():
        comp = next(x for x in payload["pareto"][preset]["points"] if x["method"] == "bf16_compiled")
        wide = p["wide_on_frontier_faster_than_bf16_compiled"]
        out.append(
            f"Pareto {preset} (compiled BF16 {comp['latency_ms']:.3f} ms, test NLL {comp['test_nll']:.6f}): frontier "
            f"{p['frontier']}; C6-02 method set alone {p['frontier_c6_02_methods']}. C6-03 cells on the frontier: "
            f"{p['new_frontier_points'] or 'none'}. Uniform W4A4 paths dominated by a C6-03 cell: "
            f"{[m for m, d in p['uniform_w4a4_dominated'].items() if d] or 'none'} of "
            f"{list(p['uniform_w4a4_dominated'])}. Wide-rotation cells faster than compiled BF16: "
            f"{p['wide_faster_than_bf16_compiled'] or 'none'}; of these on the frontier: {wide or 'none'}.")
        pairs = p["frontier_unresolved_pairs"]
        out.append(
            f"Pareto {preset}, adjacent frontier points that these measurements do not separate "
            "(the strict frontier lists both; treat each pair as one operating point): " + ("; ".join(
                f"{x['faster']} / {x['slower']}: latency gap {x['latency_gap_ms']:.6f} ms against a round-mean IQR of "
                f"{x['max_iqr_ms']:.6f} ms" + (" (below the IQR)" if x["latency_sub_iqr"] else "")
                + f", test NLL gain {x['test_nll_gain']:.10f} +/- {x['test_nll_gain_se']:.10f} nats (SE over seeds"
                + (", gain within one SE)" if x["nll_gain_within_se"] else ")") for x in pairs) or "none") + ".")
    return out


# ======================================================================================
# Provenance and guarded output (the C6-02 rules for this result file)
# ======================================================================================
def reserved(path: Path) -> bool:
    path = Path(path)
    return any(fnmatch.fnmatchcase(name, RESERVED_PATTERN) for name in (path.name, path.resolve().name))


def _module_path(name: str) -> Path:
    return ROOT.joinpath(*name.split(".")).with_suffix(".py")


@functools.cache
def code_modules() -> tuple[str, ...]:
    """Every ``research.*`` module this driver imports, directly or transitively (static ``ast`` closure)."""
    return _closure(lambda name: _module_path(name).read_text() if _module_path(name).is_file() else None)


def _closure(source_of) -> tuple[str, ...]:
    import ast
    found, todo = set(), [DRIVER_MODULE]
    while todo:
        name = todo.pop()
        if name in found:
            continue
        text = source_of(name)
        if text is None:
            continue
        found.add(name)
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("research"):
                todo += [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                todo += [alias.name for alias in node.names if alias.name.startswith("research")]
    return tuple(sorted(found))


def code_sha256() -> str:
    digest = hashlib.sha256()
    for name in code_modules():
        digest.update(name.encode() + b"\0" + _module_path(name).read_bytes())
    return digest.hexdigest()


@functools.cache
def _code_modules_at_commit(git_sha: str) -> tuple[str, ...]:
    listing = c503._git("ls-tree", "-r", "--name-only", git_sha, "--", "research")
    if listing.returncode != 0:
        raise ValueError(f"cannot list the tree of commit {git_sha}")
    files = set(listing.stdout.decode().splitlines())
    return _closure(lambda n: c503._git_blob(git_sha, c503._module_repo_path(n)).decode()
                    if c503._module_repo_path(n) in files else None)


def _matches_current_summary_code(git_sha: str) -> bool:
    """True iff every ``SUMMARY_MODULES`` file of the producer commit has the bytes of the validating checkout."""
    return all(c503._git_blob(git_sha, c503._module_repo_path(m)) == _module_path(m).read_bytes()
               for m in SUMMARY_MODULES)


def pinned_inputs() -> dict:
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in PINNED_INPUTS}


def run_config_hash(shakedown: bool, protocol: dict, code: str, git_sha, env: dict, data_sha256: dict) -> str:
    return c503._digest({"schema": SCHEMA_VERSION, "shakedown": shakedown, "protocol": protocol, "code_sha256": code,
                         "git_sha": git_sha, "env": {k: env.get(k) for k in c503.ENV_KEYS}, "data": data_sha256})


def _guarded_relative(path: Path, *, canonical_dest: bool = False) -> Path:
    """``path`` relative to ``ROOT`` (no symlink resolution, no ``..``); a canonical destination is the canonical file."""
    if ".." in path.parts:
        raise ValueError(f"Refusing to write {path}: parent traversal ('..') is not allowed")
    try:
        relative = c503._relative_under_root(path)
    except ValueError as exc:
        if "parent traversal" in str(exc):
            raise
        raise ValueError(f"The canonical result goes to {CANONICAL_OUTPUT}, not {path}" if canonical_dest
                         else f"{path} is a reserved result path outside {ROOT}") from None
    if canonical_dest and relative != CANONICAL_OUTPUT.relative_to(ROOT):
        raise ValueError(f"The canonical result goes to {CANONICAL_OUTPUT}, not {path}")
    if not relative.parts or relative.name in ("", ".", ".."):
        raise ValueError(f"Refusing to write invalid path {path}")
    return relative


def verify_canonical_output_path(path: Path) -> Path:
    """The canonical file of this checkout, reached without ``..`` and without a symlink on the way or at the file."""
    path = Path(path)
    relative = _guarded_relative(path, canonical_dest=True)
    pre = c503._open_verified_parent_fd(path, relative, create=False)
    if pre is not None:
        os.close(pre[0])
    return relative


def write_json_atomic(path: Path, payload: dict, *, canonical_dest: bool = False) -> dict:
    """Lossless atomic write through one verified ``dir_fd`` and an ``O_EXCL`` same-directory temp file.

    ``canonical_dest``: atomic no-replace publication (``os.link`` of the verified temp file, then unlink), so a
    second producer gets ``FileExistsError`` instead of replacing the result. Other paths use ``os.replace``.
    """
    path = Path(path)
    guarded = canonical_dest or reserved(path)
    text = e2e._dumps_json(payload) + "\n"
    expected = json.loads(json.dumps(payload, allow_nan=False))
    if guarded:
        relative = _guarded_relative(path, canonical_dest=canonical_dest)
        dir_fd, filename = c503._open_verified_parent_fd(path, relative, create=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        dir_fd, filename = os.open(path.parent, c503._DIR_OPEN_FLAGS), path.name
    tmp_name = None
    try:
        fd, tmp_name = c503._create_temp_at(dir_fd, filename)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        rfd = os.open(tmp_name, os.O_RDONLY | c503._NOFOLLOW_FLAGS, dir_fd=dir_fd)
        with os.fdopen(rfd, "r", encoding="utf-8") as handle:
            reloaded = json.load(handle)
        if reloaded != expected:
            raise ValueError("JSON round trip is not lossless")
        if guarded:
            c503._check_not_symlink(filename, dir_fd, path, path)
        if canonical_dest:  # no-replace publication: link fails with FileExistsError if the name exists
            os.link(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
            os.unlink(tmp_name, dir_fd=dir_fd)
        else:
            os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
        os.fsync(dir_fd)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
        os.close(dir_fd)
    return reloaded


def gpu_memory_total_mib(device) -> float | None:
    """``memory.total`` of the device from ``nvidia-smi`` (MiB), or None."""
    if device.type != "cuda":
        return None
    uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
    try:
        out = subprocess.run(["nvidia-smi", "-i", uuid, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return float(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def idle_gpu_check(device, spec: dict) -> dict:
    """``nvidia-smi`` samples before the run: idle when every sample is valid and at most the limit."""
    samples = []
    for i in range(spec["samples"]):
        if i:
            time.sleep(spec["interval_seconds"])
        sample = h.gpu_telemetry(device) or {}
        samples.append({"utilization_pct": sample.get("utilization.gpu"), "memory_used_mib": sample.get("memory.used")})
    return {"samples": samples, **_idle_verdict(samples, spec, gpu_memory_total_mib(device))}


def _number(x) -> bool:
    """A finite ``int`` or ``float`` (not ``bool``)."""
    return type(x) in (int, float) and math.isfinite(x)


def _nonneg_float(x) -> bool:
    """A finite non-negative ``float`` (not ``bool``, not ``int``)."""
    return type(x) is float and math.isfinite(x) and x >= 0.0


FP32_MAX = float(np.finfo(np.float32).max)


def _fp32_nonneg(x) -> bool:
    """A finite non-negative ``float`` that IEEE-754 float32 holds exactly.

    ``c602._max_abs_diff`` takes the maximum of FP32 differences, so its result is an FP32 value: ``1e100`` and
    ``1e39`` (above the FP32 range) and ``0.1`` (no FP32 value) cannot be measurements.
    """
    return (_nonneg_float(x) and x <= FP32_MAX and math.isfinite(float(np.float32(x)))
            and float(np.float32(x)) == x)


OPENING_KEYS = ("git_sha", "run_config_hash", "timestamp", "schedules_sha256")


def _valid_opening(entry, canonical: bool) -> bool:
    """One earlier line of the test-access log: exactly ``OPENING_KEYS``, every value a string. The git SHA has
    40 lowercase hex digits in a canonical result (a non-empty string in a shakedown), the run-config hash 16
    and the schedule digest 64. The timestamp is parsed by the caller."""
    if not (isinstance(entry, dict) and set(entry) == set(OPENING_KEYS)
            and all(type(entry[k]) is str for k in OPENING_KEYS)):
        return False
    git_ok = c503._is_hex(entry["git_sha"], 40) if canonical else bool(entry["git_sha"].strip())
    return git_ok and c503._is_hex(entry["run_config_hash"], 16) and c503._is_hex(entry["schedules_sha256"], 64)


def _valid_idle_sample(sample, total) -> bool:
    """Utilization in [0, 100] percent and used memory in [0, ``total``] MiB, both finite numbers."""
    if not (isinstance(sample, dict) and set(sample) == {"utilization_pct", "memory_used_mib"} and _number(total)):
        return False
    util, mem = sample["utilization_pct"], sample["memory_used_mib"]
    return _number(util) and 0.0 <= util <= 100.0 and _number(mem) and 0.0 <= mem <= total


def _idle_verdict(samples: list[dict], spec: dict, total) -> dict:
    """Idle only when every sample is physically valid and the largest utilization is at most the limit."""
    valid = bool(samples) and all(_valid_idle_sample(s, total) for s in samples)
    peak = float(max(s["utilization_pct"] for s in samples)) if valid else None
    return {"samples_valid": valid, "max_sample_utilization_pct": peak,
            "max_utilization_pct": spec["max_utilization_pct"], "memory_total_mib": total,
            "idle": valid and peak <= spec["max_utilization_pct"]}


def require_canonical_host(device, git: dict, output: Path) -> None:
    """The canonical run needs an sm_120+ device, a clean committed tree and no existing canonical result."""
    if device.type != "cuda" or not torch.cuda.is_available() or \
            tuple(torch.cuda.get_device_capability(device)) < (12, 0):
        raise RuntimeError(f"{Path(output).name} requires a Blackwell (sm_120+) CUDA device")
    if git.get("git_dirty") is not False or not c503._is_hex(git.get("git_sha"), 40):
        raise RuntimeError("The canonical run needs a clean, committed git tree (git_dirty must be False)")
    if Path(output).exists() or Path(output).is_symlink():
        raise RuntimeError(f"{output} exists: the canonical result is written once")


def require_superseded_openings(log_path: Path) -> None:
    """A canonical run counts the superseded runs as earlier test.bin openings: the log must hold their lines."""
    lines = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.is_file() else []
    missing = [r["producer_sha"][:7] for r in SUPERSEDED_RECEIPTS if r["test_opening"] not in lines]
    if missing:
        raise RuntimeError(f"{log_path} does not hold the test.bin opening of the superseded run(s) {missing}: "
                           "append their test_access_log.jsonl lines before the canonical run")


def verify_superseded_receipts() -> dict:
    """SHA-256 of each superseded result blob at its result commit, when git has that commit.

    Returns ``{"<commit>:<path>": "verified" | "absent"}``; raises ``ValueError`` on a mismatch.
    """
    out = {}
    for r in SUPERSEDED_RECEIPTS:
        key = f"{r['result_commit'][:7]}:{RESULT_REPO_PATH}"
        blob = c503._git("show", f"{r['result_commit']}:{RESULT_REPO_PATH}")
        if blob.returncode != 0:
            out[key] = "absent"
            continue
        _require(hashlib.sha256(blob.stdout).hexdigest() == r["result_sha256"],
                 f"{key}: SHA-256 differs from the superseded receipt")
        out[key] = "verified"
    return out


def record_test_access(git: dict, cfg_hash: str, frozen_sha: str, log_path: Path, label: str) -> dict:
    """Append this run and its freeze digest to the test-access log before test.bin is unlocked."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    prior = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.exists() else []
    entry = {"git_sha": git["git_sha"], "run_config_hash": cfg_hash, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "schedules_sha256": frozen_sha}
    with log_path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return {"log": label, "prior_openings": prior, "this_opening": entry}


def verify_external_evidence(payload: dict, *, evidence_dir: Path | None = None,
                             checkpoint_dirs: dict | None = None) -> dict:
    """The retained files outside git: the test-access log (its lines up to and including this run's opening
    must equal ``data.test_access``) and the checkpoint files (SHA-256 of each training record).

    Returns ``{"test_access_log": "verified" | "absent", "checkpoints": {"preset/seed": "verified" | "absent"}}``;
    raises ``ValueError`` on any mismatch. Defaults: ``artifacts/c6_03_run_evidence`` and the protocol's
    checkpoint directories of this checkout.
    """
    evidence_dir = ROOT / EVIDENCE_REPO_DIR if evidence_dir is None else Path(evidence_dir)
    log, out = evidence_dir / TEST_ACCESS_LOG_NAME, {"test_access_log": "absent", "checkpoints": {}}
    if log.is_file():
        lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        access = payload["data"]["test_access"]
        n = len(access["prior_openings"])
        _require(lines[:n] == access["prior_openings"] and len(lines) > n and lines[n] == access["this_opening"],
                 f"{log}: the test-access log differs from data.test_access")
        out["test_access_log"] = "verified"
    for u in payload["units"]:
        default = payload["protocol"]["presets"][u["preset"]]["checkpoint_dir"]
        directory = (checkpoint_dirs or {}).get(u["preset"], ROOT / default if default else None)
        path = None if directory is None else Path(directory) / u["training"]["checkpoint_file"]
        key = f"{u['preset']}/{u['seed']}"
        if path is None or not path.is_file():
            out["checkpoints"][key] = "absent"
            continue
        _require(c503.file_sha256(path) == u["training"]["checkpoint_file_sha256"],
                 f"{path}: SHA-256 differs from the training record")
        out["checkpoints"][key] = "verified"
    return out


def work_dir(output: Path) -> Path:
    return Path(output).with_name(Path(output).name + ".work")


def rejected_path(output: Path) -> Path:
    output = Path(output)
    return output.with_name(f"{output.name.replace('cycle6_c6_03', 'rejected_c6_03')}.rejected.json")


# ======================================================================================
# Driver
# ======================================================================================
def _shards(protocol: dict, output: Path):
    """(shards, directory record, verified) of the protocol's data source."""
    if protocol["data"] == "synthetic":
        directory = work_dir(output) / "shards"
        if directory.exists():
            shutil.rmtree(directory)
        rq.write_synthetic_shards(directory, **SYNTHETIC_SHARDS)
        return c502.Shards(directory, verify=False, expected=None), str(directory), False
    return c502.Shards(ROOT / DATA_REPO_PATH, verify=True, expected=q.EXPECTED_SHA256), DATA_REPO_PATH, True


def _units(protocol: dict, splits, device, output: Path, log) -> list[Unit]:
    """The checkpoints of the protocol: pinned C6-01 / C5-03 files, or small models trained on the synthetic shards."""
    units = []
    for preset, spec in protocol["presets"].items():
        config = PRESETS[preset]
        for seed in protocol["seeds"]:
            if protocol["training"] is None:
                ref = c6_01_reference(spec["c6_01_cell"], seed)
                _require(asdict(config) == ref["config"], f"{preset}: the config differs from the C6-01 config")
                training = {"source": "c6_01_result", "c6_01_cell": spec["c6_01_cell"], **ref["training"]}
                path = ROOT / spec["checkpoint_dir"] / training["checkpoint_file"]
            else:
                ref = None
                directory = work_dir(output) / "checkpoints"
                directory.mkdir(parents=True, exist_ok=True)
                model, row = c503.train_seed(config, splits["train"], device, {"preset": preset, **protocol["training"]},
                                             seed, directory, lambda *a, **k: None)
                del model
                training = {"source": "trained_in_shakedown", "c6_01_cell": None,
                            **{k: row[k] for k in ("checkpoint_file", "checkpoint_sha256", "checkpoint_file_sha256")}}
                path = directory / row["checkpoint_file"]
                log(f"  trained {preset} seed {seed}: {protocol['training']['steps']} steps, loss {row['train_loss']:.4f}")
            units.append(Unit(preset, seed, config, training, path, ref))
    return units


def expected_parity() -> dict:
    """Case counts of ``shared_cross_parity`` (the validator requires exactly these)."""
    cells = len(rq.WIDE_FAMILIES) * len(PARITY_SHAPES) * 2  # (family, shape, fused or exact mix)
    pairs, streams = cells * len(PARITY_DTYPES), len(rq.WIDE_FAMILIES) * 2
    kinds = {"pair_eager": pairs, "pair_inference": pairs, "inplace_input_change": cells,
             "concurrent_streams": streams, "gate_exception": streams, "gate_hook": streams * len(PARITY_GATE_HOOKS)}
    total = sum(kinds.values())
    return {"cases": total, "case_kinds": kinds,
            "contexts": {"eager": pairs, "inference_mode": total - pairs},
            "mixes": {"fused": total // 2, "exact": total // 2}, "reference": PARITY_REFERENCE}


def _parity_pair(family: str, K: int, N: int, seed: int, device):
    """Two NVFP4 layers of ``family`` on the mixed weights ``C W`` and their cross-block mix."""
    rot = rq.kernel_rotation(family)
    g = torch.Generator(device=device).manual_seed(seed)
    cross = rq.make_cross(rq.FAMILIES[family][0], K)
    _require(not cross.identity, f"{family} at K = {K} has no cross-block mix")
    layers = []
    for _ in range(2):
        W = torch.randn(N, K, generator=g, device=device) * 0.02
        angles = torch.rand(K // 16, 4, 8, generator=g, device=device) * 2 * math.pi \
            if rot == "adaptive_butterfly_b16" else None
        layers.append(fs.FastNVFP4Linear.from_layer(nb.NVFP4Linear.from_weight(cross.forward(W), rot, angles)))
    return layers[0], layers[1], cross, g


def shared_cross_parity(device) -> dict:
    """``SharedGateUpCrossInput`` against one ``FastCrossInput`` per layer, bit for bit.

    Pairs: both outputs for the fused and the exact mix, three input dtypes, eager and inference tensors. Then the
    three call patterns that broke the v1 module: an in-place change of an inference tensor between two calls,
    two CUDA streams on one immutable input (the second stream delayed), and a call after a failing gate (no
    tensor may stay allocated by the failed call). Then the pattern that broke the v2 module inside one call
    (``PARITY_GATE_HOOKS``): a hook on the inner gate that observes, or negates in place the gate output, the
    pair input or the mixed input (forward hook, forward pre-hook and global forward hook). The shared pair and
    the reference run the same hook on equal inputs (a stride-two slice of an inference tensor).
    """
    failures, kinds, contexts, mixes = [], defaultdict(int), defaultdict(int), defaultdict(int)

    def check(ok: bool, label: list, kind: str, context: str, exact: bool) -> None:
        kinds[kind] += 1
        contexts[context] += 1
        mixes["exact" if exact else "fused"] += 1
        if not ok:
            failures.append([kind, *label])

    def same(got, want, x) -> bool:
        return _bitwise_equal(got[0], want[0](x)) and _bitwise_equal(got[1], want[1](x))

    for family in rq.WIDE_FAMILIES:
        for K, N, M in PARITY_SHAPES:
            gate, up, cross, g = _parity_pair(family, K, N, K * 31 + M, device)
            for exact in (False, True):
                shared = sel.SharedGateUpCrossInput(gate, up, cross, exact)
                want = (fs.FastCrossInput(gate, cross, exact), fs.FastCrossInput(up, cross, exact))
                for name in PARITY_DTYPES:
                    dtype = getattr(torch, name.removeprefix("torch."))
                    label = [family, K, M, exact, name]
                    x = (torch.randn(M, K, generator=g, device=device) * 2).to(dtype)
                    check(same(shared(x), want, x), label, "pair_eager", "eager", exact)
                    with torch.inference_mode():
                        y = (torch.randn(2, M // 2, K, generator=g, device=device) * 2).to(dtype)
                        check(same(shared(y), want, y), label, "pair_inference", "inference_mode", exact)
                with torch.inference_mode():  # an inference tensor has no version counter
                    y = torch.randn(M, K, generator=g, device=device).to(torch.bfloat16)
                    first = same(shared(y), want, y)
                    y.neg_()
                    check(first and same(shared(y), want, y), [family, K, M, exact], "inplace_input_change",
                          "inference_mode", exact)
        K, N, M = PARITY_STREAM_SHAPE
        gate, up, cross, g = _parity_pair(family, K, N, K * 31 + M + 1, device)
        for exact in (False, True):
            shared = sel.SharedGateUpCrossInput(gate, up, cross, exact)
            want = (fs.FastCrossInput(gate, cross, exact), fs.FastCrossInput(up, cross, exact))
            label = [family, K, M, exact]
            with torch.inference_mode():
                x = torch.randn(M, K, generator=g, device=device).to(torch.bfloat16)
                a, b = torch.cuda.Stream(device), torch.cuda.Stream(device)
                for stream in (a, b):  # warm both streams
                    with torch.cuda.stream(stream):
                        shared(x)
                torch.cuda.synchronize(device)
                with torch.cuda.stream(b):
                    torch.cuda._sleep(PARITY_STREAM_DELAY_CYCLES)
                    slow = shared(x)
                with torch.cuda.stream(a):
                    fast = shared(x)
                torch.cuda.synchronize(device)
                check(same(fast, want, x) and same(slow, want, x), label, "concurrent_streams", "inference_mode",
                      exact)
                del slow, fast
                # a failing gate: nothing of the failed call stays allocated, and the next call is correct
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_allocated(device)
                hook = gate.register_forward_pre_hook(_raise_in_gate)
                try:
                    shared(x)
                    raised = False
                except _GateProbeError:
                    raised = True
                finally:
                    hook.remove()
                retained = torch.cuda.memory_allocated(device) - before
                held = [k for k, v in vars(shared).items() if isinstance(v, (Tensor, tuple, list))]
                x.neg_()
                check(raised and retained == 0 and not held and same(shared(x), want, x), [*label, retained],
                      "gate_exception", "inference_mode", exact)
                base = torch.randn(M, 2 * K, generator=g, device=device).to(torch.bfloat16)
                for name in PARITY_GATE_HOOKS:
                    outs = []
                    for call in (shared, lambda t: (want[0](t), want[1](t))):
                        y = base.clone()[:, ::2]  # equal values for both; the hook may change them in place
                        with _gate_hook(name, gate, y):
                            outs.append(call(y))
                    check(_bitwise_equal(outs[0][0], outs[1][0]) and _bitwise_equal(outs[0][1], outs[1][1])
                          and not shared._has_gate_hooks(), [*label, name], "gate_hook", "inference_mode", exact)
    return {"cases": sum(kinds.values()), "case_kinds": dict(kinds), "contexts": dict(contexts), "mixes": dict(mixes),
            "bitwise_failures": failures, "passed": not failures, "reference": PARITY_REFERENCE}


@contextlib.contextmanager
def _gate_hook(name: str, gate, x: Tensor):
    """One of ``PARITY_GATE_HOOKS`` on ``gate`` for the body of a ``with`` block (``x``: the pair input)."""
    def post(module, inputs, output):
        if name == "negate_gate_output":
            output.neg_()
        elif name == "negate_pair_input":
            x.neg_()
        elif name == "negate_mixed_input" or (name == "global_hook_negate_mixed_input" and module is gate):
            inputs[0].neg_()

    def pre(module, inputs):
        inputs[0].neg_()

    if name == "pre_hook_negate_mixed_input":
        handle = gate.register_forward_pre_hook(pre)
    elif name == "global_hook_negate_mixed_input":
        handle = torch.nn.modules.module.register_module_forward_hook(post)
    else:
        _require(name in PARITY_GATE_HOOKS, f"unknown gate hook {name}")
        handle = gate.register_forward_hook(post)
    try:
        yield
    finally:
        handle.remove()


class _GateProbeError(RuntimeError):
    pass


def _raise_in_gate(module, inputs):
    raise _GateProbeError("probe: the gate layer fails")


def run(args) -> dict:
    protocol = copy.deepcopy(SHAKEDOWN if args.synthetic_shakedown else CANONICAL)
    canonical = not args.synthetic_shakedown
    device = torch.device(protocol["device"])
    git = h.git_info()
    if canonical:
        require_canonical_host(device, git, args.output)  # before any GPU work and before any shard is read
        require_superseded_openings(ROOT / EVIDENCE_REPO_DIR / TEST_ACCESS_LOG_NAME)
    idle = idle_gpu_check(device, protocol["idle_gpu"])
    if canonical and not idle["idle"]:
        raise RuntimeError(f"The canonical run needs an idle GPU: {idle}")
    _require(pinned_inputs() == PINNED_INPUTS, "a pinned input (kernel module or earlier result) changed")
    numerics = c503.set_numerics()
    log = (lambda *a, **k: None) if args.silent else (lambda *a, **k: print(*a, **k, flush=True))
    started, timestamp_start = time.perf_counter(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    env, code = q.environment(device), code_sha256()
    shards, directory, verified = _shards(protocol, args.output)
    summary = shards.summary()
    synthetic = summary["source"].get("name") == rq.SYNTHETIC_SOURCE
    found = {k: v["sha256"] for k, v in summary["splits"].items()}
    if canonical and (synthetic or found != q.EXPECTED_SHA256):
        raise RuntimeError("The canonical run reads the pinned FineWeb-Edu shards only")
    if not canonical and (not synthetic or set(found.values()) & set(q.EXPECTED_SHA256.values())):
        raise RuntimeError("The shakedown reads generated synthetic shards only")
    cfg_hash = run_config_hash(not canonical, protocol, code, git["git_sha"], env, found)
    data = {**summary, "directory": directory, "sha256_verified": verified, "synthetic": synthetic,
            "roles": dict(ROLES), "test_access": None}
    meta = {**git, "command": [sys.executable, SCRIPT_REPO_PATH, *args.argv], "argv": list(args.argv),
            "environment": env, "numerics": numerics, "code_sha256": code, "code_modules": list(code_modules()),
            "timestamp_start": timestamp_start, "idle_gpu_check": idle,
            "superseded_receipts": copy.deepcopy(list(SUPERSEDED_RECEIPTS)),
            "gpu_telemetry": {"start": h.gpu_telemetry(device)}, "part_seconds": {},
            "gpu_memory": {"free_bytes_start": torch.cuda.mem_get_info(device)[0],
                           "total_bytes": torch.cuda.mem_get_info(device)[1], "peak_bytes": {}}}

    def mark_peak(key: str) -> None:
        """[allocated, reserved] peak bytes of this process since the last mark."""
        peaks = meta["gpu_memory"]["peak_bytes"]
        now = [torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)]
        peaks[key] = [max(a, b) for a, b in zip(peaks.get(key, [0, 0]), now)]
        torch.cuda.reset_peak_memory_stats(device)

    log(f"[c6-03] git {git['git_sha']} dirty={git['git_dirty']} device={env.get('device')} run {cfg_hash} "
        f"canonical={canonical}")
    rq.prime_cupti(device)  # before any other profiler session of this process
    payload = {"schema_version": SCHEMA_VERSION, "task": TASK, "shakedown": not canonical, "canonical": canonical,
               "meta": meta, "run_config_hash": cfg_hash, "protocol": protocol, "pinned_inputs": pinned_inputs(),
               "data": data}
    t0 = time.perf_counter()
    payload["shared_cross_parity"] = shared_cross_parity(device)
    meta["part_seconds"]["shared_cross_parity"] = time.perf_counter() - t0
    mark_peak("shared_cross_parity")
    log(f"shared gate/up parity: {payload['shared_cross_parity']['cases']} cases, "
        f"{len(payload['shared_cross_parity']['bitwise_failures'])} failures")
    if not payload["shared_cross_parity"]["passed"]:
        raise RuntimeError("The shared gate/up cross-mix is not bit-exact on this host")

    splits = c4.SplitLedger(shards.open("train", "val", "test"))  # memory maps; no token is read here
    study = Study(protocol, splits, device, log)
    names = list(protocol["presets"])
    with splits.forbid("test"):  # locked until the schedules are frozen
        t0 = time.perf_counter()
        units = _units(protocol, splits, device, args.output, log)
        for unit in units:
            study.part_a(unit)
        records = [u.rec for u in units]
        rankings = {p: sensitivity_profile(_preset_units(records, p), PRESETS[p].layers, protocol["top_k_shares"])["ranking"]
                    for p in names}
        schedules = {p: make_schedules(rankings[p], PRESETS[p].layers, protocol["budgets"],
                                       protocol["negative_control_k"]) for p in names}
        frozen_sha = schedules_sha256(rankings, schedules)
        study.ledger.schedule_freeze()
        meta["part_seconds"]["part_a"] = time.perf_counter() - t0
        mark_peak("part_a")
        for p in names:
            log(f"A {p}: schedules frozen from val.bin ({frozen_sha[:16]}); top {protocol['budgets'][-1]}: "
                f"{rankings[p][:protocol['budgets'][-1]]}")
        t0 = time.perf_counter()
        for unit in units:
            study.part_b_val(unit, schedules[unit.preset])
        study.ledger.freeze()
        meta["part_seconds"]["part_b_val"] = time.perf_counter() - t0
        mark_peak("part_b_val")
        _require(schedules_sha256(rankings, schedules) == frozen_sha and splits.reads["test"] == 0,
                 "the schedules changed or test.bin was read before the freeze")
    evidence = ROOT / EVIDENCE_REPO_DIR if canonical else work_dir(args.output) / "run_evidence"
    data["test_access"] = record_test_access(git, cfg_hash, frozen_sha, evidence / TEST_ACCESS_LOG_NAME,
                                             TEST_ACCESS_LOG_REPO_PATH if canonical else SHAKEDOWN_TEST_ACCESS_LOG)
    log(f"freeze after {study.ledger.counts['val']} val.bin scorings; schedules {frozen_sha[:16]}; test.bin unlocked")

    flush = torch.empty(protocol["timing"]["l2_flush_multiple"] * torch.cuda.get_device_properties(device).L2_cache_size,
                        dtype=torch.uint8, device=device)
    pc, models, part_c_seconds = protocol["part_c"], {}, [0.0]

    def trained_part_c(unit: Unit, dep: Deployed) -> None:
        if unit.preset not in pc["models"] or unit.seed != pc["trained_seed"]:
            return
        began = time.perf_counter()
        mark_peak("part_b_test")
        batch = pc["models"][unit.preset]
        tokens = torch.from_numpy(study.calibrate_for(unit.config)["array"][:batch]).to(device)
        models[unit.preset] = timing_session(
            device, unit.preset, unit.config, dep, tokens, schedules[unit.preset], protocol, flush, log,
            {"kind": "trained_gptq", "seed": unit.seed, "checkpoint_sha256": unit.training["checkpoint_sha256"],
             "effective_weights_sha256": {f: c["effective_weights_sha256"] for f, c in unit.rec["candidates"].items()},
             "tokens": TIMING_TOKENS["trained_gptq"]})
        mark_peak(f"part_c_{unit.preset}")
        part_c_seconds[0] += time.perf_counter() - began

    t0 = time.perf_counter()
    for unit in units:
        study.part_b_test(unit, schedules[unit.preset], trained_part_c)
    meta["part_seconds"]["part_b_test"] = time.perf_counter() - t0 - part_c_seconds[0]
    mark_peak("part_b_test")
    meta["gpu_telemetry"]["after_part_b"] = h.gpu_telemetry(device)
    t0 = time.perf_counter()
    for name, source in pc["proxy_ranking"].items():
        config = PRESETS[name]
        proxy = make_schedules(proxy_ranking(rankings[source], PRESETS[source].layers, config.layers), config.layers,
                               protocol["budgets"], protocol["negative_control_k"])
        dep, tokens = random_deployment(device, config, pc["models"][name], protocol["seed"])
        models[name] = timing_session(device, name, config, dep, tokens, proxy, protocol, flush, log,
                                      {"kind": "random_rtn", "seed": protocol["seed"], "checkpoint_sha256": None,
                                       "effective_weights_sha256": None, "tokens": TIMING_TOKENS["random_rtn"]})
        del dep, tokens
        torch.cuda.empty_cache()
        mark_peak(f"part_c_{name}")
    del flush
    meta["part_seconds"]["part_c"] = part_c_seconds[0] + time.perf_counter() - t0
    meta["gpu_telemetry"]["end"] = h.gpu_telemetry(device)
    calibration = {str(k): {key: v for key, v in cal.items() if key != "array"} for k, cal in study.calibration.items()}
    payload.update({
        "calibration": calibration, "scoring_ledger": study.ledger.record(), "rankings": rankings,
        "schedules": schedules, "schedules_sha256": frozen_sha,
        "units": [u.record(study.cells) for u in units],
        "part_c": {"design": PART_C_DESIGN,
                   "models": {name: models[name] for name in pc["models"]}}})
    payload["analysis"] = analyze(payload)
    payload["pareto"] = pareto(payload)
    payload["summary"] = summarize(payload)
    payload["caveats"] = caveats(payload)
    meta["timestamp_end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta["total_seconds"] = time.perf_counter() - started
    payload = json.loads(json.dumps(payload, allow_nan=False))
    try:
        validate_results(payload, canonical=canonical, output=args.output if canonical else None)
        external = verify_external_evidence(
            payload, evidence_dir=evidence,
            checkpoint_dirs=None if protocol["training"] is None else
            {p: work_dir(args.output) / "checkpoints" for p in names})
        _require(external["test_access_log"] == "verified" and set(external["checkpoints"].values()) == {"verified"},
                 f"external evidence is incomplete: {external}")
    except Exception:
        write_json_atomic(rejected_path(args.output), payload)  # keep the measurements, never at the output
        raise
    return payload


# ======================================================================================
# Validation
# ======================================================================================
TOP_KEYS = {"schema_version", "task", "shakedown", "canonical", "meta", "run_config_hash", "protocol", "pinned_inputs",
            "data", "shared_cross_parity", "calibration", "scoring_ledger", "rankings", "schedules", "schedules_sha256",
            "units", "part_c", "analysis", "pareto", "summary", "caveats"}
META_KEYS = {"git_sha", "git_dirty", "command", "argv", "environment", "numerics", "code_sha256", "code_modules",
             "timestamp_start", "idle_gpu_check", "superseded_receipts", "gpu_telemetry", "part_seconds",
             "gpu_memory", "timestamp_end", "total_seconds"}
IDLE_KEYS = {"samples", "samples_valid", "max_sample_utilization_pct", "max_utilization_pct", "memory_total_mib",
             "idle"}
DATA_KEYS = {"source", "encoding", "splits", "directory", "sha256_verified", "synthetic", "roles", "test_access"}
UNIT_KEYS = {"preset", "seed", "config", "training", "reference", "bf16", "bf16_compiled", "emulation", "seconds",
             "candidates", "static_global_scale_range", "probe_rows", "score_rows", "bf16_kernels", "sensitivity", "grid"}
ROW_KEYS = {"method", "schedule", "bf16_layer_count", "census", "kernels", "lt_fallback_layers",
            *(f"{s}_{k}" for s in SPLITS for k in ("nll", "ppl", "tokens", "delta_nll")),
            *(f"seconds_{s}" for s in SPLITS)}
CANDIDATE_KEYS = {"quantize_seconds", "gptq_damping_max", "hw_weights_checked_matrices",
                  "hw_weights_decode_exact_matrices", "effective_weights_sha256", "butterfly_fits",
                  "c6_01_effective_weights_sha256", "matches_c6_01"}
SCORE_KEYS = {"nll", "ppl", "tokens", "windows", "span", "split_tokens"}
PART_C_ROW_KEYS = {"config", "batch", "tokens_per_call", "weights", "schedules", "compile_seconds", "checks",
                   "bf16_compiled_parity", "logits_rel_diff_vs_bf16", "census", "lt_fallback_layers",
                   "exact_reference_fidelity", "shared_gate_up_modules", "kernel_kinds_per_forward", "williams_orders",
                   "timing", "summary"}
FIDELITY_KEYS = {"total_logits", "unequal_logits", "exact_reference_rel_l2", "exact_reference_max_abs_diff",
                 "exact_shared_unequal_logits"}
PARITY_KEYS = {"cases", "case_kinds", "contexts", "mixes", "bitwise_failures", "passed", "reference"}
TIMING_STAT_KEYS = {"median_ms", "iqr_ms", "min_ms", "max_ms", "mean_ms", "rounds", "samples_ms"}
CLOCK_TOLERANCE_SECONDS = 2.0  # timestamps have a resolution of one second


def _require_finite(value, where: str) -> None:
    """No ``inf`` or ``nan`` anywhere in the result (``json.loads`` reads ``1e400`` and ``Infinity`` as inf)."""
    if isinstance(value, dict):
        for k, v in value.items():
            _require_finite(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _require_finite(v, f"{where}[{i}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{where}: non-finite number {value!r}")


def _require_kernel_map(kmap: dict, reps: int, where: str) -> None:
    """Every kernel category (``other`` included): a positive count whose total over the ``reps`` profiled
    forwards is a whole number; an ``int`` when one forward was profiled."""
    _require(isinstance(kmap, dict) and kmap and set(kmap) <= VALID_KERNEL_KINDS, f"{where}: kernel kinds")
    for kind, value in kmap.items():
        _require(_number(value) and value > 0 and (reps > 1 or type(value) is int)
                 and abs(value * reps - round(value * reps)) <= TOL,
                 f"{where}: {kind} is not a whole number of kernel launches over {reps} profiled forward(s)")


def _launches(kmap: dict, kind: str, reps: int = 1) -> int:
    """A whole launch count per forward (``reps`` replays were averaged)."""
    value = kmap.get(kind, 0)
    _require(_finite_nonneg(value) and abs(value * reps - round(value * reps)) <= TOL
             and abs(value - round(value)) <= TOL, f"launch count of {kind} is not a whole number")
    return round(value)


def _validate_kernels(kmap: dict, base: dict, expected: dict, where: str, reps: int = 1, *, census: dict | None = None,
                      config_layers: int = 0) -> None:
    """Kernel launches of one forward of a cell against the model shape (``sel.expected_kernels``) and the BF16
    forward of the same model (``base``): FP4 GEMMs, BF16 GEMMs, quantizer passes, cross mixes, scale products.
    With ``census``: the shared gate/up modules of the cell and the cross-mix launches that they save."""
    _require_kernel_map(kmap, reps, where)
    got = {k: _launches(kmap, k, reps) for k in ("fp4_gemm", "gemm", "amax", "quant", "cross_mix", "scale_product")}
    _require(got["fp4_gemm"] == expected["fp4_gemm"], f"{where}: FP4 GEMM launches differ from the W4A4 layer count")
    _require(got["gemm"] == _launches(base, "gemm", reps) - expected["fp4_gemm"],
             f"{where}: BF16 GEMM launches (the BF16 model's minus one per W4A4 layer)")
    _require(got["quant"] == expected["quant"] and got["amax"] == expected["amax"], f"{where}: quantizer launches")
    _require(got["cross_mix"] == expected["cross_mix"], f"{where}: cross-mix launches")
    if census is not None:  # one launch less per shared gate/up module than one mix per W4A4 layer
        pairs = census["shared_gate_up_modules"]
        _require(_is_count(pairs) and pairs == expected["shared_pairs"] <= config_layers
                 and got["cross_mix"] == expected["cross_mix"] + expected["shared_pairs"] - pairs,
                 f"{where}: cross-mix launches saved by the shared gate/up modules")
    _require(got["scale_product"] == _launches(base, "scale_product", reps) + expected["delegated"],
             f"{where}: scale products (one per layer delegated to the C5-03 path)")


def _validate_bf16_kernels(kmap: dict, config: dict, where: str, reps: int = 1) -> None:
    _require_kernel_map(kmap, reps, where)
    _require(all(_launches(kmap, k, reps) == 0 for k in ("fp4_gemm", "amax", "quant", "cross_mix"))
             and _launches(kmap, "gemm", reps) >= 5 * config["layers"] + 1, f"{where}: BF16 kernel profile")


def _expected(config: dict, rows: int, method: str, bf16: list[str]) -> dict:
    spec = METHODS[method]
    return sel.expected_kernels(config, rows, rq.kernel_rotation(spec.family), bf16,
                                wide=spec.family in rq.WIDE_FAMILIES, shared=spec.shared, static=spec.static)


def _validate_census(census: dict, config: dict, method: str, bf16: list[str], where: str, emulated: bool = False) -> None:
    n = 5 * config["layers"]
    exp = _expected(config, 1, method, bf16)
    pairs = exp["shared_pairs"]
    _require(isinstance(census, dict) and set(census) == set(sel.CENSUS_KEYS)
             and all(_is_count(v) for v in census.values())
             and census["bf16_block_linears"] == len(bf16) and census["other_modules"] == 0
             and census["nvfp4_modules"] == (0 if emulated else n - len(bf16))
             and census["emulated_modules"] == (n - len(bf16) if emulated else 0)
             and census["cross_mix_modules"] == (0 if emulated else exp["cross_mix"])
             and census["shared_gate_up_modules"] == pairs, f"{where}: module census")


def _validate_score(score: dict, split_tokens: int, seq: int, max_windows, where: str, extra: tuple = ()) -> None:
    """A ``Ledger.score`` record (``extra``: further keys of the record). Counts and both span endpoints are
    ``int`` (``[False, n] == [0, n]`` in Python: the types are checked before the values)."""
    windows = (split_tokens - 1) // seq
    if max_windows is not None:
        windows = min(windows, max_windows)
    _require(isinstance(score, dict) and set(score) == SCORE_KEYS | set(extra)
             and all(type(score[k]) is int for k in ("tokens", "windows", "split_tokens"))
             and score["split_tokens"] == split_tokens and score["windows"] == windows
             and score["tokens"] == windows * seq
             and isinstance(score["span"], list) and len(score["span"]) == 2
             and all(type(v) is int for v in score["span"]) and score["span"] == [0, windows * seq + 1]
             and _finite_positive(score["nll"]) and _ppl_of(score["ppl"], score["nll"]),
             f"{where}: score record")


def _ppl_of(ppl, nll: float) -> bool:
    """A finite positive perplexity that equals ``exp(nll)`` (``inf <= inf`` must not pass)."""
    try:
        want = math.exp(nll)
    except OverflowError:
        return False
    return _finite_positive(ppl) and abs(ppl - want) <= TOL * want


def _validate_meta(payload: dict, canonical: bool, output) -> None:
    meta = payload["meta"]
    _require(set(meta) == META_KEYS, "meta keys differ")
    env, modules = meta["environment"], meta["code_modules"]
    if canonical:
        _require(c503._is_hex(meta["git_sha"], 40) and meta["git_dirty"] is False,
                 "a canonical result needs a 40-hex git_sha and a clean tree (git_dirty False)")
        c503._require_git_commit(meta["git_sha"], "meta.git_sha")
        _require(isinstance(env["capability"], list) and len(env["capability"]) == 2
                 and all(type(v) is int for v in env["capability"]) and tuple(env["capability"]) >= (12, 0),
                 "a canonical result needs an sm_120+ device")
        _require(_strict_equal(modules, list(_code_modules_at_commit(meta["git_sha"]))),
                 "meta.code_modules differ from the import closure at meta.git_sha")
        _require(meta["code_sha256"] == c503._code_sha256_at_commit(meta["git_sha"], tuple(modules)),
                 "meta.code_sha256 differs from the committed git blobs")
        _require(_matches_current_summary_code(meta["git_sha"]),
                 "meta.git_sha summary code differs from the validating checkout")
        listing = c503._git("ls-tree", "--name-only", meta["git_sha"], "--", RESULT_REPO_PATH)
        _require(listing.returncode == 0 and not listing.stdout.strip(),
                 f"meta.git_sha already contains {RESULT_REPO_PATH}: the producer is the commit before the result")
        _require(_strict_equal(meta["argv"], []) and _strict_equal(meta["command"][1:], [SCRIPT_REPO_PATH]),
                 "the canonical command takes no arguments")
        if output is not None:
            verify_canonical_output_path(Path(output))
    else:
        _require(_strict_equal(modules, list(code_modules())),
                 "meta.code_modules differ from the import closure of this driver")
        _require(meta["code_sha256"] == code_sha256(), "meta.code_sha256 differs from this checkout")
        _require("--synthetic-shakedown" in meta["argv"], "a shakedown records its flag")
    _require(isinstance(meta["command"], list) and isinstance(meta["argv"], list)
             and all(type(x) is str for x in (*meta["command"], *meta["argv"]))
             and c502._is_python_executable(meta["command"][0]) and meta["command"][1] == SCRIPT_REPO_PATH
             and meta["command"][2:] == meta["argv"], "meta.command is not an invocation of this driver")
    _require(_strict_equal(meta["numerics"], c503.NUMERICS), "numerics differ")
    _require(_strict_equal(meta["superseded_receipts"], list(SUPERSEDED_RECEIPTS)),
             "meta.superseded_receipts differ from the superseded results of this study")
    idle, spec = meta["idle_gpu_check"], payload["protocol"]["idle_gpu"]
    _require(isinstance(idle, dict) and set(idle) == IDLE_KEYS and isinstance(idle["samples"], list)
             and len(idle["samples"]) == spec["samples"] and _number(idle["memory_total_mib"])
             and _strict_equal({k: v for k, v in idle.items() if k != "samples"},
                               _idle_verdict(idle["samples"], spec, idle["memory_total_mib"])),
             "meta.idle_gpu_check is inconsistent")
    for i, sample in enumerate(idle["samples"]):  # every sample, not a summary of them
        _require(_valid_idle_sample(sample, idle["memory_total_mib"]),
                 f"meta.idle_gpu_check.samples[{i}] is not a physical reading (utilization in [0, 100] percent, "
                 "used memory in [0, memory_total_mib])")
    if canonical:
        _require(idle["idle"] is True and all(s["utilization_pct"] <= spec["max_utilization_pct"]
                                              for s in idle["samples"]),
                 "a canonical result needs an idle GPU at the start (every sample at most the limit)")
    _require(isinstance(meta["gpu_telemetry"], dict) and set(meta["gpu_telemetry"]) == {"start", "after_part_b", "end"},
             "meta.gpu_telemetry samples")
    mem = meta["gpu_memory"]
    parts = ["shared_cross_parity", "part_a", "part_b_val", "part_b_test",
             *(f"part_c_{name}" for name in payload["protocol"]["part_c"]["models"])]
    _require(isinstance(mem, dict) and set(mem) == {"free_bytes_start", "total_bytes", "peak_bytes"}
             and type(mem["total_bytes"]) is int and type(mem["free_bytes_start"]) is int
             and 0 < mem["free_bytes_start"] <= mem["total_bytes"] and sorted(mem["peak_bytes"]) == sorted(parts)
             and all(isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v)
                     and 0 < v[0] <= v[1] <= mem["total_bytes"] for v in mem["peak_bytes"].values()),
             "meta.gpu_memory is inconsistent")
    _require(abs(idle["memory_total_mib"] * 2 ** 20 - mem["total_bytes"]) <= 0.1 * mem["total_bytes"],
             "meta.idle_gpu_check.memory_total_mib differs from meta.gpu_memory.total_bytes")
    start = c502._timestamp(meta["timestamp_start"], "meta.timestamp_start")
    end = c502._timestamp(meta["timestamp_end"], "meta.timestamp_end")
    _require(start <= end and type(meta["total_seconds"]) is float and _finite_positive(meta["total_seconds"])
             and isinstance(meta["part_seconds"], dict)
             and set(meta["part_seconds"]) == {"shared_cross_parity", "part_a", "part_b_val", "part_b_test", "part_c"}
             and all(type(v) is float and _finite_positive(v) for v in meta["part_seconds"].values()),
             "meta timestamps")
    # the parts are disjoint intervals inside the run, and the run spans the two timestamps
    _require(meta["total_seconds"] >= math.fsum(meta["part_seconds"].values()) - 1e-6
             and abs((end - start).total_seconds() - meta["total_seconds"]) <= CLOCK_TOLERANCE_SECONDS,
             "meta.total_seconds is shorter than its parts or differs from the timestamps")
    found = {k: v["sha256"] for k, v in payload["data"]["splits"].items()}
    _require(_strict_equal(payload["run_config_hash"],
                           run_config_hash(payload["shakedown"], payload["protocol"], meta["code_sha256"],
                                           meta["git_sha"], env, found)), "run_config_hash differs")


def _validate_data(payload: dict, canonical: bool) -> None:
    data, meta = payload["data"], payload["meta"]
    _require(isinstance(data, dict) and set(data) == DATA_KEYS and _strict_equal(data["roles"], ROLES), "data record")
    found = {k: v["sha256"] for k, v in data["splits"].items()}
    _require(set(found) == {"train", "val", "test"} and all(c503._is_hex(v, 64) for v in found.values())
             and all(type(v["tokens"]) is int and v["tokens"] > 0 for v in data["splits"].values()), "data.splits")
    if canonical:
        _require(data["sha256_verified"] is True and data["synthetic"] is False
                 and _strict_equal(found, q.EXPECTED_SHA256) and _strict_equal(data["directory"], DATA_REPO_PATH)
                 and _strict_equal({k: v["tokens"] for k, v in data["splits"].items()}, c502.CANONICAL_DATA["tokens"])
                 and _strict_equal(data["source"], c502.CANONICAL_DATA["source"])
                 and _strict_equal(data["encoding"], c502.CANONICAL_DATA["encoding"]),
                 "canonical shards must be the SHA-256 verified pinned FineWeb-Edu shards")
    else:
        _require(data["synthetic"] is True and data["source"].get("name") == rq.SYNTHETIC_SOURCE
                 and data["sha256_verified"] is False and not set(found.values()) & set(q.EXPECTED_SHA256.values()),
                 "a shakedown reads generated synthetic shards only (no pinned real-text hash)")
    access = data["test_access"]
    _require(isinstance(access, dict) and set(access) == {"log", "prior_openings", "this_opening"}
             and _strict_equal(access["log"], TEST_ACCESS_LOG_REPO_PATH if canonical else SHAKEDOWN_TEST_ACCESS_LOG)
             and isinstance(access["prior_openings"], list), "data.test_access record")
    this = access["this_opening"]
    _require(isinstance(this, dict) and set(this) == set(OPENING_KEYS)
             and _strict_equal(this["git_sha"], meta["git_sha"])
             and c503._is_hex(this["run_config_hash"], 16) and this["run_config_hash"] == payload["run_config_hash"]
             and c503._is_hex(this["schedules_sha256"], 64) and this["schedules_sha256"] == payload["schedules_sha256"]
             and type(this["timestamp"]) is str,
             "data.test_access.this_opening must name this run and its frozen schedules")
    opened = c502._timestamp(this["timestamp"], "data.test_access.this_opening.timestamp")
    start = c502._timestamp(meta["timestamp_start"], "meta.timestamp_start")
    end = c502._timestamp(meta["timestamp_end"], "meta.timestamp_end")
    parts = meta["part_seconds"]  # timestamps have a resolution of one second
    _require(start - timedelta(seconds=1) <= opened <= end + timedelta(seconds=1)
             and (opened - start).total_seconds() >= parts["part_a"] + parts["part_b_val"] - 2.0
             and (end - opened).total_seconds() >= parts["part_b_test"] + parts["part_c"] - 2.0,
             "data.test_access.this_opening.timestamp must follow Parts A and B (val) and precede the test scoring")
    # Earlier runs that unlocked test.bin (the caveats count them): every entry has the schema of a log line, the
    # entries are distinct, in the order of the log (timestamps do not decrease) and earlier than this opening.
    # A well-formed entry that no run wrote is found only by ``verify_external_evidence`` (the retained log).
    previous, seen = None, set()
    for i, entry in enumerate(access["prior_openings"]):
        where = f"data.test_access.prior_openings[{i}]"
        _require(_valid_opening(entry, canonical),
                 f"{where} is not a line of the test-access log (git_sha, run_config_hash, timestamp and "
                 "schedules_sha256 as strings: a commit SHA, 16 and 64 lowercase hex digits)")
        at = c502._timestamp(entry["timestamp"], where)
        key = json.dumps(entry, sort_keys=True)
        _require(at <= opened and (previous is None or previous <= at) and key not in seen
                 and not _strict_equal(entry, this),
                 f"{where} is not an earlier line of the test-access log (distinct entries in time order, before "
                 "this opening)")
        if canonical:
            c503._require_git_commit(entry["git_sha"], f"{where}.git_sha")
        previous = at
        seen.add(key)
    if canonical:
        _require(all(any(_strict_equal(r["test_opening"], e) for e in access["prior_openings"])
                     for r in SUPERSEDED_RECEIPTS),
                 "data.test_access.prior_openings must hold the test.bin opening of every superseded run")


def _validate_unit(u: dict, payload: dict, canonical: bool) -> None:
    protocol = payload["protocol"]
    _require(isinstance(u, dict) and set(u) == UNIT_KEYS, "unit keys differ")
    preset, seed = u["preset"], u["seed"]
    where = f"unit {preset} seed {seed}"
    config = asdict(PRESETS[preset])
    _require(type(seed) is int and _strict_equal(u["config"], config), f"{where}: config")
    names = sel.layer_names(config["layers"])
    seq, n = config["sequence_length"], len(names)
    spec, tr = protocol["presets"][preset], u["training"]
    _require(isinstance(tr, dict) and set(tr) == {"source", "c6_01_cell", "checkpoint_file", "checkpoint_sha256",
                                                  "checkpoint_file_sha256"}
             and type(tr["checkpoint_file"]) is str and tr["checkpoint_file"]
             and c503._is_hex(tr["checkpoint_sha256"], 64) and c503._is_hex(tr["checkpoint_file_sha256"], 64),
             f"{where}: training record")
    ref = None
    pinned = protocol["training"] is None  # pinned C6-01 / C5-03 checkpoints (trained in the run otherwise)
    if pinned:
        ref = c6_01_reference(spec["c6_01_cell"], seed)
        _require(_strict_equal(tr, {"source": "c6_01_result", "c6_01_cell": spec["c6_01_cell"], **ref["training"]}),
                 f"{where}: the checkpoint is not the pinned C6-01 unit")
    else:
        _require(tr["source"] == "trained_in_shakedown" and tr["c6_01_cell"] is None, f"{where}: shakedown checkpoint")
    splits = payload["data"]["splits"]
    _require(type(u["probe_rows"]) is int and u["probe_rows"] == protocol["probe_windows"] * seq
             and type(u["score_rows"]) is int and u["score_rows"] == config["micro_batch"] * seq, f"{where}: rows")
    # candidates
    _require(isinstance(u["candidates"], dict) and list(u["candidates"]) == list(FAMILIES), f"{where}: families")
    for family, c in u["candidates"].items():
        theirs = ref["effective_weights_sha256"][family] if ref else None
        _require(set(c) == CANDIDATE_KEYS and _finite_positive(c["quantize_seconds"])
                 and _finite_nonneg(c["gptq_damping_max"]) and type(c["hw_weights_checked_matrices"]) is int
                 and c["hw_weights_checked_matrices"] == c["hw_weights_decode_exact_matrices"] == n
                 and type(c["hw_weights_decode_exact_matrices"]) is int
                 and c503._is_hex(c["effective_weights_sha256"], 64)
                 and _strict_equal(c["c6_01_effective_weights_sha256"], theirs)
                 and c["matches_c6_01"] is (None if theirs is None else c["effective_weights_sha256"] == theirs)
                 and (c["butterfly_fits"] is not None) == (rq.kernel_rotation(family) == "adaptive_butterfly_b16"),
                 f"{where}/{family}: candidate record (every NVFP4 weight must decode bit for bit)")
        if canonical:  # a reported mismatch is not a canonical result
            _require(c["matches_c6_01"] is True,
                     f"{where}/{family}: the GPTQ effective weights differ from the pinned C6-01 digest")
        if c["butterfly_fits"] is not None:
            _require(list(c["butterfly_fits"]) == list(q.LINEAR_KINDS)
                     and all(set(f) == c503.BUTTERFLY_FIT_KEYS and type(f["steps"]) is int
                             and f["steps"] == protocol["butterfly_steps"] and type(f["layers"]) is int and f["layers"] == config["layers"]
                             and type(f["layers_improved"]) is int and 0 <= f["layers_improved"] <= f["layers"]
                             and _finite_positive(f["lr"]) for f in c["butterfly_fits"].values()),
                     f"{where}/{family}: butterfly fit record")
            for kind, f in c["butterfly_fits"].items():
                start, fitted = f["weight_sq_error_hadamard_start"], f["weight_sq_error_fitted"]
                _require(_finite_positive(start) and _finite_nonneg(fitted) and fitted <= start
                         and (f["layers_improved"] > 0 or fitted == start)
                         and _number(f["relative_error_reduction"])
                         and abs(f["relative_error_reduction"] - (start - fitted) / start) <= TOL,
                         f"{where}/{family}/{kind}: butterfly fit errors (0 <= fitted <= start, start > 0, "
                         "relative_error_reduction = (start - fitted) / start)")
    _require(isinstance(u["static_global_scale_range"], list) and len(u["static_global_scale_range"]) == 2,
             f"{where}: static scales")
    lo, hi = u["static_global_scale_range"]
    _require(_finite_positive(lo) and _finite_positive(hi) and lo <= hi, f"{where}: static scales")
    # scores
    for split in SPLITS:
        tokens = splits[split]["tokens"]
        _validate_score(u["bf16"][split], tokens, seq, protocol["max_eval_windows"], f"{where}/bf16/{split}")
        r = u["reference"][split]
        _require(set(r) == {"bf16_nll", "w4a4_nll", "tokens", "windows", "split_tokens", "c6_01_bf16_nll",
                            "c6_01_w4a4_nll"} and _finite_positive(r["bf16_nll"]) and _finite_positive(r["w4a4_nll"])
                 and _strict_equal([r["tokens"], r["windows"], r["split_tokens"]],
                                   [u["bf16"][split]["tokens"], u["bf16"][split]["windows"], tokens]),
                 f"{where}/reference/{split}")
        if pinned:
            _require(_strict_equal([r["c6_01_bf16_nll"], r["c6_01_w4a4_nll"]],
                                   [ref["bf16_nll"][split], ref["w4a4_nll"][split]])
                     and abs(r["bf16_nll"] - r["c6_01_bf16_nll"]) <= protocol["reproduction_tolerance_nats"]
                     and abs(r["w4a4_nll"] - r["c6_01_w4a4_nll"]) <= protocol["reproduction_tolerance_nats"],
                     f"{where}/reference/{split}: the C6-01 protocol rows do not reproduce the pinned C6-01 NLLs")
        else:
            _require(r["c6_01_bf16_nll"] is None and r["c6_01_w4a4_nll"] is None, f"{where}/reference/{split}")
    _require(set(u["bf16"]) == set(SPLITS) and set(u["reference"]) == set(SPLITS)
             and set(u["bf16_compiled"]) == {"test"}, f"{where}: split records")
    comp = u["bf16_compiled"]["test"]
    _validate_score(comp, splits["test"]["tokens"], seq, protocol["max_eval_windows"], f"{where}/bf16_compiled",
                    extra=("seconds",))
    _require(_finite_positive(comp["seconds"])
             and abs(comp["nll"] - u["bf16"]["test"]["nll"]) <= protocol["reproduction_tolerance_nats"],
             f"{where}: compiled BF16 differs from the BF16 forward")
    _validate_bf16_kernels(u["bf16_kernels"], config, f"{where}/bf16_kernels")
    # sensitivity
    s = u["sensitivity"]
    _require(set(s) == {"method", "split", "bf16_nll", "all_w4a4_nll", "restore_bf16_nll", "isolate_w4a4_nll"}
             and s["method"] == SENSITIVITY_METHOD and s["split"] == "val"
             and _strict_equal(s["bf16_nll"], u["bf16"]["val"]["nll"])
             and _finite_positive(s["all_w4a4_nll"])
             and all(isinstance(s[k], list) and len(s[k]) == n and all(_finite_positive(x) for x in s[k])
                     for k in ("restore_bf16_nll", "isolate_w4a4_nll")), f"{where}: sensitivity record")
    # grid
    cells = grid_cells(protocol)
    schedules = payload["schedules"][preset]
    _require(isinstance(u["grid"], list)
             and _strict_equal([[r["method"], r["schedule"]] for r in u["grid"]], [list(c) for c in cells]),
             f"{where}: grid cells")
    rows = _rows(u)
    for (method, schedule), r in zip(cells, u["grid"]):
        rw, bf16 = f"{where} {method}@{schedule}", schedules[schedule]
        _require(set(r) == ROW_KEYS and type(r["bf16_layer_count"]) is int and r["bf16_layer_count"] == len(bf16),
                 f"{rw}: row keys or BF16 layer count")
        _validate_census(r["census"], config, method, bf16, rw)
        _validate_kernels(r["kernels"], u["bf16_kernels"], _expected(config, u["probe_rows"], method, bf16), rw,
                          census=r["census"], config_layers=config["layers"])
        _require(type(r["lt_fallback_layers"]) is int and r["lt_fallback_layers"] == 0,
                 f"{rw}: a cuBLASLt plan fell back to torch._scaled_mm_v2")
        for split in SPLITS:
            base = u["bf16"][split]
            _require(_finite_positive(r[f"{split}_nll"]) and type(r[f"{split}_tokens"]) is int
                     and r[f"{split}_tokens"] == base["tokens"]
                     and _ppl_of(r[f"{split}_ppl"], r[f"{split}_nll"]) and _number(r[f"{split}_delta_nll"])
                     and abs(r[f"{split}_delta_nll"] - (r[f"{split}_nll"] - base["nll"])) <= TOL
                     and _finite_positive(r[f"seconds_{split}"]), f"{rw}/{split}: score")
    # determinism and bit-identical paths: equal NLLs
    uniform = rows[cell_key(SENSITIVITY_METHOD, UNIFORM)]
    _require(_strict_equal(uniform["val_nll"], s["all_w4a4_nll"]),
             f"{where}: the uniform cell differs from the Part A all-W4A4 score")
    for shared, unshared in UNSHARED_OF.items():
        a, b = rows[cell_key(shared, UNIFORM)], rows[cell_key(unshared, UNIFORM)]
        _require(all(_strict_equal(a[f"{split}_nll"], b[f"{split}_nll"]) for split in SPLITS),
                 f"{where}: {shared} NLL differs from one mix per layer")
    # emulation
    e = u["emulation"]
    method, schedule = protocol["emulated_cell"]
    _require(set(e) == {"method", "schedule", "census", "val", "test"}
             and _strict_equal([e["method"], e["schedule"]], [method, schedule]), f"{where}: emulation record")
    _validate_census(e["census"], config, method, schedules[schedule], f"{where}/emulation", emulated=True)
    for split in SPLITS:
        x = e[split]
        _require(set(x) == {"hw_nll", "emulated_nll", "abs_diff"}
                 and _strict_equal(x["hw_nll"], rows[cell_key(method, schedule)][f"{split}_nll"])
                 and _finite_positive(x["emulated_nll"]) and _number(x["abs_diff"])
                 and abs(x["abs_diff"] - abs(x["hw_nll"] - x["emulated_nll"])) <= TOL
                 and x["abs_diff"] <= protocol["emulation_parity_nats"], f"{where}/emulation/{split}")
    _require(set(u["seconds"]) == {"part_a", "part_b_val", "test"} and all(_finite_positive(v) for v in u["seconds"].values()),
             f"{where}: seconds")


def _validate_study(payload: dict, canonical: bool) -> None:
    protocol, units = payload["protocol"], payload["units"]
    expected = [(p, s) for p in protocol["presets"] for s in protocol["seeds"]]
    _require(isinstance(units, list)
             and _strict_equal([[u["preset"], u["seed"]] for u in units], [list(x) for x in expected]), "units differ")
    _require(len(protocol["seeds"]) == N_SEEDS, "the statistics need three seeds")
    cal = payload["calibration"]
    seqs = sorted({str(PRESETS[p].sequence_length) for p in protocol["presets"]})
    _require(isinstance(cal, dict) and sorted(cal) == seqs, "calibration records")
    for key, c in cal.items():
        _require(set(c) == c503.CALIBRATION_KEYS and all(type(c[k]) is int for k in ("seed", "sequences", "seq_len",
                                                                                      "tokens"))
                 and isinstance(c["starts"], list)
                 and c["split"] == "train" and c["seed"] == protocol["calibration_seed"]
                 and c["sequences"] == protocol["calibration_sequences"] == len(c["starts"]) and c["seq_len"] == int(key)
                 and c["tokens"] == c["sequences"] * c["seq_len"] and all(type(x) is int for x in c["starts"])
                 and c["starts"] == sorted(set(c["starts"])) and all(x % c["seq_len"] == 0 for x in c["starts"])
                 and c["starts"][-1] + c["seq_len"] <= payload["data"]["splits"]["train"]["tokens"],
                 f"calibration {key}: record")
        if protocol["training"] is None:
            _require(_strict_equal(c, c6_01_calibration(int(key))), f"calibration {key}: not the C6-01 draw")
    # rankings and schedules are pure functions of the Part A records
    rankings, schedules = {}, {}
    for preset in protocol["presets"]:
        layers = PRESETS[preset].layers
        rankings[preset] = sensitivity_profile(_preset_units(units, preset), layers, protocol["top_k_shares"])["ranking"]
        schedules[preset] = make_schedules(rankings[preset], layers, protocol["budgets"], protocol["negative_control_k"])
    _require(_strict_equal(payload["rankings"], rankings) and _strict_equal(payload["schedules"], schedules)
             and payload["schedules_sha256"] == schedules_sha256(rankings, schedules),
             "rankings or schedules differ from the val.bin sensitivity records")
    for u in units:
        _validate_unit(u, payload, canonical)
    ledger, want = payload["scoring_ledger"], expected_scorings(protocol)
    _require(set(ledger) == {"val_scorings", "test_scorings", "val_scorings_at_schedule_freeze",
                             "frozen_after_val_scorings", "test_scored_only_after_freeze", "split_reads_at_freeze",
                             "split_reads_end"}
             and all(type(ledger[k]) is int for k in ("val_scorings", "test_scorings", "val_scorings_at_schedule_freeze",
                                                      "frozen_after_val_scorings"))
             and ledger["val_scorings_at_schedule_freeze"] == want["val_at_schedule_freeze"]
             and ledger["val_scorings"] == ledger["frozen_after_val_scorings"] == want["val"]
             and ledger["test_scorings"] == want["test"] and ledger["test_scored_only_after_freeze"] is True,
             "scoring ledger: every val.bin scoring precedes the freeze and every test.bin scoring follows it")
    reads, end = ledger["split_reads_at_freeze"], ledger["split_reads_end"]
    _require(all(isinstance(r, dict) and set(r) == {"train", "val", "test"} and all(_is_count(v) for v in r.values())
                 for r in (reads, end)) and reads["test"] == 0 and reads["val"] >= 1 and reads["train"] >= 1
             and end["test"] >= 1 and end["val"] == reads["val"],
             "scoring ledger: test.bin must be unread at the freeze and val.bin unread after it")
    _require(all(end[k] >= reads[k] for k in reads) and end["train"] >= reads["train"] >= 1,
             "scoring ledger: split read counts cannot decrease (train.bin is read at least once before the freeze)")


def _validate_part_c(payload: dict, canonical: bool) -> None:
    c, protocol = payload["part_c"], payload["protocol"]
    t, pc = protocol["timing"], protocol["part_c"]
    methods, cells = part_c_methods(protocol), grid_cells(protocol)
    _require(set(c) == {"design", "models"} and c["design"] == PART_C_DESIGN
             and list(c["models"]) == list(pc["models"]), "part_c models differ")
    _require(set(pc["models"]) == (set(protocol["presets"]) & set(pc["models"])) | set(pc["proxy_ranking"])
             and not set(pc["proxy_ranking"]) & set(protocol["presets"]), "part_c model sets")
    for name, row in c["models"].items():
        where = f"part_c {name}"
        _require(set(row) == PART_C_ROW_KEYS, f"{where}: keys differ")
        config = asdict(PRESETS[name])
        _require(_strict_equal(row["config"], config) and type(row["batch"]) is int and row["batch"] == pc["models"][name]
                 and type(row["tokens_per_call"]) is int
                 and row["tokens_per_call"] == row["batch"] * config["sequence_length"], f"{where}: config")
        trained = name in protocol["presets"]
        w = row["weights"]
        _require(set(w) == {"kind", "seed", "checkpoint_sha256", "effective_weights_sha256", "tokens"}
                 and type(w["kind"]) is str and w["kind"] in TIMING_TOKENS
                 and _strict_equal(w["tokens"], TIMING_TOKENS[w["kind"]]), f"{where}: weights")
        if trained:
            unit = next(u for u in payload["units"] if (u["preset"], u["seed"]) == (name, pc["trained_seed"]))
            _require(w["kind"] == "trained_gptq" and w["seed"] == pc["trained_seed"] and type(w["seed"]) is int
                     and _strict_equal(w["checkpoint_sha256"], unit["training"]["checkpoint_sha256"])
                     and _strict_equal(w["effective_weights_sha256"],
                                       {f: x["effective_weights_sha256"] for f, x in unit["candidates"].items()}),
                     f"{where}: the timed weights are not the scored checkpoint")
            schedules = payload["schedules"][name]
        else:
            source = pc["proxy_ranking"][name]
            _require(w["kind"] == "random_rtn" and w["checkpoint_sha256"] is None and w["seed"] == protocol["seed"]
                     and type(w["seed"]) is int and w["effective_weights_sha256"] is None,
                     f"{where}: latency-only weights")
            schedules = make_schedules(proxy_ranking(payload["rankings"][source], PRESETS[source].layers,
                                                     config["layers"]), config["layers"], protocol["budgets"],
                                       protocol["negative_control_k"])
        _require(_strict_equal(row["schedules"], schedules), f"{where}: schedules")
        expected_checks = {"bf16_graph_logits_equal_eager_bitwise",
                           *(f"{cell_key(m, s)}_graph_logits_equal_eager_bitwise" for m, s in cells),
                           *(f"{cell_key(m, s)}_logits_equal_unshared_bitwise" for m, s in cells if m in UNSHARED_OF)}
        _require(isinstance(row["checks"], dict) and set(row["checks"]) == expected_checks
                 and all(v is True for v in row["checks"].values()),
                 f"{where}: a bitwise logits check failed or is missing")
        logits_numel = row["tokens_per_call"] * config["vocab_size"]
        cp = row["bf16_compiled_parity"]
        _require(set(cp) == {"logits_finite", "logits_numel", "logits_rel_diff_vs_bf16_graph",
                             "logits_max_abs_diff_vs_bf16_graph"} and cp["logits_finite"] is True
                 and type(cp["logits_numel"]) is int and cp["logits_numel"] == logits_numel
                 and _nonneg_float(cp["logits_rel_diff_vs_bf16_graph"])
                 and _fp32_nonneg(cp["logits_max_abs_diff_vs_bf16_graph"]) and cp["logits_rel_diff_vs_bf16_graph"] < 1.0
                 and (cp["logits_max_abs_diff_vs_bf16_graph"] == 0.0) == (cp["logits_rel_diff_vs_bf16_graph"] == 0.0),
                 f"{where}: compiled BF16 logits record")
        rel = row["logits_rel_diff_vs_bf16"]
        _require(isinstance(rel, dict) and set(rel) == set(methods) - {"bf16_graph"}
                 and all(_nonneg_float(x) for x in rel.values())  # FP64 relative L2: a float, never a bool
                 and rel["bf16_compiled"] == cp["logits_rel_diff_vs_bf16_graph"]
                 and all(rel[cell_key(a, s)] == rel[cell_key(b, s)] for a, b in UNSHARED_OF.items() for s in [UNIFORM]),
                 f"{where}: logits errors")
        _require(type(row["compile_seconds"]) is float and _finite_positive(row["compile_seconds"]),
                 f"{where}: compile time")
        _require(isinstance(row["williams_orders"], list)
                 and all(isinstance(o, list) and all(type(x) is str for x in o) for o in row["williams_orders"]),
                 f"{where}: Williams orders are invalid")
        c602._validate_timing(row["timing"], methods, t["squares"], t["iters"], t["wall_iters"], row["williams_orders"],
                              where)
        for name, v in row["timing"].items():  # ``c602._validate_timing`` compares values: here keys and types
            _require(isinstance(v, dict) and set(v) == {"gpu", "wall"} and set(v["wall"]) == TIMING_STAT_KEYS
                     and set(v["gpu"]) == TIMING_STAT_KEYS | {"event_samples_ms"}
                     and all(type(x[k]) is float and x[k] >= 0.0 for x in v.values()
                             for k in TIMING_STAT_KEYS - {"rounds", "samples_ms"})
                     and all(type(y) is float for x in v.values() for y in x["samples_ms"])
                     and all(type(y) is float for r in v["gpu"]["event_samples_ms"] for y in r),
                     f"{where}/{name}: timing record keys or types")
        kinds = row["kernel_kinds_per_forward"]
        _require(isinstance(kinds, dict) and list(kinds) == methods, f"{where}: profiled methods")
        for m in BF16_METHODS:
            _validate_bf16_kernels(kinds[m], config, f"{where}/{m}", PROFILE_REPS_C)
        _require(set(row["census"]) == set(methods) - set(BF16_METHODS) == set(row["lt_fallback_layers"]),
                 f"{where}: census or fallback cells")
        for method, schedule in cells:
            key, bf16 = cell_key(method, schedule), schedules[schedule]
            _validate_census(row["census"][key], config, method, bf16, f"{where}/{key}")
            _validate_kernels(kinds[key], kinds["bf16_graph"], _expected(config, row["tokens_per_call"], method, bf16),
                              f"{where}/{key}", PROFILE_REPS_C, census=row["census"][key],
                              config_layers=config["layers"])
            _require(type(row["lt_fallback_layers"][key]) is int and row["lt_fallback_layers"][key] == 0,
                     f"{where}/{key}: a cuBLASLt plan fell back to torch._scaled_mm_v2")
        for shared, unshared in UNSHARED_OF.items():  # one mix less per MLP block
            saved = _launches(kinds[cell_key(unshared, UNIFORM)], "cross_mix", PROFILE_REPS_C) \
                - _launches(kinds[cell_key(shared, UNIFORM)], "cross_mix", PROFILE_REPS_C)
            _require(saved == config["layers"], f"{where}: {shared} must launch one cross mix less per block")
        pairs = sum(_expected(config, row["tokens_per_call"], m, schedules[s])["shared_pairs"] for m, s in cells)
        _require(type(row["shared_gate_up_modules"]) is int and row["shared_gate_up_modules"] == pairs > 0
                 and pairs == sum(row["census"][cell_key(m, s)]["shared_gate_up_modules"] for m, s in cells),
                 f"{where}: shared gate/up modules of the timed cells")
        fid = row["exact_reference_fidelity"]
        _require(isinstance(fid, dict) and list(fid) == list(UNSHARED_OF), f"{where}: exact-reference fidelity methods")
        for method, f in fid.items():
            _require(isinstance(f, dict) and set(f) == FIDELITY_KEYS and type(f["total_logits"]) is int
                     and f["total_logits"] == logits_numel and _is_count(f["unequal_logits"])
                     and f["unequal_logits"] <= f["total_logits"] and _nonneg_float(f["exact_reference_rel_l2"])
                     and _fp32_nonneg(f["exact_reference_max_abs_diff"])  # a maximum of FP32 differences
                     and (f["unequal_logits"] == 0) == (f["exact_reference_rel_l2"] == 0.0)
                     == (f["exact_reference_max_abs_diff"] == 0.0),
                     f"{where}/{method}: exact-reference fidelity record (counts, a finite FP64 relative L2 and a "
                     "maximum absolute difference that float32 holds exactly)")
            _require(type(f["exact_shared_unequal_logits"]) is int and f["exact_shared_unequal_logits"] == 0,
                     f"{where}/{method}: the exact shared mix differs from the reference mix")
        _close(summarize_part_c_model(row, protocol), row["summary"], f"{where}.summary")


def validate_results(payload: dict, canonical: bool | None = None, output=None) -> dict:
    """Structure, provenance, hardware counts, split discipline and every derived number of a C6-03 result.

    Offline scope: this reads the payload, the pinned inputs (the C6-01 result gives the checkpoint identities,
    the calibration draw and the reference NLLs) and git (the producer commit's blobs and tree). It recomputes
    the rankings, the schedules and every derived number, and checks the raw records against the model shapes.
    It does not rerun GPU work, and it cannot tell two runs of the same code apart: the canonical file's
    identity is its SHA-256 (pinned by the tests). The producer must be a commit without the result file.

    Checks added in schema v2 (the gaps of the v1 audit): no non-finite number anywhere; whole CUPTI totals in
    every kernel category; all GPTQ digests equal to C6-01 in a canonical result; the butterfly reduction
    recomputed from its two errors; a run time that holds its parts; read counts that do not decrease; the
    exact parity case matrix and its reference; the shared gate/up modules and the cross-mix launches that
    they save in every cell; every idle sample; the fused-path fidelity records; the superseded receipts.

    Checks added in schema v3 (the gaps of the v2 re-check): a maximum absolute logit difference is a
    non-negative float that float32 holds exactly (``_fp32_nonneg``); every earlier test.bin opening has the
    schema of a log line (``_valid_opening``), in time order, distinct, before this opening and, in a canonical
    result, from a commit of this repository; compared values are compared with their types (``_strict_equal``
    or an explicit type check), so ``False`` never passes as ``0`` and ``True`` never as ``1`` (the span of a
    score, the numerics, the timing statistics, the reference counts). A well-formed opening that no run wrote
    passes this offline check: ``verify_external_evidence`` compares the record with the retained log.

    Schema v4 adds no validator rule: the open finding of the v3 re-check is in the module census
    (``selective_nvfp4_blackwell.module_census``: the contiguous row-major layout of every derived mix buffer),
    whose counts this function already checks in every cell. The v3 receipt joins ``SUPERSEDED_RECEIPTS``.
    """
    try:
        return _validate(payload, canonical, output)
    except (KeyError, TypeError, IndexError, AttributeError, StopIteration, ArithmeticError) as exc:
        raise ValueError(f"malformed result: {exc!r}") from exc


def _validate(payload: dict, canonical: bool | None, output) -> dict:
    _require(isinstance(payload, dict) and set(payload) == TOP_KEYS, "top-level keys differ")
    _require(_strict_equal([payload["schema_version"], payload["task"]], [SCHEMA_VERSION, TASK]),
             "schema or task differs")
    if canonical is None:
        canonical = payload["canonical"]
    _require(payload["canonical"] is canonical and payload["shakedown"] is (not canonical), "canonical flags")
    _require(_strict_equal(payload["protocol"], CANONICAL if canonical else SHAKEDOWN),
             "protocol differs from the declared one")
    _require(_strict_equal(payload["pinned_inputs"], PINNED_INPUTS) and PINNED_INPUTS == pinned_inputs(),
             "pinned inputs differ")
    _require_finite(payload, "result")
    _validate_meta(payload, canonical, output)
    kp = payload["shared_cross_parity"]
    _require(isinstance(kp, dict) and set(kp) == PARITY_KEYS and _strict_equal(kp["bitwise_failures"], [])
             and kp["passed"] is True, "shared gate/up parity failed")
    _require(_strict_equal({k: kp[k] for k in ("cases", "case_kinds", "contexts", "mixes", "reference")},
                           expected_parity()),
             "shared gate/up parity: the reference or the case counts differ from the declared case matrix")
    _validate_study(payload, canonical)
    _validate_data(payload, canonical)
    _validate_part_c(payload, canonical)
    _close(analyze(payload), payload["analysis"], "analysis")
    a = payload["analysis"]
    _require(a["hardware_vs_emulation"]["passed"] is True, "hardware and emulation NLLs differ beyond the tolerance")
    _close(pareto(payload), payload["pareto"], "pareto")
    _close(summarize(payload), payload["summary"], "summary")
    _require(_strict_equal(payload["caveats"], caveats(payload)), "caveats differ")
    return payload


# ======================================================================================
# CLI
# ======================================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument("--synthetic-shakedown", action="store_true",
                   help="synthetic shards and small models trained in the run (non-canonical; never the canonical file)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--validate", type=Path, default=None, help="validate an existing result file and exit")
    p.add_argument("--silent", action="store_true")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = argv
    if args.validate is not None:
        if args.synthetic_shakedown or args.output is not None:
            raise SystemExit("--validate takes no other option")
        return args
    if args.synthetic_shakedown:
        if args.output is None:
            raise SystemExit("--synthetic-shakedown needs --output (a non-canonical path)")
        if reserved(args.output):
            raise SystemExit(f"{args.output.name} matches the reserved {RESERVED_PATTERN}: a shakedown never writes it")
    else:
        if args.output is not None or args.silent:
            raise SystemExit("the canonical run takes no options; it writes " + RESULT_REPO_PATH)
        args.output = CANONICAL_OUTPUT
        try:
            verify_canonical_output_path(args.output)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    return args


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.validate is not None:
        payload = json.loads(Path(args.validate).read_text())
        canonical = payload.get("canonical") is True
        validate_results(payload, canonical=canonical, output=args.validate if canonical else None)
        print(f"{args.validate}: valid ({'canonical' if canonical else 'shakedown'})")
        return payload
    payload = run(args)
    write_json_atomic(args.output, payload, canonical_dest=payload["canonical"])
    if not args.silent:
        print(f"wrote {args.output}")
    return payload


if __name__ == "__main__":
    main()
