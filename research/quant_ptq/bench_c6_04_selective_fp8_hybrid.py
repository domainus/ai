"""Cycle 6 C6-04: selective native Blackwell FP8 (W8A8) against BF16 as the tier of the retained layers (RTX 5080).

C6-03 kept the most sensitive block linears of an NVFP4 W4A4 model in BF16 (frozen val.bin schedules). C6-04 asks
whether those retained layers can run as native sm_120 FP8 (``float8_e4m3fn`` W8A8, ``fp8_blackwell``) instead:
does FP8 keep at least 95 % of the NLL reduction that BF16 retention buys, and do the FP8+W4A4 hybrids dominate the
BF16+W4A4 latency-against-test-NLL frontier?

Part A  Single-layer CUDA-graph latency of the eight C6-02 shapes (4x L2 flush, Williams-balanced rounds): BF16
        cuBLAS, the three FP8 modes, the two FP8 GEMMs alone, and the C6-02 NVFP4 ``had_b16`` (dynamic and static
        scale) paths, with bit-exact quantizer checks, emulation errors and CUPTI kernel kinds per method.
Part B  The six pinned checkpoints of C6-01 / C6-03 (50m and 120m, three seeds each), the four C6-03 selective
        methods and the frozen C6-03 schedules (``schedules_sha256`` 17be51c0...) plus ``all_fp8`` (every block
        linear in FP8, no W4A4). The retained layers run in BF16 (the C6-03 tier, reproduced bit for bit) or in one
        of the three FP8 modes. Static FP8 input scales come from train.bin calibration windows. All tiers are
        scored on val.bin; the primary FP8 mode is frozen from val.bin (``select_primary``); only then is test.bin
        unlocked for scoring (one line in ``artifacts/c6_04_test_access_log.jsonl``) and the BF16 tier, the primary
        FP8 tier and ``all_fp8`` are scored on the full test.bin, with paired three-seed contrasts, module censuses,
        CUPTI kernel counts and FP32-emulation rows.
Part C  One Williams-balanced CUDA-graph session per model (50m and 120m seed-1 checkpoints, ``w2048_6l`` random
        weights for latency only): ``bf16_compiled``, ``bf16_graph`` (and an A/A repeat of it), ``all_fp8`` in the
        three modes, every BF16+W4A4 cell and every primary FP8+W4A4 cell. The Pareto analysis joins these
        latencies with the three-seed test NLL means of Part B.

Scoring is the C6-03 scored forward: the BF16-cast model with the modules of the cell, inference mode, no autocast,
FP32 cross entropy of its logits over the disjoint windows of the split (``bench_c6_03.Ledger``).

Data access. At startup ``Shards(verify=True)`` hashes and validates every shard file on disk, test.bin included
(SHA-256, token range, document boundaries), and the driver maps train, val and test before it builds the
``SplitLedger``. The ledger locks test.bin from model scoring and from the mode selection until the val.bin-only
freeze of the primary FP8 mode; the access log records that scoring unlock, not a first filesystem read. The log
is cumulative over canonical attempts: a canonical run starts only when the log is exactly the openings of the two
superseded runs (``SUPERSEDED_RECEIPTS``: v1 70f438b and v2 f36cb60) and of the aborted attempt
(``ABORTED_OPENINGS``: 55b784a unlocked test.bin scoring and printed test summaries before it was stopped), in
chronological log order (70f438b, 55b784a, f36cb60), byte for byte (3 lines, 789 bytes, SHA-256 pinned in
``OPENING_PREFIX_SHA256``, and the 2-line prefix through 55b784a pinned in its receipt). The append of its own line
repeats that check under an exclusive file lock, and the result lists all three as earlier openings in log order.

Schema v2 supersedes the v1 result after the GPT 6.2 Astra audit (``SUPERSEDED_RECEIPTS``): ``fp8_blackwell``
checks GEMM operand alignment and buffer overlap, loads a state dict atomically across modes, resolves lazy neg
views, rejects unusable assigned layouts and guards before any reshape; the validator checks the GPTQ digests
against the pinned C6-03 result, the raw Part A CUPTI profiles (full kernel names) with the allowed kernel kinds
of every method, the metric domains, the calibration record and the split-read invariants. Commit 1b of schema v2
(the GPT 6.2 Astra pre-regeneration audit) adds the aborted-opening receipt, layer-local atomic loads that plan the
whole buffer set (aliasing, meta and sparse tensors, exact PyTorch key rules, pre-hooks, extra state), dtype-safe
storage and device conversions, empty-axis contracts, and validator checks of every recorded field (Part C weights,
probes, kernel identities, sampling-unit counts, the pinned BF16 baselines, environment, telemetry, memory, data,
exact split reads, calibration draws, checkpoint paths and the producer's pinned inputs). Commit 1c (the GPT 6.2
Astra CPU re-check) profiles each replay without its L2 flush (the flush runs before each profiler session), binds
the L2 size in the run hash, reads argv with one grammar, pins the synthetic shards and checkpoint names of a
shakedown and tightens the Boolean flags, the evidence IDs, the fidelity, count, environment, telemetry and
duration checks.

Schema v3 supersedes the v2 result (f36cb60, result commit 1c8ab9a) after the GPT 6.2 Astra v2 RTX 5080 audit
(``SUPERSEDED_RECEIPTS``): a load pre-hook that reports an error (or, strict, a missing or unexpected key) now leaves
the ``FP8Linear`` untouched, and ``FP8Linear`` is a leaf module without extra state: a subclass that defines
``get_extra_state`` or ``set_extra_state`` is refused at class creation, one patched onto the class or the instance
(by a load pre-hook too) raises ``TypeError`` before any write, extra state belongs to a parent ``nn.Module`` that
holds the layer, and a subclass's own parameters and buffers load only after a dry run on isolated stand-ins. The
log prefix grows to the three prior openings.

``cycle6_c6_04*.json`` is reserved: only the canonical protocol, on an idle sm_120+ device, from a clean committed
tree, in this checkout, may write it, once (atomic no-replace publication). The producer commit must not contain it.

Run (canonical, alone on the GPU, from a clean commit):
    PYTHONPATH=. .venv/bin/python research/quant_ptq/bench_c6_04_selective_fp8_hybrid.py
Shakedown (synthetic shards, small models trained in the run; never the canonical file):
    PYTHONPATH=. .venv/bin/python research/quant_ptq/bench_c6_04_selective_fp8_hybrid.py \\
        --synthetic-shakedown --output /tmp/c6_04_shakedown.json
Validate a result:
    PYTHONPATH=. .venv/bin/python research/quant_ptq/bench_c6_04_selective_fp8_hybrid.py --validate PATH
"""

from __future__ import annotations

import argparse
import ast
import copy
import fcntl
import fnmatch
import functools
import gc
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from research.polar_opt import harness_tier2_real as h
from research.quant_ptq import bench_c5_02_isoloss_ptq_mitigation as c502
from research.quant_ptq import bench_c5_03_nvfp4_120m_fusion as c503
from research.quant_ptq import bench_c6_02_nvfp4_small_shape_fusion as c602
from research.quant_ptq import bench_c6_03_selective_mixed_precision as c603
from research.quant_ptq import bench_isoloss_ptq as c4
from research.quant_ptq import bench_nvfp4_e2e as e2e
from research.quant_ptq import fp8_blackwell as f8m
from research.quant_ptq import micro_rotated_ptq as q
from research.quant_ptq import nvfp4_inference_blackwell as nb
from research.quant_ptq import nvfp4_small_shape_blackwell as fs
from research.quant_ptq import rotated_qat as rq
from research.quant_ptq import selective_nvfp4_blackwell as sel

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "cycle6_c6_04.v3"
TASK = ("Cycle 6 C6-04: selective native Blackwell FP8 (W8A8) against BF16 as the tier of the retained layers of "
        "NVFP4 W4A4 models, on the frozen C6-03 schedules")
DRIVER_MODULE = "research.quant_ptq.bench_c6_04_selective_fp8_hybrid"
SCRIPT_REPO_PATH = "/".join(DRIVER_MODULE.split(".")) + ".py"
RESULT_REPO_PATH = "results/cycle6_c6_04_selective_fp8_hybrid.json"
CANONICAL_OUTPUT = ROOT / RESULT_REPO_PATH
RESERVED_PATTERN = "cycle6_c6_04*.json"
SUMMARY_MODULES = (DRIVER_MODULE, "research.quant_ptq.fp8_blackwell", *c603.SUMMARY_MODULES)
# Preserved canonical v3 producer (8dfb276) whose numerical results, CUPTI kernel profiles, and external evidence
# passed independent live RTX 5080 verification (audit commit 747c517). Post-audit hardening touched only
# FP8Linear._load_from_state_dict / _stage_given (reused state_dict assign flag and sparse/non-strided destination
# dry-run) and this AST-checked validator allowlist; every quantizer, GEMM, forward, census, calibration, scoring,
# timing, statistical, and Pareto definition stays AST-identical to 8dfb276.
PRESERVED_V3_PRODUCER_SHA = "8dfb27673e07cdec162562794d27a2a474d691ab"
PRESERVED_V3_APPROVED_BLOBS = {
    DRIVER_MODULE: "99aa6b1f3db5edc7acd2183ea1fabae8f4970c922f6fdbdd9b17225d596fd989",
    "research.quant_ptq.fp8_blackwell": "65b527c69a2eecb3fe189f077f7f9f7eca27fa9b46fcc7da4da82fb7d366d927",
}
C6_03_RESULT = "results/cycle6_c6_03_selective_mixed_precision.json"
# Read-only inputs: the kernel and model modules, the C6-03 driver whose scoring, candidates and schedules this
# study reuses, and the earlier canonical results (C6-03 gives the frozen schedules and the comparator rows).
PINNED_INPUTS = {
    **c603.PINNED_INPUTS,
    "research/quant_ptq/bench_c6_03_selective_mixed_precision.py":
        "4dc5ca1e12047f55036d799460987d771cde4d68390cc8e582daf32c511dbbf1",
    "research/quant_ptq/selective_nvfp4_blackwell.py":
        "de9bca4e3c05a186ed2d3b95dfe837540957c398103eb3120aec980630a19bf6",
    C6_03_RESULT: "d40bd8951808d29e7a0f042072e1d04d2b032f5aeac40a324e20fb6264721458",
}
FROZEN_SCHEDULES_SHA256 = "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216"
# The earlier canonical results of this study and why each was superseded. ``test_opening`` is its line of the
# test-access log: that run scored the same test.bin, so a canonical v3 result lists it as a prior opening.
SUPERSEDED_RECEIPTS = (
    {"schema_version": "cycle6_c6_04.v1",
     "producer_sha": "70f438b0f270ad5c2124bf121df8fa059fa3da0d",
     "result_commit": "db6066012d90d460c549fb393d772757fba4dc8a",
     "result_sha256": "6e97e11abd2bef7a3bca6ea9c367a1f13487defa0595eac93077f3d551424dd9",
     "audit_commit": "00c36ad21a3db177d895f11fca9f42c74c6042f0",
     "audit_report": "audits/AUDIT_cycle6_c6_04_gpt62_astra.md",
     "test_opening": {"git_sha": "70f438b0f270ad5c2124bf121df8fa059fa3da0d", "run_config_hash": "3c833b219b224516",
                      "timestamp": "2026-11-29T04:27:37-0700",
                      "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216",
                      "primary_fp8_mode": "fp8_rowwise_dyn"},
     "reason": "Failed the independent GPT 6.2 Astra RTX 5080 audit (verdict FAIL, hold promotion) on the reusable "
               "FP8 layer and the offline checks; the audit reproduced the v1 NLLs, kernel counts and frontiers. "
               "fp8_blackwell accepted unaligned weight bytes that failed in the GEMM (HIGH 1), a strict load between "
               "the static and a dynamic mode changed live weights and a captured graph before it raised (HIGH 2), "
               "a lazy neg view gave wrong codes (HIGH 3), assigned transposed, aliased or misplaced buffers left an "
               "unusable or wrong layer (MEDIUM 6) and a reshape ran before the guard, a dynamic input_scale shadow "
               "passed and a row-wise K = 0 input failed (LOW 7). The validator accepted a wrong GPTQ digest, an "
               "erased or contradicting Part A CUPTI profile (HIGH 4), a negative relative L2, an empty calibration "
               "record and negative split reads (MEDIUM 5); the caveat said test.bin was not opened before the "
               "freeze, while Shards(verify=True) hashes it at startup. Schema v2 fixes these and repeats the run."},
    {"schema_version": "cycle6_c6_04.v2",
     "producer_sha": "f36cb609f914939111aaa673a45cc855ec9b71fd",
     "result_commit": "1c8ab9a5e37ae3158effb7769e85164ddb332dd5",
     "result_sha256": "64270f0f7da2cf1484929ecf557869caa8b49d5215127b533e447af7b2565c16",
     "audit_commit": "b23219c9ee14466446a4f7cdfda2f008a9f11ece",
     "audit_report": "audits/AUDIT_cycle6_c6_04_gpt62_astra.md",
     "test_opening": {"git_sha": "f36cb609f914939111aaa673a45cc855ec9b71fd", "run_config_hash": "cf9824a7974f9375",
                      "timestamp": "2026-11-30T00:54:29-0700",
                      "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216",
                      "primary_fp8_mode": "fp8_rowwise_dyn"},
     "reason": "Failed the independent GPT 6.2 Astra v2 RTX 5080 audit (verdict FAIL, hold retained) on the atomic "
               "load of the reusable FP8 layer; the audit reproduced every v2 NLL, kernel count and both 13-point "
               "frontiers. A load pre-hook that appended to error_msgs left the rejected checkpoint live: "
               "load_state_dict raised, but the copy load had changed the weights read by a captured graph and the "
               "assigned load had installed them for eager inference (HIGH 1). A subclass set_extra_state that "
               "transposed weight_bytes in place and raised left the restored bytes with strides (1, 64), so the "
               "layer failed buffers_valid (MEDIUM 2). Schema v3 fixes both and repeats the run."},
)
# Canonical attempts that unlocked test.bin scoring and stopped before a result. A canonical result lists their
# openings with those of ``SUPERSEDED_RECEIPTS`` in chronological log order (``prior_openings``); the raw log prefix
# through each of them and each transcript are pinned by SHA-256.
ABORTED_OPENINGS = (
    {"schema_version": "cycle6_c6_04.v2",
     "status": "aborted_after_test_scoring_began",
     "producer_sha": "55b784aaf51ee88b656d13ca64572726ec4b3421",
     "test_opening": {"git_sha": "55b784aaf51ee88b656d13ca64572726ec4b3421", "run_config_hash": "5940af583272fa38",
                      "timestamp": "2026-11-29T08:00:55-0700",
                      "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216",
                      "primary_fp8_mode": "fp8_rowwise_dyn"},
     "access_log_prefix_lines": 2,
     "access_log_prefix_sha256": "aea9b74824d26f08ab274079458561811a0598c4f5ffe05465374abe7a639f66",
     "transcript": "artifacts/c6_04_canonical_55b784a.log",
     "transcript_sha256": "4f4266a6ee1807096d5d20a4aee4af47c4fe861f267e1ef1d325567d74f478fe"},
)
# What each aborted attempt printed after its unlock (its transcript), for the study-history caveat.
ABORTED_EXPOSURE = {
    "55b784aaf51ee88b656d13ca64572726ec4b3421":
        "test-score summaries for 50m seeds 1-3 and 120m seed 1 (BF16 and primary-mode FP8 test delta NLLs of "
        "had_b16_gptq and the all_fp8 test delta NLL), with the completed 50m Part C session and the profiling "
        "after it",
}
# The raw test-access log a canonical v3 run finds before its own line: the openings of every superseded and aborted
# run in chronological order (70f438b, 55b784a, f36cb60), 789 bytes.
OPENING_PREFIX_LINES = 3
OPENING_PREFIX_SHA256 = "591b040aecd202b662face6a941419f8af87167f4663a62c421137b9fb3547da"
DATA_REPO_PATH = c603.DATA_REPO_PATH
TEST_ACCESS_LOG_REPO_PATH = "artifacts/c6_04_test_access_log.jsonl"
SHAKEDOWN_TEST_ACCESS_LOG = "<output>.work/c6_04_test_access_log.jsonl"
ROLES = {"calibration": "train", "static_scales": "train", "fp8_static_scales": "train", "timing_tokens": "train",
         "fp8_mode_selection": "val", "evaluation": "test", "schedules": "c6_03 (frozen on val.bin)"}
TOL = 1e-9
BUTTERFLY_LR = inspect.signature(q.fit_butterfly).parameters["lr"].default  # rq.make_rotation passes no lr
N_SEEDS = 3
SIGN_FLIP_MIN_P = 2 / 2 ** N_SEEDS
SPLITS = ("val", "test")
PROFILE_REPS_A = 20
PROFILE_REPS_C = 3
STALL_REL_IQR = c603.STALL_REL_IQR
STALL_EVENT_FACTOR = c603.STALL_EVENT_FACTOR
STALL_EVENT_MIN_MS = c603.STALL_EVENT_MIN_MS
STALL_MIN_ROUNDS = c603.STALL_MIN_ROUNDS
VALID_KERNEL_KINDS = c602.VALID_KERNEL_KINDS | {"fp8_gemm", "fp8_quant", "fp8_amax", "memcpy"}
FP8_GEMM_PATTERN = re.compile(r"e4m3|nvjet_sm\d+_qq")

MODES = f8m.MODES
SELECTIVE_METHODS = c603.SELECTIVE_METHODS
METHODS = c603.METHODS
UNIFORM = c603.UNIFORM
ALL_FP8 = "all_fp8"
BF16_TIER = "bf16"
TIERS = (BF16_TIER, *MODES)
BF16_METHODS = c603.BF16_METHODS
AA_CONTROL = "bf16_graph_repeat"
EMULATED_HYBRID_METHOD = "had_b16_gptq"
PRESETS = c603.PRESETS
PART_A_SHAPES = c503.PART_A_SHAPES
PART_A_LABELS = c503.PART_A_LABELS
GEMM_ONLY = {"fp8_gemm_only_tensor": f8m.TENSOR_DYN, "fp8_gemm_only_rowwise": f8m.ROWWISE}
NVFP4_METHODS = ("nvfp4_had_b16", "nvfp4_had_b16_static_gs")
PART_A_METHODS = ("bf16_cublas", *MODES, *GEMM_ONLY, *NVFP4_METHODS)
PRIMARY_RULE = (
    "Pooled val.bin retention of a mode = sum over the four selective methods, the val-ranked budgets (top_k_val) "
    "and the seeds of the NLL reduction of FP8 retention (NLL(method@uniform) - NLL(method@schedule@mode)), divided "
    "by the same sum for BF16 retention. A mode qualifies when its pooled retention is at least retention_target in "
    "every model. The primary mode is the qualifying mode with the lowest Part A CUDA-graph latency (geometric mean "
    "of the eight shapes); when no mode qualifies, the mode with the highest smallest-over-models pooled retention. "
    "Ties keep the order of fp8_blackwell.MODES.")
PART_C_DESIGN = (
    "Every timed cell as one CUDA graph of the BF16-cast model with its modules (shared memory pool), bf16_graph, an "
    "A/A repeat of bf16_graph (bf16_graph_repeat, a separately captured graph of the same model) and bf16_compiled "
    "(torch.compile default Inductor, inference mode, timed eagerly) in one Williams-balanced session per model; CUDA "
    "events around every call, 4x L2 flush before every sample, median over rounds of the mean of `iters` samples. "
    "Cells: all_fp8 in the three FP8 modes, every BF16+W4A4 cell of the C6-03 schedules and every FP8+W4A4 cell of the "
    "primary FP8 mode. Trained models: the scored seed-1 checkpoint, its GPTQ NVFP4 layers and its FP8 layers (static "
    "scales from train.bin windows), on train.bin windows. Embedding, norms, attention and the tied head stay BF16.")
TIMING_TOKENS = c603.TIMING_TOKENS
PART_A_DESIGN = (
    "CUDA graphs of one call per method, Williams-balanced orders, CUDA events, mean of `iters` flushed samples per "
    "round, 4x L2 flush before every sample, median over rounds. FP8 modes are fp8_blackwell.FP8Linear on the C6-02 "
    "inputs (static scale: the amax of the timed input); fp8_gemm_only_* time torch._scaled_mm on pre-quantized "
    "operands; nvfp4_* are the C6-02 FastNVFP4Linear paths with the C6-02 static global scale.")

CANONICAL = {
    "device": "cuda", "seed": 1, "seeds": [1, 2, 3], "data": "real_text",
    "presets": copy.deepcopy(c603.CANONICAL["presets"]),
    "training": None, "schedules_source": "c6_03_result",
    "gptq_damp": c4.GPTQ_DAMP, "calibration_sequences": 128, "calibration_seed": 20261126, "butterfly_steps": 150,
    "max_eval_windows": None, "probe_windows": 2,
    "budgets": [0, 2, 4, 6, 12], "negative_control_k": 6,
    "fp8_modes": list(MODES), "retention_target": 0.95,
    "emulated_hybrid": [EMULATED_HYBRID_METHOD, "top_12_val"], "emulation_parity_nats": 1e-3,
    "reproduction_tolerance_nats": 1e-3,
    "part_a": {"shapes": PART_A_SHAPES, "squares": 2},
    "timing": {"squares": 1, "iters": 10, "l2_flush_multiple": 4, "wall_iters": 1, "compiled_warmup": 3},
    "part_c": {"models": {"50m": 16, "120m": 8, "w2048_6l": 4}, "trained_seed": 1,
               "proxy_ranking": {"w2048_6l": "120m"}},
    "idle_gpu": {"samples": 5, "interval_seconds": 0.5, "max_utilization_pct": 10.0},
}
SHAKEDOWN = {
    **CANONICAL, "data": "synthetic", "schedules_source": "synthetic_forward_order",
    "presets": copy.deepcopy(c603.SHAKEDOWN["presets"]),
    "training": copy.deepcopy(c603.SHAKEDOWN["training"]),
    "calibration_sequences": 16, "butterfly_steps": 5, "max_eval_windows": 48,
    "budgets": [0, 1, 2, 3, 6], "negative_control_k": 3,
    "emulated_hybrid": [EMULATED_HYBRID_METHOD, "top_6_val"],
    "part_a": {"shapes": [[16, 512, 512], [256, 1408, 512]], "squares": 1},
    "timing": {"squares": 1, "iters": 3, "l2_flush_multiple": 4, "wall_iters": 1, "compiled_warmup": 3},
    "part_c": {"models": {"shake_a": 2, "shake_wide": 2}, "trained_seed": 1, "proxy_ranking": {"shake_wide": "shake_a"}},
    "idle_gpu": {"samples": 2, "interval_seconds": 0.05, "max_utilization_pct": 10.0},
}
SYNTHETIC_SHARDS = c603.SYNTHETIC_SHARDS
# SHA-256 of the shards that ``rq.write_synthetic_shards(**SYNTHETIC_SHARDS)`` writes (seeded; the tests regenerate
# them on the CPU): a shakedown reads exactly these.
SYNTHETIC_SHARD_SHA256 = {"train": "7124b98973e7b5c1866b088db9aee36d6d872a3fe838ec9cf70439337bc73639",
                          "val": "4890d7937349fb7eb3d0a81a73867c4205ee61c44f9c9da5f1980dbb7a07dcf9",
                          "test": "2faa60e6881f2c21d0311f2f5d13f1227af16cb0834e346d422e97d33b4571e6"}


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


_bitwise_equal = c503._bitwise_equal
_strict_equal = c602._strict_equal
_close = c602._close
_finite_positive = c602._finite_positive
_finite_nonneg = c602._finite_nonneg
_is_count = c602._is_count
_number = c603._number
_nonneg_float = c603._nonneg_float


# ======================================================================================
# Cells
# ======================================================================================
def schedule_names(protocol: dict) -> list[str]:
    return c603.schedule_names(protocol["budgets"], protocol["negative_control_k"])


def selective_names(protocol: dict) -> list[str]:
    """The schedules that retain at least one layer (an FP8 tier exists only there)."""
    return [s for s in schedule_names(protocol) if s != UNIFORM]


def ranked_names(protocol: dict) -> list[str]:
    """The val-ranked budgets ``top_k_val`` (the schedules of the primary-mode rule)."""
    return [f"top_{k}_val" for k in protocol["budgets"][1:]]


def cell_key(method: str, schedule: str | None, tier: str) -> str:
    if method == ALL_FP8:
        return f"{ALL_FP8}@{tier}"
    return c603.cell_key(method, schedule) if tier == BF16_TIER else f"{c603.cell_key(method, schedule)}@{tier}"


def parse_key(key: str) -> tuple[str, str | None, str]:
    """(method, schedule, tier) of a cell key."""
    parts = key.split("@")
    if parts[0] == ALL_FP8:
        return ALL_FP8, None, parts[1]
    return parts[0], parts[1], parts[2] if len(parts) == 3 else BF16_TIER


def bf16_cells(protocol: dict) -> list[tuple]:
    return [(m, s, BF16_TIER) for m in SELECTIVE_METHODS for s in schedule_names(protocol)]


def fp8_cells(protocol: dict, modes) -> list[tuple]:
    return [(m, s, mode) for mode in modes for m in SELECTIVE_METHODS for s in selective_names(protocol)]


def all_fp8_cells(modes=MODES) -> list[tuple]:
    return [(ALL_FP8, None, mode) for mode in modes]


def val_cells(protocol: dict) -> list[tuple]:
    return [*bf16_cells(protocol), *fp8_cells(protocol, MODES), *all_fp8_cells()]


def test_cells(protocol: dict, primary: str) -> list[tuple]:
    return [*bf16_cells(protocol), *fp8_cells(protocol, [primary]), *all_fp8_cells()]


def part_c_methods(protocol: dict, primary: str) -> list[str]:
    return [*BF16_METHODS, AA_CONTROL, *(cell_key(*c) for c in all_fp8_cells()),
            *(cell_key(*c) for c in bf16_cells(protocol)), *(cell_key(*c) for c in fp8_cells(protocol, [primary]))]


def retained(cell: tuple, schedules: dict, layers: int) -> list[str]:
    """The block linears that do not run as W4A4 in a cell (every one for ``all_fp8``)."""
    method, schedule, _ = cell
    return sel.layer_names(layers) if method == ALL_FP8 else list(schedules[schedule])


def expected_scorings(protocol: dict) -> dict:
    """Scorings per split (the ledger counts must equal these)."""
    units = len(protocol["presets"]) * len(protocol["seeds"])
    val = 1 + len(val_cells(protocol)) + 2 * len(MODES)  # BF16, the grid, two emulated cells per mode
    test = 2 + len(test_cells(protocol, MODES[0])) + 2  # BF16, compiled BF16, the grid, two emulated cells
    return {"val": units * val, "test": units * test}


def synthetic_ranking(layers: int) -> list[str]:
    """The shakedown ranking (no trained sensitivity sweep): forward order, the first block most sensitive."""
    return sel.layer_names(layers)


def frozen_schedules(protocol: dict) -> tuple[dict, dict, str]:
    """(rankings, schedules, digest): the frozen C6-03 schedules (canonical) or the synthetic shakedown ones."""
    if protocol["schedules_source"] == "c6_03_result":
        result = _c6_03_result()
        rankings = {p: result["rankings"][p] for p in protocol["presets"]}
        schedules = {p: result["schedules"][p] for p in protocol["presets"]}
        for p in protocol["presets"]:
            _require(schedules[p] == c603.make_schedules(rankings[p], PRESETS[p].layers, protocol["budgets"],
                                                         protocol["negative_control_k"]),
                     f"{p}: the C6-03 schedules do not follow its ranking")
    else:
        rankings = {p: synthetic_ranking(PRESETS[p].layers) for p in protocol["presets"]}
        schedules = {p: c603.make_schedules(rankings[p], PRESETS[p].layers, protocol["budgets"],
                                            protocol["negative_control_k"]) for p in protocol["presets"]}
    return rankings, schedules, c603.schedules_sha256(rankings, schedules)


def proxy_schedules(protocol: dict, rankings: dict, name: str) -> dict:
    source = protocol["part_c"]["proxy_ranking"][name]
    layers = PRESETS[name].layers
    return c603.make_schedules(c603.proxy_ranking(rankings[source], PRESETS[source].layers, layers), layers,
                               protocol["budgets"], protocol["negative_control_k"])


# ======================================================================================
# The pinned C6-03 result: frozen schedules and the comparator rows
# ======================================================================================
@functools.cache
def _c6_03_result_cached(root: str) -> dict:
    data = (Path(root) / C6_03_RESULT).read_bytes()
    _require(hashlib.sha256(data).hexdigest() == PINNED_INPUTS[C6_03_RESULT], f"{C6_03_RESULT} is not the pinned file")
    return json.loads(data)


def _c6_03_result() -> dict:
    return _c6_03_result_cached(str(ROOT))


def c6_03_unit(preset: str, seed: int) -> dict:
    """The C6-03 record of one checkpoint: identity, BF16 NLLs, candidate digests and the scored rows."""
    found = [u for u in _c6_03_result()["units"] if (u["preset"], u["seed"]) == (preset, seed)]
    _require(len(found) == 1, f"C6-03 has no unique unit {preset} seed {seed}")
    u = found[0]
    return {"training": u["training"], "config": u["config"],
            "bf16_nll": {s: u["bf16"][s]["nll"] for s in SPLITS},
            "bf16_compiled_test_nll": u["bf16_compiled"]["test"]["nll"],
            "effective_weights_sha256": {f: c["effective_weights_sha256"] for f, c in u["candidates"].items()},
            "static_global_scale_range": u["static_global_scale_range"],
            "rows": {c603.cell_key(r["method"], r["schedule"]): {s: r[f"{s}_nll"] for s in SPLITS}
                     for r in u["grid"]}}


def c6_03_openings() -> list[dict]:
    """Every test.bin opening that the pinned C6-03 result records (its superseded runs and its own)."""
    access = _c6_03_result()["data"]["test_access"]
    return [*access["prior_openings"], access["this_opening"]]


# ======================================================================================
# Hardware evidence
# ======================================================================================
def kernel_kind(name: str) -> str:
    """Role of a CUDA kernel: the FP8 quantizer passes, FP8 GEMMs (full name: the CUTLASS row-wise kernel names its
    E4M3 operand late in the mangled name), device copies, then the C6-02 kinds."""
    if name in f8m.KERNEL_NAMES["fp8_quant"]:
        return "fp8_quant"
    if name in f8m.KERNEL_NAMES["fp8_amax"]:
        return "fp8_amax"
    if name.startswith("Memcpy"):
        return "memcpy"
    kind = c602.kernel_kind(name[:160])
    if kind == "gemm" and FP8_GEMM_PATTERN.search(name.lower()):
        return "fp8_gemm"
    return kind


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
            counts[kernel_kind(event.name)] += 1
    if not counts:
        raise RuntimeError("CUPTI recorded no CUDA kernel (prime CUPTI before any CPU-only profiler session)")
    return dict(sorted(counts.items()))


def _session_profile(events) -> tuple[dict[str, float], dict[str, int]]:
    """Totals and launch counts by full CUDA kernel name of one profiled replay; raises when empty."""
    totals, counts = defaultdict(float), defaultdict(int)
    for event in events:
        if event.device_type.name == "CUDA":
            key = event.name  # the full name: a truncated CUTLASS name can lose its E4M3 operand
            totals[key] += event.device_time
            counts[key] += 1
    if not totals:
        raise RuntimeError("CUPTI recorded no CUDA kernel (prime CUPTI before any CPU-only profiler session)")
    return dict(totals), dict(counts)


def profile_entries(events, reps: int) -> dict:
    """Per full kernel name of ``reps`` profiled replays: the mean device time per replay, the CUPTI ``count``,
    ``launches = count / reps`` and the kind. ``events`` hold the replays only (``kernel_profile`` flushes the L2
    outside the profiler), so every recorded kernel belongs to the replayed method."""
    totals, counts = _session_profile(events)
    return {k: {"us": totals[k] / reps, "launches": counts[k] / reps, "count": counts[k], "kind": kernel_kind(k)}
            for k in sorted(totals)}


def profile_sessions(sessions, *, fixed_graph: bool = True, where: str = "replay") -> dict:
    """Per full kernel name over per-replay profiler ``sessions`` (one event list per replay): every session must
    record at least one CUDA kernel, and for a fixed graph every session must launch the exact same kernel names and
    counts (device durations stay free to vary)."""
    if not sessions:
        raise ValueError(f"{where}: profile_sessions needs at least one replay session")
    reps = len(sessions)
    totals, counts = defaultdict(float), defaultdict(int)
    first_counts = None
    for i, events in enumerate(sessions):
        s_totals, s_counts = _session_profile(events)
        if first_counts is None:
            first_counts = s_counts
        elif fixed_graph and s_counts != first_counts:
            raise RuntimeError(f"{where}: replay {i} launched {sorted(s_counts.items())}, not "
                               f"{sorted(first_counts.items())}")
        for k, v in s_totals.items():
            totals[k] += v
            counts[k] += s_counts[k]
    return {k: {"us": totals[k] / reps, "launches": counts[k] / reps, "count": counts[k], "kind": kernel_kind(k)}
            for k in sorted(totals)}


def kernel_profile(replays: dict, flush: Tensor, reps: int, *, fixed_graphs=None) -> dict:
    """``c602.kernel_profile`` keyed and classified on the full kernel name (``kernel_kind``). Each of the ``reps``
    iterations flushes the L2 (``flush.zero_()``) and synchronizes before its own profiler session, which records
    only ``replay()``: no flush kernel enters the trace, every session must record CUDA kernels, and fixed graphs
    (all replays unless ``fixed_graphs`` narrows them, e.g. excluding compiled eager) must match per-session kernel
    names and counts."""
    fixed = set(replays) if fixed_graphs is None else set(fixed_graphs)
    out = {}
    for name, replay in replays.items():
        sessions = []
        for _ in range(reps):
            flush.zero_()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                replay()
                torch.cuda.synchronize()
            sessions.append(list(prof.events()))
        out[name] = profile_sessions(sessions, fixed_graph=(name in fixed), where=name)
    return out


def kinds_of(profile: dict) -> dict:
    out = defaultdict(float)
    for v in profile.values():
        out[v["kind"]] += v["launches"]
    return dict(sorted(out.items()))


def expected_kernels(config: dict, rows: int, cell: tuple, schedules: dict) -> dict:
    """Launches per forward of a cell from the model shape (``sel.expected_kernels`` for the W4A4 layers, one
    quantizer pass, or two for ``fp8_tensor_dyn``, and one FP8 GEMM per FP8 layer)."""
    method, schedule, tier = cell
    layers = config["layers"]
    keep = retained(cell, schedules, layers)
    if method == ALL_FP8:
        base = {"fp4_gemm": 0, "bf16_block_gemm": 0, "quant": 0, "amax": 0, "cross_mix": 0, "shared_pairs": 0,
                "delegated": 0}
    else:
        spec = METHODS[method]
        base = sel.expected_kernels(config, rows, rq.kernel_rotation(spec.family), keep,
                                    wide=spec.family in rq.WIDE_FAMILIES, shared=spec.shared, static=spec.static)
    fp8 = 0 if tier == BF16_TIER else len(keep)
    per = f8m.KERNELS_PER_MODE.get(tier, {"fp8_quant": 0, "fp8_amax": 0})
    return {**base, "bf16_block_gemm": len(keep) - fp8, "fp8_gemm": fp8, "fp8_quant": fp8 * per["fp8_quant"],
            "fp8_amax": fp8 * per["fp8_amax"]}


def expected_census(config: dict, cell: tuple, schedules: dict, emulated: bool = False) -> dict:
    method, schedule, tier = cell
    layers = config["layers"]
    n, keep = 5 * layers, retained(cell, schedules, layers)
    exp = expected_kernels(config, 1, cell, schedules)
    w4a4 = n - len(keep)
    fp8 = 0 if tier == BF16_TIER else len(keep)
    return {"nvfp4_modules": 0 if emulated else w4a4, "bf16_block_linears": len(keep) - fp8,
            "cross_mix_modules": 0 if emulated else exp["cross_mix"],
            "shared_gate_up_modules": 0 if emulated else exp["shared_pairs"],
            "emulated_modules": w4a4 if emulated else 0, "other_modules": 0,
            "fp8_modules": 0 if emulated else fp8, "fp8_emulated_modules": fp8 if emulated else 0,
            "fp8_modes": {m: (fp8 if m == tier and not emulated else 0) for m in MODES}}


# ======================================================================================
# Installing a cell
# ======================================================================================
class Hybrid:
    """The deployed BF16-cast model of one checkpoint (``c603.Deployed``) and its FP8 layers per mode."""

    def __init__(self, dep: c603.Deployed, input_amax: dict[str, Tensor]):
        self.dep, self.base = dep, dep.base
        scales = {n: f8m.static_scale(a.to(dep.device)) for n, a in input_amax.items()}
        self.fp8 = {mode: f8m.fp8_layers(dep.linears, mode, scales) for mode in MODES}

    def install(self, model, cell: tuple, schedules: dict, emulate: bool = False) -> tuple:
        """Install a cell in ``model`` (``self.base`` or a ``c603.clone_shared`` copy); returns the restore record.

        ``emulate``: FP32 emulation of the FP8 layers and (block-16 rotation only) of the W4A4 layers."""
        method, schedule, tier = cell
        keep = retained(cell, schedules, len(model.blocks))
        previous = None
        if method != ALL_FP8:
            previous = self.dep.install(model, method, keep, emulate=emulate)
        if tier == BF16_TIER:
            return previous, {}
        layers = self.fp8[tier]
        modules = {n: f8m.EmulatedFP8Linear(layers[n]) if emulate else layers[n] for n in keep}
        return previous, e2e._swap(model, modules)

    @staticmethod
    def restore(model, record: tuple) -> None:
        previous, fp8 = record
        e2e._swap(model, fp8)
        if previous is not None:
            sel.selective_restore(model, previous)


def bf16_census(config) -> dict:
    return {**dict.fromkeys(f8m.CENSUS_KEYS, 0), "bf16_block_linears": 5 * config.layers,
            "fp8_modes": dict.fromkeys(MODES, 0)}


# ======================================================================================
# The study (Part B)
# ======================================================================================
class Ledger(c603.Ledger):
    """``c603.Ledger`` with the freeze of the primary FP8 mode as its one freeze (the schedules are C6-03's)."""

    def record(self) -> dict:
        return {"val_scorings": self.counts["val"], "test_scorings": self.counts["test"],
                "frozen_after_val_scorings": self.frozen_after_val_scorings,
                "test_scored_only_after_freeze": bool(self.first_test_after_freeze),
                "split_reads_at_freeze": self.split_reads_at_freeze, "split_reads_end": dict(self.splits.reads)}


class Unit:
    def __init__(self, preset: str, seed: int, config, training: dict, path: Path, reference: dict | None):
        self.preset, self.seed, self.config, self.training, self.path = preset, seed, config, training, Path(path)
        self.c6_03 = reference
        self.candidates = self.static = self.input_amax = None
        self.rec = {"preset": preset, "seed": seed, "config": asdict(config), "training": training, "bf16": {},
                    "bf16_compiled": {}, "emulation": {"val": [], "test": []}, "seconds": {}}
        self.rows: dict[str, dict] = {}

    @property
    def label(self) -> str:
        return f"{self.preset} seed {self.seed}"

    def record(self) -> dict:
        return {**self.rec, "grid": list(self.rows.values())}


class Study:
    def __init__(self, protocol: dict, splits: c4.SplitLedger, device, log, schedules: dict):
        self.protocol, self.splits, self.device, self.log = protocol, splits, device, log
        self.schedules = schedules
        self.ledger = Ledger(splits, device, protocol["max_eval_windows"])
        self.calibration: dict = {}
        self.units: list[Unit] = []

    def calibrate_for(self, config) -> dict:
        key = config.sequence_length
        if key not in self.calibration:
            self.calibration[key] = q.calibration_windows(
                type("Cal", (), {"splits": {"train": self.splits["train"]}})(), self.protocol["calibration_sequences"],
                key, self.protocol["calibration_seed"])
        return self.calibration[key]

    def probe(self, config) -> Tensor:
        return torch.from_numpy(self.calibrate_for(config)["array"][:self.protocol["probe_windows"]]).to(self.device)

    def _hybrid(self, unit: Unit, master) -> Hybrid:
        dep = c603.Deployed(master.to(torch.bfloat16).eval(), unit.candidates, unit.static, self.device)
        if unit.input_amax is None:
            unit.input_amax = {n: a.cpu() for n, a in f8m.calibrate_input_amax(
                dep.base, sel.layer_names(unit.config.layers), self.calibrate_for(unit.config)["array"],
                unit.config.micro_batch, self.device).items()}
        return Hybrid(dep, unit.input_amax)

    def _score(self, unit: Unit, hyb: Hybrid, cell: tuple, split: str, probe: Tensor | None) -> None:
        began = time.perf_counter()
        key, schedules = cell_key(*cell), self.schedules[unit.preset]
        record = hyb.install(hyb.base, cell, schedules)
        try:
            census = f8m.module_census(hyb.base)
            if split == "val":
                method, schedule, tier = cell
                rotation = None if method == ALL_FP8 else rq.kernel_rotation(METHODS[method].family)
                keep = retained(cell, schedules, unit.config.layers)
                rows = (probe.numel(), unit.config.micro_batch * unit.config.sequence_length)
                unit.rows[key] = {
                    "key": key, "method": method, "schedule": schedule, "tier": tier, "retained_layers": len(keep),
                    "census": census, "kernels": kernel_counts(hyb.base, probe),
                    "lt_fallback_layers": 0 if rotation is None else sum(
                        c603.lt_fallback_layers(unit.config, r, rotation, keep, self.device) for r in rows)}
            row = unit.rows[key]
            _require(row["census"] == census, f"{unit.label} {key}: module census changed between splits")
            result = self.ledger.score(hyb.base, split, unit.config)
        finally:
            Hybrid.restore(hyb.base, record)
        _require(f8m.module_census(hyb.base) == bf16_census(unit.config), f"{unit.label} {key}: BF16 model not restored")
        base = unit.rec["bf16"][split]
        _require(result["tokens"] == base["tokens"], "evaluation token count changed between runs")
        row.update({f"{split}_nll": result["nll"], f"{split}_ppl": result["ppl"], f"{split}_tokens": result["tokens"],
                    f"{split}_delta_nll": result["nll"] - base["nll"], f"seconds_{split}": time.perf_counter() - began})

    def _emulate(self, unit: Unit, hyb: Hybrid, cell: tuple, split: str) -> None:
        record = hyb.install(hyb.base, cell, self.schedules[unit.preset], emulate=True)
        try:
            census = f8m.module_census(hyb.base)
            emulated = self.ledger.score(hyb.base, split, unit.config)["nll"]
        finally:
            Hybrid.restore(hyb.base, record)
        hw = unit.rows[cell_key(*cell)][f"{split}_nll"]
        unit.rec["emulation"][split].append({"key": cell_key(*cell), "census": census, "hw_nll": hw,
                                             "emulated_nll": emulated, "abs_diff": abs(hw - emulated)})

    def emulated_cells(self, modes) -> list[tuple]:
        method, schedule = self.protocol["emulated_hybrid"]
        return [c for mode in modes for c in ((ALL_FP8, None, mode), (method, schedule, mode))]

    def _start(self, unit: Unit, split: str) -> Hybrid:
        master = c503.load_checkpoint(unit.config, self.device, unit.path, unit.training)
        if unit.candidates is None:
            cal = self.calibrate_for(unit.config)["array"]
            unit.candidates, unit.static = c603.build_candidates(master, unit.config, cal, self.protocol, self.device)
            info = {}
            for family, cand in unit.candidates.items():
                theirs = unit.c6_03["effective_weights_sha256"][family] if unit.c6_03 else None
                info[family] = {**cand["info"], "c6_03_effective_weights_sha256": theirs,
                                "matches_c6_03": None if theirs is None else
                                cand["info"]["effective_weights_sha256"] == theirs}
            values = [v.item() for v in unit.static.values()]
            unit.rec.update(candidates=info, static_global_scale_range=[min(values), max(values)])
        hyb = self._hybrid(unit, master)
        del master
        if "fp8_input_scale_range" not in unit.rec:
            scales = [f8m.static_scale(a).item() for a in unit.input_amax.values()]
            unit.rec["fp8_input_scale_range"] = [min(scales), max(scales)]
        unit.rec["bf16"][split] = self.ledger.score(hyb.base, split, unit.config)
        return hyb

    def _finish(self, unit: Unit) -> None:
        c603.candidates_to_cpu(unit.candidates)
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    def part_b_val(self, unit: Unit) -> None:
        began = time.perf_counter()
        probe = self.probe(unit.config)
        hyb = self._start(unit, "val")
        unit.rec.update(probe_rows=probe.numel(), score_rows=unit.config.micro_batch * unit.config.sequence_length,
                        bf16_kernels=kernel_counts(hyb.base, probe))
        for cell in val_cells(self.protocol):
            self._score(unit, hyb, cell, "val", probe)
        for cell in self.emulated_cells(MODES):
            self._emulate(unit, hyb, cell, "val")
        del hyb
        self._finish(unit)
        unit.rec["seconds"]["part_b_val"] = time.perf_counter() - began
        rows = unit.rows
        self.log(f"  B {unit.label} val: BF16 {unit.rec['bf16']['val']['nll']:.5f} | " + "  ".join(
            f"{tier}: " + " ".join(f"{rows[cell_key('had_b16_gptq', s, tier)]['val_delta_nll']:+.4f}"
                                   for s in (selective_names(self.protocol) if tier != BF16_TIER
                                             else schedule_names(self.protocol)))
            for tier in TIERS) + f" ({unit.rec['seconds']['part_b_val']:.0f}s)")
        self.units.append(unit)

    def part_b_test(self, unit: Unit, primary: str, part_c) -> None:
        began = time.perf_counter()
        hyb = self._start(unit, "test")
        t0 = time.perf_counter()
        compiled = torch.compile(hyb.base)  # default Inductor settings, the C6-03 primary BF16 comparator
        unit.rec["bf16_compiled"]["test"] = {**self.ledger.score(compiled, "test", unit.config),
                                             "seconds": time.perf_counter() - t0}
        del compiled
        torch._dynamo.reset()
        for cell in test_cells(self.protocol, primary):
            self._score(unit, hyb, cell, "test", None)
        for cell in self.emulated_cells([primary]):
            self._emulate(unit, hyb, cell, "test")
        unit.rec["seconds"]["part_b_test"] = time.perf_counter() - began
        rows = unit.rows
        self.log(f"  B {unit.label} test: BF16 {unit.rec['bf16']['test']['nll']:.5f} | " + "  ".join(
            f"{tier}: " + " ".join(f"{rows[cell_key('had_b16_gptq', s, tier)]['test_delta_nll']:+.4f}"
                                   for s in selective_names(self.protocol)) for tier in (BF16_TIER, primary))
            + f" | all_fp8 {rows[cell_key(ALL_FP8, None, primary)]['test_delta_nll']:+.5f}"
            + f" ({unit.rec['seconds']['part_b_test']:.0f}s)")
        part_c(unit, hyb)
        del hyb
        self._finish(unit)
        unit.candidates = unit.static = None


# ======================================================================================
# Part A: single-layer CUDA-graph latency
# ======================================================================================
def _rel_l2(a: Tensor, b: Tensor) -> float:
    return ((a.float() - b.float()).double().norm() / b.float().double().norm().clamp_min(1e-30)).item()


def part_a_shape(device, M: int, N: int, K: int, t: dict, squares: int, flush: Tensor, seed: int, log) -> dict:
    x, W, _ = c602._inputs(device, M, N, K, seed)  # the C6-02 inputs of this shape
    Wf = W.float()
    amax = x.float().abs().amax()
    layers = {mode: f8m.FP8Linear.from_weight(Wf, mode, f8m.static_scale(amax) if mode in f8m.STATIC_MODES else None)
              for mode in MODES}
    nv = {"nvfp4_had_b16": fs.FastNVFP4Linear.from_layer(nb.NVFP4Linear.from_weight(Wf, "hadamard_b16")),
          "nvfp4_had_b16_static_gs": fs.FastNVFP4Linear.from_layer(nb.NVFP4Linear.from_weight(
              Wf, "hadamard_b16", act_global_scale=nb.quantize_activation(x, "hadamard_b16").global_scale.clone()))}
    pre = {name: f8m.quantize_activation(x, mode) for name, mode in GEMM_ONLY.items()}

    def gemm_only(name):
        layer, (a, s) = layers[GEMM_ONLY[name]], pre[name]
        scale_b = layer.weight_scale.view(1, N) if layer.rowwise else layer.weight_scale
        return lambda: torch._scaled_mm(a, layer.weight_fp8.t(), scale_a=s, scale_b=scale_b, out_dtype=torch.bfloat16)

    methods = {"bf16_cublas": lambda: x @ W.T, **{m: (lambda layer=layers[m]: layer(x)) for m in MODES},
               **{name: gemm_only(name) for name in GEMM_ONLY}, **{k: (lambda m=v: m(x)) for k, v in nv.items()}}
    methods = {k: methods[k] for k in PART_A_METHODS}
    checks, errors = {}, {}
    reference = x.float() @ Wf.T
    for mode, layer in layers.items():
        codes, scale = layer.quantize_input(x)
        ref_codes, ref_scale = f8m.quantize_activation_ref(x, mode, layer.input_scale)
        checks[f"{mode}_quantizer_equals_reference_bitwise"] = (
            torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8)) and _bitwise_equal(scale, ref_scale))
        out = layer(x)
        errors[mode] = {"rel_l2_vs_fp32_emulation": _rel_l2(out, f8m.EmulatedFP8Linear(layer)(x)),
                        "rel_l2_vs_bf16_inputs_fp32_gemm": _rel_l2(out, reference)}
    for name in NVFP4_METHODS:
        errors[name] = {"rel_l2_vs_bf16_inputs_fp32_gemm": _rel_l2(methods[name](), reference)}
    graphs, outputs = {}, {}
    for name, fn in methods.items():
        eager = fn()
        graphs[name] = e2e.capture(lambda f=fn, n=name: outputs.__setitem__(n, f()))
        graphs[name]()
        torch.cuda.synchronize()
        checks[f"{name}_graph_equals_eager_bitwise"] = _bitwise_equal(outputs[name], eager)
    outputs.clear()
    timed, orders = c602.timing(graphs, t, squares, flush)
    profile = kernel_profile(graphs, flush, PROFILE_REPS_A)
    row = {"m": M, "n": N, "k": K, "label": PART_A_LABELS.get((M, N, K), ""), "checks": checks, "errors": errors,
           "plans": {mode: f8m.quantizer_plan(M, K, mode) for mode in MODES},
           "williams_orders": orders, "cuda_graph": timed, "kernel_kinds": {k: kinds_of(v) for k, v in profile.items()},
           "kernel_profile": profile}
    row["summary"] = summarize_part_a_row(row)
    s = row["summary"]
    log(f"  A ({M:5d},{N:5d},{K:5d}) graph us: " + " ".join(f"{k} {v['ms'] * 1e3:.2f}" for k, v in s["methods"].items()))
    return row


def summarize_part_a_row(row: dict) -> dict:
    flops = 2.0 * row["m"] * row["n"] * row["k"]
    t = row["cuda_graph"]
    bf16 = t["bf16_cublas"]["gpu"]["median_ms"]
    table = {name: {"ms": t[name]["gpu"]["median_ms"], "iqr_ms": t[name]["gpu"]["iqr_ms"],
                    "tflops": flops / (t[name]["gpu"]["median_ms"] * 1e-3) / 1e12,
                    "speedup_vs_bf16": bf16 / t[name]["gpu"]["median_ms"]} for name in PART_A_METHODS}
    nv = table["nvfp4_had_b16"]["ms"]
    modes = {}
    for mode in MODES:
        ms = table[mode]["ms"]
        gemm = next((table[g]["ms"] for g, m in GEMM_ONLY.items() if m == mode), table["fp8_gemm_only_tensor"]["ms"])
        modes[mode] = {"ms": ms, "speedup_vs_bf16": bf16 / ms, "beats_bf16": ms < bf16,
                       "ratio_vs_nvfp4_had_b16": ms / nv, "gemm_only_ms": gemm,
                       "quantizer_share": max(0.0, (ms - gemm) / ms)}
    return {"methods": table, "modes": modes}


def part_a(device, protocol: dict, flush: Tensor, log) -> dict:
    t, pa = protocol["timing"], protocol["part_a"]
    rows = []
    for M, N, K in pa["shapes"]:
        rows.append(part_a_shape(device, M, N, K, t, pa["squares"], flush, protocol["seed"], log))
        torch.cuda.empty_cache()
    return {"design": PART_A_DESIGN, "l2_flush_bytes": flush.numel(), "shapes": rows, "summary": part_a_summary(rows)}


def part_a_summary(rows: list[dict]) -> dict:
    """Geometric-mean CUDA-graph latency and speedups per method over the shapes (the primary-mode rule reads
    ``geomean_ms``)."""
    out = {}
    for name in PART_A_METHODS:
        ms = [r["summary"]["methods"][name]["ms"] for r in rows]
        sp = [r["summary"]["methods"][name]["speedup_vs_bf16"] for r in rows]
        out[name] = {"geomean_ms": math.exp(math.fsum(map(math.log, ms)) / len(ms)),
                     "geomean_speedup_vs_bf16": math.exp(math.fsum(map(math.log, sp)) / len(sp)),
                     "shapes_faster_than_bf16": sum(s > 1.0 for s in sp)}
    return out


# ======================================================================================
# FP8 module probes (recorded in the result; the tests repeat them)
# ======================================================================================
PROBE_SHAPE = (256, 1408, 512)  # (M, N, K)
PROBE_KINDS = ("quantizer_bitwise", "sync_free", "graph_replay_exact", "inplace_reload_replay", "strided_buffer_refused",
               "strided_buffer_repaired_by_load", "inference_buffer_load", "dtype_conversion", "bad_state_dict_refused",
               "empty_input")


def _sync_free(fn) -> dict:
    """No synchronization (``set_sync_debug_mode('error')``), no host-sync operator and no device-to-host copy."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
        raised = False
    except RuntimeError:
        raised = True
    finally:
        torch.cuda.set_sync_debug_mode("default")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function("fp8_forward"):
            for _ in range(3):
                fn()
    torch.cuda.synchronize()
    events = prof.events()
    region = next(e for e in events if e.name == "fp8_forward" and e.device_type.name == "CPU").time_range
    inside = [e.name for e in events if e.device_type.name == "CPU"
              and region.start <= e.time_range.start and e.time_range.end <= region.end]
    syncs = [n for n in inside if "Synchronize" in n or "item" in n.lower() or "local_scalar_dense" in n
             or "MemcpyDtoH" in n.replace(" ", "")]
    d2h = [e.name for e in events if "DtoH" in e.name]
    return {"sync_debug_error_raised": raised, "host_syncs_in_region": len(syncs), "d2h_copies": len(d2h)}


def fp8_module_probes(device) -> dict:
    """Per mode: bit-exact quantizer, sync freedom, graph replays, in-place reloads, layout guards and repairs."""
    M, N, K = PROBE_SHAPE
    g = torch.Generator(device=device).manual_seed(604)
    out, failures = {}, []
    for mode in MODES:
        static = mode in f8m.STATIC_MODES
        x = (torch.randn(M, K, generator=g, device=device) * 2).to(torch.bfloat16)
        scale = f8m.static_scale(x.float().abs().amax()) if static else None
        W1, W2 = (torch.randn(N, K, generator=g, device=device) * 0.02 for _ in range(2))
        layer, other = f8m.FP8Linear.from_weight(W1, mode, scale), f8m.FP8Linear.from_weight(W2, mode, scale)
        rec = {}
        codes, s = layer.quantize_input(x)
        rc, rs = f8m.quantize_activation_ref(x, mode, layer.input_scale)
        rec["quantizer_bitwise"] = torch.equal(codes.view(torch.uint8), rc.view(torch.uint8)) and _bitwise_equal(s, rs)
        sync = _sync_free(lambda: layer(x))
        rec["sync_free"] = (not sync["sync_debug_error_raised"] and sync["host_syncs_in_region"] == 0
                            and sync["d2h_copies"] == 0)
        rec["sync"] = sync
        # graph replays of new inputs (one saturating for the static scale) equal eager calls
        x_static, res = x.clone(), {}
        replay = e2e.capture(lambda: res.__setitem__("y", layer(x_static)))
        exact = 0
        for factor in (1.0, 1e-3, 50.0, 1.0):
            x_static.copy_(torch.randn(M, K, generator=g, device=device) * factor)
            replay()
            exact += _bitwise_equal(res["y"], layer(x_static))
        rec["graph_replay_exact"] = exact == 4
        # an in-place load: same storage, the captured graph replays the new weights bit for bit
        ptrs = {n: b.data_ptr() for n, b in layer.named_buffers()}
        layer.load_state_dict(other.state_dict())
        replay()
        rec["inplace_reload_replay"] = (_bitwise_equal(res["y"], other(x_static))
                                        and ptrs == {n: b.data_ptr() for n, b in layer.named_buffers()})
        # a strided view with equal values: refused before any launch, counted invalid, replaced by a load
        wide = torch.zeros(N, 2 * K, dtype=torch.uint8, device=device)
        wide[:, ::2] = layer.weight_bytes
        layer._buffers["weight_bytes"] = wide[:, ::2]
        try:
            layer(x)
            refused = False
        except RuntimeError:
            refused = True
        rec["strided_buffer_refused"] = refused and not layer.buffers_valid()
        layer.load_state_dict(other.state_dict())
        rec["strided_buffer_repaired_by_load"] = (layer.buffers_valid() and layer.weight_bytes.is_contiguous()
                                                  and _bitwise_equal(layer(x), other(x)))
        # a module built in inference mode (inference-tensor buffers) runs and loads outside inference mode
        with torch.inference_mode():
            frozen = f8m.FP8Linear.from_weight(W2, mode, scale)
        frozen.load_state_dict(layer.state_dict())
        rec["inference_buffer_load"] = frozen.buffers_valid() and _bitwise_equal(frozen(x), layer(x))
        # dtype conversions keep the FP32 scales and the FP8 bytes
        want = layer(x)
        layer.to(torch.bfloat16)
        layer.half()
        rec["dtype_conversion"] = (layer.weight_scale.dtype == torch.float32 and layer.weight_bytes.dtype == torch.uint8
                                   and (layer.input_scale is None or layer.input_scale.dtype == torch.float32)
                                   and _bitwise_equal(layer(x), want))
        # an incoming FP32 weight or a BF16 scale is refused before any buffer changes
        before = {n: b.clone() for n, b in layer.named_buffers()}
        refused = 0
        for name, value in (("weight_bytes", layer.weight_bytes.float()), ("weight_scale", layer.weight_scale.bfloat16())):
            state = {**layer.state_dict(), name: value}
            try:
                layer.load_state_dict(state)
            except ValueError:
                refused += 1
        rec["bad_state_dict_refused"] = refused == 2 and all(torch.equal(before[n], b) for n, b in layer.named_buffers())
        empty = layer(x[:0])
        rec["empty_input"] = tuple(empty.shape) == (0, N) and empty.dtype == torch.bfloat16
        for kind in PROBE_KINDS:
            if rec[kind] is not True:
                failures.append([mode, kind])
        out[mode] = rec
    return {"shape": list(PROBE_SHAPE), "modes": out, "cases": len(MODES) * len(PROBE_KINDS), "failures": failures,
            "passed": not failures}


# ======================================================================================
# Part C: one Williams-balanced CUDA-graph session per model
# ======================================================================================
def random_hybrid(device, config, batch: int, seed: int) -> tuple[Hybrid, Tensor]:
    """``c603.random_deployment`` (random weights, round-to-nearest NVFP4) with FP8 layers whose static scales come
    from the timed random tokens (latency only)."""
    dep, tokens = c603.random_deployment(device, config, batch, seed)
    amax = f8m.calibrate_input_amax(dep.base, sel.layer_names(config.layers), tokens.cpu().numpy(), batch, device)
    return Hybrid(dep, {n: a.cpu() for n, a in amax.items()}), tokens


def timing_session(device, name: str, config, hyb: Hybrid, tokens: Tensor, schedules: dict, protocol: dict,
                   primary: str, flush: Tensor, log, weights: dict) -> dict:
    t, methods = protocol["timing"], part_c_methods(protocol, primary)
    base, rows = hyb.base, tokens.numel()
    cells = [parse_key(k) for k in methods if k not in (*BF16_METHODS, AA_CONTROL)]

    def forward(m):
        def run():
            with torch.inference_mode():
                return m(tokens)
        return run

    gc.collect()  # release the previous session's graphs before the allocator returns its blocks (not timed)
    torch.cuda.empty_cache()
    compiled = torch.compile(base)
    began = time.perf_counter()
    with torch.inference_mode():
        for _ in range(t["compiled_warmup"]):
            compiled(tokens)
    torch.cuda.synchronize()
    compile_seconds = time.perf_counter() - began
    with torch.inference_mode():
        reference, compiled_logits = base(tokens), compiled(tokens)
    pool, holder = torch.cuda.graph_pool_handle(), {}
    functions = {"bf16_compiled": forward(compiled)}
    checks = {}
    for key in ("bf16_graph", AA_CONTROL):
        functions[key] = c503.capture_shared(lambda: holder.__setitem__("y", forward(base)()), pool)
        functions[key]()
        torch.cuda.synchronize()
        checks[f"{key}_logits_equal_eager_bitwise"] = _bitwise_equal(holder["y"], reference)
        holder.clear()
    compiled_parity = {"logits_finite": bool(torch.isfinite(compiled_logits).all()),
                       "logits_numel": compiled_logits.numel(),
                       "logits_rel_diff_vs_bf16_graph": c603._rel(compiled_logits, reference),
                       "logits_max_abs_diff_vs_bf16_graph": c602._max_abs_diff(compiled_logits, reference)}
    rel = {"bf16_compiled": compiled_parity["logits_rel_diff_vs_bf16_graph"]}
    del compiled_logits
    variants, census, fallbacks, fidelity = {}, {}, {}, {}
    for cell in cells:
        key = cell_key(*cell)
        method, schedule, tier = cell
        variant = c603.clone_shared(base)
        hyb.install(variant, cell, schedules)
        variants[key], census[key] = variant, f8m.module_census(variant)
        keep = retained(cell, schedules, config.layers)
        fallbacks[key] = 0 if method == ALL_FP8 else c603.lt_fallback_layers(
            config, rows, rq.kernel_rotation(METHODS[method].family), keep, device)
        with torch.inference_mode():
            eager = variant(tokens)
        rel[key] = c603._rel(eager, reference)
        if method in c603.UNSHARED_OF and schedule == UNIFORM:
            fidelity[method] = c603.exact_reference_fidelity(base, hyb.dep, method, eager, tokens)
        functions[key] = c503.capture_shared(lambda v=variant: holder.__setitem__("y", forward(v)()), pool)
        functions[key]()
        torch.cuda.synchronize()
        checks[f"{key}_graph_logits_equal_eager_bitwise"] = _bitwise_equal(holder["y"], eager)
        holder.clear()
        del eager
    del reference
    torch.cuda.empty_cache()
    functions = {k: functions[k] for k in methods}
    profile = {k: kinds_of(p) for k, p in kernel_profile(
        functions, flush, PROFILE_REPS_C, fixed_graphs={k for k in functions if k != "bf16_compiled"}).items()}
    timed, orders = c602.timing(functions, t, t["squares"], flush)
    row = {"config": asdict(config), "batch": tokens.shape[0], "tokens_per_call": rows, "weights": weights,
           "schedules": schedules, "primary_fp8_mode": primary, "compile_seconds": compile_seconds, "checks": checks,
           "bf16_compiled_parity": compiled_parity, "logits_rel_diff_vs_bf16": rel, "census": census,
           "lt_fallback_layers": fallbacks, "exact_reference_fidelity": fidelity,
           "kernel_kinds_per_forward": profile, "williams_orders": orders, "timing": timed}
    row["summary"] = summarize_part_c_model(row, protocol)
    s = row["summary"]
    log(f"  C {name}: bf16 graph {s['bf16_graph_ms']:.3f} compiled {s['bf16_compiled_ms']:.3f} ms | all_fp8 "
        + "/".join(f"{s['methods'][cell_key(ALL_FP8, None, m)]['ms']:.3f}" for m in MODES) + " | had_b16 bf16/fp8: "
        + " ".join(f"{x['bf16_ms']:.3f}/{x['fp8_ms']:.3f}" for k, x in s["same_schedule"].items()
                   if k.startswith("had_b16_gptq@")))
    del functions, variants, pool, compiled
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    return row


def summarize_part_c_model(row: dict, protocol: dict) -> dict:
    t, primary = row["timing"], row["primary_fp8_mode"]
    methods = part_c_methods(protocol, primary)
    graph, comp = t["bf16_graph"]["gpu"]["median_ms"], t["bf16_compiled"]["gpu"]["median_ms"]
    table = {n: {"ms": t[n]["gpu"]["median_ms"], "iqr_ms": t[n]["gpu"]["iqr_ms"], "wall_ms": t[n]["wall"]["median_ms"],
                 "tokens_per_s": row["tokens_per_call"] / (t[n]["gpu"]["median_ms"] * 1e-3),
                 "speedup_vs_bf16_graph": graph / t[n]["gpu"]["median_ms"],
                 "speedup_vs_bf16_compiled": comp / t[n]["gpu"]["median_ms"]} for n in methods}
    same = {}
    for m in SELECTIVE_METHODS:
        for s in selective_names(protocol):
            a, b = table[cell_key(m, s, BF16_TIER)], table[cell_key(m, s, primary)]
            same[c603.cell_key(m, s)] = {"bf16_ms": a["ms"], "fp8_ms": b["ms"], "fp8_saved_ms": a["ms"] - b["ms"],
                                         "fp8_speedup_vs_bf16_tier": a["ms"] / b["ms"],
                                         "gap_below_iqr": abs(a["ms"] - b["ms"]) < max(a["iqr_ms"], b["iqr_ms"]),
                                         "retained_layers": len(row["schedules"][s])}
    aa = {"bf16_graph_ms": graph, "repeat_ms": table[AA_CONTROL]["ms"],
          "rel_diff": abs(table[AA_CONTROL]["ms"] - graph) / graph}
    fidelity = {m: {"exact_reference_rel_l2": f["exact_reference_rel_l2"],
                    "unequal_logits_fraction": f["unequal_logits"] / f["total_logits"],
                    "bit_identical_to_exact_reference": f["unequal_logits"] == 0,
                    "exact_shared_bit_identical_to_exact_reference": f["exact_shared_unequal_logits"] == 0}
                for m, f in row["exact_reference_fidelity"].items()}
    return {"bf16_graph_ms": graph, "bf16_compiled_ms": comp, "methods": table, "same_schedule": same,
            "fp8_faster_same_schedule": sum(v["fp8_saved_ms"] > 0 for v in same.values()),
            "same_schedule_cells": len(same), "aa_control": aa, "exact_reference_fidelity": fidelity}


# ======================================================================================
# Analysis (pure functions of the stored records; the validator recomputes them)
# ======================================================================================
def _preset_units(units: list[dict], preset: str) -> list[dict]:
    return [u for u in units if u["preset"] == preset]


def _rows(unit: dict) -> dict:
    return {r["key"]: r for r in unit["grid"]}


def reductions(group: list[dict], method: str, schedule: str, tier: str, split: str) -> list[float]:
    """Per seed: NLL(method@uniform) - NLL(cell) (the NLL that retention removes; positive helps)."""
    return [_rows(u)[cell_key(method, UNIFORM, BF16_TIER)][f"{split}_nll"]
            - _rows(u)[cell_key(method, schedule, tier)][f"{split}_nll"] for u in group]


def pooled_retention(group: list[dict], schedules: list[str], mode: str, split: str) -> dict:
    """Sum of the FP8 reductions over the selective methods, ``schedules`` and seeds, over the BF16 sum."""
    fp8 = math.fsum(x for m in SELECTIVE_METHODS for s in schedules for x in reductions(group, m, s, mode, split))
    bf16 = math.fsum(x for m in SELECTIVE_METHODS for s in schedules for x in reductions(group, m, s, BF16_TIER, split))
    return {"fp8_reduction": fp8, "bf16_reduction": bf16, "retention": fp8 / bf16 if bf16 > 0 else None}


def select_primary(units: list[dict], protocol: dict, part_a_summary_: dict) -> dict:
    """The pre-declared val.bin rule (``PRIMARY_RULE``) for the primary FP8 mode."""
    target, names = protocol["retention_target"], ranked_names(protocol)
    pooled = {mode: {p: pooled_retention(_preset_units(units, p), names, mode, "val") for p in protocol["presets"]}
              for mode in MODES}
    latency = {mode: part_a_summary_[mode]["geomean_ms"] for mode in MODES}
    qualifying = [m for m in MODES if all(v["retention"] is not None and v["retention"] >= target
                                          for v in pooled[m].values())]
    if qualifying:
        primary, rule = min(qualifying, key=lambda m: (latency[m], MODES.index(m))), "fastest_qualifying_mode"
    else:
        def worst(m):
            vals = [v["retention"] for v in pooled[m].values()]
            return -math.inf if None in vals else min(vals)
        primary, rule = max(MODES, key=lambda m: (worst(m), -MODES.index(m))), "no_mode_qualifies_most_retaining"
    return {"primary": primary, "rule_applied": rule, "qualifying_modes": qualifying, "retention_target": target,
            "pooled_val_retention": {m: {p: v["retention"] for p, v in pooled[m].items()} for m in MODES},
            "part_a_geomean_ms": latency, "rule": PRIMARY_RULE}


def contrast(diffs: list[float]) -> dict:
    return {**c4.paired_t_df2(diffs), "p_sign_flip": c502.sign_flip_p(diffs)}


def _holm(entries: list[dict], split: str) -> None:
    for key, src in (("p_holm", "p_two_sided"), ("p_sign_flip_holm", "p_sign_flip")):
        for e, p in zip(entries, c4.holm_bonferroni([e[split][src] for e in entries])):
            e[split][key] = p
    for e in entries:
        e[split]["verdict"] = c603.verdict(e[split])


def analyze(payload: dict) -> dict:
    protocol, units, primary = payload["protocol"], payload["units"], payload["fp8_mode_selection"]["primary"]
    target = protocol["retention_target"]
    cells, retention, contrasts, all_fp8 = {}, {}, {}, {}
    for preset in protocol["presets"]:
        group = _preset_units(units, preset)
        rows = [_rows(u) for u in group]
        table = {}
        for key in rows[0]:
            r0 = rows[0][key]
            entry = {"retained_layers": r0["retained_layers"], "tier": r0["tier"]}
            for split in SPLITS:
                if f"{split}_nll" in r0:
                    entry[split] = {"nll": c4.mean_sd([r[key][f"{split}_nll"] for r in rows]),
                                    "delta_nll": c4.mean_sd([r[key][f"{split}_delta_nll"] for r in rows])}
            table[key] = entry
        cells[preset] = {"bf16": {s: c4.mean_sd([u["bf16"][s]["nll"] for u in group]) for s in SPLITS},
                         "bf16_compiled": {"test": c4.mean_sd([u["bf16_compiled"]["test"]["nll"] for u in group])},
                         "cells": table}
        ret = {}
        for split in SPLITS:
            modes = MODES if split == "val" else [primary]
            per_mode = {}
            for mode in modes:
                per_cell = {}
                for m in SELECTIVE_METHODS:
                    for s in selective_names(protocol):
                        bf, fp = reductions(group, m, s, BF16_TIER, split), reductions(group, m, s, mode, split)
                        b, f = c4.mean_sd(bf), c4.mean_sd(fp)
                        se = b["sd"] / math.sqrt(len(bf))
                        frac = f["mean"] / b["mean"] if b["mean"] > 0 else None
                        per_cell[c603.cell_key(m, s)] = {
                            "bf16_reduction": b, "fp8_reduction": f, "retained_fraction": frac,
                            "retained_fraction_per_seed": [x / y if y > 0 else None for x, y in zip(fp, bf)],
                            "bf16_reduction_resolved": b["mean"] > 2 * se,
                            "meets_target": frac is not None and frac >= target}
                pooled = {"ranked": pooled_retention(group, ranked_names(protocol), mode, split),
                          "all_selective": pooled_retention(group, selective_names(protocol), mode, split),
                          "by_method": {m: _method_pool(group, m, ranked_names(protocol), mode, split)
                                        for m in SELECTIVE_METHODS}}
                ranked = [per_cell[c603.cell_key(m, s)] for m in SELECTIVE_METHODS for s in ranked_names(protocol)]
                per_mode[mode] = {"cells": per_cell, "pooled": pooled,
                                  "ranked_cells_meeting_target": sum(c["meets_target"] for c in ranked),
                                  "ranked_cells": len(ranked),
                                  "pooled_ranked_meets_target": pooled["ranked"]["retention"] is not None
                                  and pooled["ranked"]["retention"] >= target}
            ret[split] = per_mode
        retention[preset] = ret
        entries = {}
        for split in SPLITS:
            modes = MODES if split == "val" else [primary]
            entries[split] = {}
            for mode in modes:
                family = []
                for m in SELECTIVE_METHODS:
                    for s in selective_names(protocol):
                        x, y = cell_key(m, s, mode), cell_key(m, s, BF16_TIER)
                        e = {"kind": "fp8_minus_bf16_tier", "x": x, "y": y,
                             split: contrast([r[x][f"{split}_nll"] - r[y][f"{split}_nll"] for r in rows])}
                        family.append(e)
                _holm(family, split)
                entries[split][mode] = family
        contrasts[preset] = entries
        afp = {}
        for mode in MODES:
            key = cell_key(ALL_FP8, None, mode)
            uni = cell_key(EMULATED_HYBRID_METHOD, UNIFORM, BF16_TIER)
            afp[mode] = {split: {"delta_nll": c4.mean_sd([r[key][f"{split}_delta_nll"] for r in rows]),
                                 "vs_bf16": contrast([r[key][f"{split}_delta_nll"] for r in rows]),
                                 "minus_had_b16_uniform": contrast([r[key][f"{split}_nll"] - r[uni][f"{split}_nll"]
                                                                    for r in rows])}
                         for split in SPLITS}
        all_fp8[preset] = afp
    return {"n_seeds": N_SEEDS, "df": N_SEEDS - 1, "sign_flip_min_p": SIGN_FLIP_MIN_P,
            "endpoint": "NLL of the scored (timed) forward. Reductions are NLL(method@uniform) - NLL(cell) at the same "
                        "checkpoint (positive = the retained layers help); retained_fraction = mean FP8 reduction / "
                        "mean BF16 reduction. Contrasts are FP8 - BF16 NLL at the same checkpoint (lower is better).",
            "primary_fp8_mode": primary, "cells": cells, "retention": retention, "contrasts": contrasts,
            "all_fp8": all_fp8, "hardware": hardware_totals(payload), "hardware_vs_emulation": emulation_summary(payload),
            "c6_03_reproduction": reproduction(payload)}


def _method_pool(group: list[dict], method: str, schedules: list[str], mode: str, split: str) -> float | None:
    fp8 = math.fsum(x for s in schedules for x in reductions(group, method, s, mode, split))
    bf16 = math.fsum(x for s in schedules for x in reductions(group, method, s, BF16_TIER, split))
    return fp8 / bf16 if bf16 > 0 else None


def hardware_totals(payload: dict) -> dict:
    grid = [r for u in payload["units"] for r in u["grid"]]
    census = [r["census"] for r in grid]
    return {"rows": len(grid),
            "fp8_gemm_kernels": sum(r["kernels"].get("fp8_gemm", 0) for r in grid),
            "fp8_modules": sum(c["fp8_modules"] for c in census),
            "fp4_gemm_kernels": sum(r["kernels"].get("fp4_gemm", 0) for r in grid),
            "nvfp4_modules": sum(c["nvfp4_modules"] for c in census),
            "bf16_block_linears": sum(c["bf16_block_linears"] for c in census),
            "fp8_quant_kernels": sum(r["kernels"].get("fp8_quant", 0) for r in grid),
            "fp8_amax_kernels": sum(r["kernels"].get("fp8_amax", 0) for r in grid),
            "memcpy_kernels": sum(r["kernels"].get("memcpy", 0) for r in grid),
            "emulated_modules": sum(c["emulated_modules"] + c["fp8_emulated_modules"] for c in census),
            "other_modules": sum(c["other_modules"] for c in census),
            "lt_fallback_layers": sum(r["lt_fallback_layers"] for r in grid),
            "unintended_fallbacks": sum(c["emulated_modules"] + c["fp8_emulated_modules"] + c["other_modules"]
                                        for c in census) + sum(r["lt_fallback_layers"] for r in grid)}


def emulation_summary(payload: dict) -> dict:
    rows = [{"preset": u["preset"], "seed": u["seed"], "split": split, **{k: e[k] for k in
            ("key", "hw_nll", "emulated_nll", "abs_diff")}} for u in payload["units"] for split in SPLITS
            for e in u["emulation"][split]]
    worst = max(r["abs_diff"] for r in rows)
    tol = payload["protocol"]["emulation_parity_nats"]
    return {"rows": rows, "max_abs_nll_difference": worst, "tolerance_nats": tol, "passed": worst <= tol}


def reproduction(payload: dict) -> dict:
    """The BF16 baseline and the BF16-tier rows against the pinned C6-03 result (canonical: exactly equal)."""
    rows = []
    for u in payload["units"]:
        ref = u["c6_03"]
        if ref is None:
            continue
        mine = _rows(u)
        for split in SPLITS:
            rows.append({"preset": u["preset"], "seed": u["seed"], "split": split, "row": "bf16",
                         "nll": u["bf16"][split]["nll"], "c6_03_nll": ref["bf16_nll"][split]})
            for key, theirs in ref["rows"].items():
                if key in mine:
                    rows.append({"preset": u["preset"], "seed": u["seed"], "split": split, "row": key,
                                 "nll": mine[key][f"{split}_nll"], "c6_03_nll": theirs[split]})
        rows.append({"preset": u["preset"], "seed": u["seed"], "split": "test", "row": "bf16_compiled",
                     "nll": u["bf16_compiled"]["test"]["nll"], "c6_03_nll": ref["bf16_compiled_test_nll"]})
    for r in rows:
        r["abs_diff"] = abs(r["nll"] - r["c6_03_nll"])
    exact = [r for r in rows if r["row"] != "bf16_compiled"]
    compiled = [r for r in rows if r["row"] == "bf16_compiled"]
    families = [c for u in payload["units"] for c in u["candidates"].values()]
    matches = [c["matches_c6_03"] for c in families if c["matches_c6_03"] is not None]
    return {"rows": rows, "exact_rows": len(exact),
            "exact_rows_equal": sum(r["abs_diff"] == 0.0 for r in exact),
            "max_abs_nll_difference_exact_rows": max((r["abs_diff"] for r in exact), default=None),
            "max_abs_nll_difference_compiled": max((r["abs_diff"] for r in compiled), default=None),
            "tolerance_compiled_nats": payload["protocol"]["reproduction_tolerance_nats"],
            "effective_weights_matching_c6_03": [sum(matches), len(matches)],
            "static_scale_ranges_equal": sum(u["c6_03"] is not None and u["static_global_scale_range"]
                                             == u["c6_03"]["static_global_scale_range"] for u in payload["units"])}


def _seed_test_nlls(units: list[dict], method: str) -> list[float]:
    if method == "bf16_compiled":
        return [u["bf16_compiled"]["test"]["nll"] for u in units]
    if method == "bf16_graph":
        return [u["bf16"]["test"]["nll"] for u in units]
    return [_rows(u)[method]["test_nll"] for u in units]


def _group(key: str) -> str:
    if key in BF16_METHODS:
        return "bf16"
    method, schedule, tier = parse_key(key)
    if method == ALL_FP8:
        return "all_fp8"
    if schedule == UNIFORM:
        return "w4a4_uniform"
    return "bf16_w4a4" if tier == BF16_TIER else "fp8_w4a4"


def frontier_unresolved_pairs(frontier: list[str], by_name: dict, units: list[dict]) -> list[dict]:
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
    """Latency (Part C GPU median, seed-1 checkpoint) against test NLL (three-seed mean) per trained model."""
    protocol, out = payload["protocol"], {}
    primary = payload["fp8_mode_selection"]["primary"]
    for preset in protocol["presets"]:
        row = payload["part_c"]["models"].get(preset)
        if row is None:
            continue
        table, c = row["summary"]["methods"], payload["analysis"]["cells"][preset]
        bf16 = c["bf16"]["test"]["mean"]
        points = []
        for key in part_c_methods(protocol, primary):
            if key == AA_CONTROL:
                continue
            nll = (c["bf16_compiled"]["test"]["mean"] if key == "bf16_compiled" else bf16 if key == "bf16_graph"
                   else c["cells"][key]["test"]["nll"]["mean"])
            points.append({"method": key, "group": _group(key), "test_nll": nll, "test_delta_nll": nll - bf16,
                           "latency_ms": table[key]["ms"], "latency_iqr_ms": table[key]["iqr_ms"]})
        points.sort(key=lambda p: (p["latency_ms"], p["test_nll"]))
        by_name = {p["method"]: p for p in points}
        unified = c602._frontier(points)
        old_set = [p for p in points if p["group"] in ("bf16", "w4a4_uniform", "bf16_w4a4")]
        old = c602._frontier(old_set)
        fp8 = [p for p in points if p["group"] == "fp8_w4a4"]
        comp = by_name["bf16_compiled"]
        for p in points:
            p["on_frontier"] = p["method"] in unified
            p["on_c6_03_frontier"] = p["method"] in old
            p["dominated_by_bf16_compiled"] = p is not comp and c603._dominates(comp, p)
        dominated = {m: [f["method"] for f in fp8 if c603._dominates(f, by_name[m])]
                     for m in old if by_name[m]["group"] == "bf16_w4a4"}
        same = {}
        for m in SELECTIVE_METHODS:
            for s in selective_names(protocol):
                a, b = by_name[cell_key(m, s, BF16_TIER)], by_name[cell_key(m, s, primary)]
                relation = ("fp8_dominates" if c603._dominates(b, a) else "bf16_dominates" if c603._dominates(a, b)
                            else "tradeoff_fp8_faster" if b["latency_ms"] < a["latency_ms"] else "tradeoff_bf16_faster")
                same[c603.cell_key(m, s)] = {"relation": relation, "fp8_saved_ms": a["latency_ms"] - b["latency_ms"],
                                             "fp8_nll_cost": b["test_nll"] - a["test_nll"],
                                             "latency_gap_below_iqr": abs(a["latency_ms"] - b["latency_ms"])
                                             < max(a["latency_iqr_ms"], b["latency_iqr_ms"])}
        relations = defaultdict(int)
        for v in same.values():
            relations[v["relation"]] += 1
        out[preset] = {
            "points": points, "frontier": unified, "frontier_c6_03_set": old,
            "fp8_hybrid_on_frontier": [m for m in unified if by_name[m]["group"] == "fp8_w4a4"],
            "bf16_hybrid_on_frontier": [m for m in unified if by_name[m]["group"] == "bf16_w4a4"],
            "all_fp8_on_frontier": [m for m in unified if by_name[m]["group"] == "all_fp8"],
            "c6_03_hybrid_frontier_points_dominated_by_fp8": dominated,
            "fp8_dominates_c6_03_hybrid_frontier": bool(dominated) and all(dominated.values()),
            "same_schedule": same, "same_schedule_relations": dict(sorted(relations.items())),
            "bf16_compiled_on_frontier": "bf16_compiled" in unified,
            "dominated_by_bf16_compiled": [p["method"] for p in points if p["dominated_by_bf16_compiled"]],
            "faster_than_bf16_compiled": [p["method"] for p in points if p["latency_ms"] < comp["latency_ms"]],
            "frontier_unresolved_pairs": frontier_unresolved_pairs(unified, by_name,
                                                                   _preset_units(payload["units"], preset)),
        }
    return out


def timing_anomalies(payload: dict) -> dict:
    return c603.timing_anomalies(payload)


def summarize(payload: dict) -> dict:
    a, protocol = payload["analysis"], payload["protocol"]
    primary = a["primary_fp8_mode"]
    part_b = {}
    for preset in protocol["presets"]:
        ret = a["retention"][preset]
        c = a["cells"][preset]
        part_b[preset] = {
            "bf16_test_nll": c["bf16"]["test"]["mean"], "bf16_compiled_test_nll": c["bf16_compiled"]["test"]["mean"],
            "test_retention_pooled_ranked": ret["test"][primary]["pooled"]["ranked"]["retention"],
            "test_retention_pooled_all_selective": ret["test"][primary]["pooled"]["all_selective"]["retention"],
            "test_retention_by_method": ret["test"][primary]["pooled"]["by_method"],
            "test_ranked_cells_meeting_target": [ret["test"][primary]["ranked_cells_meeting_target"],
                                                 ret["test"][primary]["ranked_cells"]],
            "val_retention_pooled_ranked": {m: ret["val"][m]["pooled"]["ranked"]["retention"] for m in MODES},
            "test_retained_fraction": {k: v["retained_fraction"] for k, v in ret["test"][primary]["cells"].items()},
            "test_delta_nll": {k: v["test"]["delta_nll"]["mean"] for k, v in c["cells"].items() if "test" in v},
            "all_fp8_test_delta_nll": {m: a["all_fp8"][preset][m]["test"]["delta_nll"]["mean"] for m in MODES},
            "contrasts_test": [{"x": e["x"], "y": e["y"], "mean": e["test"]["mean"], "p_holm": e["test"]["p_holm"],
                                "p_sign_flip": e["test"]["p_sign_flip"], "verdict": e["test"]["verdict"]}
                               for e in a["contrasts"][preset]["test"][primary]]}
    part_c = {name: {"weights": row["weights"]["kind"], "bf16_graph_ms": row["summary"]["bf16_graph_ms"],
                     "bf16_compiled_ms": row["summary"]["bf16_compiled_ms"],
                     "all_fp8_ms": {m: row["summary"]["methods"][cell_key(ALL_FP8, None, m)]["ms"] for m in MODES},
                     "same_schedule": row["summary"]["same_schedule"],
                     "fp8_faster_same_schedule": [row["summary"]["fp8_faster_same_schedule"],
                                                  row["summary"]["same_schedule_cells"]],
                     "aa_control_rel_diff": row["summary"]["aa_control"]["rel_diff"],
                     "exact_reference_fidelity": row["summary"]["exact_reference_fidelity"]}
              for name, row in payload["part_c"]["models"].items()}
    conclusions = {p: {k: v[k] for k in ("frontier", "frontier_c6_03_set", "fp8_hybrid_on_frontier",
                                         "bf16_hybrid_on_frontier", "all_fp8_on_frontier",
                                         "c6_03_hybrid_frontier_points_dominated_by_fp8",
                                         "fp8_dominates_c6_03_hybrid_frontier", "same_schedule_relations",
                                         "bf16_compiled_on_frontier", "frontier_unresolved_pairs")}
                   for p, v in payload["pareto"].items()}
    return {"part_a": payload["part_a"]["summary"], "fp8_mode_selection": payload["fp8_mode_selection"],
            "part_b": part_b, "hardware": a["hardware"],
            "hardware_vs_emulation_max_abs_nll": a["hardware_vs_emulation"]["max_abs_nll_difference"],
            "c6_03_reproduction": {k: v for k, v in a["c6_03_reproduction"].items() if k != "rows"},
            "part_c": part_c, "pareto_conclusions": conclusions, "timing_anomalies": timing_anomalies(payload),
            "scoring_ledger": payload["scoring_ledger"]}


def _fmt(x, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def caveats(payload: dict) -> list[str]:
    protocol, a, s = payload["protocol"], payload["analysis"], payload["summary"]
    primary, sel_ = a["primary_fp8_mode"], payload["fp8_mode_selection"]
    rep = s["c6_03_reproduction"]
    out = [
        f"Statistics use {N_SEEDS} seeds per model (df = {a['df']}): the paired t-test p-values rest on a normality "
        f"assumption that three differences cannot check, and the exact two-sided sign-flip p-value cannot fall below "
        f"{a['sign_flip_min_p']} (no sign-flip result survives a Holm adjustment). 'significant' is the Holm-adjusted "
        "t-test at 0.05 inside one model, split and FP8 mode.",
        "The schedules are the frozen C6-03 val.bin schedules (" + payload["schedules_sha256"][:16] + "); they were "
        "ranked for BF16 retention of had_b16_gptq, not for FP8. The structural names all_down_bf16 and "
        "first_last_blocks_bf16 name the retained set (the layers that leave W4A4), whatever their tier.",
        "Retained FP8 layers use round-to-nearest FP8 weights of the trained BF16 weights (no GPTQ); the W4A4 layers "
        "keep the C6-03 GPTQ weights (fitted for the all-W4A4 model). Static FP8 input scales are the amax of each "
        "layer input over the train.bin calibration windows in the BF16 model, divided by 448 (no clipping search); "
        "larger inputs saturate.",
        f"Primary FP8 mode: {primary} ({sel_['rule_applied']}; qualifying modes {sel_['qualifying_modes'] or 'none'}; "
        "pooled val.bin retention " + "; ".join(f"{m} " + ", ".join(f"{p} {_fmt(v, 4)}" for p, v in r.items())
                                                 for m, r in sel_["pooled_val_retention"].items())
        + "). Only the primary mode is scored on test.bin for the FP8+W4A4 cells; all_fp8 is scored on test.bin in "
        "all three modes as secondary rows.",
        "A retained fraction is mean FP8 reduction / mean BF16 reduction at the same checkpoints; it is unstable where "
        "the BF16 reduction is small (bf16_reduction_resolved is false when the BF16 mean is at most two standard "
        "errors), notably for the bottom_k_val negative control.",
        f"Reproduction of C6-03: {rep['exact_rows_equal']} of {rep['exact_rows']} BF16 and BF16-tier NLL rows equal the "
        f"pinned C6-03 values exactly (maximum difference {_fmt(rep['max_abs_nll_difference_exact_rows'], 12)} nats); "
        f"compiled BF16 differs by at most {_fmt(rep['max_abs_nll_difference_compiled'], 12)} nats; GPTQ digests equal "
        f"for {rep['effective_weights_matching_c6_03'][0]} of {rep['effective_weights_matching_c6_03'][1]} family "
        "builds.",
        "Hardware evidence per scored cell: module census and CUPTI kernel launches of one probe forward (train.bin "
        f"windows). Over {a['hardware']['rows']} cells: {a['hardware']['fp8_gemm_kernels']} FP8 GEMM launches for "
        f"{a['hardware']['fp8_modules']} FP8 modules, {a['hardware']['fp4_gemm_kernels']} FP4 GEMM launches for "
        f"{a['hardware']['nvfp4_modules']} NVFP4 modules, {a['hardware']['bf16_block_linears']} BF16 block linears, "
        f"{a['hardware']['unintended_fallbacks']} unintended fallbacks (emulated, unknown or invalid modules and "
        f"cuBLASLt workspace fallbacks), {a['hardware']['memcpy_kernels']} device copies of the row-wise GEMM.",
        f"Hardware against FP32 emulation (all_fp8 and {protocol['emulated_hybrid'][0]}@{protocol['emulated_hybrid'][1]} "
        "per FP8 mode on val.bin, primary mode on test.bin; the emulated hybrid also emulates its W4A4 layers): maximum "
        f"absolute NLL difference {_fmt(s['hardware_vs_emulation_max_abs_nll'], 9)} nats (tolerance "
        f"{protocol['emulation_parity_nats']}).",
        "Part C latencies come from one session per model on a GPU that also drives the desktop, for the seed-"
        f"{protocol['part_c']['trained_seed']} checkpoints and for random weights ("
        + ", ".join(protocol["part_c"]["proxy_ranking"]) + ", latency only: its schedules map the "
        + ", ".join(protocol["part_c"]["proxy_ranking"].values()) + " ranking to the same relative depth). The NLL "
        "axis of the Pareto is the three-seed test mean. Gaps smaller than the round-mean IQR do not order two cells; "
        "bf16_graph_repeat is an A/A control of the session (relative difference "
        + ", ".join(f"{n} {_fmt(v['aa_control_rel_diff'], 4)}" for n, v in s["part_c"].items()) + "). "
        + c603._timing_caveat(payload),
        *_pareto_caveats(payload),
        _test_access_caveat(payload),
        *_history_caveats(payload),
    ]
    return out


def _test_access_caveat(payload: dict) -> str:
    """How test.bin was read: the startup hashing (not a scoring read), the logged scoring unlock, and what earlier
    openings had already shown."""
    ledger, access = payload["scoring_ledger"], payload["data"]["test_access"]
    prior = len(access["prior_openings"])
    if payload["data"]["synthetic"]:
        return (
            "test.bin (synthetic shakedown): the run generated its train, val and test shards in the work directory "
            f"(rq.write_synthetic_shards, seed {payload['data']['source']['seed']}) and read them with "
            "Shards(verify=False): no pinned FineWeb-Edu file was hashed or read. The ledger locked test.bin from "
            "model scoring and from the mode selection until the primary FP8 mode was frozen after "
            f"{ledger['frozen_after_val_scorings']} val.bin scorings ({ledger['split_reads_at_freeze']['test']} test "
            f"reads before the freeze). This run's scoring unlock is logged in {access['log']} after {prior} earlier "
            "unlock(s) in the same work directory. No C6-03 run and no canonical C6-04 run scored these shards; this "
            "file is not a canonical result.")
    return (
        "test.bin: Shards(verify=True) hashed and validated every shard file on disk, test.bin included, at startup, "
        "and the driver mapped train, val and test before it built the SplitLedger; that hashing read no score. The "
        "ledger locked test.bin from model scoring and from the mode selection until the primary FP8 mode was frozen "
        f"after {ledger['frozen_after_val_scorings']} val.bin scorings ({ledger['split_reads_at_freeze']['test']} "
        f"test reads before the freeze). This run's scoring unlock is logged in {access['log']} after {prior} earlier "
        "C6-04 scoring unlock(s)"
        + (" (the superseded and aborted runs of the study history): FP8-tier test.bin scores of these checkpoints "
           "were therefore known before this run, and no rule, schedule or mode was changed from them" if prior else "")
        + f". The same test.bin was scored by {len(access['c6_03_openings'])} C6-03 runs before: the BF16-tier test "
        "NLLs were known (and are reproduced here).")


def _history_caveats(payload: dict) -> list[str]:
    """The superseded canonical results and the aborted canonical attempts, and whether this run froze the same
    primary mode from val.bin."""
    if not payload["canonical"]:
        return []
    primary, out = payload["fp8_mode_selection"]["primary"], []
    for r in payload["meta"]["superseded_receipts"]:
        then = r["test_opening"]["primary_fp8_mode"]
        out.append(
            f"Study history: the {r['schema_version']} canonical result (producer {r['producer_sha'][:7]}, result "
            f"commit {r['result_commit'][:7]}, SHA-256 {r['result_sha256'][:12]}) scored the same test.bin at "
            f"{r['test_opening']['timestamp']} and is superseded after the audit at commit {r['audit_commit'][:7]} "
            f"({r['audit_report']}). This run froze its primary FP8 mode again from val.bin with the same pre-declared "
            f"rule: {primary} ({'the same as' if primary == then else 'not'} the superseded {then}). The test.bin "
            "scores of the superseded run were known before this run; no rule, schedule or mode was changed from them.")
    for r in payload["meta"]["aborted_openings"]:
        o = r["test_opening"]
        then = o["primary_fp8_mode"]
        out.append(
            f"Study history: the {r['schema_version']} canonical attempt of producer {r['producer_sha'][:7]} froze "
            f"{then} on val.bin, unlocked test.bin scoring at {o['timestamp']} (line {r['access_log_prefix_lines']} of "
            f"the test-access log) and exposed {ABORTED_EXPOSURE[r['producer_sha']]}, printed in {r['transcript']} "
            f"(SHA-256 {r['transcript_sha256'][:12]}); it was stopped ({r['status']}) and published no canonical "
            f"result. This run froze its primary FP8 mode again from val.bin with the same pre-declared rule: {primary} "
            f"({'the same as' if primary == then else 'not'} the aborted {then}). No rule, schedule or mode was changed "
            "from those test.bin summaries.")
    return out


def _pareto_caveats(payload: dict) -> list[str]:
    out = []
    for preset, p in payload["summary"]["pareto_conclusions"].items():
        out.append(
            f"Pareto {preset}: frontier {p['frontier']}; C6-03 set alone {p['frontier_c6_03_set']}. FP8+W4A4 on the "
            f"frontier: {p['fp8_hybrid_on_frontier'] or 'none'}; BF16+W4A4 still on it: "
            f"{p['bf16_hybrid_on_frontier'] or 'none'}; every BF16+W4A4 point of the C6-03-set frontier dominated by an "
            f"FP8+W4A4 point: {p['fp8_dominates_c6_03_hybrid_frontier']}; same-schedule relations "
            f"{p['same_schedule_relations']}; bf16_compiled on the frontier: {p['bf16_compiled_on_frontier']}. "
            "Unresolved adjacent frontier pairs: " + ("; ".join(
                f"{x['faster']} / {x['slower']} (gap {x['latency_gap_ms']:.6f} ms, IQR {x['max_iqr_ms']:.6f} ms, NLL "
                f"gain {x['test_nll_gain']:.8f} +/- {x['test_nll_gain_se']:.8f})" for x in p["frontier_unresolved_pairs"])
                or "none") + ".")
    return out


# ======================================================================================
# Provenance and guarded output
# ======================================================================================
def reserved(path: Path) -> bool:
    path = Path(path)
    return any(fnmatch.fnmatchcase(name, RESERVED_PATTERN) for name in (path.name, path.resolve().name))


def _module_path(name: str) -> Path:
    return ROOT.joinpath(*name.split(".")).with_suffix(".py")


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


@functools.cache
def code_modules() -> tuple[str, ...]:
    return _closure(lambda name: _module_path(name).read_text() if _module_path(name).is_file() else None)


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


def _strip_docstrings(node: ast.AST) -> ast.AST:
    for child in ast.iter_child_nodes(node):
        _strip_docstrings(child)
    body = getattr(node, "body", None)
    if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and isinstance(body, list) and body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
        node.body = body[1:]
    return node


def _same_preserved_v3_ast(module_name: str, committed_text: str, current_text: str) -> bool:
    """True iff ``current_text`` keeps every definition of ``committed_text`` AST-identical after docstring
    stripping except the bounded post-audit closure hooks (``FP8Linear._load_from_state_dict``, ``_stage_given``,
    and ``_requested_assign`` in ``fp8_blackwell``; ``_matches_current_summary_code`` and this preserved-v3
    allowlist in ``DRIVER_MODULE``)."""
    com = _strip_docstrings(ast.parse(committed_text))
    cur = _strip_docstrings(ast.parse(current_text))
    if module_name == "research.quant_ptq.fp8_blackwell":
        allowed_new_names = {"_requested_assign"}
        cur_filtered = [s for s in cur.body if not (isinstance(s, ast.FunctionDef) and s.name in allowed_new_names)]
        if len(cur_filtered) != len(com.body):
            return False
        for cs, ms in zip(com.body, cur_filtered):
            if ast.dump(cs) == ast.dump(ms):
                continue
            if not (isinstance(cs, ast.ClassDef) and isinstance(ms, ast.ClassDef)
                    and cs.name == "FP8Linear" and ms.name == "FP8Linear"
                    and [ast.dump(b) for b in cs.bases] == [ast.dump(b) for b in ms.bases]
                    and [ast.dump(k) for k in cs.keywords] == [ast.dump(k) for k in ms.keywords]
                    and [ast.dump(d) for d in cs.decorator_list] == [ast.dump(d) for d in ms.decorator_list]
                    and len(cs.body) == len(ms.body)):
                return False
            for cb, mb in zip(cs.body, ms.body):
                if ast.dump(cb) == ast.dump(mb):
                    continue
                if not (isinstance(cb, ast.FunctionDef) and isinstance(mb, ast.FunctionDef)
                        and cb.name == mb.name and cb.name in {"_load_from_state_dict", "_stage_given"}):
                    return False
        return len(cur.body) - len(cur_filtered) == 1
    if module_name == DRIVER_MODULE:
        allowed_new_defs = {"_strip_docstrings", "_same_preserved_v3_ast"}
        allowed_new_assigns = {"PRESERVED_V3_PRODUCER_SHA", "PRESERVED_V3_APPROVED_BLOBS"}
        allowed_import = ast.dump(ast.Import(names=[ast.alias(name="ast", asname=None)]))
        cur_filtered = []
        extra = 0
        for s in cur.body:
            if isinstance(s, ast.Import) and ast.dump(s) == allowed_import:
                extra += 1
            elif isinstance(s, ast.FunctionDef) and s.name in allowed_new_defs:
                extra += 1
            elif (isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                  and s.targets[0].id in allowed_new_assigns):
                extra += 1
            else:
                cur_filtered.append(s)
        if extra != 5 or len(cur_filtered) != len(com.body):
            return False
        for cs, ms in zip(com.body, cur_filtered):
            if ast.dump(cs) == ast.dump(ms):
                continue
            if not (isinstance(cs, ast.FunctionDef) and isinstance(ms, ast.FunctionDef)
                    and cs.name == "_matches_current_summary_code" and ms.name == "_matches_current_summary_code"):
                return False
        return True
    return False


def _matches_current_summary_code(git_sha: str) -> bool:
    for m in SUMMARY_MODULES:
        committed, current = c503._git_blob(git_sha, c503._module_repo_path(m)), _module_path(m).read_bytes()
        if committed == current:
            continue
        if (git_sha == PRESERVED_V3_PRODUCER_SHA and m in PRESERVED_V3_APPROVED_BLOBS
                and hashlib.sha256(committed).hexdigest() == PRESERVED_V3_APPROVED_BLOBS[m]
                and _same_preserved_v3_ast(m, committed.decode(), current.decode())):
            continue
        return False
    return True


def pinned_inputs() -> dict:
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in PINNED_INPUTS}


RUN_ENV_KEYS = (*c503.ENV_KEYS, "l2_cache_bytes")  # the L2 size sets the flush of every timed and profiled sample


def run_config_hash(shakedown: bool, protocol: dict, code: str, git_sha, env: dict, data_sha256: dict) -> str:
    return c503._digest({"schema": SCHEMA_VERSION, "shakedown": shakedown, "protocol": protocol, "code_sha256": code,
                         "git_sha": git_sha, "env": {k: env.get(k) for k in RUN_ENV_KEYS}, "data": data_sha256})


def _guarded_relative(path: Path, *, canonical_dest: bool = False) -> Path:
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
    path = Path(path)
    relative = _guarded_relative(path, canonical_dest=True)
    pre = c503._open_verified_parent_fd(path, relative, create=False)
    if pre is not None:
        os.close(pre[0])
    return relative


def write_json_atomic(path: Path, payload: dict, *, canonical_dest: bool = False) -> dict:
    """Lossless atomic write through one verified ``dir_fd`` and an ``O_EXCL`` temp file; the canonical file is
    published with ``os.link`` (no replace)."""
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
        if canonical_dest:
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


OPENING_KEYS = ("git_sha", "run_config_hash", "timestamp", "schedules_sha256", "primary_fp8_mode")


def require_canonical_host(device, git: dict, output: Path) -> None:
    c603.require_canonical_host(device, git, output)


def _prior_runs() -> list[dict]:
    """Every superseded and aborted run, in the chronological order of its test.bin opening (the log order)."""
    return sorted((*SUPERSEDED_RECEIPTS, *ABORTED_OPENINGS),
                  key=lambda r: c502._timestamp(r["test_opening"]["timestamp"], "receipt test_opening.timestamp"))


def required_prior_openings() -> list[dict]:
    """The test.bin openings that a canonical v3 run finds before its own, in chronological log order: every
    superseded run and every aborted attempt (70f438b, 55b784a, f36cb60)."""
    return [copy.deepcopy(r["test_opening"]) for r in _prior_runs()]


def opening_prefix_bytes() -> bytes:
    """The raw test-access log before a canonical run: one ``json.dumps`` line per prior opening."""
    return "".join(json.dumps(e) + "\n" for e in required_prior_openings()).encode()


def _prefix_pins_hold(lines: list[bytes]) -> bool:
    """The raw log ``lines`` start with every pinned prefix: the full ``OPENING_PREFIX_LINES`` /
    ``OPENING_PREFIX_SHA256`` one and that of each aborted attempt (``access_log_prefix_lines`` / ``_sha256``)."""
    pins = [(OPENING_PREFIX_LINES, OPENING_PREFIX_SHA256),
            *((r["access_log_prefix_lines"], r["access_log_prefix_sha256"]) for r in ABORTED_OPENINGS)]
    return all(len(lines) >= k and hashlib.sha256(b"".join(lines[:k])).hexdigest() == sha for k, sha in pins)


def _require_opening_prefix(raw: bytes, log_path: Path) -> None:
    """``raw`` is exactly the pinned log prefix (``OPENING_PREFIX_LINES`` lines, ``OPENING_PREFIX_SHA256``, and every
    ``ABORTED_OPENINGS`` prefix pin), so no line is missing, altered, swapped, repeated or already appended. Raises
    ``RuntimeError``."""
    lines = raw.splitlines(keepends=True)
    if not (raw == opening_prefix_bytes() and _prefix_pins_hold(lines) and len(lines) == OPENING_PREFIX_LINES):
        names = [r["producer_sha"][:7] for r in _prior_runs()]
        raise RuntimeError(
            f"{log_path} must hold exactly the test.bin openings of the superseded and aborted runs {names}, in "
            f"chronological order ({OPENING_PREFIX_LINES} lines, SHA-256 {OPENING_PREFIX_SHA256[:12]}) and no later "
            "line before a canonical run")


def require_superseded_openings(log_path: Path) -> None:
    """A canonical run counts the superseded and the aborted runs as earlier test.bin openings: the log must be
    exactly their lines, in order (the preflight; ``record_test_access`` repeats it under the file lock)."""
    log_path = Path(log_path)
    _require_opening_prefix(log_path.read_bytes() if log_path.is_file() else b"", log_path)


def verify_superseded_receipts() -> dict:
    """Each superseded result blob at its result commit, when git has that commit: its SHA-256, and its own
    ``meta.git_sha`` and ``data.test_access.this_opening`` against the receipt.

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
        result = json.loads(blob.stdout)
        _require(_strict_equal(result["schema_version"], r["schema_version"])
                 and _strict_equal(result["meta"]["git_sha"], r["producer_sha"])
                 and _strict_equal(result["data"]["test_access"]["this_opening"], r["test_opening"]),
                 f"{key}: the superseded result does not name the receipt's producer and test.bin opening")
        out[key] = "verified"
    return out


def verify_aborted_transcripts(transcript_paths: dict | None = None, default_dir: Path | None = None) -> dict:
    """SHA-256 of the transcript of each aborted attempt (``ABORTED_OPENINGS``). ``transcript_paths`` maps a
    producer SHA (full or 7-hex) to a file; otherwise the file is ``default_dir`` / its name, or its repo path.

    Returns ``{"<producer>": "verified" | "absent"}``; raises ``ValueError`` on a mismatch.
    """
    out = {}
    for r in ABORTED_OPENINGS:
        sha = r["producer_sha"]
        given = (transcript_paths or {}).get(sha, (transcript_paths or {}).get(sha[:7]))
        path = Path(given) if given is not None else (
            Path(default_dir) / Path(r["transcript"]).name if default_dir is not None else ROOT / r["transcript"])
        if not path.is_file():
            out[sha[:7]] = "absent"
            continue
        _require(c503.file_sha256(path) == r["transcript_sha256"],
                 f"{path}: SHA-256 differs from the transcript receipt of the aborted run {sha[:7]}")
        out[sha[:7]] = "verified"
    return out


def record_test_access(git: dict, cfg_hash: str, frozen_sha: str, primary: str, log_path: Path, label: str, *,
                       canonical: bool = False) -> dict:
    """Append this run (its schedules and the frozen primary mode) to the test-access log when the ledger unlocks
    test.bin for scoring (after the val.bin-only freeze; the shard files were hashed at startup). The read and the
    append hold an exclusive ``flock``; a canonical run first checks again that the log is exactly the pinned
    prefix (``require_superseded_openings``), so its line is the next one and the prefix bytes stay as they are."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            raw = handle.read()
            if canonical:
                _require_opening_prefix(raw, log_path)
            if raw and not raw.endswith(b"\n"):
                raise RuntimeError(f"{log_path}: the last line is incomplete; refusing to append")
            prior = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
            entry = {"git_sha": git["git_sha"], "run_config_hash": cfg_hash,
                     "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "schedules_sha256": frozen_sha,
                     "primary_fp8_mode": primary}
            handle.write((json.dumps(entry) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return {"log": label, "prior_openings": prior, "this_opening": entry, "c6_03_openings": None}


def _checkpoint_name_ok(name, where: str = "") -> str:
    prefix = f"{where}: " if where else ""
    _require(isinstance(name, str) and name not in ("", ".", "..") and Path(name).name == name
             and "/" not in name and "\\" not in name and not Path(name).is_absolute(),
             f"{prefix}checkpoint_file {name!r} must be a plain file name inside its checkpoint directory")
    return name


def _checkpoint_path(directory, name) -> Path:
    """``directory`` / ``name`` for a plain relative file name that stays inside ``directory`` (``ValueError``)."""
    _checkpoint_name_ok(name)
    path = Path(directory) / name
    _require(path.resolve().parent == Path(directory).resolve(),
             f"{path}: the checkpoint resolves outside its checkpoint directory")
    return path


def _validate_unit_identities(payload: dict, canonical: bool) -> list[dict]:
    """Check unit coverage, exact (str, int) preset/seed types, checkpoint file naming / identity against C6-03
    (canonical) or the deterministic shakedown naming rule, and distinct file names and digests across all units
    of the protocol."""
    protocol = CANONICAL if canonical else SHAKEDOWN
    units = payload.get("units")
    want_pairs = [(p, s) for p in protocol["presets"] for s in protocol["seeds"]]
    _require(isinstance(units, list) and all(isinstance(u, dict) for u in units)
             and all(type(u.get("preset")) is str and type(u.get("seed")) is int for u in units)
             and [(u["preset"], u["seed"]) for u in units] == want_pairs,
             "units differ from the protocol")
    for u in units:
        preset, seed = u["preset"], u["seed"]
        where = f"unit {preset}/{seed}"
        training = u.get("training")
        _require(isinstance(training, dict), f"{where}: missing training record")
        if "checkpoint_file" in training:
            _checkpoint_name_ok(training["checkpoint_file"], where)
        if canonical:
            ref = c6_03_unit(preset, seed)
            _require(_strict_equal(training, ref["training"]),
                     f"{where}: the training record differs from the pinned C6-03 result")
        else:
            _validate_shakedown_training(training, where, shakedown_checkpoint_name(protocol, preset, seed))
    identities = [tuple(u["training"][k] for k in ("checkpoint_file", "checkpoint_sha256", "checkpoint_file_sha256"))
                  for u in units]
    _require(all(len({x[i] for x in identities}) == len(units) for i in range(3)),
             "units share a checkpoint file name or digest: every (preset, seed) is its own checkpoint")
    return units


def _external_evidence_claims(payload: dict, canonical: bool, units: list[dict]) -> dict:
    """The exact external claims of ``payload`` verified by ``verify_external_evidence``: mode,
    ``data.test_access`` (every key, requiring ``prior_openings`` list and ``this_opening`` dict), every
    protocol unit's ``(preset, seed, training)`` record, and (canonical) the pinned superseded/aborted receipts."""
    data = payload.get("data")
    access = data.get("test_access") if isinstance(data, dict) else None
    _require(isinstance(access, dict) and isinstance(access.get("prior_openings"), list)
             and isinstance(access.get("this_opening"), dict),
             "payload.data.test_access must hold prior_openings (list) and this_opening (dict)")
    claims = {
        "canonical": canonical,
        "test_access": access,
        "units": [[u["preset"], u["seed"], u["training"]] for u in units],
    }
    if canonical:
        claims["superseded_receipts"] = list(SUPERSEDED_RECEIPTS)
        claims["aborted_openings"] = list(ABORTED_OPENINGS)
    return claims


def _hash_external_claims(claims: dict) -> str:
    try:
        encoded = json.dumps(claims, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"external evidence claims are not finite JSON: {exc}") from None
    return hashlib.sha256(encoded).hexdigest()


def external_evidence_digest(payload: dict) -> str:
    """SHA-256 of the external claims of ``payload`` (``canonical``, ``data.test_access``, every unit's typed
    identity and training record, and canonical receipts). Binds a ``verify_external_evidence`` report to the
    exact payload claims it checked so a stale report cannot accept altered digests or openings."""
    canonical = _result_flags(payload)
    units = _validate_unit_identities(payload, canonical)
    return _hash_external_claims(_external_evidence_claims(payload, canonical, units))


def verify_external_evidence(payload: dict, *, log_path: Path | None = None, checkpoint_dirs: dict | None = None,
                             transcript_paths: dict | None = None, transcript_path: Path | None = None) -> dict:
    """Verify the retained files outside git after pre-hash validation of typed unit identities, checkpoint directory
    containment, and distinct resolved checkpoint paths/inodes across all protocol units: the test-access log (its
    lines up to and including this run's opening equal ``data.test_access``; only that prefix is parsed, so a later
    line cannot change an earlier verdict) and the checkpoints (SHA-256 of each training record). A canonical result
    also verifies the superseded result blobs in git (``verify_superseded_receipts``), the raw log prefix of every
    aborted attempt and its transcript (``ABORTED_OPENINGS``; ``transcript_paths`` / ``transcript_path`` override the
    location, which is otherwise next to a given ``log_path`` or the repo path). Raises ``ValueError`` on a mismatch.

    Returns ``{"test_access_log": ..., "claims_sha256": ..., "checkpoints": {"preset/seed": ...}}`` with
    ``"verified"`` or ``"absent"`` item values (plus ``"superseded_receipts"`` and ``"aborted_transcripts"`` for
    a canonical result), where ``"claims_sha256"`` binds the report to ``external_evidence_digest(payload)``.
    """
    canonical = _result_flags(payload)
    protocol = CANONICAL if canonical else SHAKEDOWN
    units = _validate_unit_identities(payload, canonical)
    claims_sha256 = _hash_external_claims(_external_evidence_claims(payload, canonical, units))
    resolved_units, seen_paths, seen_inodes = [], set(), set()
    for u in units:
        default = protocol["presets"][u["preset"]]["checkpoint_dir"]
        directory = (checkpoint_dirs or {}).get(u["preset"], ROOT / default if default else None)
        key = f"{u['preset']}/{u['seed']}"
        path = None if directory is None else _checkpoint_path(directory, u["training"]["checkpoint_file"])
        if path is not None:
            resolved = path.resolve()
            _require(resolved not in seen_paths,
                     f"{path}: checkpoint paths must be distinct across units (reuses {resolved})")
            seen_paths.add(resolved)
            if path.is_file():
                st = path.stat()
                inode = (st.st_dev, st.st_ino)
                _require(inode not in seen_inodes,
                         f"{path}: checkpoint files must be distinct across units (shares inode with another unit)")
                seen_inodes.add(inode)
        resolved_units.append((key, u, path))
    custom_log = log_path is not None
    log_path = ROOT / TEST_ACCESS_LOG_REPO_PATH if log_path is None else Path(log_path)
    out = {"test_access_log": "absent", "claims_sha256": claims_sha256, "checkpoints": {}}
    if canonical:
        if transcript_path is not None:
            transcript_paths = {**(transcript_paths or {}), ABORTED_OPENINGS[-1]["producer_sha"]: transcript_path}
        out["superseded_receipts"] = verify_superseded_receipts()
        out["aborted_transcripts"] = verify_aborted_transcripts(transcript_paths,
                                                                log_path.parent if custom_log else None)
    if log_path.is_file():
        data = payload.get("data")
        access = data.get("test_access") if isinstance(data, dict) else None
        _require(isinstance(access, dict) and isinstance(access.get("prior_openings"), list)
                 and "this_opening" in access,
                 f"{log_path}: the test-access log cannot be checked against a malformed data.test_access")
        n = len(access["prior_openings"])
        raw = log_path.read_bytes().splitlines(keepends=True)
        _require(len(raw) > n, f"{log_path}: the test-access log differs from data.test_access (too few lines)")
        try:
            lines = [json.loads(line) for line in raw[:n + 1]]
        except ValueError:
            raise ValueError(f"{log_path}: the test-access log differs from data.test_access (a line is not "
                             "JSON)") from None
        _require(_strict_equal(lines[:n], access["prior_openings"])
                 and _strict_equal(lines[n], access["this_opening"]),
                 f"{log_path}: the test-access log differs from data.test_access")
        if canonical:
            for r in ABORTED_OPENINGS:
                k = r["access_log_prefix_lines"]
                _require(n >= k and hashlib.sha256(b"".join(raw[:k])).hexdigest() == r["access_log_prefix_sha256"],
                         f"{log_path}: the raw {k}-line test-access log prefix differs from the receipt of the "
                         f"aborted run {r['producer_sha'][:7]}")
            _require(n >= OPENING_PREFIX_LINES and _prefix_pins_hold(raw),
                     f"{log_path}: the raw {OPENING_PREFIX_LINES}-line test-access log prefix differs from the pinned "
                     f"prior openings (SHA-256 {OPENING_PREFIX_SHA256[:12]})")
        out["test_access_log"] = "verified"
    for key, u, path in resolved_units:
        if path is None or not path.is_file():
            out["checkpoints"][key] = "absent"
            continue
        _require(c503.file_sha256(path) == u["training"]["checkpoint_file_sha256"],
                 f"{path}: SHA-256 differs from the training record")
        out["checkpoints"][key] = "verified"
    return out


def _result_flags(payload) -> bool:
    """``payload["canonical"]``, after checking that ``canonical`` and ``shakedown`` are the Booleans ``True`` /
    ``False`` and opposite (an integer ``1`` is not a canonical flag). Raises ``ValueError``."""
    _require(isinstance(payload, dict) and type(payload.get("canonical")) is bool
             and type(payload.get("shakedown")) is bool and payload["shakedown"] is not payload["canonical"],
             "canonical flags: canonical and shakedown must be opposite Booleans")
    return payload["canonical"]


def expected_evidence_keys(payload: dict) -> dict:
    """The item IDs of a complete ``verify_external_evidence`` report: one checkpoint per protocol unit and
    (canonical) one entry per superseded receipt and per aborted transcript."""
    canonical = _result_flags(payload)
    protocol = CANONICAL if canonical else SHAKEDOWN
    keys = {"test_access_log": None, "claims_sha256": None,
            "checkpoints": [f"{p}/{s}" for p in protocol["presets"] for s in protocol["seeds"]]}
    if canonical:
        keys["superseded_receipts"] = [f"{r['result_commit'][:7]}:{RESULT_REPO_PATH}" for r in SUPERSEDED_RECEIPTS]
        keys["aborted_transcripts"] = [r["producer_sha"][:7] for r in ABORTED_OPENINGS]
    return keys


def external_evidence_complete(report: dict, payload: dict) -> bool:
    """Every item of a ``verify_external_evidence`` report is verified (none absent), the report holds exactly
    the expected items (``expected_evidence_keys``), and ``report["claims_sha256"]`` matches
    ``external_evidence_digest(payload)`` so a stale report cannot validate altered digests, openings or units."""
    want = expected_evidence_keys(payload)
    try:
        claims_sha256 = external_evidence_digest(payload)
    except (ValueError, TypeError):
        return False
    if not (isinstance(report, dict) and set(report) == set(want)
            and type(report["test_access_log"]) is str and report["test_access_log"] == "verified"
            and type(report["claims_sha256"]) is str and report["claims_sha256"] == claims_sha256):
        return False
    # Every status must be the string "verified": a malformed (list, dict) status is False, never a TypeError.
    return all(isinstance(report[k], dict) and all(type(x) is str for x in report[k])
               and sorted(report[k]) == sorted(ids) and len(ids) == len(set(ids))
               and all(type(v) is str and v == "verified" for v in report[k].values())
               for k, ids in want.items() if ids is not None)


def work_dir(output: Path) -> Path:
    return Path(output).with_name(Path(output).name + ".work")


def rejected_path(output: Path) -> Path:
    output = Path(output)
    return output.with_name(f"{output.name.replace('cycle6_c6_04', 'rejected_c6_04')}.rejected.json")


# ======================================================================================
# Driver
# ======================================================================================
def _units(protocol: dict, splits, device, output: Path, log) -> list[Unit]:
    units = []
    for preset, spec in protocol["presets"].items():
        config = PRESETS[preset]
        for seed in protocol["seeds"]:
            if protocol["training"] is None:
                ref = c6_03_unit(preset, seed)
                _require(asdict(config) == ref["config"], f"{preset}: the config differs from the C6-03 config")
                training = ref["training"]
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


def run(args) -> dict:
    protocol = copy.deepcopy(SHAKEDOWN if args.synthetic_shakedown else CANONICAL)
    canonical = not args.synthetic_shakedown
    device = torch.device(protocol["device"])
    git = h.git_info()
    if canonical:
        require_canonical_host(device, git, args.output)  # before any GPU work and before any shard is read
        require_superseded_openings(ROOT / TEST_ACCESS_LOG_REPO_PATH)
        history = {"superseded_receipts": verify_superseded_receipts(), "aborted_transcripts": verify_aborted_transcripts()}
        if any(set(v.values()) != {"verified"} for v in history.values()):
            raise RuntimeError(f"The canonical run needs every superseded receipt and aborted transcript: {history}")
    idle = c603.idle_gpu_check(device, protocol["idle_gpu"])
    if canonical and not (idle["idle"] and all(s["utilization_pct"] < protocol["idle_gpu"]["max_utilization_pct"]
                                               for s in idle["samples"])):  # the validator's strict rule
        raise RuntimeError(f"The canonical run needs an idle GPU (every sample below the limit): {idle}")
    _require(pinned_inputs() == PINNED_INPUTS, "a pinned input (kernel module, C6-03 driver or earlier result) changed")
    l2_cache_bytes = torch.cuda.get_device_properties(device).L2_cache_size  # the flush is a multiple of it
    if not (type(l2_cache_bytes) is int and l2_cache_bytes > 0):
        raise RuntimeError(f"The L2 flush needs a positive integer L2 cache size, not {l2_cache_bytes!r}")
    numerics = c503.set_numerics()
    log = (lambda *a, **k: None) if args.silent else (lambda *a, **k: print(*a, **k, flush=True))
    started, timestamp_start = time.perf_counter(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    env, code = q.environment(device), code_sha256()
    env["l2_cache_bytes"] = l2_cache_bytes
    shards, directory, verified = c603._shards(protocol, args.output)
    summary = shards.summary()
    synthetic = summary["source"].get("name") == rq.SYNTHETIC_SOURCE
    found = {k: v["sha256"] for k, v in summary["splits"].items()}
    if canonical and (synthetic or found != q.EXPECTED_SHA256):
        raise RuntimeError("The canonical run reads the pinned FineWeb-Edu shards only")
    if not canonical and (not synthetic or found != SYNTHETIC_SHARD_SHA256):
        raise RuntimeError("The shakedown reads the generated synthetic shards only (SYNTHETIC_SHARD_SHA256)")
    cfg_hash = run_config_hash(not canonical, protocol, code, git["git_sha"], env, found)
    data = {**summary, "directory": directory, "sha256_verified": verified, "synthetic": synthetic,
            "roles": dict(ROLES), "test_access": None}
    meta = {**git, "command": [sys.executable, SCRIPT_REPO_PATH, *args.argv], "argv": list(args.argv),
            "environment": env, "numerics": numerics, "code_sha256": code, "code_modules": list(code_modules()),
            "timestamp_start": timestamp_start, "idle_gpu_check": idle,
            "superseded_receipts": copy.deepcopy(list(SUPERSEDED_RECEIPTS)),
            "aborted_openings": copy.deepcopy(list(ABORTED_OPENINGS)),
            "gpu_telemetry": {"start": h.gpu_telemetry(device)}, "part_seconds": {},
            "gpu_memory": {"free_bytes_start": torch.cuda.mem_get_info(device)[0],
                           "total_bytes": torch.cuda.mem_get_info(device)[1], "peak_bytes": {}}}

    def mark_peak(key: str) -> None:
        peaks = meta["gpu_memory"]["peak_bytes"]
        now = [torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)]
        peaks[key] = [max(a, b) for a, b in zip(peaks.get(key, [0, 0]), now)]
        torch.cuda.reset_peak_memory_stats(device)

    log(f"[c6-04] git {git['git_sha']} dirty={git['git_dirty']} device={env.get('device')} run {cfg_hash} "
        f"canonical={canonical}")
    rq.prime_cupti(device)
    payload = {"schema_version": SCHEMA_VERSION, "task": TASK, "shakedown": not canonical, "canonical": canonical,
               "meta": meta, "run_config_hash": cfg_hash, "protocol": protocol, "pinned_inputs": pinned_inputs(),
               "data": data}
    t0 = time.perf_counter()
    payload["fp8_module_probes"] = fp8_module_probes(device)
    meta["part_seconds"]["fp8_module_probes"] = time.perf_counter() - t0
    mark_peak("fp8_module_probes")
    log(f"FP8 module probes: {payload['fp8_module_probes']['cases']} cases, "
        f"{len(payload['fp8_module_probes']['failures'])} failures")
    if not payload["fp8_module_probes"]["passed"]:
        raise RuntimeError(f"FP8 module probes failed: {payload['fp8_module_probes']['failures']}")
    flush = torch.empty(protocol["timing"]["l2_flush_multiple"] * env["l2_cache_bytes"], dtype=torch.uint8,
                        device=device)
    t0 = time.perf_counter()
    payload["part_a"] = part_a(device, protocol, flush, log)
    meta["part_seconds"]["part_a"] = time.perf_counter() - t0
    mark_peak("part_a")

    rankings, schedules, frozen_sha = frozen_schedules(protocol)
    if canonical:
        _require(frozen_sha == FROZEN_SCHEDULES_SHA256, "the C6-03 schedules differ from the frozen digest")
    splits = c4.SplitLedger(shards.open("train", "val", "test"))
    study = Study(protocol, splits, device, log, schedules)
    names = list(protocol["presets"])
    with splits.forbid("test"):  # locked until the primary FP8 mode is frozen
        t0 = time.perf_counter()
        units = _units(protocol, splits, device, args.output, log)
        for unit in units:
            study.part_b_val(unit)
        records = [u.record() for u in units]
        selection = select_primary(records, protocol, payload["part_a"]["summary"])
        study.ledger.freeze()
        meta["part_seconds"]["part_b_val"] = time.perf_counter() - t0
        mark_peak("part_b_val")
        _require(splits.reads["test"] == 0, "test.bin was read before the freeze")
    primary = selection["primary"]
    log(f"primary FP8 mode frozen on val.bin: {primary} ({selection['rule_applied']}); retention "
        f"{selection['pooled_val_retention']}")
    log_path = ROOT / TEST_ACCESS_LOG_REPO_PATH if canonical else work_dir(args.output) / "c6_04_test_access_log.jsonl"
    data["test_access"] = record_test_access(git, cfg_hash, frozen_sha, primary, log_path,
                                             TEST_ACCESS_LOG_REPO_PATH if canonical else SHAKEDOWN_TEST_ACCESS_LOG,
                                             canonical=canonical)
    data["test_access"]["c6_03_openings"] = c6_03_openings() if canonical else []
    pc, models, part_c_seconds = protocol["part_c"], {}, [0.0]

    def trained_part_c(unit: Unit, hyb: Hybrid) -> None:
        if unit.preset not in pc["models"] or unit.seed != pc["trained_seed"]:
            return
        began = time.perf_counter()
        mark_peak("part_b_test")
        tokens = torch.from_numpy(study.calibrate_for(unit.config)["array"][:pc["models"][unit.preset]]).to(device)
        models[unit.preset] = timing_session(
            device, unit.preset, unit.config, hyb, tokens, schedules[unit.preset], protocol, primary, flush, log,
            {"kind": "trained_gptq", "seed": unit.seed, "checkpoint_sha256": unit.training["checkpoint_sha256"],
             "effective_weights_sha256": {f: c["effective_weights_sha256"] for f, c in unit.rec["candidates"].items()},
             "tokens": TIMING_TOKENS["trained_gptq"]})
        mark_peak(f"part_c_{unit.preset}")
        part_c_seconds[0] += time.perf_counter() - began

    t0 = time.perf_counter()
    for unit in units:
        study.part_b_test(unit, primary, trained_part_c)
    meta["part_seconds"]["part_b_test"] = time.perf_counter() - t0 - part_c_seconds[0]
    mark_peak("part_b_test")
    meta["gpu_telemetry"]["after_part_b"] = h.gpu_telemetry(device)
    t0 = time.perf_counter()
    for name in pc["proxy_ranking"]:
        config = PRESETS[name]
        hyb, tokens = random_hybrid(device, config, pc["models"][name], protocol["seed"])
        models[name] = timing_session(device, name, config, hyb, tokens, proxy_schedules(protocol, rankings, name),
                                      protocol, primary, flush, log,
                                      {"kind": "random_rtn", "seed": protocol["seed"], "checkpoint_sha256": None,
                                       "effective_weights_sha256": None, "tokens": TIMING_TOKENS["random_rtn"]})
        del hyb, tokens
        torch.cuda.empty_cache()
        mark_peak(f"part_c_{name}")
    meta["part_seconds"]["part_c"] = part_c_seconds[0] + time.perf_counter() - t0
    meta["gpu_telemetry"]["end"] = h.gpu_telemetry(device)
    calibration = {str(k): {key: v for key, v in cal.items() if key != "array"} for k, cal in study.calibration.items()}
    unit_records = []
    for u in units:
        rec = u.record()
        rec["c6_03"] = u.c6_03
        unit_records.append(rec)
    payload.update({"calibration": calibration, "scoring_ledger": study.ledger.record(), "rankings": rankings,
                    "schedules": schedules, "schedules_sha256": frozen_sha, "fp8_mode_selection": selection,
                    "units": unit_records,
                    "part_c": {"design": PART_C_DESIGN, "models": {name: models[name] for name in pc["models"]}}})
    payload["analysis"] = analyze(payload)
    payload["pareto"] = pareto(payload)
    payload["summary"] = summarize(payload)
    payload["caveats"] = caveats(payload)
    meta["timestamp_end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta["total_seconds"] = time.perf_counter() - started
    payload = json.loads(json.dumps(payload, allow_nan=False))
    try:
        validate_results(payload, canonical=canonical, output=args.output if canonical else None)
        external = verify_external_evidence(payload, log_path=log_path, checkpoint_dirs=None if protocol["training"]
                                            is None else {p: work_dir(args.output) / "checkpoints" for p in names})
        _require(external_evidence_complete(external, payload), f"external evidence is incomplete: {external}")
    except Exception:
        write_json_atomic(rejected_path(args.output), payload)
        raise
    return payload


# ======================================================================================
# Validation
# ======================================================================================
TOP_KEYS = {"schema_version", "task", "shakedown", "canonical", "meta", "run_config_hash", "protocol", "pinned_inputs",
            "data", "fp8_module_probes", "part_a", "calibration", "scoring_ledger", "rankings", "schedules",
            "schedules_sha256", "fp8_mode_selection", "units", "part_c", "analysis", "pareto", "summary", "caveats"}
META_KEYS = {"git_sha", "git_dirty", "command", "argv", "environment", "numerics", "code_sha256", "code_modules",
             "timestamp_start", "idle_gpu_check", "superseded_receipts", "aborted_openings", "gpu_telemetry",
             "part_seconds", "gpu_memory", "timestamp_end", "total_seconds"}
PARTS = ("fp8_module_probes", "part_a", "part_b_val", "part_b_test", "part_c")
UNIT_KEYS = {"preset", "seed", "config", "training", "bf16", "bf16_compiled", "emulation", "seconds", "candidates",
             "static_global_scale_range", "fp8_input_scale_range", "probe_rows", "score_rows", "bf16_kernels", "grid",
             "c6_03"}
ROW_KEYS = {"key", "method", "schedule", "tier", "retained_layers", "census", "kernels", "lt_fallback_layers"}
SPLIT_ROW_KEYS = ("nll", "ppl", "tokens", "delta_nll")
FIDELITY_KEYS = {"total_logits", "unequal_logits", "exact_reference_rel_l2", "exact_reference_max_abs_diff",
                 "exact_shared_unequal_logits"}
CANDIDATE_KEYS = {*c603.CANDIDATE_KEYS - {"c6_01_effective_weights_sha256", "matches_c6_01"},
                  "c6_03_effective_weights_sha256", "matches_c6_03"}
LEDGER_KEYS = {"val_scorings", "test_scorings", "frozen_after_val_scorings", "test_scored_only_after_freeze",
               "split_reads_at_freeze", "split_reads_end"}
READ_SPLITS = ("train", "val", "test")
DATA_RECORD_KEYS = ("source", "encoding", "splits", "directory", "sha256_verified", "synthetic")
PART_C_ROW_KEYS = {"config", "batch", "tokens_per_call", "weights", "schedules", "primary_fp8_mode", "compile_seconds",
                   "checks", "bf16_compiled_parity", "logits_rel_diff_vs_bf16", "census", "lt_fallback_layers",
                   "exact_reference_fidelity", "kernel_kinds_per_forward", "williams_orders", "timing", "summary"}


def _require_finite(value, where: str) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _require_finite(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _require_finite(v, f"{where}[{i}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{where}: non-finite number {value!r}")


def _launches(kmap: dict, kind: str, reps: int = 1) -> int:
    """Launches per forward of ``kind`` (0 when absent): exactly a whole number (``1 + 1e-12`` is not), whose
    total over the ``reps`` sampled forwards (the CUPTI count ``k``) is exact in its sampling unit too:
    ``value == k / reps`` to within 1e-15."""
    value = kmap.get(kind, 0)
    _require(_finite_nonneg(value) and float(value).is_integer() and abs(value - round(value * reps) / reps) <= 1e-15,
             f"launch count of {kind} is not a whole number")
    return round(value)


def _require_counts(kmap, reps: int, where: str) -> None:
    """A kernel-kind record: known kinds only, each a positive whole number of launches per forward over its
    ``reps`` sampled forwards (no 0, negative, fractional or Boolean count)."""
    _require(isinstance(kmap, dict) and kmap and set(kmap) <= VALID_KERNEL_KINDS
             and all(type(v) in (int, float) for v in kmap.values())
             and all(_launches(kmap, k, reps) >= 1 for k in kmap), f"{where}: kernel kinds")


FP8_LAUNCHES_PER_GEMM = {True: 1, False: 2}  # canonical shapes: one nvjet / CUTLASS launch; tiny shakedown shapes:
# cuBLASLt may pick an sm89 xmma E4M3 kernel that launches twice per GEMM (measured at M = 128, K <= 256)


def _validate_kernels(kmap: dict, base: dict, expected: dict, census: dict, where: str, reps: int = 1,
                      canonical: bool = True) -> None:
    """Launches of one forward of a cell against the model shape and the BF16 forward of the same model. The BF16
    GEMM count must drop by exactly one per W4A4 or FP8 layer (no BF16 fallback); every FP8 layer launches its FP8
    GEMM (``FP8_LAUNCHES_PER_GEMM``)."""
    _require_counts(kmap, reps, where)
    got = {k: _launches(kmap, k, reps) for k in ("fp4_gemm", "fp8_gemm", "gemm", "amax", "quant", "fp8_quant",
                                                  "fp8_amax", "cross_mix", "scale_product")}
    replaced = expected["fp4_gemm"] + expected["fp8_gemm"]
    _require(got["fp4_gemm"] == expected["fp4_gemm"] == census["nvfp4_modules"],
             f"{where}: FP4 GEMM launches differ from the W4A4 layer count")
    _require(expected["fp8_gemm"] == census["fp8_modules"]
             and census["fp8_modules"] <= got["fp8_gemm"] <= FP8_LAUNCHES_PER_GEMM[canonical] * census["fp8_modules"],
             f"{where}: FP8 GEMM launches differ from the FP8 layer count (a BF16 fallback or a missing FP8 GEMM)")
    _require(got["gemm"] == _launches(base, "gemm", reps) - replaced,
             f"{where}: BF16 GEMM launches (the BF16 model's minus one per W4A4 or FP8 layer)")
    _require(got["quant"] == expected["quant"] and got["amax"] == expected["amax"], f"{where}: NVFP4 quantizer launches")
    _require(got["fp8_quant"] == expected["fp8_quant"] and got["fp8_amax"] == expected["fp8_amax"],
             f"{where}: FP8 quantizer launches")
    _require(got["cross_mix"] == expected["cross_mix"], f"{where}: cross-mix launches")
    _require(got["scale_product"] == _launches(base, "scale_product", reps) + expected["delegated"],
             f"{where}: scale products")
    _require(_launches(kmap, "memcpy", reps) <= census["fp8_modes"][f8m.ROWWISE],
             f"{where}: device copies beyond one per row-wise FP8 GEMM")


def _validate_bf16_kernels(kmap: dict, config: dict, where: str, reps: int = 1, baseline: dict | None = None,
                           min_gemm: int | None = None) -> None:
    """A BF16 forward: no quantized kind, at least one BF16 GEMM per block linear plus the head (``min_gemm`` for
    the compiled model, whose fused kernels count differently) and, when given, exactly the ``baseline`` record
    (canonical: the pinned C6-03 profile of the same model and call shape)."""
    _require_counts(kmap, reps, where)
    _require(all(_launches(kmap, k, reps) == 0 for k in ("fp4_gemm", "fp8_gemm", "amax", "quant", "fp8_quant",
                                                           "fp8_amax", "cross_mix"))
             and _launches(kmap, "gemm", reps) >= (5 * config["layers"] + 1 if min_gemm is None else min_gemm),
             f"{where}: BF16 kernel profile")
    if baseline is not None:
        _require(_strict_equal(kmap, baseline), f"{where}: BF16 kernel profile differs from the pinned C6-03 profile")


def c6_03_bf16_kernels(preset: str, seed: int) -> dict:
    """The eager BF16 probe-forward kernel kinds of one checkpoint in the pinned C6-03 result."""
    found = [u for u in _c6_03_result()["units"] if (u["preset"], u["seed"]) == (preset, seed)]
    _require(len(found) == 1, f"C6-03 has no unique unit {preset} seed {seed}")
    return found[0]["bf16_kernels"]


def c6_03_part_c_bf16_graph(name: str) -> dict:
    """The ``bf16_graph`` kernel kinds per forward of one Part C model in the pinned C6-03 result."""
    return _c6_03_result()["part_c"]["models"][name]["kernel_kinds_per_forward"]["bf16_graph"]


def _validate_score(score: dict, split_tokens: int, seq: int, max_windows, where: str, extra: tuple = ()) -> None:
    windows = (split_tokens - 1) // seq
    if max_windows is not None:
        windows = min(windows, max_windows)
    _require(isinstance(score, dict) and set(score) == c603.SCORE_KEYS | set(extra)
             and all(type(score[k]) is int for k in ("tokens", "windows", "split_tokens"))
             and score["split_tokens"] == split_tokens and score["windows"] == windows
             and score["tokens"] == windows * seq and _strict_equal(score["span"], [0, windows * seq + 1])
             and _finite_positive(score["nll"]) and c603._ppl_of(score["ppl"], score["nll"]), f"{where}: score record")


ENV_KEYS = {"python", "platform", "torch", "cuda", "cudnn", "host_cpus", "numpy", "env", "triton", "device",
            "capability", "driver", "l2_cache_bytes"}
ENV_VARS = {"CUDA_VISIBLE_DEVICES", "PYTHONPATH", "OMP_NUM_THREADS"}
TELEMETRY_NUMBERS = ("time", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "utilization.gpu",
                     "memory.used")
TELEMETRY_TEXT = ("pstate", "clocks_event_reasons.active")


def _validate_environment(env, canonical: bool) -> None:
    """``q.environment`` of a CUDA device plus its L2 size: every key with its primitive JSON type (a non-empty
    string for the names, a string or ``None`` for the versions and the driver, an ``int`` or ``None`` for cuDNN,
    positive ``int`` CPU and L2 counts) and a ``[major, minor]`` capability."""
    _require(isinstance(env, dict) and set(env) == ENV_KEYS
             and all(type(env[k]) is str and env[k] for k in ("python", "platform", "torch", "numpy", "device"))
             and all(env[k] is None or (type(env[k]) is str and env[k]) for k in ("cuda", "triton", "driver"))
             and (env["cudnn"] is None or (type(env["cudnn"]) is int and env["cudnn"] > 0))
             and type(env["env"]) is dict and set(env["env"]) == ENV_VARS
             and all(v is None or type(v) is str for v in env["env"].values())
             and type(env["host_cpus"]) is int and env["host_cpus"] > 0
             and type(env["l2_cache_bytes"]) is int and env["l2_cache_bytes"] > 0
             and type(env["capability"]) is list and len(env["capability"]) == 2
             and all(type(x) is int and x >= 0 for x in env["capability"]), "meta.environment record")
    if canonical:
        _require(tuple(env["capability"]) >= (12, 0), "a canonical result needs an sm_120+ device")


def _validate_telemetry(telemetry, start, end) -> None:
    """Three ``h.gpu_telemetry`` samples (start, after Part B, end) in time order inside the run's clock interval
    ``[start, end]`` (``datetime``; ``c603.CLOCK_TOLERANCE_SECONDS``), with finite non-negative clocks, power,
    temperature and memory and a utilization percentage in [0, 100]."""
    tol = c603.CLOCK_TOLERANCE_SECONDS
    _require(isinstance(telemetry, dict) and set(telemetry) == {"start", "after_part_b", "end"}
             and all(isinstance(x, dict) and set(x) == {*TELEMETRY_NUMBERS, *TELEMETRY_TEXT}
                     and all(type(x[k]) is float and math.isfinite(x[k]) and x[k] >= 0 for k in TELEMETRY_NUMBERS)
                     and x["utilization.gpu"] <= 100.0
                     and all(type(x[k]) is str and x[k] for k in TELEMETRY_TEXT) for x in telemetry.values())
             and start.timestamp() - tol <= telemetry["start"]["time"] <= telemetry["after_part_b"]["time"]
             <= telemetry["end"]["time"] <= end.timestamp() + tol,
             "meta.gpu_telemetry samples (in time order inside meta.timestamp_start .. meta.timestamp_end)")


def _validate_meta(payload: dict, canonical: bool, output) -> None:
    meta = payload["meta"]
    _require(set(meta) == META_KEYS, "meta keys differ")
    env, modules = meta["environment"], meta["code_modules"]
    _validate_environment(env, canonical)
    if canonical:
        _require(c503._is_hex(meta["git_sha"], 40) and meta["git_dirty"] is False,
                 "a canonical result needs a 40-hex git_sha and a clean tree (git_dirty False)")
        c503._require_git_commit(meta["git_sha"], "meta.git_sha")
        _require(all(hashlib.sha256(c503._git_blob(meta["git_sha"], path)).hexdigest() == sha
                     for path, sha in PINNED_INPUTS.items()),
                 "a pinned input at meta.git_sha differs from PINNED_INPUTS (the producer read other inputs)")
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
        _require(_strict_equal(modules, list(code_modules())), "meta.code_modules differ from this driver's closure")
        _require(meta["code_sha256"] == code_sha256(), "meta.code_sha256 differs from this checkout")
    args = recorded_args(meta["argv"])
    _require(args.validate is None and args.synthetic_shakedown is (not canonical),
             "meta.argv is not a run of this mode (a shakedown records --synthetic-shakedown and --output PATH, a "
             "canonical run no argument)")
    _require(isinstance(meta["command"], list) and all(type(x) is str for x in meta["command"])
             and c502._is_python_executable(meta["command"][0]) and meta["command"][1] == SCRIPT_REPO_PATH
             and meta["command"][2:] == meta["argv"], "meta.command is not an invocation of this driver")
    _require(_strict_equal(meta["numerics"], c503.NUMERICS), "numerics differ")
    _require(_strict_equal(meta["superseded_receipts"], list(SUPERSEDED_RECEIPTS)),
             "meta.superseded_receipts differ from the superseded results of this study")
    _require(_strict_equal(meta["aborted_openings"], list(ABORTED_OPENINGS)),
             "meta.aborted_openings differ from the aborted canonical attempts of this study")
    idle, spec = meta["idle_gpu_check"], payload["protocol"]["idle_gpu"]
    _require(isinstance(idle, dict) and set(idle) == c603.IDLE_KEYS and len(idle["samples"]) == spec["samples"]
             and _strict_equal({k: v for k, v in idle.items() if k != "samples"},
                               c603._idle_verdict(idle["samples"], spec, idle["memory_total_mib"]))
             and all(c603._valid_idle_sample(s, idle["memory_total_mib"]) for s in idle["samples"]),
             "meta.idle_gpu_check is inconsistent")
    if canonical:
        _require(idle["idle"] is True and all(s["utilization_pct"] < spec["max_utilization_pct"] for s in idle["samples"]),
                 f"a canonical result needs an idle GPU at the start (every sample below "
                 f"{spec['max_utilization_pct']} percent)")
    start = c502._timestamp(meta["timestamp_start"], "meta.timestamp_start")
    end = c502._timestamp(meta["timestamp_end"], "meta.timestamp_end")
    _validate_telemetry(meta["gpu_telemetry"], start, end)
    mem = meta["gpu_memory"]
    parts = ["fp8_module_probes", "part_a", "part_b_val", "part_b_test",
             *(f"part_c_{name}" for name in payload["protocol"]["part_c"]["models"])]
    _require(set(mem) == {"free_bytes_start", "total_bytes", "peak_bytes"} and sorted(mem["peak_bytes"]) == sorted(parts)
             and type(mem["free_bytes_start"]) is int and type(mem["total_bytes"]) is int
             and 0 < mem["free_bytes_start"] <= mem["total_bytes"]
             and all(isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v)
                     and 0 < v[0] <= v[1] <= mem["total_bytes"] for v in mem["peak_bytes"].values()),
             "meta.gpu_memory is inconsistent")
    _require(start <= end and type(meta["total_seconds"]) is float and _finite_positive(meta["total_seconds"])
             and set(meta["part_seconds"]) == set(PARTS)
             and all(type(v) is float and _finite_positive(v) for v in meta["part_seconds"].values())
             and meta["total_seconds"] >= math.fsum(meta["part_seconds"].values()) - 1e-6
             and abs((end - start).total_seconds() - meta["total_seconds"]) <= c603.CLOCK_TOLERANCE_SECONDS,
             "meta timestamps")
    found = {k: v["sha256"] for k, v in payload["data"]["splits"].items()}
    _require(_strict_equal(payload["run_config_hash"], run_config_hash(payload["shakedown"], payload["protocol"],
                                                                      meta["code_sha256"], meta["git_sha"], env, found)),
             "run_config_hash differs")


def recorded_args(argv) -> argparse.Namespace:
    """``meta.argv`` read with the driver's own grammar (``check_argv``, as ``parse_args`` at startup), so the
    validator and the startup accept exactly the same argument lists. Raises ``ValueError``."""
    try:
        return check_argv(argv)
    except ArgvError as exc:
        raise ValueError(f"meta.argv {argv!r} is not an invocation of this driver: {exc}") from None


def _valid_opening(entry, canonical: bool) -> bool:
    if not (isinstance(entry, dict) and set(entry) == set(OPENING_KEYS) and all(type(entry[k]) is str for k in entry)):
        return False
    git_ok = c503._is_hex(entry["git_sha"], 40) if canonical else bool(entry["git_sha"].strip())
    return (git_ok and c503._is_hex(entry["run_config_hash"], 16) and c503._is_hex(entry["schedules_sha256"], 64)
            and entry["primary_fp8_mode"] in MODES)


def _validate_data(payload: dict, canonical: bool) -> None:
    data, meta = payload["data"], payload["meta"]
    _require(set(data) == c603.DATA_KEYS and _strict_equal(data["roles"], ROLES), "data record")
    found = {k: v["sha256"] for k, v in data["splits"].items()}
    if canonical:
        pinned = _c6_03_result()["data"]
        _require(data["sha256_verified"] is True and data["synthetic"] is False
                 and _strict_equal(found, q.EXPECTED_SHA256) and _strict_equal(data["directory"], DATA_REPO_PATH)
                 and _strict_equal({k: v["tokens"] for k, v in data["splits"].items()}, c502.CANONICAL_DATA["tokens"])
                 and all(_strict_equal(data[k], pinned[k]) for k in DATA_RECORD_KEYS),
                 "canonical shards must be the SHA-256 verified pinned FineWeb-Edu shards (the C6-03 data record)")
    else:
        spec = SYNTHETIC_SHARDS
        source = {"name": rq.SYNTHETIC_SOURCE, **{k: spec[k] for k in ("seed", "vocab", "branching",
                                                                         "document_tokens")}}
        output = recorded_args(meta["argv"]).output
        _require(data["synthetic"] is True and data["sha256_verified"] is False
                 and _strict_equal(found, SYNTHETIC_SHARD_SHA256) and len(set(found.values())) == len(found)
                 and _strict_equal(data["source"], source) and data["encoding"] == rq.SYNTHETIC_ENCODING
                 and isinstance(data["splits"], dict) and list(data["splits"]) == list(READ_SPLITS)
                 and all(isinstance(v, dict) and set(v) == {"tokens", "sha256"} and c503._is_hex(v["sha256"], 64)
                         and _strict_equal(v["tokens"], spec["documents"][k] * spec["document_tokens"])
                         for k, v in data["splits"].items())
                 and output is not None and data["directory"] == str(work_dir(Path(output)) / "shards"),
                 "a shakedown reads the generated synthetic shards only (source, encoding, the pinned "
                 "SYNTHETIC_SHARD_SHA256 digests, tokens)")
    access = data["test_access"]
    _require(isinstance(access, dict) and set(access) == {"log", "prior_openings", "this_opening", "c6_03_openings"}
             and _strict_equal(access["log"], TEST_ACCESS_LOG_REPO_PATH if canonical else SHAKEDOWN_TEST_ACCESS_LOG)
             and _strict_equal(access["c6_03_openings"], c6_03_openings() if canonical else []),
             "data.test_access record")
    this = access["this_opening"]
    primary = select_primary(payload["units"], payload["protocol"], payload["part_a"]["summary"])["primary"]
    _require(_valid_opening(this, canonical) and _strict_equal(this["git_sha"], meta["git_sha"])
             and this["run_config_hash"] == payload["run_config_hash"]
             and this["schedules_sha256"] == payload["schedules_sha256"] == frozen_schedules(payload["protocol"])[2]
             and this["primary_fp8_mode"] == primary == payload["fp8_mode_selection"]["primary"],
             "data.test_access.this_opening must name this run, its schedules and its frozen primary mode")
    opened = c502._timestamp(this["timestamp"], "this_opening.timestamp")
    start = c502._timestamp(meta["timestamp_start"], "meta.timestamp_start")
    end = c502._timestamp(meta["timestamp_end"], "meta.timestamp_end")
    parts = meta["part_seconds"]
    _require(start - timedelta(seconds=1) <= opened <= end + timedelta(seconds=1)
             and (opened - start).total_seconds() >= parts["part_a"] + parts["part_b_val"] - 2.0
             and (end - opened).total_seconds() >= parts["part_b_test"] + parts["part_c"] - 2.0,
             "the test.bin opening must follow the val.bin scoring and precede the test scoring")
    _require(isinstance(access["prior_openings"], list), "data.test_access.prior_openings")
    previous, seen = None, set()
    for i, entry in enumerate(access["prior_openings"]):
        _require(_valid_opening(entry, canonical) and not _strict_equal(entry, this),
                 f"data.test_access.prior_openings[{i}] is not an earlier line of the C6-04 test-access log")
        at = c502._timestamp(entry["timestamp"], f"prior_openings[{i}]")
        key = json.dumps(entry, sort_keys=True)
        _require(at <= opened and (previous is None or previous <= at) and key not in seen,
                 f"prior_openings[{i}] out of order or repeated")
        if canonical:
            c503._require_git_commit(entry["git_sha"], f"data.test_access.prior_openings[{i}].git_sha")
        previous = at
        seen.add(key)
    if canonical:
        _require(_strict_equal(access["prior_openings"], required_prior_openings()),
                 "data.test_access.prior_openings must be the test.bin openings of the superseded runs and of the "
                 "aborted attempt, in chronological log order")
        _require(all(e["git_sha"] != this["git_sha"] for e in access["prior_openings"])
                 and not any(_strict_equal(e, c) for e in access["prior_openings"] for c in access["c6_03_openings"]),
                 "data.test_access.this_opening must be a new producer, and the C6-03 openings stay separate")


def _validate_row(row: dict, unit: dict, payload: dict, primary: str, where: str) -> None:
    protocol, config = payload["protocol"], unit["config"]
    schedules = payload["schedules"][unit["preset"]]
    method, schedule, tier = parse_key(row["key"])
    cell = (method, schedule, tier)
    splits = ["val"] + (["test"] if cell in test_cells(protocol, primary) else [])
    keys = ROW_KEYS | {f"{s}_{k}" for s in splits for k in SPLIT_ROW_KEYS} | {f"seconds_{s}" for s in splits}
    _require(set(row) == keys and _strict_equal([row["method"], row["schedule"], row["tier"]], list(cell))
             and row["retained_layers"] == len(retained(cell, schedules, config["layers"])), f"{where}: row keys")
    _require(_strict_equal(row["census"], expected_census(config, cell, schedules)), f"{where}: module census")
    _validate_kernels(row["kernels"], unit["bf16_kernels"], expected_kernels(config, unit["probe_rows"], cell, schedules),
                      row["census"], where, canonical=payload["canonical"])
    _require(type(row["lt_fallback_layers"]) is int and row["lt_fallback_layers"] == 0,
             f"{where}: a cuBLASLt plan fell back to torch._scaled_mm_v2")
    for split in splits:
        base = unit["bf16"][split]
        _require(type(row[f"{split}_tokens"]) is int and row[f"{split}_tokens"] == base["tokens"]
                 and _finite_positive(row[f"{split}_nll"]) and c603._ppl_of(row[f"{split}_ppl"], row[f"{split}_nll"])
                 and abs(row[f"{split}_delta_nll"] - (row[f"{split}_nll"] - base["nll"])) <= TOL
                 and _finite_positive(row[f"seconds_{split}"]), f"{where}: {split} score")


SHAKEDOWN_TRAINING_KEYS = {"source", "c6_01_cell", "checkpoint_file", "checkpoint_sha256", "checkpoint_file_sha256"}
SECONDS_TOL = 1e-3  # seconds: separate perf_counter reads of nested intervals


def shakedown_checkpoint_name(protocol: dict, preset: str, seed: int) -> str:
    """The file that ``_units`` trains for (preset, seed): ``c503.train_seed`` names it ``c503.checkpoint_name``."""
    return c503.checkpoint_name(seed, {"preset": preset, **protocol["training"]})


def _validate_shakedown_training(training, where: str, name: str | None = None) -> None:
    """The training record of a checkpoint trained in a shakedown (``_units``); ``name``: the file name the producer
    gives that preset and seed (``shakedown_checkpoint_name``)."""
    _require(isinstance(training, dict) and set(training) == SHAKEDOWN_TRAINING_KEYS
             and training["source"] == "trained_in_shakedown" and training["c6_01_cell"] is None
             and isinstance(training["checkpoint_file"], str) and training["checkpoint_file"]
             and Path(training["checkpoint_file"]).name == training["checkpoint_file"]
             and training["checkpoint_file"] not in (".", "..")
             and (name is None or training["checkpoint_file"] == name)
             and c503._is_hex(training["checkpoint_sha256"], 64) and c503._is_hex(training["checkpoint_file_sha256"], 64),
             f"{where}: shakedown training record (the producer's checkpoint name and 64-hex digests)")


def _validate_seconds(payload: dict) -> None:
    """Every per-unit duration lies inside its enclosing interval: the compiled BF16 scoring inside its unit's
    test scoring, each unit's val (test) scoring and their sum inside ``meta.part_seconds.part_b_val``
    (``part_b_test``), which lies inside ``meta.total_seconds`` (``SECONDS_TOL`` for the clock reads)."""
    meta, units = payload["meta"], payload["units"]
    parts, total = meta["part_seconds"], meta["total_seconds"]
    for u in units:
        where = f"unit {u['preset']}/{u['seed']}"
        _require(u["bf16_compiled"]["test"]["seconds"] <= u["seconds"]["part_b_test"] + SECONDS_TOL,
                 f"{where}: the compiled BF16 scoring outlasts the unit's test scoring (seconds)")
    for key in ("part_b_val", "part_b_test"):
        each = [u["seconds"][key] for u in units]
        _require(max(each) <= math.fsum(each) <= parts[key] + SECONDS_TOL and parts[key] <= total,
                 f"unit seconds ({key}) exceed meta.part_seconds.{key} or meta.total_seconds")
    _require(math.fsum(u["bf16_compiled"]["test"]["seconds"] for u in units) <= parts["part_b_test"] + SECONDS_TOL,
             "compiled BF16 seconds exceed meta.part_seconds.part_b_test")


def _validate_unit(u: dict, payload: dict, canonical: bool) -> None:
    protocol, primary = payload["protocol"], payload["fp8_mode_selection"]["primary"]
    where = f"unit {u.get('preset')}/{u.get('seed')}"
    _require(set(u) == UNIT_KEYS and _strict_equal(u["config"], asdict(PRESETS[u["preset"]])), f"{where}: unit keys")
    config, seq = u["config"], u["config"]["sequence_length"]
    splits = payload["data"]["splits"]
    for split in SPLITS:
        _validate_score(u["bf16"][split], splits[split]["tokens"], seq, protocol["max_eval_windows"], f"{where} bf16 {split}")
    _validate_score(u["bf16_compiled"]["test"], splits["test"]["tokens"], seq, protocol["max_eval_windows"],
                    f"{where} compiled", ("seconds",))
    _require(set(u["bf16_compiled"]) == {"test"} and set(u["bf16"]) == set(SPLITS)
             and type(u["bf16_compiled"]["test"]["seconds"]) is float
             and _finite_positive(u["bf16_compiled"]["test"]["seconds"]), f"{where}: BF16 records")
    _require(isinstance(u["seconds"], dict) and set(u["seconds"]) == {"part_b_val", "part_b_test"}
             and all(type(v) is float and _finite_positive(v) for v in u["seconds"].values()), f"{where}: seconds")
    _require(type(u["probe_rows"]) is int and u["probe_rows"] == protocol["probe_windows"] * seq
             and u["score_rows"] == config["micro_batch"] * seq, f"{where}: probe rows")
    _validate_bf16_kernels(u["bf16_kernels"], config, f"{where} bf16 kernels",
                           baseline=c6_03_bf16_kernels(u["preset"], u["seed"]) if canonical else None)
    if not canonical:
        _validate_shakedown_training(u["training"], where, shakedown_checkpoint_name(protocol, u["preset"], u["seed"]))
    want = [cell_key(*c) for c in val_cells(protocol)]
    _require([r["key"] for r in u["grid"]] == want, f"{where}: grid cells")
    for row in u["grid"]:
        _validate_row(row, u, payload, primary, f"{where} {row['key']}")
    emulated = {"val": [cell_key(*c) for mode in MODES for c in ((ALL_FP8, None, mode),
                                                                  (*protocol["emulated_hybrid"], mode))],
                "test": [cell_key(*c) for c in ((ALL_FP8, None, primary), (*protocol["emulated_hybrid"], primary))]}
    rows = _rows(u)
    for split in SPLITS:
        _require([e["key"] for e in u["emulation"][split]] == emulated[split], f"{where}: emulated cells ({split})")
        for e in u["emulation"][split]:
            cell = parse_key(e["key"])
            _require(set(e) == {"key", "census", "hw_nll", "emulated_nll", "abs_diff"}
                     and _strict_equal(e["census"], expected_census(config, cell, payload["schedules"][u["preset"]],
                                                                    emulated=True))
                     and e["hw_nll"] == rows[e["key"]][f"{split}_nll"] and _finite_positive(e["emulated_nll"])
                     and _nonneg_float(e["abs_diff"])
                     and abs(e["abs_diff"] - abs(e["hw_nll"] - e["emulated_nll"])) <= TOL, f"{where}: emulation row")
    # GPTQ candidates: the measured digest of every family against the pinned C6-03 result, read here
    # independently of the stored comparator copy and of the stored match flag.
    ref = c6_03_unit(u["preset"], u["seed"]) if canonical else None
    _require(isinstance(u["candidates"], dict) and list(u["candidates"]) == list(c603.FAMILIES),
             f"{where}: candidate families")
    n = 5 * config["layers"]
    for family, c in u["candidates"].items():
        theirs = ref["effective_weights_sha256"][family] if canonical else None
        _require(set(c) == CANDIDATE_KEYS and _finite_positive(c["quantize_seconds"])
                 and _finite_nonneg(c["gptq_damping_max"]) and type(c["hw_weights_checked_matrices"]) is int
                 and type(c["hw_weights_decode_exact_matrices"]) is int
                 and c["hw_weights_checked_matrices"] == c["hw_weights_decode_exact_matrices"] == n
                 and c503._is_hex(c["effective_weights_sha256"], 64)
                 and (c["butterfly_fits"] is not None) == (rq.kernel_rotation(family) == "adaptive_butterfly_b16"),
                 f"{where}: {family} candidate record (64-hex GPTQ digest; every NVFP4 weight decodes bit for bit)")
        if canonical:
            _require(c["effective_weights_sha256"] == theirs and c["c6_03_effective_weights_sha256"] == theirs
                     and c["matches_c6_03"] is True,
                     f"{where}: {family} GPTQ weights differ from the pinned C6-03 digest")
        else:
            _require(c["c6_03_effective_weights_sha256"] is None and c["matches_c6_03"] is None,
                     f"{where}: {family}: a shakedown candidate has no C6-03 GPTQ digest")
        if c["butterfly_fits"] is not None:
            fits = c["butterfly_fits"]
            _require(isinstance(fits, dict) and list(fits) == list(q.LINEAR_KINDS)
                     and all(isinstance(f, dict) and set(f) == c503.BUTTERFLY_FIT_KEYS and type(f["steps"]) is int
                             and f["steps"] == protocol["butterfly_steps"] and type(f["layers"]) is int
                             and f["layers"] == config["layers"] and type(f["layers_improved"]) is int
                             and 0 <= f["layers_improved"] <= f["layers"] and type(f["lr"]) is float
                             and f["lr"] == BUTTERFLY_LR
                             for f in fits.values()), f"{where}: {family} butterfly fit record")
            for kind, f in fits.items():
                start, fitted = f["weight_sq_error_hadamard_start"], f["weight_sq_error_fitted"]
                _require(_finite_positive(start) and _finite_nonneg(fitted) and fitted <= start
                         and (f["layers_improved"] > 0 or fitted == start) and _number(f["relative_error_reduction"])
                         and abs(f["relative_error_reduction"] - (start - fitted) / start) <= TOL,
                         f"{where}: {family}/{kind} butterfly fit errors")
    for key in ("static_global_scale_range", "fp8_input_scale_range"):
        rng = u[key]
        _require(isinstance(rng, list) and len(rng) == 2 and all(_finite_positive(v) for v in rng)
                 and rng[0] <= rng[1], f"{where}: {key.replace('_', ' ')}")
    if canonical:
        _require(_strict_equal(u["c6_03"], ref) and _strict_equal(u["training"], ref["training"])
                 and _strict_equal(u["static_global_scale_range"], ref["static_global_scale_range"]),
                 f"{where}: the C6-03 comparator record differs from the pinned result")
    else:
        _require(u["c6_03"] is None, f"{where}: a shakedown has no C6-03 comparator")


# Allowed CUPTI kernel kinds of one Part A call per method: (required kinds, optional kinds). The FP8 GEMM may launch
# ``FP8_LAUNCHES_PER_GEMM`` kernels; every other required kind launches once; the row-wise GEMM adds at most one copy.
PART_A_KINDS = {
    "bf16_cublas": ({"gemm"}, set()),
    f8m.ROWWISE: ({"fp8_gemm", "fp8_quant"}, {"memcpy"}),
    f8m.TENSOR_DYN: ({"fp8_gemm", "fp8_quant", "fp8_amax"}, set()),
    f8m.TENSOR_STATIC: ({"fp8_gemm", "fp8_quant"}, set()),
    "fp8_gemm_only_tensor": ({"fp8_gemm"}, set()),
    "fp8_gemm_only_rowwise": ({"fp8_gemm"}, {"memcpy"}),
    "nvfp4_had_b16": ({"fp4_gemm", "quant", "amax"}, set()),
    "nvfp4_had_b16_static_gs": ({"fp4_gemm", "quant"}, set()),
}
# Shakedown only: at its tiny shapes cuBLASLt may pick a split-K sm89 E4M3 kernel for a per-tensor FP8 GEMM, which
# clears its output with one ``Memset (Device)`` (kind ``other``); the canonical shapes launch the GEMM alone.
SHAKEDOWN_MEMSET_METHODS = (f8m.TENSOR_DYN, f8m.TENSOR_STATIC, "fp8_gemm_only_tensor")
# The Triton kernels each FP8 mode must launch under its quantizer kinds (the row kernel only for the row-wise mode).
QUANTIZER_KERNELS = {
    f8m.ROWWISE: {"fp8_quant": {f8m._fp8_row_kernel.fn.__name__}},
    f8m.TENSOR_DYN: {"fp8_quant": {f8m._fp8_tensor_kernel.fn.__name__}, "fp8_amax": {f8m._fp8_amax_kernel.fn.__name__}},
    f8m.TENSOR_STATIC: {"fp8_quant": {f8m._fp8_tensor_kernel.fn.__name__}},
}
PROFILE_ENTRY_KEYS = {"us", "launches", "count", "kind"}
PART_A_ROW_KEYS = {"m", "n", "k", "label", "checks", "errors", "plans", "williams_orders", "cuda_graph", "kernel_kinds",
                   "kernel_profile", "summary"}
PART_A_ERROR_KEYS = {**{m: {"rel_l2_vs_fp32_emulation", "rel_l2_vs_bf16_inputs_fp32_gemm"} for m in MODES},
                     **{m: {"rel_l2_vs_bf16_inputs_fp32_gemm"} for m in NVFP4_METHODS}}


def _validate_part_a_profile(r: dict, canonical: bool, where: str) -> None:
    """The raw CUPTI profile of every method: full kernel names that classify to their kind, positive counts that
    are whole multiples of ``PROFILE_REPS_A`` (a fixed graph launches every kernel in every replay, so no name holds
    a fraction of a replay), the per-call kind totals rebuilt from them, and the allowed kinds."""
    profile, kinds = r["kernel_profile"], r["kernel_kinds"]
    _require(isinstance(profile, dict) and list(profile) == list(PART_A_METHODS)
             and isinstance(kinds, dict) and list(kinds) == list(PART_A_METHODS), f"{where}: profiled methods")
    for m in PART_A_METHODS:
        p = profile[m]
        _require(isinstance(p, dict) and p and list(p) == sorted(p), f"{where}: {m} raw CUPTI profile")
        for name, e in p.items():
            _require(isinstance(name, str) and name.strip() and isinstance(e, dict) and set(e) == PROFILE_ENTRY_KEYS
                     and type(e["count"]) is int and e["count"] > 0 and e["count"] % PROFILE_REPS_A == 0
                     and type(e["launches"]) is float
                     and e["launches"] == e["count"] / PROFILE_REPS_A and _nonneg_float(e["us"])
                     and e["kind"] == kernel_kind(name) and (e["kind"] != "other" or name.startswith("Memset")),
                     f"{where}: {m} kernel {name[:60]!r}")
        _require(_strict_equal(kinds_of(p), kinds[m]), f"{where}: {m} kernel kinds differ from the raw CUPTI profile")
        required, optional = PART_A_KINDS[m]
        if not canonical and m in SHAKEDOWN_MEMSET_METHODS:
            optional = optional | {"other"}
        got = {k: _launches(kinds[m], k, PROFILE_REPS_A) for k in kinds[m]}
        _require(required <= set(got) <= required | optional
                 and all((1 <= v <= FP8_LAUNCHES_PER_GEMM[canonical]) if k == "fp8_gemm" else v == 1
                         for k, v in got.items()),
                 f"{where}: {m} kernels {got} (allowed: {sorted(required)} once, optional {sorted(optional)})")
        for kind, names in QUANTIZER_KERNELS.get(m, {}).items():
            launched = {n for n, e in p.items() if e["kind"] == kind}
            _require(launched == names, f"{where}: {m} launches {sorted(launched)} as {kind}, not {sorted(names)}")


def _validate_part_a(payload: dict) -> None:
    pa, protocol = payload["part_a"], payload["protocol"]
    t = protocol["timing"]
    _require(set(pa) == {"design", "l2_flush_bytes", "shapes", "summary"}
             and [[r["m"], r["n"], r["k"]] for r in pa["shapes"]] == protocol["part_a"]["shapes"], "part_a shapes")
    _require(pa["design"] == PART_A_DESIGN and type(pa["l2_flush_bytes"]) is int
             and pa["l2_flush_bytes"] == t["l2_flush_multiple"] * payload["meta"]["environment"]["l2_cache_bytes"] > 0,
             "part_a design and L2 flush size (l2_flush_multiple times the device L2 cache)")
    for r in pa["shapes"]:
        where = f"part_a ({r['m']},{r['n']},{r['k']})"
        _require(set(r) == PART_A_ROW_KEYS and _strict_equal(r["label"], PART_A_LABELS.get((r["m"], r["n"], r["k"]), "")),
                 f"{where}: record keys and shape label")
        want = {*(f"{m}_quantizer_equals_reference_bitwise" for m in MODES),
                *(f"{m}_graph_equals_eager_bitwise" for m in PART_A_METHODS)}
        _require(set(r["checks"]) == want and all(v is True for v in r["checks"].values()), f"{where}: checks")
        errors = r["errors"]
        _require(isinstance(errors, dict) and set(errors) == set(PART_A_ERROR_KEYS)
                 and all(isinstance(errors[m], dict) and set(errors[m]) == keys
                         and all(_nonneg_float(v) for v in errors[m].values())
                         for m, keys in PART_A_ERROR_KEYS.items()),
                 f"{where}: error records (finite non-negative relative L2 norms)")
        _require(all(errors[m]["rel_l2_vs_fp32_emulation"] <= 1e-2 for m in MODES), f"{where}: FP8 emulation error")
        _require(_strict_equal(r["plans"], {mode: f8m.quantizer_plan(r["m"], r["k"], mode) for mode in MODES}),
                 f"{where}: quantizer plans")
        c602._validate_timing(r["cuda_graph"], PART_A_METHODS, protocol["part_a"]["squares"], t["iters"],
                              t["wall_iters"], r["williams_orders"], where)
        _validate_part_a_profile(r, payload["canonical"], where)
        _close(summarize_part_a_row(r), r["summary"], f"{where}.summary")
    _close(part_a_summary(pa["shapes"]), pa["summary"], "part_a.summary")


def fidelity_consistent(f: dict) -> bool:
    """The bit count and the two error norms of an exact-reference record agree: no unequal bit means both norms are
    0, a positive error means some unequal bit, and the relative L2 is 0 exactly when the maximum difference is. A
    BF16 ``+0.0`` against ``-0.0`` differs in its bits only (``c602._mismatches``), so unequal bits with both norms
    0 are consistent."""
    unequal, rel, max_abs = f["unequal_logits"], f["exact_reference_rel_l2"], f["exact_reference_max_abs_diff"]
    return (rel == 0.0) == (max_abs == 0.0) and (unequal > 0 or max_abs == 0.0)


def _validate_part_c(payload: dict) -> None:
    c, protocol = payload["part_c"], payload["protocol"]
    t, pc, primary = protocol["timing"], protocol["part_c"], payload["fp8_mode_selection"]["primary"]
    methods = part_c_methods(protocol, primary)
    _require(set(c) == {"design", "models"} and c["design"] == PART_C_DESIGN and list(c["models"]) == list(pc["models"]),
             "part_c models differ")
    for name, row in c["models"].items():
        where = f"part_c {name}"
        config = asdict(PRESETS[name])
        _require(set(row) == PART_C_ROW_KEYS and _strict_equal(row["config"], config)
                 and row["batch"] == pc["models"][name] and row["tokens_per_call"] == row["batch"] * config["sequence_length"]
                 and row["primary_fp8_mode"] == primary, f"{where}: record")
        trained = name in protocol["presets"]
        schedules = payload["schedules"][name] if trained else proxy_schedules(protocol, payload["rankings"], name)
        _require(_strict_equal(row["schedules"], schedules), f"{where}: schedules")
        w = row["weights"]
        if trained:
            unit = next(u for u in payload["units"] if (u["preset"], u["seed"]) == (name, pc["trained_seed"]))
            _require(_strict_equal(w, {"kind": "trained_gptq", "seed": pc["trained_seed"],
                                       "checkpoint_sha256": unit["training"]["checkpoint_sha256"],
                                       "effective_weights_sha256": {f: x["effective_weights_sha256"]
                                                                    for f, x in unit["candidates"].items()},
                                       "tokens": TIMING_TOKENS["trained_gptq"]}),
                     f"{where}: the timed weights are not the scored checkpoint")
        else:
            _require(_strict_equal(w, {"kind": "random_rtn", "seed": protocol["seed"], "checkpoint_sha256": None,
                                       "effective_weights_sha256": None, "tokens": TIMING_TOKENS["random_rtn"]}),
                     f"{where}: latency-only weights")
        cells = [k for k in methods if k not in (*BF16_METHODS, AA_CONTROL)]
        want = {"bf16_graph_logits_equal_eager_bitwise", f"{AA_CONTROL}_logits_equal_eager_bitwise",
                *(f"{k}_graph_logits_equal_eager_bitwise" for k in cells)}
        _require(set(row["checks"]) == want and all(v is True for v in row["checks"].values()),
                 f"{where}: a bitwise logits check failed or is missing")
        parity = row["bf16_compiled_parity"]
        _require(isinstance(parity, dict) and set(parity) == {"logits_finite", "logits_numel",
                                                              "logits_rel_diff_vs_bf16_graph",
                                                              "logits_max_abs_diff_vs_bf16_graph"}
                 and parity["logits_finite"] is True and type(parity["logits_numel"]) is int
                 and parity["logits_numel"] == row["tokens_per_call"] * config["vocab_size"]
                 and _nonneg_float(parity["logits_rel_diff_vs_bf16_graph"])
                 and _nonneg_float(parity["logits_max_abs_diff_vs_bf16_graph"])
                 and (parity["logits_rel_diff_vs_bf16_graph"] == 0) == (parity["logits_max_abs_diff_vs_bf16_graph"] == 0)
                 and set(row["logits_rel_diff_vs_bf16"]) == {"bf16_compiled", *cells}
                 and all(_nonneg_float(x) for x in row["logits_rel_diff_vs_bf16"].values())
                 and row["logits_rel_diff_vs_bf16"]["bf16_compiled"] == parity["logits_rel_diff_vs_bf16_graph"]
                 and _finite_positive(row["compile_seconds"]), f"{where}: logits errors (finite, non-negative)")
        c602._validate_timing(row["timing"], methods, t["squares"], t["iters"], t["wall_iters"], row["williams_orders"],
                              where)
        kinds = row["kernel_kinds_per_forward"]
        _require(list(kinds) == methods, f"{where}: profiled methods")
        _validate_bf16_kernels(kinds["bf16_graph"], config, f"{where}/bf16_graph", PROFILE_REPS_C,
                               baseline=c6_03_part_c_bf16_graph(name) if payload["canonical"] else None)
        _require(_strict_equal(kinds[AA_CONTROL], kinds["bf16_graph"]),
                 f"{where}: the A/A repeat of bf16_graph launches other kernels than bf16_graph")
        _validate_bf16_kernels(kinds["bf16_compiled"], config, f"{where}/bf16_compiled", PROFILE_REPS_C, min_gemm=1)
        _require(set(row["census"]) == set(cells) == set(row["lt_fallback_layers"]), f"{where}: census cells")
        for key in cells:
            cell = parse_key(key)
            _require(_strict_equal(row["census"][key], expected_census(config, cell, schedules)), f"{where}/{key}: census")
            _validate_kernels(kinds[key], kinds["bf16_graph"], expected_kernels(config, row["tokens_per_call"], cell,
                                                                                schedules),
                              row["census"][key], f"{where}/{key}", PROFILE_REPS_C, canonical=payload["canonical"])
            _require(type(row["lt_fallback_layers"][key]) is int and row["lt_fallback_layers"][key] == 0,
                     f"{where}/{key}: cuBLASLt fallback")
        fidelity = row["exact_reference_fidelity"]
        _require(list(fidelity) == list(c603.UNSHARED_OF)
                 and all(isinstance(f, dict) and set(f) == FIDELITY_KEYS
                         and all(type(f[k]) is int and f[k] >= 0 for k in ("total_logits", "unequal_logits",
                                                                            "exact_shared_unequal_logits"))
                         and f["total_logits"] == parity["logits_numel"] and f["unequal_logits"] <= f["total_logits"]
                         and _nonneg_float(f["exact_reference_rel_l2"]) and _nonneg_float(f["exact_reference_max_abs_diff"])
                         and fidelity_consistent(f) and f["exact_shared_unequal_logits"] == 0
                         for f in fidelity.values()),
                 f"{where}: exact-reference fidelity (finite, non-negative errors)")
        _close(summarize_part_c_model(row, protocol), row["summary"], f"{where}.summary")


def _validate_study(payload: dict, canonical: bool) -> None:
    protocol = payload["protocol"]
    rankings, schedules, digest = frozen_schedules(protocol)
    _require(_strict_equal(payload["rankings"], rankings) and _strict_equal(payload["schedules"], schedules)
             and payload["schedules_sha256"] == digest, "rankings or schedules differ from the frozen ones")
    if canonical:
        _require(digest == FROZEN_SCHEDULES_SHA256, "the schedules are not the frozen C6-03 schedules")
    units = _validate_unit_identities(payload, canonical)
    _require(_strict_equal(payload["fp8_mode_selection"], select_primary(units, protocol, payload["part_a"]["summary"])),
             "the primary FP8 mode does not follow the pre-declared val.bin rule")
    _validate_calibration(payload, canonical)
    for u in units:
        _validate_unit(u, payload, canonical)
    _validate_seconds(payload)
    _validate_ledger(payload["scoring_ledger"], protocol)
    _validate_probes(payload["fp8_module_probes"])


SYNC_KEYS = ("sync_debug_error_raised", "host_syncs_in_region", "d2h_copies")


def _validate_probes(probes) -> None:
    """The ``fp8_module_probes`` record: its keys and probe shape, every mode and case, and ``sync_free``
    recomputed from its three observations."""
    _require(isinstance(probes, dict) and set(probes) == {"shape", "modes", "cases", "failures", "passed"}
             and _strict_equal(probes["shape"], list(PROBE_SHAPE)) and isinstance(probes["modes"], dict)
             and list(probes["modes"]) == list(MODES) and type(probes["cases"]) is int
             and probes["cases"] == len(MODES) * len(PROBE_KINDS) and _strict_equal(probes["failures"], [])
             and probes["passed"] is True, "FP8 module probes (record)")
    for mode, rec in probes["modes"].items():
        _require(isinstance(rec, dict) and set(rec) == {*PROBE_KINDS, "sync"}
                 and all(rec[k] is True for k in PROBE_KINDS), f"FP8 module probes: {mode} cases")
        sync = rec["sync"]
        _require(isinstance(sync, dict) and set(sync) == set(SYNC_KEYS)
                 and type(sync["sync_debug_error_raised"]) is bool
                 and _is_count(sync["host_syncs_in_region"]) and _is_count(sync["d2h_copies"]),
                 f"FP8 module probes: {mode} sync observations")
        free = (not sync["sync_debug_error_raised"] and sync["host_syncs_in_region"] == 0 and sync["d2h_copies"] == 0)
        _require(rec["sync_free"] is free, f"FP8 module probes: {mode} sync_free contradicts its observations {sync}")


def _validate_calibration(payload: dict, canonical: bool) -> None:
    """One train.bin calibration record per sequence length of the presets, with the protocol's draw (canonical:
    the record of the pinned C6-03 result, whose GPTQ weights this study reproduces)."""
    protocol, cal = payload["protocol"], payload["calibration"]
    seqs = sorted({str(PRESETS[p].sequence_length) for p in protocol["presets"]})
    _require(isinstance(cal, dict) and sorted(cal) == seqs, f"calibration records (sequence lengths {seqs})")
    for key, c in cal.items():
        _require(isinstance(c, dict) and set(c) == c503.CALIBRATION_KEYS
                 and all(type(c[k]) is int for k in ("seed", "sequences", "seq_len", "tokens"))
                 and c["split"] == "train" and c["seed"] == protocol["calibration_seed"]
                 and c["sequences"] == protocol["calibration_sequences"] and c["seq_len"] == int(key)
                 and c["tokens"] == c["sequences"] * c["seq_len"] > 0 and isinstance(c["starts"], list)
                 and len(c["starts"]) == c["sequences"] and all(type(x) is int and x >= 0 for x in c["starts"])
                 and c["starts"] == sorted(set(c["starts"])) and all(x % c["seq_len"] == 0 for x in c["starts"])
                 and c["starts"][-1] + c["seq_len"] <= payload["data"]["splits"]["train"]["tokens"],
                 f"calibration {key}: record (train.bin, the protocol's seed and sequence count)")
        _require(c["starts"] == calibration_starts(c["seed"], c["sequences"], c["seq_len"],
                                                   payload["data"]["splits"]["train"]["tokens"]),
                 f"calibration {key}: starts differ from the seeded draw of q.calibration_windows")
    if canonical:
        _require(_strict_equal(cal, _c6_03_result()["calibration"]), "calibration differs from the pinned C6-03 draw")


def calibration_starts(seed: int, sequences: int, seq_len: int, train_tokens: int) -> list[int]:
    """The window starts that ``q.calibration_windows`` draws from a train split of ``train_tokens`` tokens
    (the same generator and draw; no shard is read)."""
    available = train_tokens // seq_len
    _require(0 < sequences <= available, "calibration: more windows than the train split holds")
    rng = np.random.default_rng(seed)
    return [int(x) for x in np.sort(rng.choice(available, size=sequences, replace=False)) * seq_len]


def expected_split_reads(protocol: dict) -> tuple[dict, dict]:
    """Split reads of the ``SplitLedger`` at the freeze and at the end: the scorer and the calibration read each
    split once per sequence length (cached windows), a shakedown also reads train.bin once per trained checkpoint,
    and test.bin is read only after the freeze. Canonical: (1, 1, 0) and (1, 1, 1)."""
    seqs = len({PRESETS[p].sequence_length for p in protocol["presets"]})
    trained = len(protocol["presets"]) * len(protocol["seeds"]) if protocol["training"] is not None else 0
    at = {"train": seqs + trained, "val": seqs, "test": 0}
    return at, {**at, "test": seqs}


def _validate_ledger(ledger: dict, protocol: dict) -> None:
    """Scoring counts and split reads of the source record: train and val read before the freeze, test only after,
    each exactly as often as the protocol reads it (``expected_split_reads``)."""
    want = expected_scorings(protocol)
    _require(isinstance(ledger, dict) and set(ledger) == LEDGER_KEYS
             and all(type(ledger[k]) is int for k in ("val_scorings", "test_scorings", "frozen_after_val_scorings")),
             "scoring ledger keys")
    at, end = ledger["split_reads_at_freeze"], ledger["split_reads_end"]
    _require(all(isinstance(r, dict) and set(r) == set(READ_SPLITS)
                 and all(type(r[k]) is int and r[k] >= 0 for k in READ_SPLITS) for r in (at, end))
             and at["train"] >= 1 and at["val"] >= 1 and at["test"] == 0
             and end["train"] >= at["train"] and end["val"] >= at["val"] and end["test"] >= 1,
             "scoring ledger split reads (train and val before the freeze, test only after it)")
    _require(_strict_equal([at, end], list(expected_split_reads(protocol))),
             f"scoring ledger split reads {at} / {end} differ from the protocol's {expected_split_reads(protocol)}")
    _require(ledger["val_scorings"] == ledger["frozen_after_val_scorings"] == want["val"]
             and ledger["test_scorings"] == want["test"] and ledger["test_scored_only_after_freeze"] is True,
             "scoring ledger counts")


def validate_results(payload: dict, canonical: bool | None = None, output=None) -> dict:
    """Structure, provenance, hardware counts, split discipline and every derived number of a C6-04 result.

    Offline: it reads the payload, the pinned inputs (the C6-03 result gives the frozen schedules and the
    comparator rows) and git. It recomputes the schedules, the primary-mode choice, the analysis, the Pareto
    frontiers, the summary and the caveats, and checks every raw record against the model shapes. In a canonical
    result, every BF16 and BF16-tier NLL must equal the pinned C6-03 value exactly. It does not rerun GPU work.

    Checks added in schema v2 (the gaps of the v1 audit): the measured GPTQ digest of every family and seed, and its
    stored comparator copy, equal the pinned C6-03 digest (canonical); the raw Part A CUPTI profiles (full kernel
    names, positive whole counts, ``launches = count / reps``) rebuild the kind totals, and each method launches only
    its allowed kinds (``PART_A_KINDS``: no BF16 GEMM in an FP8 path); every error, norm and difference is a finite
    non-negative float; the calibration record has the protocol's draw (canonical: the C6-03 draw); the split reads
    of the source ledger record hold the freeze order; a canonical result lists every superseded opening.

    Commit 1b: the canonical prior openings are exactly the superseded and the aborted ones in log order
    (``meta.aborted_openings`` too); ``this_opening`` names the producer, its run hash, schedules and the
    independently recomputed primary mode; the Part C weights and the probe records are rebuilt key for key
    (``sync_free`` from its observations); each FP8 mode launches its own quantizer kernels; every kernel count is a
    positive whole number in its sampling unit; the canonical BF16 profiles equal the pinned C6-03 ones and the A/A
    repeat equals ``bf16_graph``; environment, telemetry, memory, data, Part A design, labels and L2 flush size,
    timing seconds, butterfly learning rate, Part C error pairs, the exact split reads and the calibration starts are
    checked; a canonical producer commit holds the pinned inputs. Files outside git (the test-access log, the
    aborted transcript, the checkpoints) are ``verify_external_evidence``'s.

    Commit 1c: ``canonical`` and ``shakedown`` must be Booleans (an integer ``1`` is refused, here and in the
    external-evidence checks, whose complete report holds exactly the expected IDs); a Part C exact-reference
    record may count signed-zero bit differences with both norms 0 (``fidelity_consistent``); ``l2_cache_bytes``
    is in ``run_config_hash``; a shakedown names each checkpoint by the producer's rule, keeps every checkpoint
    distinct and reads the pinned synthetic shards (``SYNTHETIC_SHARD_SHA256``); ``meta.argv`` is read with the
    startup grammar (``check_argv``); launch counts are exact in their sampling unit and every Part A kernel count
    is a multiple of ``PROFILE_REPS_A``; the environment fields have their primitive types, telemetry lies in the
    run's clock interval with a utilization percentage, and unit durations lie inside their part.
    """
    try:
        return _validate(payload, canonical, output)
    except (KeyError, TypeError, IndexError, AttributeError, StopIteration, ArithmeticError) as exc:
        raise ValueError(f"malformed result: {exc!r}") from exc


def _validate(payload: dict, canonical: bool | None, output) -> dict:
    _require(isinstance(payload, dict) and set(payload) == TOP_KEYS, "top-level keys differ")
    _require(_strict_equal([payload["schema_version"], payload["task"]], [SCHEMA_VERSION, TASK]), "schema or task")
    _require(canonical is None or type(canonical) is bool, "canonical flags: the requested mode must be a Boolean")
    recorded = _result_flags(payload)
    if canonical is None:
        canonical = recorded
    _require(recorded is canonical, "canonical flags: the result is not of the requested mode")
    _require(_strict_equal(payload["protocol"], CANONICAL if canonical else SHAKEDOWN), "protocol differs")
    _require(_strict_equal(payload["pinned_inputs"], PINNED_INPUTS) and PINNED_INPUTS == pinned_inputs(),
             "pinned inputs differ")
    _require_finite(payload, "result")
    _validate_meta(payload, canonical, output)
    _validate_part_a(payload)
    _validate_study(payload, canonical)
    _validate_data(payload, canonical)
    _validate_part_c(payload)
    a = analyze(payload)  # the checks below read the recomputed analysis, not the stored one
    _close(a, payload["analysis"], "analysis")
    _require(a["hardware_vs_emulation"]["passed"] is True, "hardware and emulation NLLs differ beyond the tolerance")
    _require(a["hardware"]["unintended_fallbacks"] == 0, "unintended fallbacks")
    if canonical:
        rep = a["c6_03_reproduction"]
        _require(rep["exact_rows"] > 0 and rep["exact_rows_equal"] == rep["exact_rows"],
                 "a BF16 or BF16-tier NLL differs from the pinned C6-03 value")
        _require(rep["max_abs_nll_difference_compiled"] <= rep["tolerance_compiled_nats"],
                 "compiled BF16 differs from C6-03 beyond the tolerance")
    _close(pareto(payload), payload["pareto"], "pareto")
    _close(summarize(payload), payload["summary"], "summary")
    _require(_strict_equal(payload["caveats"], caveats(payload)), "caveats differ")
    return payload


# ======================================================================================
# CLI
# ======================================================================================
class ArgvError(ValueError):
    """An argument list outside the driver's grammar (``check_argv``)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # raise instead of printing and exiting, for the validator
        raise ArgvError(message)


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument("--synthetic-shakedown", action="store_true",
                   help="synthetic shards and small models trained in the run (non-canonical)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--validate", type=Path, default=None, help="validate an existing result file and exit")
    p.add_argument("--silent", action="store_true")
    return p


OPTIONS = ("--synthetic-shakedown", "--output", "--validate", "--silent")


def check_argv(argv) -> argparse.Namespace:
    """The one argument grammar of the driver, shared by ``parse_args`` (startup) and the validator
    (``recorded_args``): ``--validate PATH`` alone (``--silent`` allowed); ``--synthetic-shakedown`` with one
    ``--output PATH`` (``--output=PATH`` too; a non-blank path outside the reserved pattern) and at most
    ``--silent``; the canonical run with no argument. No option may repeat. Raises ``ArgvError``.

    The namespace keeps ``argv``; the canonical output path is set by ``parse_args``, not here."""
    if not (isinstance(argv, list) and all(type(x) is str for x in argv)):
        raise ArgvError("the argument list must be a list of strings")
    if any(a in ("-h", "--help") for a in argv):
        raise ArgvError("--help is not a run")
    args = build_parser().parse_args(argv)
    args.argv = list(argv)
    for option in OPTIONS:
        if sum(a == option or a.startswith(option + "=") for a in argv) > 1:
            raise ArgvError(f"{option} is given more than once")
    if args.validate is not None:
        if args.synthetic_shakedown or args.output is not None:
            raise ArgvError("--validate takes no other option")
    elif args.synthetic_shakedown:
        if args.output is None or args.output.name in ("", ".", "..") or str(args.output).startswith("-"):
            raise ArgvError("--synthetic-shakedown needs --output (a non-canonical path)")
        if reserved(args.output):
            raise ArgvError(f"{args.output.name} matches the reserved {RESERVED_PATTERN}: a shakedown never writes it")
    elif args.output is not None or args.silent:
        raise ArgvError("the canonical run takes no options; it writes " + RESULT_REPO_PATH)
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in argv):
        build_parser().parse_args(["--help"])  # prints the usage and exits
    try:
        args = check_argv(argv)
    except ArgvError as exc:
        raise SystemExit(str(exc)) from None
    if args.validate is None and not args.synthetic_shakedown:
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
