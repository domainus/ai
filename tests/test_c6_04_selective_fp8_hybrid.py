"""Checks for Cycle 6 C6-04: native Blackwell FP8 (W8A8) layers and the selective FP8+W4A4 hybrid study.

Module tests check ``fp8_blackwell`` against its PyTorch reference bit for bit (codes and scales of the three modes),
its GEMM against FP32 emulation, the layout guards (strided, transposed, negated, subclass, shadowed and misplaced
buffers), ``load_state_dict`` (in place for healthy buffers so captured CUDA graphs replay the loaded weights,
repairs of damaged buffers, refusal of silent casts), dtype and device conversions, sync freedom, CUPTI kernel kinds,
concurrent streams and the module census. Driver tests cover the cells, the frozen C6-03 schedules, the retention and
primary-mode rules, the kernel and census expectations, the CLI and writer guards, the validator (on a shakedown run,
with tampering probes) and the committed canonical result, whose SHA-256 and producer commit are pinned here.

Schema v2 regressions (GPT 6.2 Astra audit of v1, ``audits/AUDIT_cycle6_c6_04_gpt62_astra.md``): unaligned weight
bytes, strict and non-strict cross-mode loads with a captured graph, lazy neg views of the input and of a static
scale, aliased, transposed, offset and mixed-device buffers, a missing byte buffer, the guard order before a reshape,
a dynamic ``input_scale`` shadow, row-wise K = 0, and the validator probes (GPTQ digest, raw CUPTI profile, BF16 GEMM
injection, negative norms, calibration, split reads), canonical ones on the superseded v1 result from git.

Commit 1b regressions (GPT 6.2 Astra pre-regeneration CPU audit): every pure test runs without a GPU
(``CUDA_VISIBLE_DEVICES=""``); ``needs_fp8`` marks only the tests that launch CUDA, Triton or Blackwell kernels. CPU
layers cover aliasing under ``assign=True`` and ``assign=False``, meta, sparse and nested tensors, the exact PyTorch
key rules (dotted keys, ``_extra_state``, load pre-hooks, a nested model), registry damage, an invalid mode, atomic
dtype-safe conversions, empty axes, the emulator contract, the static-scale guard and ``fp8_layers``. Driver tests
cover the ordered opening contract (the aborted 55b784a receipt, the exact log prefix, the locked append, the
transcript and v1 blob cross-checks, prefix-only parsing), and the validator on an in-memory adaptation of the v1
canonical result to the current schema (``v3_canonical``) with mutation probes that each check the expected message
after the unmutated fixture validates.

Commit 1c regressions (GPT 6.2 Astra CPU re-check): the shakedown mutation probes run on a CPU-built shakedown
result (``build_cpu_shakedown``; a real GPU shakedown is one ``needs_fp8`` test) and each probe must change the
result. New checks: signed-zero BF16 logits through the real bit comparator, Boolean ``canonical`` / ``shakedown``
flags and exact evidence IDs, a profiler stand-in where a 100 us flush and 1 us same-name kernels of the replay meet,
the L2 size in the run hash and the preflight, shakedown checkpoint names and distinctness, the regenerated synthetic
shard digests, one argv grammar for startup and validator, exact launch counts, environment types, telemetry and
duration bounds, subclass buffers and a failing ``set_extra_state`` in ``FP8Linear`` loads, partial-cast callbacks
in ``_apply``, and the retained-artifact check before and after the canonical run.

Schema v3 regressions (GPT 6.2 Astra v2 RTX 5080 audit, ``hooks_v2.py``): a load pre-hook that appends to
``error_msgs`` (with and without a key migration), or under a strict load to ``missing_keys`` / ``unexpected_keys``,
leaves the layer, its pointers, a captured graph and eager output unchanged for both ``assign`` settings, while an
earlier sibling's error does not veto the layer and a clean migration still loads; a failing ``set_extra_state`` that
transposes, rebinds (``set_``, ``.data =``), resizes or unsqueezes a buffer, or transposes an ``expand()`` or
inference buffer, is rolled back on the same objects and pointers of the destination and of an assigned source. The
driver pins the 3-line chronological log prefix (70f438b, 55b784a, f36cb60; 789 bytes) and both superseded
receipts (db60660, 1c8ab9a), and ``external_evidence_complete`` returns ``False`` for a malformed status.
"""

import copy
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import warnings
import weakref
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()
FP8_HW = CUDA and torch.cuda.get_device_capability() >= (12, 0)
needs_fp8 = pytest.mark.skipif(not FP8_HW, reason="needs a Blackwell sm_120+ GPU (native FP8 and NVFP4 GEMMs)")

# Pure Python imports: no GPU is needed to import the layer, the driver or its validator.
from research.polar_opt.harness_tier2_lm import Transformer  # noqa: E402
from research.quant_ptq import bench_c5_02_isoloss_ptq_mitigation as c502  # noqa: E402
from research.quant_ptq import bench_c5_03_nvfp4_120m_fusion as c503  # noqa: E402
from research.quant_ptq import bench_c6_03_selective_mixed_precision as c603  # noqa: E402
from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b  # noqa: E402
from research.quant_ptq import bench_nvfp4_e2e as e2e  # noqa: E402
from research.quant_ptq import fp8_blackwell as f8m  # noqa: E402
from research.quant_ptq import micro_rotated_ptq as q  # noqa: E402
from research.quant_ptq import rotated_qat as rq  # noqa: E402
from research.quant_ptq import selective_nvfp4_blackwell as sel  # noqa: E402

CANONICAL_RESULT = ROOT / "results" / "cycle6_c6_04_selective_fp8_hybrid.json"
# The canonical result and its producer commit. ``None`` only in the producer commit itself, before the canonical run
# (the result file does not exist there); the result commit pins both.
CANONICAL_SHA256 = None
CANONICAL_PRODUCER = None
C6_03_SCHEDULES_SHA256 = "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216"


def _bits(a, b_):
    return c503._bitwise_equal(a, b_)


def _codes_equal(a, b_):
    return torch.equal(a.view(torch.uint8), b_.view(torch.uint8))


def _input(M, K, seed=0, dtype=torch.bfloat16, scale=2.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = torch.rand(M, 1, generator=g, device="cuda") * 4  # rows of different magnitude
    return (torch.randn(M, K, generator=g, device="cuda") * rows * scale).to(dtype)


def _layer(mode, N=256, K=512, seed=1, x=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    W = torch.randn(N, K, generator=g, device="cuda") * 0.02
    scale = f8m.static_scale((x if x is not None else _input(64, K)).float().abs().amax()) \
        if mode in f8m.STATIC_MODES else None
    return f8m.FP8Linear.from_weight(W, mode, scale), W


# ======================================================================================
# fp8_blackwell: numerics
# ======================================================================================
@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
@pytest.mark.parametrize("M,K", [(1, 16), (7, 96), (16, 4096), (128, 768), (1024, 1408), (300, 2048), (64, 8192),
                                 (5, 11264), (1024, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_quantizer_equals_the_reference_bit_for_bit(mode, M, K, dtype):
    x = _input(M, K, seed=M + K, dtype=dtype)
    x[0] = 0  # an all-zero row keeps zero codes and the floor scale
    scale = f8m.static_scale(x.float().abs().amax() * 0.7) if mode in f8m.STATIC_MODES else None  # saturates
    codes, s = f8m.quantize_activation(x, mode, scale)
    want_codes, want_s = f8m.quantize_activation_ref(x, mode, scale)
    assert codes.dtype == f8m.FP8 and _codes_equal(codes, want_codes) and _bits(s, want_s)
    assert s.shape == ((M, 1) if mode == f8m.ROWWISE else ())
    if mode == f8m.ROWWISE:
        assert s[0].item() == pytest.approx(f8m.MIN_AMAX / f8m.FP8_MAX)


@needs_fp8
def test_reference_rule_is_ieee_division_and_saturation():
    x = torch.tensor([[1.0, -3.0, 448.0 * 3, 0.0]], device="cuda")
    scale = f8m.scale_of(torch.tensor(3.0, device="cuda"))
    assert scale.item() == torch.tensor(3.0 / 448.0, dtype=torch.float32).item()  # FP32 IEEE quotient
    codes = f8m.codes_of(x, scale)
    assert codes.float()[0, 2].item() == 448.0 and codes.float()[0, 1].item() == -448.0  # clamp, no NaN
    assert f8m.scale_of(torch.zeros((), device="cuda")).item() == pytest.approx(f8m.MIN_AMAX / 448.0)
    W = torch.randn(32, 64, device="cuda")
    codes, scales = f8m.quantize_weight(W, rowwise=True)
    assert scales.shape == (32,) and _bits(scales, f8m.scale_of(W.abs().amax(1)))
    assert _codes_equal(codes, f8m.codes_of(W, scales[:, None]))
    codes, scale = f8m.quantize_weight(W, rowwise=False)
    assert scale.shape == () and _codes_equal(codes, f8m.codes_of(W, f8m.scale_of(W.abs().amax())))


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
@pytest.mark.parametrize("M,N,K", [(16, 4096, 4096), (1024, 512, 1408), (1024, 1408, 512), (7, 96, 96)])
def test_forward_matches_fp32_emulation(mode, M, N, K):
    x = _input(M, K, seed=3)
    layer, W = _layer(mode, N, K, x=x)
    out, emu = layer(x), f8m.EmulatedFP8Linear(layer)(x)
    rel = ((out.float() - emu.float()).norm() / emu.float().norm()).item()
    ref = x.float() @ W.T
    err = ((out.float() - ref).norm() / ref.norm()).item()
    assert out.dtype == torch.bfloat16 and out.shape == (M, N)
    assert rel < 2e-3 and err < 0.06  # BF16 output rounding; E4M3 has three mantissa bits
    x3 = x.reshape(1, M, K)
    assert _bits(layer(x3), out.reshape(1, M, N))


@needs_fp8
def test_static_scale_saturates_and_dynamic_modes_follow_the_input():
    x = _input(64, 512)
    layer, _ = _layer(f8m.TENSOR_STATIC, x=x)
    big = x * 100
    codes, _ = layer.quantize_input(big)
    assert codes.float().abs().max().item() == 448.0  # saturated, finite
    assert torch.isfinite(layer(big).float()).all()
    for mode in (f8m.ROWWISE, f8m.TENSOR_DYN):
        dyn, _ = _layer(mode)
        a, b_ = dyn(x), dyn(x * 1024)  # a power of two: the dynamic scale absorbs it exactly
        assert _bits((a.float() * 1024).to(torch.bfloat16), b_)


@needs_fp8
def test_rowwise_scales_follow_each_row():
    x = _input(32, 512)
    x[5] *= 1000
    codes, s = f8m.quantize_activation(x, f8m.ROWWISE)
    assert s[5].item() > 100 * s[4].item() and codes.float()[4].abs().max().item() > 100


# ======================================================================================
# fp8_blackwell: module contract
# ======================================================================================
@needs_fp8
def test_constructor_and_input_checks():
    W = torch.randn(64, 64, device="cuda")
    with pytest.raises(ValueError, match="multiples of 16"):
        f8m.FP8Linear.from_weight(torch.randn(64, 40, device="cuda"), f8m.ROWWISE)
    with pytest.raises(ValueError, match="needs input scale"):
        f8m.FP8Linear.from_weight(W, f8m.TENSOR_STATIC)
    with pytest.raises(ValueError, match="has no input scale"):
        f8m.FP8Linear.from_weight(W, f8m.TENSOR_DYN, torch.tensor(0.1, device="cuda"))
    with pytest.raises(ValueError, match="unknown FP8 mode"):
        f8m.FP8Linear.from_weight(W, "fp8_blockwise")
    with pytest.raises(ValueError, match="no bias"):
        f8m.FP8Linear.from_linear(nn.Linear(64, 64, device="cuda"), f8m.ROWWISE)
    layer = f8m.FP8Linear.from_weight(W, f8m.ROWWISE)
    with pytest.raises(ValueError, match="CUDA"):
        layer(torch.randn(4, 64))
    with pytest.raises(ValueError, match="CUDA"):
        layer(torch.ones(4, 64, device="cuda", dtype=torch.int32))
    empty = layer(torch.randn(0, 64, device="cuda", dtype=torch.bfloat16))
    assert empty.shape == (0, 64) and empty.dtype == torch.bfloat16
    strided = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)[:, ::2]
    assert _bits(layer(strided), layer(strided.contiguous()))  # a strided input is copied, not misread
    with pytest.raises(ValueError, match="contiguous"):
        f8m.quantize_activation(strided, f8m.ROWWISE)
    assert {"mode=fp8_rowwise_dyn", "in=64"} <= set(layer.extra_repr().replace(",", "").split())


def _views(t):
    """Equal-valued buffers in a layout the kernels cannot read: padded, transposed or a Parameter subclass."""
    out = {}
    if t.dim() == 2:
        wide = torch.zeros(t.shape[0], 2 * t.shape[1], dtype=t.dtype, device=t.device)
        wide[:, ::2] = t
        out["padded"] = wide[:, ::2]
        out["transposed"] = t.t().contiguous().t()
    elif t.dim() == 1:
        wide = torch.zeros(2 * t.shape[0], dtype=t.dtype, device=t.device)
        wide[::2] = t
        out["padded"] = wide[::2]
    out["parameter"] = nn.Parameter(t.clone(), requires_grad=False)
    return out


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
def test_layout_guards_refuse_damaged_buffers_before_any_launch(mode):
    x = _input(16, 512)
    layer, _ = _layer(mode, x=x)
    want = layer(x)
    for name in ("weight_bytes", "weight_scale", "input_scale"):
        current = layer._buffers.get(name)
        if current is None:
            continue
        for label, view in _views(current).items():
            fresh = copy.deepcopy(layer)
            fresh._buffers[name] = view
            assert not fresh.buffers_valid(), (name, label)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                with pytest.raises(RuntimeError, match="contiguous row-major"):
                    fresh(x)
                torch.cuda.synchronize()
            assert not [e for e in prof.events() if e.device_type.name == "CUDA"], (name, label)
            fresh.load_state_dict(layer.state_dict())  # a load repairs the layout
            assert fresh.buffers_valid() and _bits(fresh(x), want), (name, label)
    shadowed = copy.deepcopy(layer)
    shadowed.__dict__["weight_scale"] = shadowed.weight_scale.clone()  # a plain attribute hides the buffer
    assert not shadowed.buffers_valid()
    wrong = copy.deepcopy(layer)
    wrong._buffers["weight_scale"] = wrong.weight_scale.double()
    assert not wrong.buffers_valid()
    if mode not in f8m.STATIC_MODES:
        extra = copy.deepcopy(layer)
        extra._buffers["input_scale"] = torch.tensor(0.1, device="cuda")
        assert not extra.buffers_valid()


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
def test_inplace_load_keeps_storage_and_captured_graphs_replay_the_new_weights(mode):
    x = _input(128, 512)
    layer, _ = _layer(mode, x=x, seed=1)
    other, _ = _layer(mode, x=x * 3, seed=2)
    layer(x)
    res = {}
    replay = e2e.capture(lambda: res.__setitem__("y", layer(x)))
    ptrs = {n: t.data_ptr() for n, t in layer.named_buffers()}
    layer.load_state_dict(other.state_dict())
    assert {n: t.data_ptr() for n, t in layer.named_buffers()} == ptrs
    replay()
    assert _bits(res["y"], other(x))
    for strict in (True, False):
        layer.load_state_dict(other.state_dict(), strict=strict)
        assert {n: t.data_ptr() for n, t in layer.named_buffers()} == ptrs


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_static"])
def test_load_repairs_inference_subclass_and_misplaced_buffers(mode):
    x = _input(32, 512)
    with torch.inference_mode():
        frozen, _ = _layer(mode, x=x, seed=4)
    assert frozen.weight_bytes.is_inference() and frozen.buffers_valid()
    with torch.inference_mode():
        out = frozen(x)  # inference-tensor buffers are readable
    source, _ = _layer(mode, x=x, seed=5)
    frozen.load_state_dict(source.state_dict())  # outside inference mode: repaired, then copied
    assert not frozen.weight_bytes.is_inference() and _bits(frozen(x), source(x)) and out.shape == (32, 256)
    moved = copy.deepcopy(source)
    moved._buffers["weight_scale"] = moved.weight_scale.cpu()  # another device than weight_bytes
    assert not moved.buffers_valid()
    moved.load_state_dict(source.state_dict())
    assert moved.weight_scale.is_cuda and _bits(moved(x), source(x))


@needs_fp8
@pytest.mark.parametrize("strict", [True, False])
def test_load_refuses_silent_casts_before_any_buffer_changes(strict):
    layer, _ = _layer(f8m.TENSOR_STATIC)
    before = {n: t.clone() for n, t in layer.named_buffers()}
    state = layer.state_dict()
    bad = [("weight_bytes", state["weight_bytes"].float()), ("weight_bytes", state["weight_bytes"].view(f8m.FP8)),
           ("weight_scale", state["weight_scale"].bfloat16()), ("input_scale", state["input_scale"].reshape(1)),
           ("weight_bytes", state["weight_bytes"][:, :256])]
    for name, value in bad:
        with pytest.raises(ValueError, match="no silent cast"):
            layer.load_state_dict({**state, name: value}, strict=strict)
        assert all(torch.equal(before[n], t) for n, t in layer.named_buffers())
    rowwise, _ = _layer(f8m.ROWWISE)
    with pytest.raises(ValueError, match="no silent cast"):  # a per-tensor scale into a row-wise layer
        rowwise.load_state_dict({**rowwise.state_dict(), "weight_scale": state["weight_scale"]})
    dyn, _ = _layer(f8m.TENSOR_DYN)
    with pytest.raises(RuntimeError, match="Unexpected key"):  # a static state dict into a dynamic layer
        dyn.load_state_dict(state)
    with pytest.raises(RuntimeError, match="Missing key"):
        layer.load_state_dict({k: v for k, v in state.items() if k != "input_scale"})


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
def test_dtype_and_device_conversions_keep_the_fp32_scales_and_fp8_bytes(mode):
    x = _input(16, 512)
    layer, _ = _layer(mode, x=x)
    want = layer(x)
    for convert in (lambda m: m.to(torch.bfloat16), lambda m: m.half(), lambda m: m.float(), lambda m: m.double()):
        convert(layer)
        assert layer.weight_scale.dtype == torch.float32 and layer.weight_bytes.dtype == torch.uint8
        assert layer.input_scale is None or layer.input_scale.dtype == torch.float32
        assert _bits(layer(x), want)
    layer.to("cpu")
    assert all(t.device.type == "cpu" for t in layer.buffers())
    layer.to("cuda")
    assert layer.buffers_valid() and _bits(layer(x), want)
    emu = f8m.EmulatedFP8Linear(layer).to(torch.bfloat16)
    assert emu.weight_values.dtype == torch.float32


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
def test_forward_is_sync_free_and_graph_replays_are_exact(mode):
    x = _input(256, 1408)
    layer, _ = _layer(mode, N=512, K=1408, x=x)
    record = b._sync_free(lambda: layer(x))
    assert record == {"sync_debug_error_raised": False, "host_syncs_in_region": 0, "d2h_copies": 0}
    static, res = x.clone(), {}
    replay = e2e.capture(lambda: res.__setitem__("y", layer(static)))
    g = torch.Generator(device="cuda").manual_seed(9)
    for factor in (1.0, 1e-3, 50.0):
        static.copy_(torch.randn(256, 1408, generator=g, device="cuda") * factor)
        replay()
        assert _bits(res["y"], layer(static))


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"])
def test_cupti_kernels_are_fp8_gemms_and_the_declared_quantizer_launches(mode):
    x = _input(1024, 1408)
    layer, _ = _layer(mode, N=512, K=1408, x=x)
    counts = b.kernel_counts(layer, x)
    per = f8m.KERNELS_PER_MODE[mode]
    assert counts == {"fp8_gemm": 1, "fp8_quant": per["fp8_quant"], **({"fp8_amax": 1} if per["fp8_amax"] else {})}
    assert f8m.quantizer_plan(1024, 1408, mode)["launches"] == per["fp8_quant"] + per["fp8_amax"]


def test_kernel_kind_classifier():
    assert b.kernel_kind("nvjet_sm120_qqtst_mma_128x64x64_8_64x32x64_tmaAB_bz_TNNN") == "fp8_gemm"
    assert b.kernel_kind("_ZN7cutlass13device_kernelI" + "x" * 300 + "float_e4m3_t") == "fp8_gemm"
    assert b.kernel_kind("sm89_xmma_gemm_e4m3bf16_e4m3f32_f32_tn_n_tilesize32x64x64") == "fp8_gemm"
    assert b.kernel_kind("cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_ue4m3xe2m1_f32") == "fp4_gemm"
    assert b.kernel_kind("void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn>") == "gemm"
    assert b.kernel_kind("nvjet_sm120_tst_mma_128x64") == "gemm"
    assert b.kernel_kind("_fp8_row_kernel") == b.kernel_kind("_fp8_tensor_kernel") == "fp8_quant"
    assert b.kernel_kind("_fp8_amax_kernel") == "fp8_amax"
    assert b.kernel_kind("Memcpy DtoD (Device -> Device)") == "memcpy"


@needs_fp8
def test_concurrent_streams_give_the_same_bits():
    x = _input(512, 1408)
    layer, _ = _layer(f8m.TENSOR_DYN, N=512, K=1408)
    want = layer(x)
    a, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(s2):
        torch.cuda._sleep(50_000_000)
        slow = layer(x)
    with torch.cuda.stream(a):
        fast = layer(x)
    torch.cuda.synchronize()
    assert _bits(slow, want) and _bits(fast, want)


def _model(layers=2, width=64, hidden=192, device="cuda"):
    from research.polar_opt import harness_tier2_real as h
    config = h.ModelConfig(vocab_size=128, width=width, layers=layers, heads=4, hidden=hidden, sequence_length=32,
                           micro_batch=2, grad_accum=1)
    torch.manual_seed(0)
    with torch.device(device):
        return Transformer(config).to(torch.bfloat16).eval(), config


@needs_fp8
def test_module_census_counts_valid_fp8_layers_per_mode():
    from research.quant_ptq import micro_rotated_ptq as q
    model, config = _model()
    linears = dict(q.quantized_linears(model))
    layers = f8m.fp8_layers(linears, f8m.ROWWISE)
    names = sorted(linears)
    e2e._swap(model, {names[0]: layers[names[0]], names[1]: f8m.EmulatedFP8Linear(layers[names[1]])})
    census = f8m.module_census(model)
    assert census["fp8_modules"] == 1 and census["fp8_emulated_modules"] == 1 and census["other_modules"] == 0
    assert census["fp8_modes"] == {f8m.ROWWISE: 1, f8m.TENSOR_DYN: 0, f8m.TENSOR_STATIC: 0}
    assert census["bf16_block_linears"] == 5 * config.layers - 2
    layers[names[0]]._buffers["weight_scale"] = _views(layers[names[0]].weight_scale)["padded"]
    census = f8m.module_census(model)
    assert census["fp8_modules"] == 0 and census["other_modules"] == 1  # an invalid FP8 layer is not counted as FP8
    with pytest.raises(ValueError, match="input scale for every layer"):
        f8m.fp8_layers(linears, f8m.TENSOR_STATIC, {})


@needs_fp8
def test_calibrated_static_scales_cover_the_calibration_inputs():
    model, config = _model()
    windows = torch.randint(0, 128, (4, 32)).numpy()
    names = sel.layer_names(config.layers)
    amax = f8m.calibrate_input_amax(model, names, windows, 2, torch.device("cuda"))
    seen = {}
    hooks = [dict(model.named_modules())[n].register_forward_pre_hook(
        lambda m, i, n=n: seen.__setitem__(n, max(seen.get(n, 0.0), i[0].float().abs().max().item()))) for n in names]
    with torch.inference_mode():
        for first in range(0, 4, 2):
            model(torch.from_numpy(windows[first:first + 2]).cuda())
    for hook in hooks:
        hook.remove()
    assert all(amax[n].item() == pytest.approx(seen[n], rel=0, abs=0) for n in names)
    assert set(amax) == set(names) and all(a.dtype == torch.float32 for a in amax.values())


# ======================================================================================
# fp8_blackwell: schema v2 regressions (the v1 audit probes)
# ======================================================================================
MODES3 = ["fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static"]


def _cuda_launches(fn):
    """CUDA kernels and copies that ``fn`` launches (``fn`` may raise)."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        try:
            fn()
        except (RuntimeError, ValueError):
            pass
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


def _snapshot(layer):
    return {n: (t.clone(), t.data_ptr()) for n, t in layer.named_buffers()}


def _unchanged(layer, snap):
    now = dict(layer.named_buffers())
    return set(now) == set(snap) and all(torch.equal(now[n], v) and now[n].data_ptr() == ptr
                                         for n, (v, ptr) in snap.items())


def _offset(t, nbytes=1):
    """An equal-valued copy of ``t`` whose first byte sits ``nbytes`` past an allocation (unaligned)."""
    raw = torch.empty(t.numel() * t.element_size() + nbytes, dtype=torch.uint8, device=t.device)
    return raw[nbytes:].view(t.dtype).view(t.shape).copy_(t)  # ``nbytes``: a multiple of the element size


@needs_fp8
@pytest.mark.parametrize("mode", MODES3)
def test_unaligned_weight_bytes_are_refused_counted_repaired_and_never_assigned(mode):
    x = _input(16, 512)
    layer, _ = _layer(mode, x=x)
    want, state = layer(x), {k: v.clone() for k, v in layer.state_dict().items()}
    damaged = copy.deepcopy(layer)
    damaged._buffers["weight_bytes"] = _offset(layer.weight_bytes)
    assert damaged.weight_bytes.data_ptr() % 16 == 1 and damaged.weight_bytes.is_contiguous()
    assert not damaged.buffers_valid()
    assert _cuda_launches(lambda: damaged(x)) == []  # refused before the TMA / cuBLASLt launch
    with pytest.raises(RuntimeError, match="contiguous row-major"):
        damaged(x)
    damaged.load_state_dict(state)  # assign=False: fresh aligned storage, then the copy
    assert damaged.buffers_valid() and damaged.weight_bytes.data_ptr() % 16 == 0 and _bits(damaged(x), want)
    target = copy.deepcopy(layer)
    snap = _snapshot(target)
    with pytest.raises(ValueError, match="assign=True"):
        target.load_state_dict({**state, "weight_bytes": _offset(state["weight_bytes"])}, assign=True)
    assert _unchanged(target, snap) and target.buffers_valid()
    if mode == f8m.ROWWISE:  # a row-wise weight scale is a GEMM operand too (16 bytes)
        scale = copy.deepcopy(layer)
        scale._buffers["weight_scale"] = _offset(layer.weight_scale, 4)
        assert scale.weight_scale.data_ptr() % 16 == 4 and not scale.buffers_valid()


@needs_fp8
def test_module_census_counts_an_unaligned_fp8_layer_as_other():
    from research.quant_ptq import micro_rotated_ptq as q
    model, _ = _model()
    linears = dict(q.quantized_linears(model))
    name = sorted(linears)[0]
    layer = f8m.FP8Linear.from_linear(linears[name], f8m.ROWWISE)
    layer._buffers["weight_bytes"] = _offset(layer.weight_bytes)
    e2e._swap(model, {name: layer})
    census = f8m.module_census(model)
    assert census["fp8_modules"] == 0 and census["other_modules"] == 1


def _identity(mode, sign=1.0):
    w = torch.eye(64, device="cuda") * sign
    return f8m.FP8Linear.from_weight(w, mode, torch.tensor(0.1, device="cuda") if mode in f8m.STATIC_MODES else None)


@needs_fp8
@pytest.mark.parametrize("dst,src", [("fp8_tensor_dyn", "fp8_tensor_static"), ("fp8_tensor_static", "fp8_tensor_dyn")])
@pytest.mark.parametrize("assign", [False, True])
def test_strict_cross_mode_load_raises_without_changing_the_layer_or_its_graph(dst, src, assign):
    x = torch.ones(17, 64, device="cuda")
    layer, other = _identity(dst), _identity(src, -1.0)
    layer(x)
    out = {}
    graph = e2e.capture(lambda: out.update(y=layer(x)))
    graph()
    assert out["y"][0, 0].item() == 1.0
    snap = _snapshot(layer)
    with pytest.raises(RuntimeError, match="Unexpected key|Missing key"):
        layer.load_state_dict(other.state_dict(), strict=True, assign=assign)
    graph()
    assert out["y"][0, 0].item() == 1.0 and _unchanged(layer, snap) and layer.buffers_valid()
    # the same inside a model: the layer's own keys decide, under the model's strict flag
    model = nn.Sequential(nn.Identity(), _identity(dst))
    held = _snapshot(model[1])
    with pytest.raises(RuntimeError, match="Unexpected key|Missing key"):
        model.load_state_dict({f"1.{k}": v for k, v in other.state_dict().items()}, assign=assign)
    assert _unchanged(model[1], held)


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
def test_non_strict_cross_mode_load_loads_the_shared_keys_and_reports_the_rest(assign):
    x = torch.ones(17, 64, device="cuda")
    dyn, static = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_STATIC, -1.0)
    keys = dyn.load_state_dict(static.state_dict(), strict=False, assign=assign)
    assert keys.missing_keys == [] and keys.unexpected_keys == ["input_scale"]  # ignored
    assert dyn.input_scale is None and dyn.buffers_valid() and dyn(x)[0, 0].item() == -1.0
    static = _identity(f8m.TENSOR_STATIC)
    kept = static.input_scale.clone()
    keys = static.load_state_dict(_identity(f8m.TENSOR_DYN, -1.0).state_dict(), strict=False, assign=assign)
    assert keys.missing_keys == ["input_scale"] and keys.unexpected_keys == []
    assert torch.equal(static.input_scale, kept) and static.buffers_valid() and static(x)[0, 0].item() == -1.0
    snap = _snapshot(static)  # a wrong dtype is refused before any change, strict or not
    bad = {**_identity(f8m.TENSOR_STATIC).state_dict()}
    bad["input_scale"] = bad["input_scale"].half()
    with pytest.raises(ValueError, match="no silent cast"):
        static.load_state_dict(bad, strict=False, assign=assign)
    assert _unchanged(static, snap)


@needs_fp8
@pytest.mark.parametrize("mode", MODES3)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_lazy_neg_views_quantize_and_multiply_as_materialized_inputs(mode, dtype):
    x = _input(17, 512, dtype=dtype)
    layer, _ = _layer(mode, x=x)
    neg = torch._neg_view(x)
    assert neg.is_neg() and neg.is_contiguous()
    codes, scale = f8m.quantize_activation(neg, mode, layer.input_scale)
    want_codes, want_scale = f8m.quantize_activation_ref(-x, mode, layer.input_scale)
    assert _codes_equal(codes, want_codes) and _bits(scale, want_scale)
    assert _bits(layer(neg), layer(-x)) and _bits(layer(torch._neg_view(-x).reshape(1, 17, 512))[0], layer(x))
    assert f8m._resolved(x) is x  # an ordinary input: no copy
    if mode in f8m.STATIC_MODES:  # a logically positive static scale stored as a neg view of its negation
        lazy = torch._neg_view(-layer.input_scale)
        codes, scale = f8m.quantize_activation(x, mode, lazy)
        want_codes, want_scale = f8m.quantize_activation_ref(x, mode, layer.input_scale)
        assert _codes_equal(codes, want_codes) and _bits(scale, want_scale)
        ref_codes, _ = f8m.quantize_activation_ref(x, mode, lazy)
        assert _codes_equal(codes, ref_codes)
        built = f8m.FP8Linear(layer.weight_fp8, torch._neg_view(-layer.weight_scale), mode=mode, input_scale=lazy)
        assert built.buffers_valid() and _bits(built(x), layer(x))


def _assign_damage(layer, state):
    """State dicts whose (correctly shaped and typed) buffers ``assign=True`` cannot install."""
    out = {"offset": {**state, "weight_bytes": _offset(state["weight_bytes"])},
           "transposed": {**state, "weight_bytes": state["weight_bytes"].t().contiguous().t()},
           "padded": {**state, "weight_bytes": _views(state["weight_bytes"])["padded"]},
           "parameter": {**state, "weight_scale": nn.Parameter(state["weight_scale"].clone(), requires_grad=False)},
           "neg_view": {**state, "weight_scale": torch._neg_view(-state["weight_scale"])},
           "mixed_device": {**state, "weight_scale": state["weight_scale"].cpu()}}
    if "input_scale" in state:
        out["aliased"] = {**state, "weight_scale": state["input_scale"].clone()}
        out["aliased"]["input_scale"] = out["aliased"]["weight_scale"]
    return out


@needs_fp8
@pytest.mark.parametrize("mode", MODES3)
def test_assign_rejects_unusable_layouts_before_any_change(mode):
    x = _input(16, 256)
    layer, _ = _layer(mode, N=256, K=256, x=x)
    state = {k: v.clone() for k, v in _layer(mode, N=256, K=256, x=x, seed=7)[0].state_dict().items()}
    for label, bad in _assign_damage(layer, state).items():
        snap = _snapshot(layer)
        with pytest.raises(ValueError, match="assign=True"):
            layer.load_state_dict(bad, assign=True)
        assert _unchanged(layer, snap) and layer.buffers_valid(), label
        copied = copy.deepcopy(layer)
        copied.load_state_dict(bad)  # assign=False copies the values into healthy storage
        assert copied.buffers_valid(), label
    layer.load_state_dict(state, assign=True)  # a usable layout is installed as it is
    assert layer.buffers_valid() and layer.weight_bytes.data_ptr() == state["weight_bytes"].data_ptr()


@needs_fp8
def test_aliased_static_scales_are_invalid_and_get_separate_storage_on_load():
    layer, _ = _layer(f8m.TENSOR_STATIC)
    state = copy.deepcopy(layer.state_dict())
    state["input_scale"].fill_(0.125)
    layer._buffers["input_scale"] = layer.weight_scale  # both scalars share one storage
    assert not layer.buffers_valid()
    with pytest.raises(RuntimeError, match="contiguous row-major"):
        layer(_input(16, 512))
    layer.load_state_dict(state)
    assert layer.buffers_valid() and layer.input_scale.data_ptr() != layer.weight_scale.data_ptr()
    assert _bits(layer.weight_scale, state["weight_scale"]) and layer.input_scale.item() == 0.125


@needs_fp8
@pytest.mark.parametrize("source_device", ["cuda", "cpu"])
def test_reload_after_a_missing_byte_buffer_keeps_the_surviving_device(source_device):
    x = _input(16, 512)
    layer, _ = _layer(f8m.ROWWISE, x=x)
    want = layer(x)
    state = {k: v.to(source_device) for k, v in layer.state_dict().items()}
    layer._buffers["weight_bytes"] = None
    assert not layer.buffers_valid()
    layer.load_state_dict(state)
    assert all(t.is_cuda for t in layer.buffers()) and layer.buffers_valid() and _bits(layer(x), want)
    empty, _ = _layer(f8m.ROWWISE, x=x)  # no surviving buffer: the incoming tensors set the device
    empty._buffers.update(weight_bytes=None, weight_scale=None)
    empty.load_state_dict(state)
    assert all(t.device.type == source_device for t in empty.buffers()) and empty.buffers_valid()


@needs_fp8
def test_metadata_guards_run_before_a_copying_reshape():
    layer, _ = _layer(f8m.ROWWISE, N=64, K=64)
    z = torch.rand(3, 5, 64, device="cuda").transpose(0, 1)  # non-contiguous: a reshape would copy
    layer._buffers["weight_scale"] = None
    assert _cuda_launches(lambda: layer(z)) == []
    with pytest.raises(RuntimeError, match="contiguous row-major"):
        layer(z)
    healthy, _ = _layer(f8m.ROWWISE, N=64, K=64)
    with pytest.raises(ValueError, match="shape"):
        healthy(torch.rand(4, 32, device="cuda"))
    with pytest.raises(ValueError, match="shape"):
        healthy(torch.tensor(1.0, device="cuda"))


@needs_fp8
@pytest.mark.parametrize("mode", ["fp8_rowwise_dyn", "fp8_tensor_dyn"])
def test_dynamic_layers_refuse_an_input_scale_shadow_and_a_load_drops_it(mode):
    x = _input(16, 512)
    layer, _ = _layer(mode, x=x)
    want = layer(x)
    layer.__dict__["input_scale"] = torch.tensor(0.5, device="cuda")
    assert not layer.buffers_valid()
    with pytest.raises(RuntimeError):
        layer(x)
    layer.load_state_dict(_layer(mode, x=x)[0].state_dict())
    assert "input_scale" not in layer.__dict__ and layer.input_scale is None
    assert layer.buffers_valid() and _bits(layer(x), want)


@needs_fp8
@pytest.mark.parametrize("M", [0, 1, 7, 300])
@pytest.mark.parametrize("mode", MODES3)
def test_empty_k_matches_the_reference(M, mode):
    x = torch.randn(M, 0, device="cuda", dtype=torch.bfloat16)
    scale = torch.tensor(0.01, device="cuda") if mode in f8m.STATIC_MODES else None
    codes, s = f8m.quantize_activation(x, mode, scale)
    want_codes, want_s = f8m.quantize_activation_ref(x, mode, scale)
    assert codes.shape == want_codes.shape == (M, 0) and _bits(s, want_s)
    if mode == f8m.ROWWISE:
        triton = {n for names in f8m.KERNEL_NAMES.values() for n in names}
        assert not triton & set(_cuda_launches(lambda: f8m.quantize_activation(x, mode)))  # only the scale fill


# ======================================================================================
# The driver: cells, schedules, rules
# ======================================================================================
def test_pinned_inputs_and_frozen_c6_03_schedules():
    assert b.pinned_inputs() == b.PINNED_INPUTS
    assert b.PINNED_INPUTS[b.C6_03_RESULT] == hashlib.sha256((ROOT / b.C6_03_RESULT).read_bytes()).hexdigest()
    rankings, schedules, digest = b.frozen_schedules(b.CANONICAL)
    assert digest == b.FROZEN_SCHEDULES_SHA256 == C6_03_SCHEDULES_SHA256
    c603_result = json.loads((ROOT / b.C6_03_RESULT).read_text())
    assert schedules == c603_result["schedules"] and rankings == c603_result["rankings"]
    proxy = b.proxy_schedules(b.CANONICAL, rankings, "w2048_6l")
    assert proxy == c603_result["part_c"]["models"]["w2048_6l"]["schedules"]
    assert all(e["schedules_sha256"] == digest for e in b.c6_03_openings()) and len(b.c6_03_openings()) == 4


def test_cells_and_expected_scorings():
    p = b.CANONICAL
    assert b.schedule_names(p) == ["uniform", "top_2_val", "top_4_val", "top_6_val", "top_12_val", "all_down_bf16",
                                   "first_last_blocks_bf16", "bottom_6_val"]
    assert len(b.bf16_cells(p)) == 32 and len(b.fp8_cells(p, b.MODES)) == 84 and len(b.val_cells(p)) == 119
    assert len(b.test_cells(p, "fp8_tensor_static")) == 32 + 28 + 3
    assert b.expected_scorings(p) == {"val": 6 * (1 + 119 + 6), "test": 6 * (2 + 63 + 2)}
    methods = b.part_c_methods(p, "fp8_rowwise_dyn")
    assert len(methods) == 66 and len(set(methods)) == 66 and len(methods) % 2 == 0  # one Williams square of n rows
    for cell in b.val_cells(p):
        assert b.parse_key(b.cell_key(*cell)) == cell
    assert b.cell_key("had_b16_gptq", "top_2_val", "bf16") == c603.cell_key("had_b16_gptq", "top_2_val")
    _, schedules, _ = b.frozen_schedules(p)
    assert b.retained(("all_fp8", None, "fp8_tensor_dyn"), schedules["50m"], 12) == sel.layer_names(12)


def test_expected_kernels_and_census_of_the_tiers():
    config = {"layers": 12, "width": 512, "hidden": 1408, "vocab_size": 50304}
    _, schedules, _ = b.frozen_schedules(b.CANONICAL)
    s = schedules["50m"]
    bf = b.expected_kernels(config, 1024, ("had_b16_gptq", "top_12_val", "bf16"), s)
    fp = b.expected_kernels(config, 1024, ("had_b16_gptq", "top_12_val", "fp8_tensor_dyn"), s)
    assert bf["fp4_gemm"] == fp["fp4_gemm"] == 48 and bf["bf16_block_gemm"] == 12 and fp["bf16_block_gemm"] == 0
    assert fp["fp8_gemm"] == fp["fp8_quant"] == fp["fp8_amax"] == 12 and bf["fp8_gemm"] == 0
    st = b.expected_kernels(config, 1024, ("had_b16_gptq_static", "top_12_val", "fp8_tensor_static"), s)
    assert st["fp8_amax"] == 0 and st["amax"] == 0 and st["fp8_quant"] == 12
    al = b.expected_kernels(config, 1024, ("all_fp8", None, "fp8_rowwise_dyn"), s)
    assert al["fp8_gemm"] == 60 and al["fp4_gemm"] == 0 and al["cross_mix"] == 0
    census = b.expected_census(config, ("shared_kron_hadamard_full_gptq", "top_2_val", "fp8_rowwise_dyn"), s)
    assert census["fp8_modules"] == 2 and census["nvfp4_modules"] == 58 and census["bf16_block_linears"] == 0
    assert census["shared_gate_up_modules"] == 12  # blocks.0 qkv and out retained: every gate/up pair stays shared
    emu = b.expected_census(config, ("had_b16_gptq", "top_12_val", "fp8_rowwise_dyn"), s, emulated=True)
    assert emu["fp8_emulated_modules"] == 12 and emu["emulated_modules"] == 48 and emu["nvfp4_modules"] == 0


def _record(preset, seed, nlls):
    """A unit record with the val/test NLLs of the given cells (key -> (val, test))."""
    grid = [{"key": k, "retained_layers": 1, "tier": b.parse_key(k)[2], "val_nll": v, "test_nll": t,
             "val_delta_nll": v - 5.0, "test_delta_nll": t - 5.0} for k, (v, t) in nlls.items()]
    return {"preset": preset, "seed": seed, "grid": grid}


def _synthetic_units(protocol, gain, fp8_share, mode_share=None):
    units = []
    for preset in protocol["presets"]:
        for seed in protocol["seeds"]:
            nlls = {}
            for m in b.SELECTIVE_METHODS:
                base = 5.1 + 0.001 * seed
                nlls[b.cell_key(m, "uniform", "bf16")] = (base, base)
                for s in b.selective_names(protocol):
                    nlls[b.cell_key(m, s, "bf16")] = (base - gain, base - gain)
                    for mode in b.MODES:
                        share = (mode_share or {}).get(mode, fp8_share)
                        nlls[b.cell_key(m, s, mode)] = (base - gain * share, base - gain * share)
            units.append(_record(preset, seed, nlls))
    return units


def test_primary_mode_rule():
    protocol = b.CANONICAL
    latency = {m: {"geomean_ms": v} for m, v in zip(b.MODES, (0.03, 0.02, 0.01))}
    units = _synthetic_units(protocol, 0.01, 0.97)
    pick = b.select_primary(units, protocol, latency)
    assert pick["primary"] == "fp8_tensor_static" and pick["rule_applied"] == "fastest_qualifying_mode"
    assert all(v == pytest.approx(0.97) for r in pick["pooled_val_retention"].values() for v in r.values())
    units = _synthetic_units(protocol, 0.01, 0.97, {"fp8_tensor_static": 0.90})
    assert b.select_primary(units, protocol, latency)["primary"] == "fp8_tensor_dyn"
    units = _synthetic_units(protocol, 0.01, 0.80, {"fp8_rowwise_dyn": 0.9})
    pick = b.select_primary(units, protocol, latency)
    assert pick["primary"] == "fp8_rowwise_dyn" and pick["rule_applied"] == "no_mode_qualifies_most_retaining"
    tie = {m: {"geomean_ms": 0.01} for m in b.MODES}
    assert b.select_primary(_synthetic_units(protocol, 0.01, 1.0), protocol, tie)["primary"] == b.MODES[0]


def test_reductions_and_pooled_retention():
    protocol = b.CANONICAL
    units = [u for u in _synthetic_units(protocol, 0.02, 0.5) if u["preset"] == "50m"]
    assert b.reductions(units, "had_b16_gptq", "top_2_val", "bf16", "val") == pytest.approx([0.02] * 3)
    pooled = b.pooled_retention(units, b.ranked_names(protocol), "fp8_rowwise_dyn", "test")
    assert pooled["retention"] == pytest.approx(0.5)
    assert pooled["bf16_reduction"] == pytest.approx(0.02 * 3 * 4 * 4)
    flat = [u for u in _synthetic_units(protocol, 0.0, 0.5) if u["preset"] == "50m"]
    assert b.pooled_retention(flat, b.ranked_names(protocol), "fp8_rowwise_dyn", "val")["retention"] is None


@needs_fp8
def test_hybrid_install_and_restore_on_a_small_model():
    model, config = _model(layers=2, width=128, hidden=256)
    from research.quant_ptq import micro_rotated_ptq as q
    from research.quant_ptq import nvfp4_inference_blackwell as nb
    from research.quant_ptq import rotated_qat as rq
    linears = dict(q.quantized_linears(model))
    candidates = {}
    for family in c603.FAMILIES:
        layers, crosses = {}, {}
        for n, m in linears.items():
            cross = rq.make_cross(rq.FAMILIES[family][0], m.in_features)
            cross = None if cross is None or cross.identity else cross
            weight = m.weight.float() if cross is None else cross.forward(m.weight.float())
            angles = torch.rand(m.in_features // 16, 4, 8, device="cuda") * 6.28
            rot = rq.kernel_rotation(family)
            layers[n] = nb.NVFP4Linear.from_weight(weight, rot, angles if rot == "adaptive_butterfly_b16" else None)
            crosses[n] = cross
        candidates[family] = {"layers": layers, "crosses": crosses}
    static = {n: torch.tensor(0.01, device="cuda") for n in linears}
    dep = c603.Deployed(model, candidates, static, torch.device("cuda"))
    amax = {n: torch.tensor(4.0) for n in linears}
    hyb = b.Hybrid(dep, amax)
    tokens = torch.randint(0, 128, (2, 32), device="cuda")
    with torch.inference_mode():
        want = model(tokens)
    schedules = c603.make_schedules(sel.layer_names(2), 2, [0, 1, 2], 1)
    for cell in [("had_b16_gptq", "top_2_val", "fp8_tensor_dyn"), ("shared_kron_hadamard_full_gptq", "top_1_val",
                                                                    "fp8_rowwise_dyn"),
                 ("all_fp8", None, "fp8_tensor_static"), ("had_b16_gptq_static", "first_last_blocks_bf16", "bf16")]:
        record = hyb.install(model, cell, schedules)
        census = f8m.module_census(model)
        cfg = {"layers": 2, "width": 128, "hidden": 256}
        assert census == b.expected_census(cfg, cell, schedules), cell
        with torch.inference_mode():
            out = model(tokens)
        assert torch.isfinite(out.float()).all()
        b.Hybrid.restore(model, record)
        assert f8m.module_census(model) == b.bf16_census(config)
        with torch.inference_mode():
            assert _bits(model(tokens), want)


# ======================================================================================
# CLI, writer and test-access log
# ======================================================================================
def test_cli_guards(tmp_path):
    with pytest.raises(SystemExit):
        b.parse_args(["--synthetic-shakedown"])
    with pytest.raises(SystemExit, match="reserved"):
        b.parse_args(["--synthetic-shakedown", "--output", str(tmp_path / "cycle6_c6_04_x.json")])
    with pytest.raises(SystemExit, match="no options"):
        b.parse_args(["--output", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="no options"):
        b.parse_args(["--silent"])
    with pytest.raises(SystemExit):
        b.parse_args(["--validate", "x.json", "--synthetic-shakedown"])
    with pytest.raises(SystemExit):
        b.parse_args(["--synthetic", "--output", str(tmp_path / "y.json")])
    args = b.parse_args(["--synthetic-shakedown", "--output", str(tmp_path / "y.json")])
    assert args.synthetic_shakedown and args.output == tmp_path / "y.json"
    assert b.parse_args([]).output == b.CANONICAL_OUTPUT
    assert b.reserved(Path(b.RESULT_REPO_PATH)) and not b.reserved(tmp_path / "y.json")
    assert b.rejected_path(b.CANONICAL_OUTPUT).name == "rejected_c6_04_selective_fp8_hybrid.json.rejected.json"
    assert not b.reserved(b.rejected_path(b.CANONICAL_OUTPUT))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    monkeypatch.setattr(b, "ROOT", root)
    monkeypatch.setattr(c503, "ROOT", root)
    monkeypatch.setattr(b, "CANONICAL_OUTPUT", root / b.RESULT_REPO_PATH)
    return root


@needs_fp8
def test_atomic_writer_guards(sandbox, tmp_path):
    payload = {"a": [1, 2.5, None]}
    assert b.write_json_atomic(b.CANONICAL_OUTPUT, payload, canonical_dest=True) == payload
    with pytest.raises(RuntimeError, match="written once"):
        b.require_canonical_host(torch.device("cuda"), {"git_sha": "a" * 40, "git_dirty": False}, b.CANONICAL_OUTPUT)
    with pytest.raises(FileExistsError):
        b.write_json_atomic(b.CANONICAL_OUTPUT, {"trial": 2}, canonical_dest=True)
    b.CANONICAL_OUTPUT.unlink()
    b.CANONICAL_OUTPUT.symlink_to(tmp_path / "outside.json")
    with pytest.raises(ValueError, match="symlink"):
        b.write_json_atomic(b.CANONICAL_OUTPUT, payload, canonical_dest=True)
    b.CANONICAL_OUTPUT.unlink()
    with pytest.raises(ValueError, match="parent traversal"):
        b.write_json_atomic(sandbox / "results" / ".." / "results" / b.CANONICAL_OUTPUT.name, payload,
                            canonical_dest=True)
    with pytest.raises(ValueError, match="canonical result goes to"):
        b.write_json_atomic(sandbox / "results" / "cycle6_c6_04_alias.json", payload, canonical_dest=True)
    with pytest.raises(ValueError, match="outside"):
        b.write_json_atomic(tmp_path / "cycle6_c6_04_x.json", payload)
    with pytest.raises(ValueError):
        b.write_json_atomic(sandbox / "results" / "nan.json", {"x": float("nan")})
    with pytest.raises(RuntimeError, match="clean"):
        b.require_canonical_host(torch.device("cuda"), {"git_sha": "a" * 40, "git_dirty": True}, tmp_path / "z.json")


def test_test_access_log_appends_and_reports_earlier_openings(tmp_path):
    log = tmp_path / "c6_04_test_access_log.jsonl"
    first = b.record_test_access({"git_sha": "a" * 40}, "1" * 16, "f" * 64, "fp8_rowwise_dyn", log, "label")
    second = b.record_test_access({"git_sha": "b" * 40}, "2" * 16, "e" * 64, "fp8_tensor_dyn", log, "label")
    assert first["prior_openings"] == [] and second["prior_openings"] == [first["this_opening"]]
    assert [json.loads(line) for line in log.read_text().splitlines()] == [first["this_opening"], second["this_opening"]]
    assert set(first["this_opening"]) == set(b.OPENING_KEYS)
    assert b._valid_opening(first["this_opening"], True) and not b._valid_opening({**first["this_opening"],
                                                                                    "primary_fp8_mode": "x"}, True)


ABORTED_55B784A = {
    "schema_version": "cycle6_c6_04.v2",
    "status": "aborted_after_test_scoring_began",
    "producer_sha": "55b784aaf51ee88b656d13ca64572726ec4b3421",
    "test_opening": {"git_sha": "55b784aaf51ee88b656d13ca64572726ec4b3421", "run_config_hash": "5940af583272fa38",
                     "timestamp": "2026-11-29T08:00:55-0700",
                     "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216",
                     "primary_fp8_mode": "fp8_rowwise_dyn"},
    "access_log_prefix_lines": 2,
    "access_log_prefix_sha256": "aea9b74824d26f08ab274079458561811a0598c4f5ffe05465374abe7a639f66",
    "transcript": "artifacts/c6_04_canonical_55b784a.log",
    "transcript_sha256": "4f4266a6ee1807096d5d20a4aee4af47c4fe861f267e1ef1d325567d74f478fe",
}


V2_RECEIPT_TEST_OPENING = {"git_sha": "f36cb609f914939111aaa673a45cc855ec9b71fd", "run_config_hash": "cf9824a7974f9375",
                           "timestamp": "2026-11-30T00:54:29-0700",
                           "schedules_sha256": "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216",
                           "primary_fp8_mode": "fp8_rowwise_dyn"}
REAL_LOG_SHA256 = "591b040aecd202b662face6a941419f8af87167f4663a62c421137b9fb3547da"  # 3 lines, 789 bytes


def test_superseded_receipts_and_the_required_openings(tmp_path):
    v1, v2 = b.SUPERSEDED_RECEIPTS
    assert (v1["schema_version"], v2["schema_version"], b.SCHEMA_VERSION) == (
        "cycle6_c6_04.v1", "cycle6_c6_04.v2", "cycle6_c6_04.v3")
    assert v1["result_sha256"] == "6e97e11abd2bef7a3bca6ea9c367a1f13487defa0595eac93077f3d551424dd9"
    assert (v2["producer_sha"], v2["result_commit"], v2["result_sha256"], v2["audit_commit"]) == (
        "f36cb609f914939111aaa673a45cc855ec9b71fd", "1c8ab9a5e37ae3158effb7769e85164ddb332dd5",
        "64270f0f7da2cf1484929ecf557869caa8b49d5215127b533e447af7b2565c16", "b23219c9ee14466446a4f7cdfda2f008a9f11ece")
    assert v2["test_opening"] == V2_RECEIPT_TEST_OPENING
    assert b.verify_superseded_receipts() == {"db60660:results/cycle6_c6_04_selective_fp8_hybrid.json": "verified",
                                              "1c8ab9a:results/cycle6_c6_04_selective_fp8_hybrid.json": "verified"}
    assert b.ABORTED_OPENINGS == (ABORTED_55B784A,)
    # Chronological log order: v1 (70f438b), the aborted 55b784a, then v2 (f36cb60), not receipts-then-aborted.
    want = [v1["test_opening"], ABORTED_55B784A["test_opening"], v2["test_opening"]]
    assert b.required_prior_openings() == want
    prefix = b.opening_prefix_bytes()
    assert len(prefix) == 789 and prefix.count(b"\n") == b.OPENING_PREFIX_LINES == 3
    assert hashlib.sha256(prefix).hexdigest() == b.OPENING_PREFIX_SHA256 == REAL_LOG_SHA256
    assert hashlib.sha256(b"".join(prefix.splitlines(keepends=True)[:2])).hexdigest() == \
        ABORTED_55B784A["access_log_prefix_sha256"]
    assert hashlib.sha256(prefix.splitlines(keepends=True)[0]).hexdigest() == \
        "610ea95e886b2637424adfb18d6cc0b822a413039f85c300f7581872a281a540"  # the retained v1 log line
    log = tmp_path / "c6_04_test_access_log.jsonl"
    with pytest.raises(RuntimeError, match="superseded and aborted"):
        b.require_superseded_openings(log)  # no log
    v1_line, aborted_line, v2_line = prefix.splitlines(keepends=True)
    fourth = (json.dumps({**want[2], "git_sha": "c" * 40}) + "\n").encode()
    for label, raw in {"v1_only": v1_line, "missing_line_3": v1_line + aborted_line,
                       "missing_aborted": v1_line + v2_line, "swapped_2_3": v1_line + v2_line + aborted_line, "reversed": v2_line + aborted_line + v1_line,
                       "duplicated": v1_line + v1_line + aborted_line + v2_line, "appended": prefix + fourth,
                       "no_final_newline": prefix[:-1], "reformatted": v1_line + aborted_line + v2_line.replace(b", ", b",", 1),
                       "altered": prefix.replace(b"fp8_rowwise_dyn", b"fp8_tensor_dyn", 1), "blank": prefix + b"\n"}.items():
        log.write_bytes(raw)
        with pytest.raises(RuntimeError, match="superseded and aborted"):
            b.require_superseded_openings(log)
        assert log.read_bytes() == raw, label
    log.write_bytes(prefix)
    b.require_superseded_openings(log)


def test_prefix_pins_are_enforced_besides_the_rebuilt_bytes(tmp_path, monkeypatch):
    """A wrong pinned 3-line SHA-256, or a wrong aborted 2-line pin, refuses even the exact rebuilt prefix."""
    log = tmp_path / "c6_04_test_access_log.jsonl"
    log.write_bytes(b.opening_prefix_bytes())
    b.require_superseded_openings(log)
    monkeypatch.setattr(b, "OPENING_PREFIX_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="superseded and aborted"):
        b.require_superseded_openings(log)
    monkeypatch.setattr(b, "OPENING_PREFIX_SHA256", REAL_LOG_SHA256)
    monkeypatch.setattr(b, "OPENING_PREFIX_LINES", 2)
    with pytest.raises(RuntimeError, match="superseded and aborted"):
        b.require_superseded_openings(log)
    monkeypatch.setattr(b, "OPENING_PREFIX_LINES", 3)
    (aborted,) = b.ABORTED_OPENINGS
    monkeypatch.setattr(b, "ABORTED_OPENINGS", ({**aborted, "access_log_prefix_sha256": "0" * 64},))
    with pytest.raises(RuntimeError, match="superseded and aborted"):
        b.require_superseded_openings(log)


@pytest.fixture(scope="module")
def v1_result():
    """The superseded v1 canonical result, read from git (its unit, calibration and ledger schema is unchanged)."""
    receipt = b.SUPERSEDED_RECEIPTS[0]
    blob = subprocess.run(["git", "show", f"{receipt['result_commit']}:{b.RESULT_REPO_PATH}"], cwd=ROOT,
                          capture_output=True, check=True).stdout
    assert hashlib.sha256(blob).hexdigest() == receipt["result_sha256"]
    return json.loads(blob)


def _v1_digest_zero(p):
    next(iter(p["units"][1]["candidates"].values()))["effective_weights_sha256"] = "0" * 64


def _v1_digest_all_copies(p):
    c = next(iter(p["units"][1]["candidates"].values()))
    c.update(effective_weights_sha256="0" * 64, c6_03_effective_weights_sha256="0" * 64, matches_c6_03=True)


def _v1_comparator_digest(p):
    next(iter(p["units"][4]["candidates"].values()))["c6_03_effective_weights_sha256"] = "1" * 64


V1_UNIT_TAMPERS = {"digest_zero": _v1_digest_zero, "digest_all_copies": _v1_digest_all_copies,
                   "comparator_digest": _v1_comparator_digest,
                   "digest_not_hex": lambda p: next(iter(p["units"][0]["candidates"].values())).update(
                       effective_weights_sha256="xyz"),
                   "static_range": lambda p: p["units"][2].update(static_global_scale_range=[0.5, 0.25])}


def test_canonical_unit_checks_accept_v1_units_and_pin_every_gptq_digest(v1_result):
    for u in v1_result["units"]:
        b._validate_unit(u, v1_result, True)
    b._validate_calibration(v1_result, True)
    b._validate_ledger(v1_result["scoring_ledger"], v1_result["protocol"])
    for name, fn in V1_UNIT_TAMPERS.items():
        p = copy.deepcopy(v1_result)
        fn(p)
        with pytest.raises(ValueError, match="GPTQ|candidate|static global scale range"):
            for u in p["units"]:
                b._validate_unit(u, p, True)


@pytest.mark.parametrize("name", ["empty", "split", "seed", "sequences", "starts"])
def test_canonical_calibration_check(v1_result, name):
    p = copy.deepcopy(v1_result)
    c = p["calibration"]["512"]
    {"empty": lambda: p["calibration"].clear(), "split": lambda: c.update(split="val"),
     "seed": lambda: c.update(seed=c["seed"] + 1), "sequences": lambda: c.update(sequences=0, tokens=0, starts=[]),
     "starts": lambda: c["starts"].reverse()}[name]()
    with pytest.raises(ValueError, match="calibration"):
        b._validate_calibration(p, True)


@pytest.mark.parametrize("split,where,value", [("test", "split_reads_end", -111), ("test", "split_reads_end", 0),
                                               ("val", "split_reads_at_freeze", 0), ("train", "split_reads_end", 0),
                                               ("test", "split_reads_at_freeze", 1), ("val", "split_reads_end", True)])
def test_source_ledger_split_reads(v1_result, split, where, value):
    ledger = copy.deepcopy(v1_result["scoring_ledger"])
    ledger[where][split] = value
    with pytest.raises(ValueError, match="split reads"):
        b._validate_ledger(ledger, v1_result["protocol"])


# ======================================================================================
# The validator on a shakedown run
# ======================================================================================
def _sha(text) -> str:
    return hashlib.sha256(str(text).encode()).hexdigest()


def _timing_record(rng, methods, squares, iters, wall_iters, base_ms):
    """``e2e.williams_timing`` records from seeded samples (1 % spread): the Williams orders and the statistics."""
    square = e2e.williams_square(len(methods))
    rounds = squares * len(square)
    orders = [[methods[i] for i in square[r % len(square)]] for r in range(rounds)]
    out = {}
    for m in methods:
        events = [[float(base_ms[m] * (1 + 0.01 * rng.random())) for _ in range(iters)] for _ in range(rounds)]
        means = [sum(e) / iters for e in events]
        wall = [1.5 * x for x in means for _ in range(wall_iters)]
        out[m] = {"gpu": {**e2e._stats(means), "event_samples_ms": events}, "wall": e2e._stats(wall)}
    return out, orders


# One CUPTI kernel name per kind (classified by ``b.kernel_kind``) for the Part A profiles of the CPU shakedown.
_KERNELS = {"gemm": "nvjet_sm120_tst_mma_128x64x64_bf16", "fp8_gemm_tensor": "nvjet_sm120_qqtst_mma_128x64x64_TNNN",
            "fp8_gemm_row": "void cutlass::device_kernel<cutlass_sm120_rowwise_gemm_float_e4m3_t_bf16>",
            "fp4_gemm": "cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_ue4m3xe2m1_f32",
            "fp8_row": "_fp8_row_kernel", "fp8_tensor": "_fp8_tensor_kernel", "fp8_amax": "_fp8_amax_kernel",
            "quant": "_quant_kernel", "amax": "_amax_kernel"}
_PART_A_KERNELS = {"bf16_cublas": ("gemm",), "fp8_rowwise_dyn": ("fp8_gemm_row", "fp8_row"),
                   "fp8_tensor_dyn": ("fp8_gemm_tensor", "fp8_tensor", "fp8_amax"),
                   "fp8_tensor_static": ("fp8_gemm_tensor", "fp8_tensor"), "fp8_gemm_only_tensor": ("fp8_gemm_tensor",),
                   "fp8_gemm_only_rowwise": ("fp8_gemm_row",), "nvfp4_had_b16": ("fp4_gemm", "quant", "amax"),
                   "nvfp4_had_b16_static_gs": ("fp4_gemm", "quant")}
_PART_A_MS = {"bf16_cublas": 0.010, "fp8_rowwise_dyn": 0.012, "fp8_tensor_dyn": 0.013, "fp8_tensor_static": 0.011,
              "fp8_gemm_only_tensor": 0.008, "fp8_gemm_only_rowwise": 0.009, "nvfp4_had_b16": 0.009,
              "nvfp4_had_b16_static_gs": 0.0085}


def _cell_kernels(base: dict, exp: dict, number=int) -> dict:
    """Launches per forward of a cell from its expected kernels and the BF16 forward (no zero entries)."""
    kmap = {**base, "gemm": base["gemm"] - exp["fp4_gemm"] - exp["fp8_gemm"],
            **{k: exp[k] for k in ("fp4_gemm", "fp8_gemm", "quant", "amax", "fp8_quant", "fp8_amax", "cross_mix")},
            "scale_product": base.get("scale_product", 0) + exp["delegated"]}
    return {k: number(v) for k, v in sorted(kmap.items()) if v}


def build_cpu_shakedown(out: Path) -> dict:
    """A shakedown result built on the CPU with no GPU work: every raw record has the shape, keys and counts of a
    real ``b.run`` (from the model shapes, the protocol and seeded NLLs and timings) and every derived record comes
    from the driver (``analyze``, ``pareto``, ``summarize``, ``caveats``). Writes stand-in checkpoints and the
    work-directory test-access log next to ``out``. A test fixture only: never written as a result."""
    rng = np.random.default_rng(604)
    protocol = copy.deepcopy(b.SHAKEDOWN)
    work = b.work_dir(out)
    (work / "checkpoints").mkdir(parents=True, exist_ok=True)
    argv = ["--synthetic-shakedown", "--silent", "--output", str(out)]
    git_sha = _git_head()
    env = {"python": "3.13.12", "platform": "Linux-x86_64", "torch": torch.__version__, "cuda": "13.0", "cudnn": 92400,
           "host_cpus": 16, "numpy": np.__version__,
           "env": {"CUDA_VISIBLE_DEVICES": None, "PYTHONPATH": ".", "OMP_NUM_THREADS": None}, "triton": "3.8.0",
           "device": "NVIDIA GeForce RTX 5080", "capability": [12, 0], "driver": "615.78.08",
           "l2_cache_bytes": 64 * 2 ** 20}
    found = dict(b.SYNTHETIC_SHARD_SHA256)
    code = b.code_sha256()
    cfg_hash = b.run_config_hash(True, protocol, code, git_sha, env, found)
    t = protocol["timing"]
    # Part A
    rows = []
    for M, N, K in protocol["part_a"]["shapes"]:
        profile = {}
        for m, kinds in _PART_A_KERNELS.items():
            names = [_KERNELS[k] for k in kinds]
            profile[m] = {n: {"us": float(2.0 + rng.random()), "launches": 1.0, "count": b.PROFILE_REPS_A,
                              "kind": b.kernel_kind(n)} for n in sorted(names)}
        timed, orders = _timing_record(rng, list(b.PART_A_METHODS), protocol["part_a"]["squares"], t["iters"],
                                       t["wall_iters"], _PART_A_MS)
        row = {"m": M, "n": N, "k": K, "label": b.PART_A_LABELS.get((M, N, K), ""),
               "checks": {**{f"{m}_quantizer_equals_reference_bitwise": True for m in b.MODES},
                          **{f"{m}_graph_equals_eager_bitwise": True for m in b.PART_A_METHODS}},
               "errors": {**{m: {"rel_l2_vs_fp32_emulation": 1e-3, "rel_l2_vs_bf16_inputs_fp32_gemm": 0.03}
                             for m in b.MODES},
                          **{m: {"rel_l2_vs_bf16_inputs_fp32_gemm": 0.08} for m in b.NVFP4_METHODS}},
               "plans": {mode: f8m.quantizer_plan(M, K, mode) for mode in b.MODES},
               "williams_orders": orders, "cuda_graph": timed,
               "kernel_kinds": {k: b.kinds_of(v) for k, v in profile.items()}, "kernel_profile": profile}
        row["summary"] = b.summarize_part_a_row(row)
        rows.append(row)
    part_a = {"design": b.PART_A_DESIGN, "l2_flush_bytes": t["l2_flush_multiple"] * env["l2_cache_bytes"],
              "shapes": rows, "summary": b.part_a_summary(rows)}
    rankings, schedules, digest = b.frozen_schedules(protocol)
    # Part B: val.bin rows, the primary mode, then the test.bin rows
    split_tokens = {k: b.SYNTHETIC_SHARDS["documents"][k] * b.SYNTHETIC_SHARDS["document_tokens"]
                    for k in b.READ_SPLITS}

    def score(split, nll, seq, **extra):
        windows = min((split_tokens[split] - 1) // seq, protocol["max_eval_windows"])
        return {"nll": nll, "ppl": math.exp(nll), "tokens": windows * seq, "windows": windows,
                "span": [0, windows * seq + 1], "split_tokens": split_tokens[split], **extra}

    units, nlls = [], {}
    for pi, preset in enumerate(protocol["presets"]):
        config = b.PRESETS[preset]
        cfg, seq, n = asdict(config), config.sequence_length, 5 * config.layers
        for seed in protocol["seeds"]:
            name = b.shakedown_checkpoint_name(protocol, preset, seed)
            blob = f"stand-in checkpoint {preset} seed {seed}\n".encode()
            (work / "checkpoints" / name).write_bytes(blob)
            base = {s: 2.0 + 0.05 * pi + 0.01 * seed + 0.001 * i for i, s in enumerate(b.SPLITS)}
            cells = {}
            for cell in b.val_cells(protocol):
                method, schedule, tier = cell
                key = b.cell_key(*cell)
                if method == b.ALL_FP8:
                    gap = 0.002 * (1 + b.MODES.index(tier)) * (1 + 0.2 * rng.random())
                else:
                    keep = len(b.retained(cell, schedules[preset], config.layers))
                    gain = 0.2 * keep / n * (1 + 0.3 * rng.random())
                    share = 1.0 if tier == b.BF16_TIER else 0.9 + 0.08 * rng.random()
                    gap = 0.2 + 0.01 * b.SELECTIVE_METHODS.index(method) - gain * share
                cells[key] = {s: base[s] + gap + 1e-4 * rng.random() for s in b.SPLITS}
            nlls[(preset, seed)] = cells
            exp_rows = 2 * seq  # probe_windows rows of the probe forward
            bf16_kernels = {"gemm": n + 1, "other": 20}
            grid = []
            for cell in b.val_cells(protocol):
                key, (method, schedule, tier) = b.cell_key(*cell), cell
                census = b.expected_census(cfg, cell, schedules[preset])
                grid.append({"key": key, "method": method, "schedule": schedule, "tier": tier,
                             "retained_layers": len(b.retained(cell, schedules[preset], config.layers)),
                             "census": census, "lt_fallback_layers": 0,
                             "kernels": _cell_kernels(bf16_kernels, b.expected_kernels(cfg, exp_rows, cell,
                                                                                       schedules[preset]))})
            fits = {kind: {"steps": protocol["butterfly_steps"], "lr": b.BUTTERFLY_LR, "layers": config.layers,
                           "layers_improved": config.layers, "weight_sq_error_hadamard_start": 2.0,
                           "weight_sq_error_fitted": 1.5, "relative_error_reduction": 0.25} for kind in q.LINEAR_KINDS}
            candidates = {f: {"quantize_seconds": 0.5, "gptq_damping_max": 0.01, "hw_weights_checked_matrices": n,
                              "hw_weights_decode_exact_matrices": n,
                              "effective_weights_sha256": _sha(f"{preset}/{seed}/{f}"),
                              "butterfly_fits": copy.deepcopy(fits) if rq.kernel_rotation(f) == "adaptive_butterfly_b16"
                              else None, "c6_03_effective_weights_sha256": None, "matches_c6_03": None}
                          for f in c603.FAMILIES}
            units.append({"preset": preset, "seed": seed, "config": cfg,
                          "training": {"source": "trained_in_shakedown", "c6_01_cell": None, "checkpoint_file": name,
                                       "checkpoint_sha256": _sha(f"{preset}/{seed}/state"),
                                       "checkpoint_file_sha256": hashlib.sha256(blob).hexdigest()},
                          "bf16": {s: score(s, base[s], seq) for s in b.SPLITS},
                          "bf16_compiled": {"test": score("test", base["test"] + 1e-6, seq, seconds=2.0)},
                          "emulation": {"val": [], "test": []}, "seconds": {"part_b_val": 90.0, "part_b_test": 40.0},
                          "candidates": candidates, "static_global_scale_range": [0.01, 0.02],
                          "fp8_input_scale_range": [0.005, 0.03], "probe_rows": exp_rows,
                          "score_rows": config.micro_batch * seq, "bf16_kernels": bf16_kernels, "grid": grid,
                          "c6_03": None})
            for r in grid:
                r.update(val_nll=cells[r["key"]]["val"], val_ppl=math.exp(cells[r["key"]]["val"]),
                         val_tokens=units[-1]["bf16"]["val"]["tokens"],
                         val_delta_nll=cells[r["key"]]["val"] - base["val"], seconds_val=0.01)
    selection = b.select_primary(units, protocol, part_a["summary"])
    primary = selection["primary"]
    method_e, schedule_e = protocol["emulated_hybrid"]
    for u in units:
        cells, base, rows_ = nlls[(u["preset"], u["seed"])], u["bf16"], {r["key"]: r for r in u["grid"]}
        cfg, sched = u["config"], schedules[u["preset"]]
        for cell in b.test_cells(protocol, primary):
            r = rows_[b.cell_key(*cell)]
            nll = cells[r["key"]]["test"]
            r.update(test_nll=nll, test_ppl=math.exp(nll), test_tokens=base["test"]["tokens"],
                     test_delta_nll=nll - base["test"]["nll"], seconds_test=0.01)
        for split, modes in (("val", b.MODES), ("test", [primary])):
            for mode in modes:
                for cell in ((b.ALL_FP8, None, mode), (method_e, schedule_e, mode)):
                    key = b.cell_key(*cell)
                    hw = rows_[key][f"{split}_nll"]
                    emulated = hw + 1e-5
                    u["emulation"][split].append({"key": key, "census": b.expected_census(cfg, cell, sched, emulated=True),
                                                  "hw_nll": hw, "emulated_nll": emulated, "abs_diff": abs(hw - emulated)})
    # Part C
    pc, models = protocol["part_c"], {}
    methods = b.part_c_methods(protocol, primary)
    for name, batch in pc["models"].items():
        config = b.PRESETS[name]
        cfg, n = asdict(config), 5 * config.layers
        trained = name in protocol["presets"]
        sched = schedules[name] if trained else b.proxy_schedules(protocol, rankings, name)
        tokens = batch * config.sequence_length
        cells = [k for k in methods if k not in (*b.BF16_METHODS, b.AA_CONTROL)]
        bf16_graph = {"gemm": float(n + 1), "other": 10.0}
        kinds = {"bf16_compiled": {"gemm": 4.0, "other": 6.0}, "bf16_graph": bf16_graph,
                 b.AA_CONTROL: dict(bf16_graph)}
        for key in cells:
            kinds[key] = _cell_kernels(bf16_graph, b.expected_kernels(cfg, tokens, b.parse_key(key), sched), float)
        unit = next(u for u in units if (u["preset"], u["seed"]) == (name, pc["trained_seed"])) if trained else None
        weights = ({"kind": "trained_gptq", "seed": pc["trained_seed"],
                    "checkpoint_sha256": unit["training"]["checkpoint_sha256"],
                    "effective_weights_sha256": {f: c["effective_weights_sha256"] for f, c in unit["candidates"].items()},
                    "tokens": b.TIMING_TOKENS["trained_gptq"]} if trained else
                   {"kind": "random_rtn", "seed": protocol["seed"], "checkpoint_sha256": None,
                    "effective_weights_sha256": None, "tokens": b.TIMING_TOKENS["random_rtn"]})
        numel = tokens * cfg["vocab_size"]
        base_ms = {k: 0.5 + 0.001 * i for i, k in enumerate(methods)}
        timed, orders = _timing_record(rng, methods, t["squares"], t["iters"], t["wall_iters"], base_ms)
        parity = {"logits_finite": True, "logits_numel": numel, "logits_rel_diff_vs_bf16_graph": 0.002,
                  "logits_max_abs_diff_vs_bf16_graph": 0.015625}
        row = {"config": cfg, "batch": batch, "tokens_per_call": tokens, "weights": weights, "schedules": sched,
               "primary_fp8_mode": primary, "compile_seconds": 5.0,
               "checks": {"bf16_graph_logits_equal_eager_bitwise": True,
                          f"{b.AA_CONTROL}_logits_equal_eager_bitwise": True,
                          **{f"{k}_graph_logits_equal_eager_bitwise": True for k in cells}},
               "bf16_compiled_parity": parity,
               "logits_rel_diff_vs_bf16": {"bf16_compiled": 0.002, **{k: 0.05 for k in cells}},
               "census": {k: b.expected_census(cfg, b.parse_key(k), sched) for k in cells},
               "lt_fallback_layers": dict.fromkeys(cells, 0),
               "exact_reference_fidelity": {m: {"total_logits": numel, "unequal_logits": 0, "exact_reference_rel_l2": 0.0,
                                                "exact_reference_max_abs_diff": 0.0, "exact_shared_unequal_logits": 0}
                                            for m in c603.UNSHARED_OF},
               "kernel_kinds_per_forward": kinds, "williams_orders": orders, "timing": timed}
        row["summary"] = b.summarize_part_c_model(row, protocol)
        models[name] = row
    # provenance, data and the derived records
    start = c502._timestamp("2026-11-29T10:00:00-0700", "start")
    clock = lambda s: (start + timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S%z")  # noqa: E731
    parts = {"fp8_module_probes": 1.0, "part_a": 20.0, "part_b_val": 600.0, "part_b_test": 300.0, "part_c": 200.0}
    opening = {"git_sha": git_sha, "run_config_hash": cfg_hash, "timestamp": clock(625), "schedules_sha256": digest,
               "primary_fp8_mode": primary}
    with (work / "c6_04_test_access_log.jsonl").open("w") as handle:
        handle.write(json.dumps(opening) + "\n")

    def telemetry(at, util):
        return {"time": start.timestamp() + at, "clocks.sm": 2700.0, "clocks.mem": 14801.0, "temperature.gpu": 50.0,
                "power.draw": 250.0, "utilization.gpu": util, "memory.used": 4000.0, "pstate": "P1",
                "clocks_event_reasons.active": "0x0000000000000000"}

    samples = [{"utilization_pct": 0.0, "memory_used_mib": 2186.0} for _ in range(protocol["idle_gpu"]["samples"])]
    peaks = ["fp8_module_probes", "part_a", "part_b_val", "part_b_test", *(f"part_c_{m}" for m in pc["models"])]
    meta = {"git_sha": git_sha, "git_dirty": False, "command": ["/usr/bin/python3", b.SCRIPT_REPO_PATH, *argv],
            "argv": argv, "environment": env, "numerics": dict(c503.NUMERICS), "code_sha256": code,
            "code_modules": list(b.code_modules()), "timestamp_start": clock(0),
            "idle_gpu_check": {"samples": samples, **c603._idle_verdict(samples, protocol["idle_gpu"], 16303.0)},
            "superseded_receipts": copy.deepcopy(list(b.SUPERSEDED_RECEIPTS)),
            "aborted_openings": copy.deepcopy(list(b.ABORTED_OPENINGS)),
            "gpu_telemetry": {"start": telemetry(1.0, 0.0), "after_part_b": telemetry(925.0, 40.0),
                              "end": telemetry(1125.0, 100.0)},
            "part_seconds": parts,
            "gpu_memory": {"free_bytes_start": 14 * 2 ** 30, "total_bytes": 16 * 2 ** 30,
                           "peak_bytes": {k: [2 ** 28, 2 ** 29] for k in peaks}},
            "timestamp_end": clock(1130), "total_seconds": 1130.0}
    at, end = b.expected_split_reads(protocol)
    want = b.expected_scorings(protocol)
    payload = {
        "schema_version": b.SCHEMA_VERSION, "task": b.TASK, "shakedown": True, "canonical": False, "meta": meta,
        "run_config_hash": cfg_hash, "protocol": protocol, "pinned_inputs": b.pinned_inputs(),
        "data": {"source": {"name": rq.SYNTHETIC_SOURCE, **{k: b.SYNTHETIC_SHARDS[k] for k in
                                                           ("seed", "vocab", "branching", "document_tokens")}},
                 "encoding": rq.SYNTHETIC_ENCODING,
                 "splits": {k: {"tokens": split_tokens[k], "sha256": found[k]} for k in b.READ_SPLITS},
                 "directory": str(work / "shards"), "sha256_verified": False, "synthetic": True,
                 "roles": dict(b.ROLES),
                 "test_access": {"log": b.SHAKEDOWN_TEST_ACCESS_LOG, "prior_openings": [], "this_opening": opening,
                                 "c6_03_openings": []}},
        "fp8_module_probes": {"shape": list(b.PROBE_SHAPE), "cases": len(b.MODES) * len(b.PROBE_KINDS),
                              "failures": [], "passed": True,
                              "modes": {m: {**dict.fromkeys(b.PROBE_KINDS, True),
                                            "sync": {"sync_debug_error_raised": False, "host_syncs_in_region": 0,
                                                     "d2h_copies": 0}} for m in b.MODES}},
        "part_a": part_a,
        "calibration": {str(s): {"split": "train", "seed": protocol["calibration_seed"],
                                 "sequences": protocol["calibration_sequences"], "seq_len": s,
                                 "tokens": protocol["calibration_sequences"] * s,
                                 "starts": b.calibration_starts(protocol["calibration_seed"],
                                                                protocol["calibration_sequences"], s,
                                                                split_tokens["train"])}
                        for s in sorted({b.PRESETS[p].sequence_length for p in protocol["presets"]})},
        "scoring_ledger": {"val_scorings": want["val"], "test_scorings": want["test"],
                           "frozen_after_val_scorings": want["val"], "test_scored_only_after_freeze": True,
                           "split_reads_at_freeze": at, "split_reads_end": end},
        "rankings": rankings, "schedules": schedules, "schedules_sha256": digest, "fp8_mode_selection": selection,
        "units": units, "part_c": {"design": b.PART_C_DESIGN, "models": models}}
    payload["analysis"] = b.analyze(payload)
    payload["pareto"] = b.pareto(payload)
    payload["summary"] = b.summarize(payload)
    payload["caveats"] = b.caveats(payload)
    return json.loads(json.dumps(payload, allow_nan=False))


@pytest.fixture(scope="module")
def shakedown(tmp_path_factory):
    """The CPU-built shakedown result (``build_cpu_shakedown``): the validator's mutation probes run without a GPU."""
    payload = build_cpu_shakedown(tmp_path_factory.mktemp("c6_04") / "shakedown.json")
    b.validate_results(copy.deepcopy(payload), canonical=False)  # the unmutated baseline is valid
    return payload


@pytest.fixture(scope="module")
def gpu_shakedown(tmp_path_factory):
    """A real shakedown run (Blackwell GPU only)."""
    out = tmp_path_factory.mktemp("c6_04_gpu") / "shakedown.json"
    payload = b.run(b.parse_args(["--synthetic-shakedown", "--silent", "--output", str(out)]))
    b.write_json_atomic(out, payload)
    return payload


def _unit(p, preset=None, seed=1):
    return next(u for u in p["units"] if (preset is None or u["preset"] == preset) and u["seed"] == seed)


def _row(p, key, preset=None):
    return next(r for r in _unit(p, preset)["grid"] if r["key"] == key)


def _primary(p):
    return p["fp8_mode_selection"]["primary"]


def _first_fp8(p):
    return b.cell_key("had_b16_gptq", "top_2_val", _primary(p))


def _part_c(p):
    return next(iter(p["part_c"]["models"].values()))


TAMPERS = {
    "val_nll": (lambda p: _row(p, _first_fp8(p)).update(val_nll=_row(p, _first_fp8(p))["val_nll"] - 1e-3),
                "score|primary"),
    "test_nll_of_fp8": (lambda p: _row(p, _first_fp8(p)).update(test_nll=_row(p, _first_fp8(p))["test_nll"] - 1e-3),
                        "score|ppl"),
    "primary_mode": (lambda p: p["fp8_mode_selection"].update(primary=next(m for m in b.MODES if m != _primary(p))),
                     "primary FP8 mode"),
    "census_fp8_modules": (lambda p: _row(p, _first_fp8(p))["census"].update(fp8_modules=0), "module census"),
    "bf16_fallback": (lambda p: (_row(p, _first_fp8(p))["kernels"].pop("fp8_gemm"),
                                 _row(p, _first_fp8(p))["kernels"].update(gemm=_row(p, _first_fp8(p))["kernels"]["gemm"]
                                                                           + _row(p, _first_fp8(p))["retained_layers"])),
                      "FP8 GEMM|BF16 GEMM"),
    "fp8_quant_launches": (lambda p: _row(p, _first_fp8(p))["kernels"].update(fp8_quant=99), "FP8 quantizer"),
    "lt_fallback": (lambda p: _row(p, _first_fp8(p)).update(lt_fallback_layers=1), "cuBLASLt"),
    "emulation_gap": (lambda p: _unit(p)["emulation"]["val"][0].update(abs_diff=0.5), "emulation"),
    "emulated_nll": (lambda p: _unit(p)["emulation"]["test"][0].update(
        emulated_nll=_unit(p)["emulation"]["test"][0]["hw_nll"] + 0.01,
        abs_diff=0.01), "tolerance|analysis"),
    "schedule": (lambda p: p["schedules"][next(iter(p["schedules"]))]["top_2_val"].reverse(), "schedules"),
    "protocol": (lambda p: p["protocol"].update(retention_target=0.5), "protocol"),
    "test_opening_mode": (lambda p: p["data"]["test_access"]["this_opening"].update(
        primary_fp8_mode=next(m for m in b.MODES if m != _primary(p))), "this_opening"),
    "ledger": (lambda p: p["scoring_ledger"].update(test_scorings=p["scoring_ledger"]["test_scorings"] + 1), "ledger"),
    "ledger_freeze": (lambda p: p["scoring_ledger"]["split_reads_at_freeze"].update(test=1), "ledger"),
    "probe": (lambda p: p["fp8_module_probes"]["modes"][b.MODES[0]].update(sync_free=False), "probes"),
    "part_a_check": (lambda p: p["part_a"]["shapes"][0]["checks"].update(
        fp8_tensor_dyn_quantizer_equals_reference_bitwise=False), "checks"),
    "part_a_timing": (lambda p: p["part_a"]["shapes"][0]["cuda_graph"]["fp8_tensor_dyn"]["gpu"].update(median_ms=1e-6),
                      "statistics"),
    "part_c_check": (lambda p: _part_c(p)["checks"].update({next(iter(_part_c(p)["checks"])): False}), "bitwise"),
    "part_c_census": (lambda p: next(iter(_part_c(p)["census"].values())).update(other_modules=1), "census"),
    "part_c_kernels": (lambda p: _part_c(p)["kernel_kinds_per_forward"][b.cell_key("all_fp8", None, b.MODES[0])].pop(
        "fp8_gemm"), "FP8 GEMM"),
    "part_c_timing": (lambda p: _part_c(p)["timing"]["bf16_graph"]["gpu"].update(median_ms=0.001), "statistics"),
    "caveat": (lambda p: p["caveats"].__setitem__(0, "edited"), "caveats"),
    "summary": (lambda p: _bump_summary_retention(p), "summary"),
    "pareto": (lambda p: p["pareto"][next(iter(p["pareto"]))].update(fp8_dominates_c6_03_hybrid_frontier=True)
               if not p["pareto"][next(iter(p["pareto"]))]["fp8_dominates_c6_03_hybrid_frontier"] else
               p["pareto"][next(iter(p["pareto"]))].update(fp8_dominates_c6_03_hybrid_frontier=False), "pareto"),
    "idle": (lambda p: p["meta"]["idle_gpu_check"]["samples"][0].update(utilization_pct=150.0), "idle"),
    "nan": (lambda p: _unit(p)["bf16"]["val"].update(nll=float("nan")), "non-finite"),
    "code_sha": (lambda p: p["meta"].update(code_sha256="0" * 64), "code_sha256"),
    "fp8_scale_range": (lambda p: _unit(p).update(fp8_input_scale_range=[0.0, 1.0]), "scale range"),
    "candidate_decode": (lambda p: _unit(p)["candidates"]["hadamard_b16"].update(hw_weights_decode_exact_matrices=0),
                         "candidate"),
    "c6_03_record_in_shakedown": (lambda p: _unit(p).update(c6_03={"rows": {}}), "comparator|analysis"),
    "grid_order": (lambda p: _unit(p)["grid"].reverse(), "grid cells"),
    "memcpy": (lambda p: _row(p, b.cell_key("all_fp8", None, "fp8_tensor_static"))["kernels"].update(memcpy=5),
               "device copies"),
    # schema v2: the probes of the v1 audit
    "rel_l2_negative": (lambda p: p["part_a"]["shapes"][0]["errors"][_primary(p)].update(
        rel_l2_vs_fp32_emulation=-1.0), "error records"),
    "rel_l2_nvfp4_negative": (lambda p: p["part_a"]["shapes"][0]["errors"]["nvfp4_had_b16"].update(
        rel_l2_vs_bf16_inputs_fp32_gemm=-1e-9), "error records"),
    "profile_erased": (lambda p: p["part_a"]["shapes"][0].update(kernel_profile={}), "profiled methods"),
    "profile_method_erased": (lambda p: p["part_a"]["shapes"][0]["kernel_profile"].update({_primary(p): {}}),
                              "raw CUPTI"),
    "profile_negative_count": (lambda p: _profile_gemm(p).update(count=-50000), "kernel"),
    "profile_launches": (lambda p: _profile_gemm(p).update(launches=_profile_gemm(p)["launches"] * 2), "kernel"),
    "profile_relabelled": (lambda p: _profile_gemm(p).update(kind="gemm"), "kernel"),
    "kinds_without_profile": (lambda p: p["part_a"]["shapes"][0]["kernel_kinds"][_primary(p)].update(fp8_gemm=2.0),
                              "raw CUPTI"),
    "bf16_gemm_in_fp8_gemm_only_tensor": (lambda p: _inject_bf16_gemm(p, "fp8_gemm_only_tensor"), "allowed"),
    "bf16_gemm_in_fp8_gemm_only_rowwise": (lambda p: _inject_bf16_gemm(p, "fp8_gemm_only_rowwise"), "allowed"),
    "bf16_gemm_in_fp8_mode": (lambda p: _inject_bf16_gemm(p, "fp8_tensor_static"), "allowed"),
    "second_gemm_in_bf16_cublas": (lambda p: _inject_bf16_gemm(p, "bf16_cublas"), "allowed"),
    "fp8_in_nvfp4": (lambda p: _inject_bf16_gemm(p, "nvfp4_had_b16", "_fp8_amax_kernel"), "allowed"),
    "candidate_digest_not_hex": (lambda p: _unit(p)["candidates"]["hadamard_b16"].update(
        effective_weights_sha256="0" * 63), "candidate"),
    "candidate_c6_03_digest_in_shakedown": (lambda p: _unit(p)["candidates"]["hadamard_b16"].update(
        c6_03_effective_weights_sha256=_unit(p)["candidates"]["hadamard_b16"]["effective_weights_sha256"],
        matches_c6_03=True), "shakedown candidate"),
    "calibration_empty": (lambda p: p["calibration"].clear(), "calibration"),
    "calibration_split": (lambda p: next(iter(p["calibration"].values())).update(split="val"), "calibration"),
    "ledger_end_negative_both": (lambda p: [r["split_reads_end"].update(test=-111)
                                            for r in (p["scoring_ledger"], p["summary"]["scoring_ledger"])],
                                 "split reads"),
    "ledger_freeze_val_zero_both": (lambda p: [r["split_reads_at_freeze"].update(val=0)
                                               for r in (p["scoring_ledger"], p["summary"]["scoring_ledger"])],
                                    "split reads"),
    "emulation_abs_diff_negative": (lambda p: _unit(p)["emulation"]["val"][0].update(abs_diff=-1.0), "emulation"),
    "compiled_max_abs_negative": (lambda p: _part_c(p)["bf16_compiled_parity"].update(
        logits_max_abs_diff_vs_bf16_graph=-1.0), "logits errors"),
    "fidelity_negative": (lambda p: next(iter(_part_c(p)["exact_reference_fidelity"].values())).update(
        exact_reference_max_abs_diff=-1.0), "fidelity"),
    "superseded_receipts": (lambda p: p["meta"].update(superseded_receipts=[]), "superseded"),
    # commit 1b
    "aborted_openings": (lambda p: p["meta"].update(aborted_openings=[]), "aborted"),
    "part_c_weights_extra": (lambda p: _part_c(p)["weights"].update(note="x"), "timed weights|latency-only weights"),
    "probe_sync_contradiction": (lambda p: p["fp8_module_probes"]["modes"][b.MODES[0]]["sync"].update(d2h_copies=1),
                                 "sync_free contradicts"),
    "probe_shape": (lambda p: p["fp8_module_probes"].update(shape=[0]), "probes"),
    "probe_extra_key": (lambda p: p["fp8_module_probes"]["modes"][b.MODES[1]].update(extra=True), "probes"),
    "aa_repeat_profile": (lambda p: _part_c(p)["kernel_kinds_per_forward"][b.AA_CONTROL].update(
        other=_part_c(p)["kernel_kinds_per_forward"][b.AA_CONTROL]["other"] + 1), "A/A repeat"),
    "bf16_count_fraction": (lambda p: _unit(p)["bf16_kernels"].update(other=0.5), "whole number|kernel kinds"),
    "row_count_zero": (lambda p: _row(p, _first_fp8(p))["kernels"].update(memcpy=0), "kernel kinds"),
    "telemetry_null": (lambda p: p["meta"]["gpu_telemetry"]["start"].update({"power.draw": None}), "telemetry"),
    "environment_capability": (lambda p: p["meta"]["environment"].update(capability=[12]), "environment"),
    "memory_free_above_total": (lambda p: p["meta"]["gpu_memory"].update(
        free_bytes_start=p["meta"]["gpu_memory"]["total_bytes"] + 1), "gpu_memory"),
    "part_a_design": (lambda p: p["part_a"].update(design="edited"), "design"),
    "part_a_label": (lambda p: p["part_a"]["shapes"][0].update(label="edited"), "label"),
    "part_a_l2_flush": (lambda p: p["part_a"].update(l2_flush_bytes=p["part_a"]["l2_flush_bytes"] + 1), "L2 flush"),
    "compiled_seconds": (lambda p: _unit(p)["bf16_compiled"]["test"].update(seconds=0.0), "BF16 records"),
    "unit_seconds": (lambda p: _unit(p)["seconds"].pop("part_b_val"), "seconds"),
    "part_c_lt_fallback_bool": (lambda p: _part_c(p)["lt_fallback_layers"].update(
        {next(iter(_part_c(p)["lt_fallback_layers"])): False}), "cuBLASLt"),
    "compiled_parity_inconsistent": (lambda p: _part_c(p)["bf16_compiled_parity"].update(
        logits_max_abs_diff_vs_bf16_graph=0.0 if _part_c(p)["bf16_compiled_parity"]["logits_rel_diff_vs_bf16_graph"] > 0
        else 0.5), "logits errors"),
    "split_reads_exact_both": (lambda p: [r["split_reads_end"].update(train=r["split_reads_end"]["train"] + 1)
                                          for r in (p["scoring_ledger"], p["summary"]["scoring_ledger"])],
                               "split reads"),
    "calibration_starts": (lambda p: _shift_calibration_start(p), "seeded draw"),
    "quantizer_kernel_identity": (lambda p: _rename_profile_kernel(p, b.MODES[0], "_fp8_row_kernel", "_fp8_tensor_kernel"),
                                  "launches"),
    # commit 1c
    "canonical_flag_integer": (lambda p: p.update(canonical=int(p["canonical"])), "canonical flags"),
    "shakedown_flag_integer": (lambda p: p.update(shakedown=int(p["shakedown"])), "canonical flags"),
    "l2_cache_bytes": (lambda p: p["meta"]["environment"].update(
        l2_cache_bytes=p["meta"]["environment"]["l2_cache_bytes"] * 2), "run_config_hash"),
    "l2_cache_and_flush_bytes": (lambda p: (p["meta"]["environment"].update(
        l2_cache_bytes=p["meta"]["environment"]["l2_cache_bytes"] * 2),
        p["part_a"].update(l2_flush_bytes=p["part_a"]["l2_flush_bytes"] * 2)), "run_config_hash"),
    "launch_count_not_exact": (lambda p: _unit(p)["bf16_kernels"].update(other=_unit(p)["bf16_kernels"]["other"] + 1e-12),
                               "whole number"),
    "part_a_split_replay_counts": (lambda p: _split_profile_kernel(p), "kernel"),
    "environment_cudnn_object": (lambda p: p["meta"]["environment"].update(cudnn={"version": 92400}), "environment"),
    "environment_torch_list": (lambda p: p["meta"]["environment"].update(torch=["2.14.1"]), "environment"),
    "environment_cuda_dict": (lambda p: p["meta"]["environment"].update(cuda={"v": "13.0"}), "environment"),
    "environment_host_cpus_bool": (lambda p: p["meta"]["environment"].update(host_cpus=True), "environment"),
    "telemetry_utilization_above_100": (lambda p: p["meta"]["gpu_telemetry"]["end"].update({"utilization.gpu": 150.0}),
                                        "telemetry"),
    "telemetry_before_start": (lambda p: p["meta"]["gpu_telemetry"]["start"].update(
        time=c502._timestamp(p["meta"]["timestamp_start"], "t").timestamp() - 60.0), "telemetry"),
    "telemetry_after_end": (lambda p: p["meta"]["gpu_telemetry"]["end"].update(
        time=c502._timestamp(p["meta"]["timestamp_end"], "t").timestamp() + 60.0), "telemetry"),
    "unit_seconds_beyond_part": (lambda p: _unit(p)["seconds"].update(
        part_b_val=p["meta"]["part_seconds"]["part_b_val"] + 1.0), "unit seconds"),
    "unit_seconds_sum_beyond_part": (lambda p: [u["seconds"].update(
        part_b_test=p["meta"]["part_seconds"]["part_b_test"] / len(p["units"]) + 1.0) for u in p["units"]],
        "unit seconds"),
    "compiled_seconds_beyond_unit": (lambda p: _unit(p)["bf16_compiled"]["test"].update(
        seconds=_unit(p)["seconds"]["part_b_test"] + 1.0), "compiled BF16"),
    "fidelity_bits_without_max_abs": (lambda p: next(iter(_part_c(p)["exact_reference_fidelity"].values())).update(
        exact_reference_rel_l2=1e-3, exact_reference_max_abs_diff=0.0), "fidelity"),
    "fidelity_max_abs_without_rel": (lambda p: next(iter(_part_c(p)["exact_reference_fidelity"].values())).update(
        unequal_logits=max(1, next(iter(_part_c(p)["exact_reference_fidelity"].values()))["unequal_logits"]),
        exact_reference_rel_l2=0.0, exact_reference_max_abs_diff=0.5), "fidelity"),
    "shakedown_checkpoint_name": (lambda p: _unit(p, seed=2)["training"].update(
        checkpoint_file=_unit(p, seed=1)["training"]["checkpoint_file"]), "shakedown training record"),
    "shakedown_checkpoint_duplicated": (lambda p: _unit(p, seed=2)["training"].update(
        {k: _unit(p, seed=1)["training"][k] for k in ("checkpoint_sha256", "checkpoint_file_sha256")}),
        "share a checkpoint"),
    "synthetic_digests_zero": (lambda p: _set_synthetic_digests(p, dict.fromkeys(b.READ_SPLITS, "0" * 64)),
                               "synthetic shards"),
    "synthetic_digest_swapped": (lambda p: _set_synthetic_digests(p, {**b.SYNTHETIC_SHARD_SHA256,
                                                                      "test": b.SYNTHETIC_SHARD_SHA256["val"]}),
                                 "synthetic shards"),
}


def _set_synthetic_digests(p, digests):
    """Other shard digests, consistently recorded (the run hash and the opening follow them)."""
    for k, v in p["data"]["splits"].items():
        v["sha256"] = digests[k]
    meta = p["meta"]
    p["run_config_hash"] = b.run_config_hash(p["shakedown"], p["protocol"], meta["code_sha256"], meta["git_sha"],
                                             meta["environment"], digests)
    p["data"]["test_access"]["this_opening"]["run_config_hash"] = p["run_config_hash"]


def _bump_summary_retention(p):
    """Change the stored pooled test retention (whatever it is) and check that it changed."""
    entry = p["summary"]["part_b"][next(iter(p["summary"]["part_b"]))]
    old = entry["test_retention_pooled_ranked"]
    entry["test_retention_pooled_ranked"] = 1.0 if old is None else old + 0.5
    assert entry["test_retention_pooled_ranked"] != old


def _split_profile_kernel(p):
    """Split one Part A GEMM name into two names of half the replays each: the kind totals stay whole per call."""
    row = p["part_a"]["shapes"][0]
    raw = row["kernel_profile"]["bf16_cublas"]
    name, e = next(iter(raw.items()))
    half = e["count"] // 2
    raw[name] = {**e, "count": half, "launches": half / b.PROFILE_REPS_A}
    raw[name + "_split"] = {**e, "count": e["count"] - half, "launches": (e["count"] - half) / b.PROFILE_REPS_A}
    row["kernel_profile"]["bf16_cublas"] = dict(sorted(raw.items()))
    row["kernel_kinds"]["bf16_cublas"] = b.kinds_of(row["kernel_profile"]["bf16_cublas"])
SHAKEDOWN_ONLY_TAMPERS = {"c6_03_record_in_shakedown", "candidate_c6_03_digest_in_shakedown", "shakedown_checkpoint_name",
                          "shakedown_checkpoint_duplicated", "synthetic_digests_zero", "synthetic_digest_swapped"}


def _shift_calibration_start(p):
    """Move one calibration window to the next free window: still sorted, unique and aligned, but not the draw."""
    c = next(iter(p["calibration"].values()))
    starts, seq = c["starts"], c["seq_len"]
    i = next(i for i in range(len(starts) - 1) if starts[i + 1] - starts[i] > seq)
    starts[i] += seq


def _rename_profile_kernel(p, method, old, new):
    """Relabel one Part A kernel to another name of the same kind (the kind totals stay consistent)."""
    row = p["part_a"]["shapes"][0]
    raw = row["kernel_profile"][method]
    raw[new] = raw.pop(old)
    row["kernel_profile"][method] = dict(sorted(raw.items()))


def _profile_gemm(p):
    raw = p["part_a"]["shapes"][0]["kernel_profile"][_primary(p)]
    return next(v for v in raw.values() if v["kind"] == "fp8_gemm")


def _inject_bf16_gemm(p, method, name="nvjet_sm120_tst_mma_128x64x64_injected"):
    """Ten extra launches per call, recorded consistently in the raw profile and the kind totals."""
    row = p["part_a"]["shapes"][0]
    raw = row["kernel_profile"][method]
    raw[name] = {"us": 1.0, "launches": 10.0, "count": 10 * b.PROFILE_REPS_A, "kind": b.kernel_kind(name)}
    row["kernel_profile"][method] = dict(sorted(raw.items()))
    row["kernel_kinds"][method] = b.kinds_of(row["kernel_profile"][method])


def _check_shakedown(s):
    assert b.validate_results(copy.deepcopy(s)) == s and s["canonical"] is False and s["shakedown"] is True
    assert s["fp8_module_probes"]["passed"] and s["fp8_module_probes"]["cases"] == 30
    assert s["scoring_ledger"]["val_scorings"] == b.expected_scorings(s["protocol"])["val"]
    assert s["scoring_ledger"]["split_reads_at_freeze"]["test"] == 0 and s["scoring_ledger"]["test_scored_only_after_freeze"]
    a = s["analysis"]
    assert a["hardware"]["unintended_fallbacks"] == 0 and a["hardware"]["fp8_modules"] > 0
    assert a["hardware"]["fp8_gemm_kernels"] >= a["hardware"]["fp8_modules"]
    assert a["hardware_vs_emulation"]["passed"] and a["hardware_vs_emulation"]["max_abs_nll_difference"] <= 1e-3
    assert a["c6_03_reproduction"]["exact_rows"] == 0  # no C6-03 comparator for synthetic checkpoints
    assert set(s["part_c"]["models"]) == {"shake_a", "shake_wide"} and set(s["pareto"]) == {"shake_a"}
    assert s["fp8_mode_selection"]["primary"] in b.MODES
    for preset, ret in a["retention"].items():
        assert set(ret["val"]) == set(b.MODES) and set(ret["test"]) == {_primary(s)}
    for row in s["part_c"]["models"].values():
        assert len(row["timing"]) == 66 and row["summary"]["aa_control"]["rel_diff"] < 0.5
    assert {k: v["sha256"] for k, v in s["data"]["splits"].items()} == b.SYNTHETIC_SHARD_SHA256
    for u in s["units"]:
        assert u["training"]["checkpoint_file"] == b.shakedown_checkpoint_name(s["protocol"], u["preset"], u["seed"])


def test_shakedown_is_valid_and_complete(shakedown):
    _check_shakedown(shakedown)
    text = " ".join(shakedown["caveats"])
    assert "test.bin (synthetic shakedown)" in text and "no pinned FineWeb-Edu file was hashed or read" in text
    assert "Shards(verify=True)" not in text and "BF16-tier test NLLs were known" not in text


@needs_fp8
def test_real_shakedown_run_is_valid_and_complete(gpu_shakedown):
    _check_shakedown(gpu_shakedown)


@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_validator_rejects_tampering_of_a_shakedown(shakedown, name):
    fn, match = TAMPERS[name]
    payload = copy.deepcopy(shakedown)
    assert payload == shakedown  # the baseline validated in the fixture
    fn(payload)
    assert not b._strict_equal(payload, shakedown), name  # the probe changed the result (1 is not True)
    with pytest.raises(ValueError, match=match):
        b.validate_results(json.loads(json.dumps(payload)) if name != "nan" else payload, canonical=False)


def test_validator_refuses_a_shakedown_as_canonical(shakedown):
    with pytest.raises(ValueError):
        b.validate_results(copy.deepcopy(shakedown), canonical=True)


def test_external_evidence_of_a_shakedown(shakedown, tmp_path):
    out = b.recorded_args(shakedown["meta"]["argv"]).output
    log = b.work_dir(out) / "c6_04_test_access_log.jsonl"
    checkpoints = {p: b.work_dir(out) / "checkpoints" for p in shakedown["protocol"]["presets"]}
    report = b.verify_external_evidence(shakedown, log_path=log, checkpoint_dirs=checkpoints)
    assert report["test_access_log"] == "verified" and set(report["checkpoints"].values()) == {"verified"}
    assert b.verify_external_evidence(shakedown, log_path=tmp_path / "none.jsonl",
                                      checkpoint_dirs={})["test_access_log"] == "absent"
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"git_sha": None}) + "\n")
    with pytest.raises(ValueError, match="test-access log"):
        b.verify_external_evidence(shakedown, log_path=bad, checkpoint_dirs={})
    name = _unit(shakedown)["training"]["checkpoint_file"]
    (tmp_path / name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        b.verify_external_evidence(shakedown, log_path=log, checkpoint_dirs={_unit(shakedown)["preset"]: tmp_path})


# ======================================================================================
# The committed canonical result
# ======================================================================================
@pytest.fixture(scope="module")
def canonical():
    unpinned = CANONICAL_SHA256 is None and CANONICAL_PRODUCER is None
    if unpinned and not CANONICAL_RESULT.exists():  # the producer commit, before its canonical run
        pytest.skip("the canonical result is pinned in the commit that adds it")
    assert CANONICAL_SHA256 is not None and CANONICAL_PRODUCER is not None and CANONICAL_RESULT.is_file(), \
        "the canonical result, its SHA-256 and its producer are committed together"
    data = CANONICAL_RESULT.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CANONICAL_SHA256
    payload = json.loads(data)
    b.validate_results(copy.deepcopy(payload), canonical=True)  # the unmutated baseline is valid
    return payload


def test_canonical_pins_and_result_are_present_together():
    pins = (CANONICAL_SHA256 is None, CANONICAL_PRODUCER is None)
    assert pins in ((True, True), (False, False)), "pin the canonical SHA-256 and its producer together"
    assert CANONICAL_RESULT.exists() == (pins == (False, False))


def test_committed_canonical_result_is_pinned_and_valid(canonical):
    payload = b.validate_results(copy.deepcopy(canonical), canonical=True, output=b.CANONICAL_OUTPUT)
    assert payload["meta"]["git_sha"] == CANONICAL_PRODUCER and payload["schema_version"] == b.SCHEMA_VERSION
    assert payload["schedules_sha256"] == C6_03_SCHEDULES_SHA256
    assert payload["data"]["test_access"]["c6_03_openings"] == b.c6_03_openings()
    assert payload["data"]["test_access"]["prior_openings"] == b.required_prior_openings()
    assert payload["meta"]["superseded_receipts"] == list(b.SUPERSEDED_RECEIPTS)
    assert payload["meta"]["aborted_openings"] == list(b.ABORTED_OPENINGS)


def test_canonical_result_reproduces_c6_03_and_has_no_fallback(canonical):
    a = canonical["analysis"]
    rep = a["c6_03_reproduction"]
    assert rep["exact_rows"] == 6 * 2 * (1 + 32) and rep["exact_rows_equal"] == rep["exact_rows"]
    assert rep["max_abs_nll_difference_exact_rows"] == 0.0
    assert rep["effective_weights_matching_c6_03"] == [18, 18] and rep["static_scale_ranges_equal"] == 6
    hw = a["hardware"]
    assert hw["unintended_fallbacks"] == 0 and hw["fp8_gemm_kernels"] == hw["fp8_modules"] > 0
    assert hw["fp4_gemm_kernels"] == hw["nvfp4_modules"] > 0
    assert a["hardware_vs_emulation"]["passed"] and a["hardware_vs_emulation"]["max_abs_nll_difference"] <= 1e-3
    assert canonical["data"]["splits"]["test"]["tokens"] == 2000081
    assert all(u["bf16"]["test"]["tokens"] == 1999872 for u in canonical["units"])


def test_canonical_part_c_covers_three_models_with_every_cell(canonical):
    models = canonical["part_c"]["models"]
    assert list(models) == ["50m", "120m", "w2048_6l"] and models["w2048_6l"]["weights"]["kind"] == "random_rtn"
    for row in models.values():
        assert len(row["timing"]) == 66 and all(row["checks"].values())
    assert set(canonical["pareto"]) == {"50m", "120m"}


@pytest.mark.parametrize("name", ["val_nll", "primary_mode", "census_fp8_modules", "bf16_fallback", "emulation_gap",
                                  "schedule", "test_opening_mode", "ledger", "part_c_kernels", "caveat", "summary",
                                  "pareto", "code_sha", "rel_l2_negative", "profile_erased", "profile_negative_count",
                                  "bf16_gemm_in_fp8_gemm_only_tensor", "calibration_empty", "ledger_end_negative_both",
                                  "superseded_receipts"])
def test_validator_rejects_tampering_of_the_canonical_result(canonical, name):
    fn, match = TAMPERS[name]
    payload = copy.deepcopy(canonical)
    fn(payload)
    with pytest.raises(ValueError, match=match):
        b.validate_results(json.loads(json.dumps(payload)), canonical=True)


@pytest.mark.parametrize("name", sorted(V1_UNIT_TAMPERS))
def test_validator_rejects_a_canonical_gptq_digest_mismatch(canonical, name):
    payload = copy.deepcopy(canonical)
    V1_UNIT_TAMPERS[name](payload)
    with pytest.raises(ValueError, match="GPTQ|candidate|static global scale range|timed weights"):
        b.validate_results(payload, canonical=True)


def test_validator_requires_the_superseded_opening(canonical):
    payload = copy.deepcopy(canonical)
    payload["data"]["test_access"]["prior_openings"] = []
    with pytest.raises(ValueError, match="superseded run|caveats"):
        b.validate_results(payload, canonical=True)


def test_validator_rejects_a_changed_c6_03_comparator_row(canonical):
    payload = copy.deepcopy(canonical)
    unit = payload["units"][0]
    key = next(iter(unit["c6_03"]["rows"]))
    unit["c6_03"]["rows"][key]["test"] += 1e-9
    with pytest.raises(ValueError, match="comparator"):
        b.validate_results(payload, canonical=True)
    payload = copy.deepcopy(canonical)
    row = next(r for r in payload["units"][0]["grid"] if r["tier"] == "bf16")
    row["test_nll"] += 1e-12
    row["test_delta_nll"] += 1e-12
    row["test_ppl"] = math.exp(row["test_nll"])
    with pytest.raises(ValueError, match="C6-03|analysis"):
        b.validate_results(payload, canonical=True)


def test_canonical_external_evidence(canonical):
    """Release verification: every retained artifact outside git must be present and verified."""
    report = b.verify_external_evidence(canonical)
    if not b.external_evidence_complete(report, canonical):
        pytest.skip(f"the retained artifacts are not in this checkout: {report}")
    assert report["test_access_log"] == "verified" and set(report["aborted_transcripts"].values()) == {"verified"}


# ======================================================================================
# Commit 1b: fp8_blackwell on the CPU (no kernel launch: buffers, loads, conversions, emulation)
# ======================================================================================
def _cpu_layer(mode, N=32, K=64, seed=0, scale=0.25):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(N, K, generator=g) * 0.02
    return f8m.FP8Linear.from_weight(W, mode, torch.tensor(scale) if mode in f8m.STATIC_MODES else None)


def _held(layer):
    """Identity, pointer and values of every registered buffer (meta tensors by identity only)."""
    return {n: (t, None if t is None else t.data_ptr(), t.clone() if f8m._readable(t) else None)
            for n, t in layer._buffers.items()}


def _kept(layer, held):
    now = layer._buffers
    return set(now) == set(held) and all(
        now[n] is t and (t is None or (t.data_ptr() == ptr and (v is None or torch.equal(t, v))))
        for n, (t, ptr, v) in held.items())


def test_cpu_constructor_normalizes_inputs_and_never_returns_an_invalid_layer():
    codes, scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, True)
    plain = f8m.FP8Linear(codes, scale, mode=f8m.ROWWISE)
    built = f8m.FP8Linear(nn.Parameter(codes.view(torch.uint8), requires_grad=False),
                          nn.Parameter(scale, requires_grad=False), mode=f8m.ROWWISE)
    assert built.buffers_valid() and all(type(t) is torch.Tensor for t in built.buffers())
    assert torch.equal(built.weight_bytes, plain.weight_bytes) and torch.equal(built.weight_scale, plain.weight_scale)
    lazy = f8m.FP8Linear(codes, torch._neg_view(-scale), mode=f8m.ROWWISE)
    assert lazy.buffers_valid() and torch.equal(lazy.weight_scale, scale)
    for bad in (codes.to("meta"), torch.nested.nested_tensor([codes.view(torch.uint8)[0], codes.view(torch.uint8)[1]])):
        with pytest.raises(ValueError, match="storage"):
            f8m.FP8Linear(bad, scale, mode=f8m.ROWWISE)
    with pytest.raises(ValueError, match="storage"):
        f8m.FP8Linear(codes, scale.to_sparse(), mode=f8m.ROWWISE)
    with pytest.raises(ValueError, match="multiples of 16"):
        f8m.FP8Linear(codes[:, :40], scale, mode=f8m.ROWWISE)


@pytest.mark.parametrize("strict", [True, False])
def test_cpu_assign_validates_the_complete_buffer_set_before_any_change(strict):
    layer = _cpu_layer(f8m.TENSOR_STATIC)
    alias = layer.weight_bytes.view(torch.float32)[0, 0]  # a scalar FP32 view of the surviving weight bytes
    assert alias.shape == () and alias.data_ptr() % 4 == 0 and f8m._overlap(alias, layer.weight_bytes)
    for name in ("input_scale", "weight_scale"):
        held = _held(layer)
        with pytest.raises(ValueError, match="assign=True"):  # partial: the surviving weight bytes would alias it
            layer.load_state_dict({name: alias}, strict=False, assign=True)
        assert _kept(layer, held) and layer.buffers_valid(), name
        held = _held(layer)
        state = {**{k: v.clone() for k, v in layer.state_dict().items()}, name: alias}
        with pytest.raises(ValueError, match="assign=True"):  # complete: two incoming buffers alias each other
            state["weight_bytes"] = layer.weight_bytes
            layer.load_state_dict(state, strict=strict, assign=True)
        assert _kept(layer, held) and layer.buffers_valid(), name
    fresh = {k: v.clone() for k, v in _cpu_layer(f8m.TENSOR_STATIC, seed=3).state_dict().items()}
    keys = layer.load_state_dict({"input_scale": fresh["input_scale"]}, strict=False, assign=True)
    assert keys.missing_keys == ["weight_bytes", "weight_scale"] and layer.buffers_valid()
    assert layer.input_scale is fresh["input_scale"]


@pytest.mark.parametrize("order", ["weight_first", "input_first"])
def test_cpu_copy_load_of_swapped_scales_keeps_both_values_and_the_storage(order):
    layer = _cpu_layer(f8m.TENSOR_STATIC)
    with torch.no_grad():
        layer.weight_scale.fill_(2.0)
        layer.input_scale.fill_(3.0)
    ptrs = {n: t.data_ptr() for n, t in layer.named_buffers()}
    pairs = [("weight_scale", layer.input_scale), ("input_scale", layer.weight_scale)]
    state = {"weight_bytes": layer.weight_bytes, **dict(pairs if order == "weight_first" else pairs[::-1])}
    layer.load_state_dict(state)
    assert (layer.weight_scale.item(), layer.input_scale.item()) == (3.0, 2.0)
    assert {n: t.data_ptr() for n, t in layer.named_buffers()} == ptrs and layer.buffers_valid()


def test_cpu_meta_sparse_and_nested_inputs_are_refused_before_any_change():
    layer = _cpu_layer(f8m.ROWWISE)
    state = {k: v.clone() for k, v in layer.state_dict().items()}
    for name, value in (("weight_bytes", state["weight_bytes"].to("meta")), ("weight_scale", state["weight_scale"].to_sparse()),
                        ("weight_scale", state["weight_scale"].to("meta")),
                        ("weight_scale", torch.nested.nested_tensor([state["weight_scale"]]))):
        for strict in (True, False):
            for assign in (False, True):
                held = _held(layer)
                with pytest.raises(ValueError, match="meta, sparse or nested|no silent cast"):
                    layer.load_state_dict({**state, name: value}, strict=strict, assign=assign)
                assert _kept(layer, held), (name, strict, assign)


def test_cpu_unusable_destination_is_replaced_or_refused_cleanly():
    layer = _cpu_layer(f8m.TENSOR_STATIC)
    state = {k: v.clone() for k, v in _cpu_layer(f8m.TENSOR_STATIC, seed=5).state_dict().items()}
    layer._buffers["weight_scale"] = torch.empty((), device="meta")
    assert not layer.buffers_valid()
    held = _held(layer)
    with pytest.raises(ValueError, match="cannot be rebuilt"):  # omitted and unreadable: refused, nothing moved
        layer.load_state_dict({k: v for k, v in state.items() if k != "weight_scale"}, strict=False)
    assert _kept(layer, held) and layer.weight_bytes.device.type == "cpu"
    layer.load_state_dict(state)  # a full load skips the unreadable old buffer and installs the values
    assert layer.buffers_valid() and all(torch.equal(getattr(layer, k), v) for k, v in state.items())
    meta = copy.deepcopy(layer)
    meta._buffers["weight_bytes"] = torch.empty(32, 64, dtype=torch.uint8, device="meta")
    assert meta._device(state).type == "cpu"  # the device follows real storage, not a meta buffer
    meta.load_state_dict(state)
    assert meta.buffers_valid() and meta.weight_bytes.device.type == "cpu"
    sparse = copy.deepcopy(layer)
    sparse._buffers["weight_scale"] = torch.zeros(3).to_sparse()
    with pytest.raises(ValueError, match="cannot be rebuilt"):
        sparse.load_state_dict({k: v for k, v in state.items() if k != "weight_scale"}, strict=False)


@pytest.mark.parametrize("nested", [False, True])
def test_cpu_load_keys_match_exactly_as_pytorch(nested):
    layer = _cpu_layer(f8m.TENSOR_STATIC)
    module, prefix = (nn.Sequential(nn.Identity(), layer), "1.") if nested else (layer, "")
    state = {prefix + k: v.clone() for k, v in _cpu_layer(f8m.TENSOR_STATIC, seed=2).state_dict().items()}
    for extra in ("weight_bytes.foo", "weight_scale.bar", "input_scale.baz", "_extra_state", "other"):
        held = _held(layer)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            module.load_state_dict({**state, prefix + extra: torch.ones(1)})
        assert _kept(layer, held), extra
        keys = module.load_state_dict({**state, prefix + extra: torch.ones(1)}, strict=False)
        assert keys.unexpected_keys == [prefix + extra] and keys.missing_keys == [], extra
        assert torch.equal(layer.weight_bytes, state[prefix + "weight_bytes"]) and layer.buffers_valid()
    held = _held(layer)
    with pytest.raises(RuntimeError, match="Missing key"):
        module.load_state_dict({k: v for k, v in state.items() if not k.endswith("weight_scale")})
    assert _kept(layer, held)


class _TaggedFP8Linear(f8m.FP8Linear):
    """A subclass with extra state: ``_extra_state`` is its key."""
    tag = None

    def get_extra_state(self):
        return {"tag": self.tag}

    def set_extra_state(self, state):
        self.tag = state["tag"]


def test_cpu_extra_state_and_load_pre_hooks_follow_pytorch():
    codes, scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, True)
    tagged, source = _TaggedFP8Linear(codes, scale, mode=f8m.ROWWISE), _TaggedFP8Linear(codes, scale * 2, mode=f8m.ROWWISE)
    source.tag = "v2"
    state = source.state_dict()
    assert "_extra_state" in state
    tagged.load_state_dict(state)
    assert tagged.tag == "v2" and torch.equal(tagged.weight_scale, scale * 2)
    held = _held(tagged)
    with pytest.raises(RuntimeError, match="Missing key.*_extra_state"):
        tagged.load_state_dict({k: v for k, v in state.items() if k != "_extra_state"})
    assert _kept(tagged, held)
    layer = _cpu_layer(f8m.ROWWISE)
    old = {"codes": codes.view(torch.uint8).clone(), "weight_scale": scale.clone()}

    def migrate(module, state_dict, prefix, *args):  # an old checkpoint layout, renamed before the key check
        if prefix + "codes" in state_dict:
            state_dict[prefix + "weight_bytes"] = state_dict.pop(prefix + "codes")

    handle = layer.register_load_state_dict_pre_hook(migrate)
    layer.load_state_dict(old)
    handle.remove()
    assert torch.equal(layer.weight_bytes, old["codes"]) and layer.buffers_valid()
    with pytest.raises(RuntimeError, match="Unexpected key.*codes"):
        layer.load_state_dict(old)


def test_cpu_registry_damage_mode_and_nested_tensors_are_invalid_then_repaired():
    state = {k: v.clone() for k, v in _cpu_layer(f8m.TENSOR_DYN).state_dict().items()}
    deleted = _cpu_layer(f8m.TENSOR_DYN)
    del deleted._buffers["input_scale"]  # the empty slot of a dynamic layer is gone
    assert not deleted.buffers_valid()
    deleted.load_state_dict(state)
    assert deleted.buffers_valid() and deleted.input_scale is None and "input_scale" in deleted._buffers
    param = _cpu_layer(f8m.TENSOR_DYN)
    param._parameters["weight_scale"] = nn.Parameter(param._buffers.pop("weight_scale"), requires_grad=False)
    assert not param.buffers_valid() and isinstance(param.weight_scale, nn.Parameter)
    keys = param.load_state_dict({k: v for k, v in state.items() if k != "weight_scale"}, strict=False)
    assert keys.missing_keys == ["weight_scale"] and param.buffers_valid() and "weight_scale" not in param._parameters
    masked = _cpu_layer(f8m.TENSOR_DYN)
    masked._parameters["weight_scale"] = nn.Parameter(masked.weight_scale.clone(), requires_grad=False)
    assert not masked.buffers_valid()  # a Parameter of the same name would mask the buffer in getattr
    child = _cpu_layer(f8m.TENSOR_DYN)
    child._modules["weight_bytes"] = nn.Identity()
    assert not child.buffers_valid()
    child.load_state_dict(state)
    assert child.buffers_valid() and "weight_bytes" not in child._modules
    shadow = _cpu_layer(f8m.TENSOR_DYN)
    shadow._modules["input_scale"] = nn.Identity()
    assert not shadow.buffers_valid()
    bad_mode = _cpu_layer(f8m.TENSOR_DYN)
    bad_mode.mode = "fp8_blockwise"
    assert bad_mode.buffers_valid() is False
    with pytest.raises(ValueError, match="unknown FP8 mode"):
        bad_mode.load_state_dict(state)
    nested = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
    assert not f8m._plain(nested) and not f8m._readable(nested)
    hidden = _cpu_layer(f8m.TENSOR_DYN)
    hidden._buffers["weight_scale"] = nested
    assert hidden.buffers_valid() is False


def test_cpu_module_census_counts_an_invalid_mode_as_other():
    from research.quant_ptq import micro_rotated_ptq as q
    model, _ = _model(device="cpu")
    linears = dict(q.quantized_linears(model))
    name = sorted(linears)[0]
    layer = f8m.FP8Linear.from_linear(linears[name], f8m.ROWWISE)
    e2e._swap(model, {name: layer})
    assert f8m.module_census(model)["fp8_modules"] == 1
    layer.mode = "not_a_mode"
    census = f8m.module_census(model)
    assert census["fp8_modules"] == 0 and census["other_modules"] == 1 and sum(census["fp8_modes"].values()) == 0


@pytest.mark.parametrize("mode", MODES3)
def test_cpu_conversions_keep_fp32_scales_and_restore_registrations_on_failure(mode):
    layer = _cpu_layer(mode)
    want = {n: t.clone() for n, t in layer.named_buffers()}
    for convert in (lambda m: m.half(), lambda m: m.bfloat16(), lambda m: m.to(torch.float16),
                    lambda m: m.to(torch.bfloat16), lambda m: m.float(), lambda m: m.double()):
        convert(layer)
        assert all(t.dtype == want[n].dtype and torch.equal(t, want[n]) for n, t in layer.named_buffers())
    layer.share_memory()
    assert all(t.is_shared() for t in layer.buffers()) and layer.buffers_valid()
    meta = copy.deepcopy(layer).to("meta")
    assert all(t.is_meta for t in meta.buffers()) and not meta.buffers_valid()
    meta.to_empty(device="cpu")
    assert meta.buffers_valid() and meta.weight_scale.dtype == torch.float32
    meta.load_state_dict(layer.state_dict())
    assert all(torch.equal(getattr(meta, n), t) for n, t in want.items())
    broken = copy.deepcopy(layer)
    broken._buffers["weight_bytes"] = None
    held = dict(broken._buffers)
    broken.half()  # a missing weight buffer no longer drops the scales
    assert set(broken._buffers) == set(held) and broken.weight_scale.dtype == torch.float32
    assert torch.equal(broken.weight_scale, want["weight_scale"])
    calls = []

    def failing(t):
        calls.append(t)
        if len(calls) == 2:
            raise RuntimeError("conversion failed")
        return t.clone()

    held = dict(layer._buffers)
    with pytest.raises(RuntimeError, match="conversion failed"):
        layer._apply(failing)
    assert all(layer._buffers[n] is t for n, t in held.items()) and set(layer._buffers) == set(held)
    emu = f8m.EmulatedFP8Linear(layer).to(torch.bfloat16)
    assert emu.weight_values.dtype == torch.float32 and layer.weight_scale.dtype == torch.float32


@pytest.mark.parametrize("mode", MODES3)
def test_cpu_empty_axes_plans_weights_and_the_emulator(mode):
    assert f8m.tensor_plan(0)["amax_programs"] == f8m.tensor_plan(0)["quant_programs"] == 0
    for M, K in ((0, 64), (5, 0), (0, 0)):
        assert f8m.quantizer_plan(M, K, mode)["launches"] == 0, (M, K)
    assert f8m.row_plan(7, 0)["programs"] == 0 and f8m.row_plan(0, 512)["programs"] == 0
    assert f8m.quantizer_plan(5, 64, mode)["launches"] == (2 if mode == f8m.TENSOR_DYN else 1)
    for shape in ((0, 64), (32, 0), (0, 0)):
        codes, scale = f8m.quantize_weight(torch.zeros(shape), mode == f8m.ROWWISE)
        assert codes.shape == shape and torch.all(scale == f8m.MIN_AMAX / f8m.FP8_MAX)
    for N, K in ((32, 0), (0, 64)):
        empty = f8m.EmulatedFP8Linear(f8m.FP8Linear.from_weight(torch.zeros(N, K), mode,
                                                               torch.tensor(0.1) if mode in f8m.STATIC_MODES else None))
        assert empty.layer.buffers_valid()
        out = empty(torch.randn(3, K))
        assert out.shape == (3, N) and torch.all(out == 0)
    layer = _cpu_layer(mode)
    emu = f8m.EmulatedFP8Linear(layer)
    assert emu(torch.randn(0, 64)).shape == (0, 32) and emu(torch.randn(2, 0, 64)).shape == (2, 0, 32)
    with pytest.raises(ValueError, match="shape"):
        emu(torch.randn(8, 32))
    with pytest.raises(ValueError, match="shape"):
        emu(torch.tensor(1.0))
    x = torch.randn(4, 64)
    before = emu(x)
    layer.load_state_dict(_cpu_layer(mode, seed=9).state_dict())  # the emulator follows the reloaded weights
    after = emu(x)
    assert not torch.equal(before, after) and torch.equal(after, f8m.EmulatedFP8Linear(_cpu_layer(mode, seed=9))(x))


def test_cpu_static_input_scale_guard_and_fp8_layers_keys():
    cpu = torch.device("cpu")
    scale = torch.tensor(0.25)
    assert f8m.static_input_scale(scale, cpu) is not None and f8m.static_input_scale(scale, cpu).data_ptr() == scale.data_ptr()
    lazy = f8m.static_input_scale(torch._neg_view(-scale), cpu)
    assert not lazy.is_neg() and lazy.item() == 0.25
    raw = bytearray(1) + bytearray(torch.tensor([0.25]).numpy().tobytes()) + bytearray(3)
    unaligned = torch.frombuffer(raw, dtype=torch.float32, offset=1, count=1)
    assert unaligned.data_ptr() % 4 == 1
    fixed = f8m.static_input_scale(unaligned, cpu)
    assert fixed.data_ptr() % 4 == 0 and fixed.item() == 0.25 and fixed.shape == ()
    for bad, match in ((nn.Parameter(scale.clone(), requires_grad=False), "plain"), (scale.to("meta"), "FP32 scalar"),
                       (scale.double(), "FP32 scalar"), (torch.ones(2), "FP32 scalar"), (None, "FP32 scalar")):
        with pytest.raises(ValueError, match=match):
            f8m.static_input_scale(bad, cpu)
    with pytest.raises(ValueError, match="FP32 scalar"):
        f8m.static_input_scale(scale, torch.device("meta"))
    linears = {"a": nn.Linear(64, 32, bias=False), "b": nn.Linear(64, 32, bias=False)}
    with pytest.raises(ValueError, match="input scale for every layer"):  # a missing key beside an extra key
        f8m.fp8_layers(linears, f8m.TENSOR_STATIC, {"a": scale, "zzz": scale})
    layers = f8m.fp8_layers(linears, f8m.TENSOR_STATIC, {"a": scale, "b": scale, "extra": scale})
    assert set(layers) == {"a", "b"} and all(m.buffers_valid() for m in layers.values())


# ======================================================================================
# Commit 1b: the driver on the CPU (receipts, the access log, profiles, external evidence)
# ======================================================================================
def _event(name, us=1.0):
    return SimpleNamespace(name=name, device_time=us, device_type=SimpleNamespace(name="CUDA"))


class _FakeProfiler:
    """``torch.profiler.profile`` stand-in: records the fake CUDA kernels launched while it is active."""
    active = None

    def __init__(self, activities=None):
        self.recorded = []

    def __enter__(self):
        _FakeProfiler.active = self
        return self

    def __exit__(self, *exc):
        _FakeProfiler.active = None
        return False

    def events(self):
        return list(self.recorded)


def _launch(name, us):
    if _FakeProfiler.active is not None:
        _FakeProfiler.active.recorded.append(_event(name, us))


def test_kernel_profile_records_only_the_replays(monkeypatch):
    """A 100 us L2 flush and a replay that launches 1 us kernels of the same names (``Memset (Device)`` and a
    ``FillFunctor`` fill): the flush runs outside every profiler session, so the replay keeps 1.0 us and its exact
    launch count."""
    fill = "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<unsigned char>>"
    memset = "Memset (Device)"
    monkeypatch.setattr(torch.profiler, "profile", _FakeProfiler)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    flush = SimpleNamespace(zero_=lambda: (_launch(memset, 100.0), _launch(fill, 100.0)))

    def replay():
        _launch(memset, 1.0)
        _launch(fill, 1.0)
        _launch("nvjet_sm120_qqtst_mma_128x64x64_TNNN", 5.0)

    reps = 20
    out = b.kernel_profile({"m": replay}, flush, reps)["m"]
    assert out[memset] == {"us": 1.0, "launches": 1.0, "count": reps, "kind": "other"}
    assert out[fill] == {"us": 1.0, "launches": 1.0, "count": reps, "kind": "other"}
    assert out["nvjet_sm120_qqtst_mma_128x64x64_TNNN"]["kind"] == "fp8_gemm"
    assert b.kinds_of(out) == {"fp8_gemm": 1.0, "other": 2.0}
    with pytest.raises(RuntimeError, match="no CUDA kernel"):  # a replay that launches nothing
        b.kernel_profile({"m": lambda: None}, flush, reps)
    half_idx = [0]

    def half_empty_replay():  # 10 sessions with 2 launches + 10 empty sessions: never passes as 1 launch/replay
        if half_idx[0] < 10:
            _launch("nvjet_sm120_qqtst_mma_128x64x64_TNNN", 1.0)
            _launch("nvjet_sm120_qqtst_mma_128x64x64_TNNN", 1.0)
        half_idx[0] += 1

    with pytest.raises(RuntimeError, match="no CUDA kernel"):
        b.kernel_profile({"m": half_empty_replay}, flush, reps)
    mismatch_idx = [0]

    def mismatched_replay():  # fixed graph whose kernel counts differ across replays
        _launch("nvjet_sm120_qqtst_mma_128x64x64_TNNN", 1.0)
        if mismatch_idx[0] == 1:
            _launch(memset, 1.0)
        mismatch_idx[0] += 1

    with pytest.raises(RuntimeError, match="replay 1 launched"):
        b.kernel_profile({"m": mismatched_replay}, flush, reps)
    var_idx = [0]

    def varying_duration_replay():  # fixed kernel-count map with varying device durations passes
        _launch("nvjet_sm120_qqtst_mma_128x64x64_TNNN", 1.0 + var_idx[0])
        var_idx[0] += 1

    varied = b.kernel_profile({"m": varying_duration_replay}, flush, 4)["m"]
    assert varied["nvjet_sm120_qqtst_mma_128x64x64_TNNN"] == {"us": 2.5, "launches": 1.0, "count": 4, "kind": "fp8_gemm"}
    # Dynamic compiled mode (fixed_graphs excludes bf16_compiled) still checks every session is non-empty.
    dyn_idx = [0]

    def compiled_replay():
        _launch("gemm_a", 1.0)
        if dyn_idx[0] == 1:
            _launch("gemm_b", 2.0)
        dyn_idx[0] += 1

    dyn = b.kernel_profile({"bf16_compiled": compiled_replay}, flush, 2, fixed_graphs=set())["bf16_compiled"]
    assert dyn["gemm_a"]["count"] == 2 and dyn["gemm_b"]["count"] == 1
    entries = b.profile_entries([_event("k", 2.0)] * 3 + [SimpleNamespace(name="cpu op", device_time=9.0,
                                                                          device_type=SimpleNamespace(name="CPU"))], 3)
    assert entries == {"k": {"us": 2.0, "launches": 1.0, "count": 3, "kind": "other"}}
    assert not hasattr(b, "flush_kernels")  # no flush attribution or subtraction is left


def test_record_test_access_rechecks_the_prefix_under_an_exclusive_lock(tmp_path, monkeypatch):
    log = tmp_path / "c6_04_test_access_log.jsonl"
    prefix = b.opening_prefix_bytes()
    log.write_bytes(prefix)
    locks = []
    real = fcntl.flock
    monkeypatch.setattr(b.fcntl, "flock", lambda fd, op: (locks.append(op), real(fd, op))[1])
    entry = b.record_test_access({"git_sha": "c" * 40}, "1" * 16, b.FROZEN_SCHEDULES_SHA256, "fp8_rowwise_dyn", log,
                                 b.TEST_ACCESS_LOG_REPO_PATH, canonical=True)
    assert locks == [fcntl.LOCK_EX, fcntl.LOCK_UN]
    assert entry["prior_openings"] == b.required_prior_openings()
    raw = log.read_bytes()
    assert raw.startswith(prefix) and raw[len(prefix):] == (json.dumps(entry["this_opening"]) + "\n").encode()
    with pytest.raises(RuntimeError, match="superseded and aborted"):  # line 4 exists: a second canonical append
        b.record_test_access({"git_sha": "d" * 40}, "2" * 16, b.FROZEN_SCHEDULES_SHA256, "fp8_rowwise_dyn", log,
                             b.TEST_ACCESS_LOG_REPO_PATH, canonical=True)
    assert log.read_bytes() == raw
    torn = tmp_path / "torn.jsonl"
    torn.write_bytes(prefix[:-1])
    with pytest.raises(RuntimeError, match="incomplete"):
        b.record_test_access({"git_sha": "e" * 40}, "3" * 16, "f" * 64, "fp8_rowwise_dyn", torn, "label")
    assert torn.read_bytes() == prefix[:-1]


@pytest.mark.parametrize("index", [0, 1])
def test_superseded_receipt_is_cross_checked_against_its_git_blob(monkeypatch, index):
    receipts = b.SUPERSEDED_RECEIPTS
    receipt = receipts[index]

    def with_(edited):
        return tuple(edited if i == index else r for i, r in enumerate(receipts))

    for key, value in (("producer_sha", "a" * 40), ("test_opening", {**receipt["test_opening"], "run_config_hash": "0" * 16}),
                       ("schema_version", "cycle6_c6_04.v0")):
        monkeypatch.setattr(b, "SUPERSEDED_RECEIPTS", with_({**receipt, key: value}))
        with pytest.raises(ValueError, match="does not name"):
            b.verify_superseded_receipts()
    monkeypatch.setattr(b, "SUPERSEDED_RECEIPTS", with_({**receipt, "result_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256"):
        b.verify_superseded_receipts()


def test_aborted_transcript_receipts(tmp_path, monkeypatch):
    transcript = tmp_path / "c6_04_canonical_55b784a.log"
    transcript.write_bytes(b"[c6-04] git 55b784a ...\n")
    (aborted,) = b.ABORTED_OPENINGS
    monkeypatch.setattr(b, "ABORTED_OPENINGS", ({**aborted, "transcript_sha256": hashlib.sha256(
        transcript.read_bytes()).hexdigest()},))
    assert b.verify_aborted_transcripts(default_dir=tmp_path) == {"55b784a": "verified"}
    assert b.verify_aborted_transcripts({"55b784a": transcript}) == {"55b784a": "verified"}
    assert b.verify_aborted_transcripts({aborted["producer_sha"]: transcript}) == {"55b784a": "verified"}
    assert b.verify_aborted_transcripts(default_dir=tmp_path / "none") == {"55b784a": "absent"}
    transcript.write_bytes(b"edited\n")
    with pytest.raises(ValueError, match="transcript receipt"):
        b.verify_aborted_transcripts(default_dir=tmp_path)


def _canonical_access(v1_result, producer="c" * 40):
    """The v1 result as a canonical payload with the v2 test-access record (enough for the external checks)."""
    p = copy.deepcopy(v1_result)
    p["data"]["test_access"].update(prior_openings=b.required_prior_openings(),
                                    this_opening={**p["data"]["test_access"]["this_opening"], "git_sha": producer})
    return p


def test_external_evidence_parses_only_the_prefix_through_this_run(v1_result, tmp_path, monkeypatch):
    p = _canonical_access(v1_result)
    log = tmp_path / "c6_04_test_access_log.jsonl"
    line4 = (json.dumps(p["data"]["test_access"]["this_opening"]) + "\n").encode()
    log.write_bytes(b.opening_prefix_bytes() + line4 + b"{not json\n")
    transcript = tmp_path / "c6_04_canonical_55b784a.log"
    transcript.write_bytes(b"transcript\n")
    (aborted,) = b.ABORTED_OPENINGS
    monkeypatch.setattr(b, "ABORTED_OPENINGS", ({**aborted, "transcript_sha256": hashlib.sha256(b"transcript\n").hexdigest()},))
    absent = {preset: tmp_path / "no_checkpoints" for preset in b.CANONICAL["presets"]}
    report = b.verify_external_evidence(p, log_path=log, checkpoint_dirs=absent)
    assert report["test_access_log"] == "verified" and report["aborted_transcripts"] == {"55b784a": "verified"}
    assert report["superseded_receipts"] == b.verify_superseded_receipts()
    assert not b.external_evidence_complete(report, p)  # the checkpoints are absent here
    assert b.verify_external_evidence(p, log_path=log, checkpoint_dirs=absent, transcript_path=tmp_path / "x.log"
                                      )["aborted_transcripts"] == {"55b784a": "absent"}
    v1_line, aborted_line, v2_line = b.opening_prefix_bytes().splitlines(keepends=True)
    reordered = (json.dumps(dict(reversed(list(json.loads(v1_line).items())))) + "\n").encode()  # same JSON, other bytes
    reordered_v2 = (json.dumps(dict(reversed(list(json.loads(v2_line).items())))) + "\n").encode()
    for label, raw in {"reordered_keys": reordered + aborted_line + v2_line + line4,
                       "reordered_keys_line_3": v1_line + aborted_line + reordered_v2 + line4,
                       "swapped": aborted_line + v1_line + v2_line + line4,
                       "swapped_2_3": v1_line + v2_line + aborted_line + line4,
                       "missing_aborted": v1_line + v2_line + line4, "missing_line_3": v1_line + aborted_line + line4,
                       "no_line_4": v1_line + aborted_line + v2_line}.items():
        log.write_bytes(raw)
        with pytest.raises(ValueError, match="test-access log"):
            b.verify_external_evidence(p, log_path=log, checkpoint_dirs=absent)
    log.write_bytes(b.opening_prefix_bytes() + line4)
    monkeypatch.setattr(b, "OPENING_PREFIX_SHA256", "0" * 64)  # the 3-line pin is enforced on its own
    with pytest.raises(ValueError, match="3-line test-access log prefix"):
        b.verify_external_evidence(p, log_path=log, checkpoint_dirs=absent)
    monkeypatch.setattr(b, "OPENING_PREFIX_SHA256", REAL_LOG_SHA256)
    for name in ("../ab_seed1_muon_ss3_54.pt", "/etc/passwd", "sub/x.pt", ".."):
        bad = copy.deepcopy(p)
        bad["units"][0]["training"]["checkpoint_file"] = name
        with pytest.raises(ValueError, match="plain file name"):
            b.verify_external_evidence(bad, log_path=log, checkpoint_dirs={"50m": tmp_path})


ARGV_CASES = {
    "plain": ["--synthetic-shakedown", "--output", "/tmp/x.json"],
    "silent": ["--synthetic-shakedown", "--silent", "--output", "/tmp/x.json"],
    "reordered": ["--output", "/tmp/x.json", "--silent", "--synthetic-shakedown"],
    "equals_form": ["--synthetic-shakedown", "--output=quick.json"],
    "canonical": [],
    "validate": ["--validate", "x.json"],
    "flag_only": ["--synthetic-shakedown"], "dangling_output": ["--synthetic-shakedown", "--output"],
    "output_only": ["--output", "/tmp/x.json"], "output_is_a_flag": ["--synthetic-shakedown", "--output", "--silent"],
    "unknown": ["--synthetic-shakedown", "--output", "/tmp/x.json", "--x"],
    "output_twice": ["--synthetic-shakedown", "--output", "/tmp/x.json", "--output", "/tmp/x.json"],
    "output_twice_mixed": ["--synthetic-shakedown", "--output=a.json", "--output", "b.json"],
    "silent_twice": ["--synthetic-shakedown", "--silent", "--silent", "--output", "/tmp/x.json"],
    "empty_output": ["--synthetic-shakedown", "--output="], "dash_output": ["--synthetic-shakedown", "--output=-x"],
    "reserved": ["--synthetic-shakedown", "--output", "results/cycle6_c6_04_x.json"],
    "canonical_silent": ["--silent"], "validate_and_shakedown": ["--validate", "x.json", "--synthetic-shakedown"],
    "abbreviated": ["--synthetic", "--output", "/tmp/x.json"], "positional": ["x"], "help": ["--help"],
}
ARGV_ACCEPTED = {"plain", "silent", "reordered", "equals_form", "canonical", "validate"}


@pytest.mark.parametrize("name", sorted(ARGV_CASES))
def test_startup_and_validator_share_one_argv_grammar(name):
    """``parse_args`` (startup) and ``recorded_args`` (the validator) accept and refuse exactly the same lists."""
    argv = ARGV_CASES[name]
    try:
        started = b.parse_args(argv)
    except SystemExit:
        started = None
    try:
        recorded = b.recorded_args(argv)
    except ValueError:
        recorded = None
    assert (started is not None) == (recorded is not None) == (name in ARGV_ACCEPTED), name
    if recorded is not None:
        assert (recorded.synthetic_shakedown, recorded.validate, recorded.silent) == (
            started.synthetic_shakedown, started.validate, started.silent)
        assert recorded.output == (None if name == "canonical" else started.output)


def test_shakedown_with_an_equals_form_output_validates_the_same(shakedown):
    p = copy.deepcopy(shakedown)
    out = b.recorded_args(p["meta"]["argv"]).output
    p["meta"]["argv"] = ["--synthetic-shakedown", "--silent", f"--output={out}"]
    p["meta"]["command"] = [*p["meta"]["command"][:2], *p["meta"]["argv"]]
    b.validate_results(copy.deepcopy(p), canonical=False)
    p["meta"]["argv"] = ["--synthetic-shakedown", f"--output={out}", "--output", str(out)]
    p["meta"]["command"] = [*p["meta"]["command"][:2], *p["meta"]["argv"]]
    with pytest.raises(ValueError, match="meta.argv"):
        b.validate_results(p, canonical=False)


def test_shakedown_records_training_and_split_reads():
    good = {"source": "trained_in_shakedown", "c6_01_cell": None, "checkpoint_file": "seed1_shake_a.pt",
            "checkpoint_sha256": "a" * 64, "checkpoint_file_sha256": "b" * 64}
    b._validate_shakedown_training(good, "unit")
    b._validate_shakedown_training(good, "unit", "seed1_shake_a.pt")
    with pytest.raises(ValueError, match="checkpoint name"):
        b._validate_shakedown_training(good, "unit", "seed2_shake_a.pt")
    assert b.shakedown_checkpoint_name(b.SHAKEDOWN, "shake_a", 2) == "seed2_shake_a_muon_ps3_blackwell_30steps.pt"
    for bad in ({**good, "checkpoint_file": "../x.pt"}, {**good, "checkpoint_sha256": "a" * 63}, {**good, "extra": 1},
                {**good, "source": "c6_01_result"}, {k: v for k, v in good.items() if k != "c6_01_cell"}):
        with pytest.raises(ValueError, match="shakedown training"):
            b._validate_shakedown_training(bad, "unit")
    assert b.expected_split_reads(b.CANONICAL) == ({"train": 1, "val": 1, "test": 0}, {"train": 1, "val": 1, "test": 1})
    at, end = b.expected_split_reads(b.SHAKEDOWN)  # one sequence length, six checkpoints trained on train.bin
    assert at == {"train": 7, "val": 1, "test": 0} and end == {**at, "test": 1}


def test_calibration_starts_are_the_seeded_draw(v1_result):
    for c in v1_result["calibration"].values():
        assert c["starts"] == b.calibration_starts(c["seed"], c["sequences"], c["seq_len"],
                                                   v1_result["data"]["splits"]["train"]["tokens"])


# ======================================================================================
# Commit 1b: the validator on an in-memory v2 adaptation of the v1 canonical result
# ======================================================================================
def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _fixture_producer() -> str | None:
    """A commit whose code this checkout runs unchanged and that holds no canonical result: the pinned producer, else
    HEAD (``None`` when the checkout differs from it, for example before the change is committed)."""
    sha = CANONICAL_PRODUCER or _git_head()
    if sha in {e["git_sha"] for e in b.required_prior_openings()}:
        return None
    try:
        modules = b._code_modules_at_commit(sha)
        same = (b._matches_current_summary_code(sha) and list(modules) == list(b.code_modules())
                and c503._code_sha256_at_commit(sha, tuple(modules)) == b.code_sha256())
    except ValueError:
        return None
    listing = c503._git("ls-tree", "--name-only", sha, "--", b.RESULT_REPO_PATH)
    return sha if same and listing.returncode == 0 and not listing.stdout.strip() else None


def _shifted(text, shift):
    return (c502._timestamp(text, "t") + shift).strftime("%Y-%m-%dT%H:%M:%S%z")


def adapt_v1_to_v3(v1, producer):
    """The v1 canonical result as the v3 producer ``producer`` would record it: schema, receipts, the L2 size,
    full CUPTI kernel names (v1 kept 160 characters), the three prior openings and an opening after them (every
    clock 30 hours later, after the superseded v2 opening), then the derived records recomputed. A test fixture only:
    never written as a result."""
    shift = timedelta(hours=30)
    p = copy.deepcopy(v1)
    p["schema_version"] = b.SCHEMA_VERSION
    meta = p["meta"]
    meta.update(timestamp_start=_shifted(meta["timestamp_start"], shift),
                timestamp_end=_shifted(meta["timestamp_end"], shift), git_sha=producer, git_dirty=False,
                superseded_receipts=copy.deepcopy(list(b.SUPERSEDED_RECEIPTS)),
                aborted_openings=copy.deepcopy(list(b.ABORTED_OPENINGS)))
    for sample in meta["gpu_telemetry"].values():
        sample["time"] += shift.total_seconds()
    meta["environment"]["l2_cache_bytes"] = p["part_a"]["l2_flush_bytes"] // p["protocol"]["timing"]["l2_flush_multiple"]
    meta["code_modules"] = list(b._code_modules_at_commit(producer))
    meta["code_sha256"] = c503._code_sha256_at_commit(producer, tuple(meta["code_modules"]))
    p["pinned_inputs"] = dict(b.PINNED_INPUTS)
    for r in p["part_a"]["shapes"]:
        for m, prof in r["kernel_profile"].items():
            r["kernel_profile"][m] = dict(sorted(
                (n + "<cutlass::float_e4m3_t>" if e["kind"] != b.kernel_kind(n) else n, e) for n, e in prof.items()))
    found = {k: v["sha256"] for k, v in p["data"]["splits"].items()}
    p["run_config_hash"] = b.run_config_hash(False, p["protocol"], meta["code_sha256"], producer, meta["environment"],
                                             found)
    access = p["data"]["test_access"]
    access["prior_openings"] = b.required_prior_openings()
    access["this_opening"] = {**access["this_opening"], "git_sha": producer, "run_config_hash": p["run_config_hash"],
                              "timestamp": _shifted(access["this_opening"]["timestamp"], shift)}
    p["analysis"] = b.analyze(p)
    p["pareto"] = b.pareto(p)
    p["summary"] = b.summarize(p)
    p["caveats"] = b.caveats(p)
    return json.loads(json.dumps(p, allow_nan=False))


@pytest.fixture(scope="module")
def v3_canonical(v1_result):
    producer = _fixture_producer()
    if producer is None:
        pytest.skip("the adapted canonical fixture needs a clean checkout of a producer commit (commit the change)")
    payload = adapt_v1_to_v3(v1_result, producer)
    b.validate_results(copy.deepcopy(payload), canonical=True)  # the unmutated baseline is valid
    return payload


def test_adapted_v3_canonical_fixture_is_valid_and_discloses_the_aborted_opening(v3_canonical):
    p = b.validate_results(copy.deepcopy(v3_canonical), canonical=True)
    access = p["data"]["test_access"]
    assert access["prior_openings"] == b.required_prior_openings() and access["c6_03_openings"] == b.c6_03_openings()
    assert [o["git_sha"][:7] for o in access["prior_openings"]] == ["70f438b", "55b784a", "f36cb60"]
    assert p["schema_version"] == "cycle6_c6_04.v3" and p["meta"]["aborted_openings"] == [ABORTED_55B784A]
    assert [r["result_commit"][:7] for r in p["meta"]["superseded_receipts"]] == ["db60660", "1c8ab9a"]
    for version, producer, result, at in (("v1", "70f438b", "db60660", "2026-11-29T04:27:37-0700"),
                                          ("v2", "f36cb60", "1c8ab9a", "2026-11-30T00:54:29-0700")):
        (superseded,) = [c for c in p["caveats"] if f"cycle6_c6_04.{version} canonical result (producer {producer}" in c]
        assert f"result commit {result}" in superseded and at in superseded, superseded
    text = " ".join(p["caveats"])
    assert "the FP8-tier test NLLs were not" not in text and "hashing read no score" in text
    assert "scoring unlock" in text and "FP8-tier test.bin scores of these checkpoints were therefore known" in text
    (history,) = [c for c in p["caveats"] if "canonical attempt of producer 55b784a" in c]
    for part in ("froze fp8_rowwise_dyn on val.bin", "unlocked test.bin scoring at 2026-11-29T08:00:55-0700",
                 "50m seeds 1-3 and 120m seed 1", "completed 50m Part C session", "profiling",
                 "artifacts/c6_04_canonical_55b784a.log", "published no canonical result"):
        assert part in history, part


CANONICAL_PROBES = {
    "prior_openings_swapped": (lambda p: p["data"]["test_access"]["prior_openings"].reverse(), "prior_openings"),
    "prior_openings_without_aborted": (lambda p: p["data"]["test_access"]["prior_openings"].pop(1), "aborted attempt"),
    "prior_openings_without_v2": (lambda p: p["data"]["test_access"]["prior_openings"].pop(), "aborted attempt"),
    "prior_openings_receipts_then_aborted": (lambda p: p["data"]["test_access"].update(prior_openings=[
        r["test_opening"] for r in (*b.SUPERSEDED_RECEIPTS, *b.ABORTED_OPENINGS)]), "prior_openings"),
    "superseded_v2_receipt_edited": (lambda p: p["meta"]["superseded_receipts"][1].update(result_sha256="0" * 64),
                                     "superseded_receipts"),
    "prior_openings_duplicated": (lambda p: p["data"]["test_access"]["prior_openings"].append(
        copy.deepcopy(p["data"]["test_access"]["prior_openings"][-1])), "repeated"),
    "this_opening_is_the_aborted_producer": (lambda p: (p["meta"].update(git_sha=b.ABORTED_OPENINGS[0]["producer_sha"]),
                                                        p["data"]["test_access"]["this_opening"].update(
                                                            git_sha=b.ABORTED_OPENINGS[0]["producer_sha"])),
                                             "code_modules|code_sha256|run_config_hash"),
    "aborted_receipt_edited": (lambda p: p["meta"]["aborted_openings"][0].update(transcript_sha256="0" * 64),
                               "aborted_openings"),
    "part_c_trained_seed": (lambda p: p["part_c"]["models"]["50m"]["weights"].update(seed=2), "timed weights"),
    "part_c_trained_tokens": (lambda p: p["part_c"]["models"]["120m"]["weights"].update(tokens="random"), "timed weights"),
    "part_c_proxy_seed": (lambda p: p["part_c"]["models"]["w2048_6l"]["weights"].update(seed=2), "latency-only"),
    "part_c_proxy_digest": (lambda p: p["part_c"]["models"]["w2048_6l"]["weights"].update(
        effective_weights_sha256={}), "latency-only"),
    "bf16_gemm_plus_100_everywhere": (lambda p: _add_bf16_gemms(p, 100), "pinned C6-03 profile"),
    "part_c_bf16_graph_plus_100": (lambda p: _add_part_c_gemms(p, 100), "pinned C6-03 profile"),
    "compiled_profile_count_negative": (lambda p: p["part_c"]["models"]["50m"]["kernel_kinds_per_forward"][
        "bf16_compiled"].update(other=-1.0), "whole number|kernel kinds"),
    "fidelity_unequal_without_error": (lambda p: p["part_c"]["models"]["w2048_6l"]["exact_reference_fidelity"][
        next(iter(p["part_c"]["models"]["w2048_6l"]["exact_reference_fidelity"]))].update(unequal_logits=0),
        "fidelity"),
    "row_lt_fallback_bool": (lambda p: _row(p, _first_fp8(p)).update(lt_fallback_layers=False), "cuBLASLt"),
    "butterfly_lr": (lambda p: next(c for c in _unit(p)["candidates"].values() if c["butterfly_fits"])[
        "butterfly_fits"]["qkv"].update(lr=0.02), "butterfly fit"),
    "data_source": (lambda p: p["data"]["source"].update(config="sample-100BT"), "canonical shards"),
    "environment_missing_driver": (lambda p: p["meta"]["environment"].pop("driver"), "environment"),
    "telemetry_out_of_order": (lambda p: p["meta"]["gpu_telemetry"]["end"].update(time=0.0), "telemetry"),
}


def _add_bf16_gemms(p, extra):
    """``extra`` more BF16 GEMMs in every eager probe forward, baseline and grid alike (the drop per layer holds)."""
    for u in p["units"]:
        u["bf16_kernels"]["gemm"] += extra
        for r in u["grid"]:
            r["kernels"]["gemm"] = r["kernels"].get("gemm", 0) + extra


def _add_part_c_gemms(p, extra):
    for row in p["part_c"]["models"].values():
        for key, kinds in row["kernel_kinds_per_forward"].items():
            if key != "bf16_compiled":
                kinds["gemm"] = kinds.get("gemm", 0) + float(extra)


@pytest.mark.parametrize("name", sorted({*TAMPERS, *CANONICAL_PROBES} - SHAKEDOWN_ONLY_TAMPERS))
def test_validator_rejects_tampering_of_the_adapted_canonical_fixture(v3_canonical, name):
    fn, match = {**TAMPERS, **CANONICAL_PROBES}[name]
    payload = copy.deepcopy(v3_canonical)
    assert payload == v3_canonical  # the baseline validated in the fixture
    fn(payload)
    assert not b._strict_equal(payload, v3_canonical), name  # the probe changed the result (1 is not True)
    with pytest.raises(ValueError, match=match) as raised:
        b.validate_results(json.loads(json.dumps(payload)) if name != "nan" else payload, canonical=True)
    assert not re.search(r"^meta\.git_sha|git_dirty", str(raised.value)) or "git" in match, str(raised.value)


def test_validator_checks_the_pinned_inputs_at_the_producer_commit(v3_canonical, monkeypatch):
    b._validate_meta(copy.deepcopy(v3_canonical), True, None)
    real = c503._git_blob
    path = b.C6_03_RESULT
    monkeypatch.setattr(c503, "_git_blob", lambda sha, p: b"edited" if p == path else real(sha, p))
    with pytest.raises(ValueError, match="pinned input at meta.git_sha"):
        b._validate_meta(copy.deepcopy(v3_canonical), True, None)


def test_external_evidence_of_the_adapted_canonical_fixture(v3_canonical, tmp_path, monkeypatch):
    """Line 4 appended to the pinned prefix in a private copy, a stand-in transcript and stand-in checkpoints."""
    p = copy.deepcopy(v3_canonical)
    log = tmp_path / "c6_04_test_access_log.jsonl"
    log.write_bytes(b.opening_prefix_bytes())
    b.require_superseded_openings(log)
    (tmp_path / "c6_04_canonical_55b784a.log").write_bytes(b"transcript\n")
    (aborted,) = b.ABORTED_OPENINGS
    monkeypatch.setattr(b, "ABORTED_OPENINGS", ({**aborted, "transcript_sha256": hashlib.sha256(b"transcript\n").hexdigest()},))
    with log.open("ab") as handle:
        handle.write((json.dumps(p["data"]["test_access"]["this_opening"]) + "\n").encode())
    dirs = {}
    for u in p["units"]:
        d = dirs.setdefault(u["preset"], tmp_path / u["preset"])
        d.mkdir(exist_ok=True)
        (d / u["training"]["checkpoint_file"]).write_bytes(u["training"]["checkpoint_file"].encode())
        u["training"]["checkpoint_file_sha256"] = hashlib.sha256(u["training"]["checkpoint_file"].encode()).hexdigest()
    real_unit = b.c6_03_unit
    monkeypatch.setattr(b, "c6_03_unit", lambda preset, seed: {
        **real_unit(preset, seed),
        "training": next(u["training"] for u in p["units"] if (u["preset"], u["seed"]) == (preset, seed)),
    })
    report = b.verify_external_evidence(p, log_path=log, checkpoint_dirs=dirs)
    assert b.external_evidence_complete(report, p), report
    (dirs["50m"] / p["units"][0]["training"]["checkpoint_file"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        b.verify_external_evidence(p, log_path=log, checkpoint_dirs=dirs)


RETAINED = os.environ.get("C6_04_RETAINED_ARTIFACTS")  # a directory with the real log and transcript (read-only)
CHECKPOINT_ROOT = os.environ.get("C6_04_CHECKPOINT_ROOT")  # the directory that holds the checkpoint directories


@pytest.mark.skipif(not (RETAINED and CHECKPOINT_ROOT), reason="set C6_04_RETAINED_ARTIFACTS and C6_04_CHECKPOINT_ROOT")
def test_release_verification_of_the_retained_artifacts(v3_canonical, tmp_path):
    """The real test-access log, the real aborted transcript and the six real checkpoints (all read-only).

    Pre-run (the log holds the three pinned lines): the canonical preflight accepts exactly that prefix, and the
    post-publication check runs on a simulated four-line release log (a private copy with this result's line 4),
    which the preflight then refuses. Post-run (the real log holds four lines): the preflight refuses it and the
    release check verifies its line 4 against the committed canonical result."""
    real_log = Path(RETAINED) / Path(b.TEST_ACCESS_LOG_REPO_PATH).name
    raw = real_log.read_bytes()
    prefix = b.opening_prefix_bytes()
    if raw == prefix:  # before the canonical run
        b.require_superseded_openings(real_log)
        payload, log = v3_canonical, tmp_path / real_log.name
        log.write_bytes(prefix + (json.dumps(payload["data"]["test_access"]["this_opening"]) + "\n").encode())
    else:  # after the canonical run: line 4 is the published result's opening
        assert raw.startswith(prefix) and raw.count(b"\n") == b.OPENING_PREFIX_LINES + 1, \
            "the release log is the pinned prefix and one line"
        if not CANONICAL_RESULT.is_file():
            pytest.fail("the release log has line 4 but the canonical result is not in this checkout")
        payload, log = json.loads(CANONICAL_RESULT.read_bytes()), real_log
    with pytest.raises(RuntimeError, match="superseded and aborted"):
        b.require_superseded_openings(log)  # the preflight holds only before the run
    dirs = {p: Path(CHECKPOINT_ROOT) / Path(spec["checkpoint_dir"]).name
            for p, spec in payload["protocol"]["presets"].items()}
    transcript = Path(RETAINED) / Path(b.ABORTED_OPENINGS[0]["transcript"]).name
    report = b.verify_external_evidence(payload, log_path=log, checkpoint_dirs=dirs, transcript_path=transcript)
    assert b.external_evidence_complete(report, payload), report
    if log != real_log:  # a different line 4 is refused
        other = tmp_path / "other.jsonl"
        other.write_bytes(prefix + (json.dumps({**payload["data"]["test_access"]["this_opening"],
                                                "primary_fp8_mode": "x"}) + "\n").encode())
        with pytest.raises(ValueError, match="test-access log"):
            b.verify_external_evidence(payload, log_path=other, checkpoint_dirs=dirs, transcript_path=transcript)
    assert real_log.read_bytes() == raw  # read-only


# ======================================================================================
# Commit 1c: the GPT 6.2 Astra CPU re-check (release findings and partial cleanups)
# ======================================================================================
def _with_fidelity(p, **values):
    """``p`` with the first exact-reference record of every Part C model set to ``values`` and the summaries that
    copy it recomputed."""
    for row in p["part_c"]["models"].values():
        next(iter(row["exact_reference_fidelity"].values())).update(values)
        row["summary"] = b.summarize_part_c_model(row, p["protocol"])
    p["summary"] = b.summarize(p)
    p["caveats"] = b.caveats(p)
    return p


def _signed_zero_record():
    """The fidelity numbers of BF16 logits that differ only in a signed zero, through the real comparators."""
    from research.quant_ptq import bench_c6_02_nvfp4_small_shape_fusion as c602
    fused = torch.tensor([[1.5, 0.0, -2.0]], dtype=torch.bfloat16)
    reference = torch.tensor([[1.5, -0.0, -2.0]], dtype=torch.bfloat16)
    return {"unequal_logits": c602._mismatches(fused, reference), "exact_reference_rel_l2": c603._rel(fused, reference),
            "exact_reference_max_abs_diff": c602._max_abs_diff(fused, reference)}


@pytest.mark.parametrize("fixture", ["shakedown", "v3_canonical"])
def test_signed_zero_bit_differences_pass_the_fidelity_check(fixture, request):
    payload = request.getfixturevalue(fixture)
    zero = _signed_zero_record()
    assert zero == {"unequal_logits": 1, "exact_reference_rel_l2": 0.0, "exact_reference_max_abs_diff": 0.0}
    assert b.fidelity_consistent(zero)
    canonical = payload["canonical"]
    p = _with_fidelity(copy.deepcopy(payload), **zero)
    b.validate_results(json.loads(json.dumps(p)), canonical=canonical)
    for bad in ({"unequal_logits": 1, "exact_reference_rel_l2": 1e-6, "exact_reference_max_abs_diff": 0.0},
                {"unequal_logits": 1, "exact_reference_rel_l2": 0.0, "exact_reference_max_abs_diff": 0.25},
                {"unequal_logits": 0, "exact_reference_rel_l2": 1e-6, "exact_reference_max_abs_diff": 0.25}):
        assert not b.fidelity_consistent(bad)
        p = _with_fidelity(copy.deepcopy(payload), **bad)
        with pytest.raises(ValueError, match="fidelity"):
            b.validate_results(json.loads(json.dumps(p)), canonical=canonical)


@pytest.mark.parametrize("fixture", ["shakedown", "v3_canonical"])
def test_integer_flags_are_refused_by_every_check(fixture, request, tmp_path):
    payload = request.getfixturevalue(fixture)
    for flags in ({"canonical": int(payload["canonical"])}, {"shakedown": int(payload["shakedown"])},
                  {"canonical": 1, "shakedown": False}, {"canonical": None}):
        p = {**copy.deepcopy(payload), **flags}
        for check in (lambda: b.validate_results(copy.deepcopy(p)),
                      lambda: b.validate_results(copy.deepcopy(p), canonical=payload["canonical"]),
                      lambda: b.verify_external_evidence(p, log_path=tmp_path / "none.jsonl", checkpoint_dirs={}),
                      lambda: b.external_evidence_complete({"test_access_log": "verified", "checkpoints": {}}, p)):
            with pytest.raises(ValueError, match="canonical flags"):
                check()
    with pytest.raises(ValueError, match="canonical flags"):
        b.validate_results(copy.deepcopy(payload), canonical=1)


def test_complete_external_evidence_holds_exactly_the_expected_ids(v3_canonical, shakedown):
    for p in (v3_canonical, shakedown):
        want = b.expected_evidence_keys(p)
        report = {
            **{k: "verified" if ids is None else dict.fromkeys(ids, "verified") for k, ids in want.items()},
            "claims_sha256": b.external_evidence_digest(p),
        }
        assert b.external_evidence_complete(report, p)
        assert len(report["checkpoints"]) == len(p["units"])
        for name, broken in _evidence_damage(report).items():
            assert not b.external_evidence_complete(broken, p), name
    assert set(b.expected_evidence_keys(v3_canonical)) == {"test_access_log", "claims_sha256", "checkpoints",
                                                           "superseded_receipts", "aborted_transcripts"}
    assert set(b.expected_evidence_keys(shakedown)) == {"test_access_log", "claims_sha256", "checkpoints"}


def _evidence_damage(report):
    out = {
        "absent_log": {**report, "test_access_log": "absent"},
        "extra_section": {**report, "extra": {}},
        "wrong_claims_sha256": {**report, "claims_sha256": "0" * 64},
        "missing_claims_sha256": {k: v for k, v in report.items() if k != "claims_sha256"},
    }
    for key, items in report.items():
        if not isinstance(items, dict):
            continue
        first = next(iter(items))
        out[f"{key}_unrelated"] = {**report, key: {**{k: v for k, v in items.items() if k != first}, "zzzzzzz": "verified"}}
        out[f"{key}_missing"] = {**report, key: {k: v for k, v in items.items() if k != first}}
        out[f"{key}_extra"] = {**report, key: {**items, "zzzzzzz": "verified"}}
        out[f"{key}_absent"] = {**report, key: {**items, first: "absent"}}
    return out


def test_run_refuses_a_device_without_a_positive_integer_l2_size(tmp_path, monkeypatch):
    """The preflight reads the L2 size before the flush and the environment are built (no GPU work runs here)."""
    monkeypatch.setattr(c603, "idle_gpu_check", lambda device, spec: {"idle": True, "samples": []})
    monkeypatch.setattr(b.h, "git_info", lambda: {"git_sha": "0" * 40, "git_dirty": False})
    built = []
    monkeypatch.setattr(b.q, "environment", lambda device: built.append(device) or {})
    args = b.parse_args(["--synthetic-shakedown", "--silent", "--output", str(tmp_path / "x.json")])
    for size in (0, -1, None, 1.5, True):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device, s=size: SimpleNamespace(L2_cache_size=s))
        with pytest.raises(RuntimeError, match="positive integer L2"):
            b.run(args)
    assert built == [] and not b.work_dir(tmp_path / "x.json").exists()


def test_synthetic_shard_digests_are_the_generated_shards(tmp_path):
    manifest = rq.write_synthetic_shards(tmp_path / "shards", **b.SYNTHETIC_SHARDS)
    assert {k: v["sha256"] for k, v in manifest["splits"].items()} == b.SYNTHETIC_SHARD_SHA256
    assert list(b.SYNTHETIC_SHARD_SHA256) == list(b.READ_SPLITS) and len(set(b.SYNTHETIC_SHARD_SHA256.values())) == 3
    assert not set(b.SYNTHETIC_SHARD_SHA256.values()) & set(q.EXPECTED_SHA256.values())


def test_launch_counts_are_exact_in_their_sampling_unit():
    for value, reps in ((1, 1), (2.0, 1), (1.0, 20), (3.0, 3), (0, 3)):
        assert b._launches({"k": value}, "k", reps) == round(value)
    for value, reps in ((1 + 1e-12, 1), (1 + 1e-12, 20), (1 - 1e-12, 3), (0.5, 20), (0.5, 1), (True, 1), (-1.0, 1),
                        (float("nan"), 1)):
        with pytest.raises(ValueError, match="whole number"):
            b._launches({"k": value}, "k", reps)


class _CalibratedFP8Linear(f8m.FP8Linear):
    """A subclass with its own persistent buffer (and a non-persistent one, which is not in the state dict)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("calibration", torch.zeros(4))
        self.register_buffer("scratch", torch.zeros(2), persistent=False)


class _FailingExtraFP8Linear(_CalibratedFP8Linear):
    def get_extra_state(self):
        return {"tag": 1}

    def set_extra_state(self, state):
        raise RuntimeError("extra state refused")


def _sub(cls, seed):
    g = torch.Generator().manual_seed(seed)
    codes, scale = f8m.quantize_weight(torch.randn(32, 64, generator=g) * 0.02, True)
    layer = cls(codes, scale, mode=f8m.ROWWISE)
    with torch.no_grad():
        layer.calibration.copy_(torch.arange(4.0) + seed)
    return layer


def _all_held(layer):
    return {n: (t.data_ptr(), t.clone()) for n, t in (*layer._buffers.items(), *layer._parameters.items())
            if t is not None}


def _all_kept(layer, held):
    now = {n: t for n, t in (*layer._buffers.items(), *layer._parameters.items()) if t is not None}
    return set(now) == set(held) and all(now[n].data_ptr() == p and torch.equal(now[n], v) for n, (p, v) in held.items())


@pytest.mark.parametrize("assign", [False, True])
def test_cpu_subclass_buffers_load_with_the_fp8_buffers(assign):
    layer, source = _sub(_CalibratedFP8Linear, 0), _sub(_CalibratedFP8Linear, 7)
    state = {k: v.clone() for k, v in source.state_dict().items()}
    assert set(state) == {"weight_bytes", "weight_scale", "calibration"}  # the non-persistent buffer is not saved
    assert layer.load_state_dict(state, assign=assign) is not None
    assert torch.equal(layer.calibration, source.calibration) and torch.equal(layer.weight_bytes, source.weight_bytes)
    assert layer.buffers_valid() and torch.equal(layer.scratch, torch.zeros(2))
    held = _all_held(layer)
    with pytest.raises(RuntimeError, match="Missing key.*calibration"):
        layer.load_state_dict({k: v for k, v in state.items() if k != "calibration"}, assign=assign)
    assert _all_kept(layer, held)
    with pytest.raises(ValueError, match="calibration must be a tensor of shape"):
        layer.load_state_dict({**state, "calibration": torch.zeros(5)}, assign=assign)
    assert _all_kept(layer, held)
    keys = layer.load_state_dict({k: v for k, v in state.items() if k != "calibration"}, strict=False, assign=assign)
    assert keys.missing_keys == ["calibration"] and keys.unexpected_keys == []
    model = nn.Sequential(nn.Identity(), _sub(_CalibratedFP8Linear, 1))  # nested under a prefix
    model.load_state_dict({f"1.{k}": v for k, v in state.items()}, assign=assign)
    assert torch.equal(model[1].calibration, source.calibration)


@pytest.mark.parametrize("assign", [False, True])
def test_cpu_failed_set_extra_state_leaves_the_layer_unchanged(assign):
    layer, source = _sub(_FailingExtraFP8Linear, 0), _sub(_CalibratedFP8Linear, 9)
    state = {**{k: v.clone() for k, v in source.state_dict().items()}, "_extra_state": {"tag": 2}}
    held, registries = _all_held(layer), (dict(layer._buffers), dict(layer._parameters))
    with pytest.raises(RuntimeError, match="extra state refused"):
        layer.load_state_dict(state, assign=assign)
    assert _all_kept(layer, held) and layer.buffers_valid()
    assert all(layer._buffers[n] is t for n, t in registries[0].items()) and set(layer._buffers) == set(registries[0])
    assert not torch.equal(layer.weight_bytes, source.weight_bytes)


def test_cpu_conversions_read_the_converted_scale():
    for mode in MODES3:
        layer = _cpu_layer(mode)
        want = {n: t.clone() for n, t in layer.named_buffers()}
        layer._apply(lambda t: t.half() if t.is_floating_point() and t.numel() > 0 else t)
        assert layer.buffers_valid() and all(t.dtype == want[n].dtype and torch.equal(t, want[n])
                                             for n, t in layer.named_buffers())
        layer._apply(lambda t: t.to(torch.bfloat16) if t.is_floating_point() and t.dim() > 0 else t)
        assert layer.buffers_valid() and layer.weight_scale.dtype == torch.float32


# ======================================================================================
# Commit 1d: standalone evidence identity, subclass aliasing / requires_grad / rollback
# ======================================================================================
class _ParamFP8Linear(_CalibratedFP8Linear):
    """Subclass with a scalar calibration buffer, non-persistent scratch buffer, frozen Parameter and extra state."""

    def __init__(self, *args, fail_extra=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("cal", torch.tensor(7.0))
        self.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
        self.tag = "init"
        self._fail_extra = fail_extra

    def get_extra_state(self):
        return {"tag": self.tag}

    def set_extra_state(self, state):
        if self._fail_extra:
            self.tag = "mutated_before_raise"
            self.new_attr = 42
            with torch.no_grad():
                self.scratch.fill_(99.0)
            raise RuntimeError("mutated and refused")
        self.tag = state["tag"]


def test_cpu_subclass_swap_aliasing_and_assign_requires_grad():
    codes, _ = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    layer = _ParamFP8Linear(codes, torch.tensor(0.00223214), mode=f8m.TENSOR_DYN)
    ptrs = {n: t.data_ptr() for n, t in (*layer._buffers.items(), *layer._parameters.items()) if t is not None}
    # Swap scalar subclass buffer ``cal`` (7.0) with ``weight_scale`` (0.00223214) via a shallow state_dict.
    shallow = layer.state_dict()
    swapped = {**shallow, "cal": shallow["weight_scale"], "weight_scale": shallow["cal"]}
    layer.load_state_dict(swapped)
    assert layer.weight_scale.item() == pytest.approx(7.0)
    assert layer.cal.item() == pytest.approx(0.00223214)
    assert {n: t.data_ptr() for n, t in (*layer._buffers.items(), *layer._parameters.items()) if t is not None} == ptrs
    assert layer.buffers_valid()
    # assign=True keeps the destination Parameter's requires_grad (False) even when incoming is a requires_grad=True Param.
    fresh_codes, fresh_scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    incoming = {
        "weight_bytes": fresh_codes.view(torch.uint8).clone(),
        "weight_scale": fresh_scale.clone(),
        "calibration": torch.arange(4.0) + 3.0,
        "cal": torch.tensor(9.0),
        "frozen": nn.Parameter(torch.full((2,), 5.0), requires_grad=True),
        "_extra_state": {"tag": "ok"},
    }
    layer.load_state_dict(incoming, assign=True)
    assert layer.frozen is incoming["frozen"] and layer.frozen.requires_grad is False
    assert torch.equal(layer.frozen, torch.full((2,), 5.0)) and layer.tag == "ok"


@pytest.mark.parametrize("assign", [False, True])
def test_cpu_failed_set_extra_state_rolls_back_attributes_and_scratch(assign):
    codes, scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    layer = _ParamFP8Linear(codes, scale, mode=f8m.TENSOR_DYN, fail_extra=True)
    with torch.no_grad():
        layer.scratch.copy_(torch.tensor([1.5, 2.5]))
    held = _all_held(layer)
    other_codes, other_scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    incoming_param = nn.Parameter(torch.full((2,), 8.0), requires_grad=True)
    state = {
        "weight_bytes": other_codes.view(torch.uint8).clone(),
        "weight_scale": other_scale.clone(),
        "calibration": torch.arange(4.0) + 11.0,
        "cal": torch.tensor(12.0),
        "frozen": incoming_param,
        "_extra_state": {"tag": "new"},
    }
    with pytest.raises(RuntimeError, match="mutated and refused"):
        layer.load_state_dict(state, assign=assign)
    assert _all_kept(layer, held) and layer.buffers_valid()
    assert layer.tag == "init" and not hasattr(layer, "new_attr")
    assert torch.equal(layer.scratch, torch.tensor([1.5, 2.5]))
    assert layer.frozen.requires_grad is False and incoming_param.requires_grad is True


def test_standalone_external_evidence_rejects_empty_or_duplicated_units(v3_canonical, shakedown, tmp_path):
    for p in (v3_canonical, shakedown):
        empty = copy.deepcopy(p)
        empty["units"] = []
        assert not b.external_evidence_complete({"test_access_log": "verified", "checkpoints": {},
                                                 **({"superseded_receipts": {f"{b.SUPERSEDED_RECEIPTS[0]['result_commit'][:7]}:{b.RESULT_REPO_PATH}": "verified"},
                                                     "aborted_transcripts": {b.ABORTED_OPENINGS[0]["producer_sha"][:7]: "verified"}}
                                                    if p["canonical"] else {})},
                                                empty)
        with pytest.raises(ValueError, match="units differ"):
            b.verify_external_evidence(empty, log_path=tmp_path / "none.jsonl", checkpoint_dirs={})
        dup = copy.deepcopy(p)
        dup["units"][1]["training"] = copy.deepcopy(dup["units"][0]["training"])
        with pytest.raises(ValueError, match="differs from the pinned C6-03|shakedown training record|share a checkpoint"):
            b.verify_external_evidence(dup, log_path=tmp_path / "none.jsonl", checkpoint_dirs={})
    # Even when canonical C6-03 training check is bypassed, standalone external verification rejects reused files/digests.
    dup_shake = copy.deepcopy(shakedown)
    dup_shake["units"][1]["training"]["checkpoint_sha256"] = dup_shake["units"][0]["training"]["checkpoint_sha256"]
    dup_shake["units"][1]["training"]["checkpoint_file_sha256"] = dup_shake["units"][0]["training"]["checkpoint_file_sha256"]
    with pytest.raises(ValueError, match="share a checkpoint"):
        b.verify_external_evidence(dup_shake, log_path=tmp_path / "none.jsonl", checkpoint_dirs={})


# ======================================================================================
# Commit 1e: typed seeds, pre-hash path/inode validation, complete stale-report guard, expand/inference rollback
# ======================================================================================
def test_external_evidence_complete_rejects_stale_report_on_malformed_payload(v3_canonical, shakedown):
    for p in (v3_canonical, shakedown):
        want = b.expected_evidence_keys(p)
        report = {
            **{k: "verified" if ids is None else dict.fromkeys(ids, "verified") for k, ids in want.items()},
            "claims_sha256": b.external_evidence_digest(p),
        }
        assert b.external_evidence_complete(report, p)

        empty = copy.deepcopy(p)
        empty["units"] = []
        assert not b.external_evidence_complete(report, empty)

        dup = copy.deepcopy(p)
        dup["units"][1]["training"] = copy.deepcopy(dup["units"][0]["training"])
        assert not b.external_evidence_complete(report, dup)

        wrong = copy.deepcopy(p)
        wrong["units"][0]["training"]["checkpoint_file"] = "other.pt"
        if p["canonical"]:
            wrong["units"][0]["training"]["checkpoint_file_sha256"] = "0" * 64
        assert not b.external_evidence_complete(report, wrong)

        for bad_seed in (1.0, True):
            fseed = copy.deepcopy(p)
            fseed["units"][0]["seed"] = bad_seed
            assert not b.external_evidence_complete(report, fseed)

        edited_open = copy.deepcopy(p)
        other_mode = next(m for m in b.MODES if m != edited_open["data"]["test_access"]["this_opening"]["primary_fp8_mode"])
        edited_open["data"]["test_access"]["this_opening"]["primary_fp8_mode"] = other_mode
        assert not b.external_evidence_complete(report, edited_open)

        bad_key_report = copy.deepcopy(report)
        bad_key_report["checkpoints"] = {1: "verified"}
        assert not b.external_evidence_complete(bad_key_report, p)

    # Real shakedown checkpoints: swapping digests between units or altering a digest invalidates an earlier report.
    out = b.recorded_args(shakedown["meta"]["argv"]).output
    log = b.work_dir(out) / "c6_04_test_access_log.jsonl"
    checkpoints = {preset: b.work_dir(out) / "checkpoints" for preset in shakedown["protocol"]["presets"]}
    real_report = b.verify_external_evidence(shakedown, log_path=log, checkpoint_dirs=checkpoints)
    assert b.external_evidence_complete(real_report, shakedown)

    swapped = copy.deepcopy(shakedown)
    d0 = swapped["units"][0]["training"]["checkpoint_file_sha256"]
    d1 = swapped["units"][1]["training"]["checkpoint_file_sha256"]
    swapped["units"][0]["training"]["checkpoint_file_sha256"] = d1
    swapped["units"][1]["training"]["checkpoint_file_sha256"] = d0
    assert not b.external_evidence_complete(real_report, swapped)
    with pytest.raises(ValueError, match="SHA-256"):
        b.verify_external_evidence(swapped, log_path=log, checkpoint_dirs=checkpoints)

    edited = copy.deepcopy(shakedown)
    edited["units"][0]["training"]["checkpoint_file_sha256"] = "f" * 64
    assert not b.external_evidence_complete(real_report, edited)


def test_float_and_bool_seeds_are_refused_by_validator_and_external_evidence(v3_canonical, shakedown, tmp_path):
    for p in (v3_canonical, shakedown):
        for bad_seed in (1.0, True):
            bad = copy.deepcopy(p)
            bad["units"][0]["seed"] = bad_seed
            with pytest.raises(ValueError, match="units differ"):
                b.validate_results(copy.deepcopy(bad), canonical=p["canonical"])
            with pytest.raises(ValueError, match="units differ"):
                b.verify_external_evidence(bad, log_path=tmp_path / "none.jsonl", checkpoint_dirs={})


def test_verify_external_evidence_validates_units_and_paths_before_hashing(v3_canonical, shakedown, tmp_path, monkeypatch):
    hash_calls = []
    real_hash = c503.file_sha256
    monkeypatch.setattr(c503, "file_sha256", lambda path: hash_calls.append(Path(path)) or real_hash(path))

    # Case A: canonical with units=[] refuses before hashing aborted transcript.
    transcript = tmp_path / "c6_04_canonical_55b784a.log"
    transcript.write_bytes(b"transcript\n")
    empty = copy.deepcopy(v3_canonical)
    empty["units"] = []
    with pytest.raises(ValueError, match="units differ"):
        b.verify_external_evidence(empty, log_path=tmp_path / "none.jsonl", checkpoint_dirs={}, transcript_path=transcript)
    assert hash_calls == []

    # Case B: symlink alias across two units fails before hashing seed 1 (shakedown and canonical).
    for p in (shakedown, v3_canonical):
        sub = tmp_path / f"sym_{'can' if p['canonical'] else 'shk'}"
        sub.mkdir()
        u0, u1 = p["units"][0], p["units"][1]
        f0 = sub / u0["training"]["checkpoint_file"]
        f0.write_bytes(b"ckpt0")
        f1 = sub / u1["training"]["checkpoint_file"]
        f1.symlink_to(f0)
        dirs = {u0["preset"]: sub, u1["preset"]: sub}
        hash_calls.clear()
        with pytest.raises(ValueError, match="distinct across units"):
            b.verify_external_evidence(p, log_path=tmp_path / "none.jsonl", checkpoint_dirs=dirs)
        assert hash_calls == []

    # Case C: hard-link alias across two units fails before hashing seed 1.
    hl_dir = tmp_path / "hardlink"
    hl_dir.mkdir()
    u0, u1 = shakedown["units"][0], shakedown["units"][1]
    f0 = hl_dir / u0["training"]["checkpoint_file"]
    f1 = hl_dir / u1["training"]["checkpoint_file"]
    f0.write_bytes(b"ckpt_hard")
    os.link(f0, f1)
    hash_calls.clear()
    with pytest.raises(ValueError, match="distinct across units"):
        b.verify_external_evidence(shakedown, log_path=tmp_path / "none.jsonl",
                                   checkpoint_dirs={u0["preset"]: hl_dir, u1["preset"]: hl_dir})
    assert hash_calls == []


class _ExpandInferenceFP8Linear(_ParamFP8Linear):
    """Subclass with untouched/mutated expand() non-persistent buffers and an inference-mode scratch buffer."""

    def __init__(self, *args, mutate_frozen_grad=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._mutate_frozen_grad = mutate_frozen_grad
        with torch.inference_mode():
            inf_scratch = torch.tensor([1.5, 2.5])
        self.register_buffer("scratch", inf_scratch, persistent=False)
        self.register_buffer("untouched_exp", torch.tensor([3.5]).expand(4), persistent=False)
        self.register_buffer("mut_exp", torch.tensor([4.5]).expand(4), persistent=False)

    def set_extra_state(self, state):
        if self._fail_extra:
            self.tag = "mutated_before_raise"
            self.new_attr = 42
            if self._mutate_frozen_grad:
                self.frozen.requires_grad_(True)
            with torch.inference_mode():
                self.scratch.fill_(99.0)
            self.mut_exp[0] = 99.0
            raise RuntimeError("mutated expand and inference buffers before raise")
        self.tag = state["tag"]


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("inside_inference", [False, True])
def test_cpu_failed_set_extra_state_rolls_back_expand_and_inference_buffers(assign, inside_inference):
    codes, scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    layer = _ExpandInferenceFP8Linear(codes, scale, mode=f8m.TENSOR_DYN, fail_extra=True)
    held = _all_held(layer)
    other_codes, other_scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    incoming_param = nn.Parameter(torch.full((2,), 8.0), requires_grad=True)
    state = {
        "weight_bytes": other_codes.view(torch.uint8).clone(),
        "weight_scale": other_scale.clone(),
        "calibration": torch.arange(4.0) + 11.0,
        "cal": torch.tensor(12.0),
        "frozen": incoming_param,
        "_extra_state": {"tag": "new"},
    }
    if inside_inference:
        with torch.inference_mode():
            with pytest.raises(RuntimeError, match="mutated expand and inference buffers"):
                layer.load_state_dict(state, assign=assign)
    else:
        with pytest.raises(RuntimeError, match="mutated expand and inference buffers"):
            layer.load_state_dict(state, assign=assign)
    assert _all_kept(layer, held) and layer.buffers_valid()
    assert layer.tag == "init" and not hasattr(layer, "new_attr")
    assert layer.frozen.requires_grad is False and incoming_param.requires_grad is True
    assert torch.equal(layer.scratch, torch.tensor([1.5, 2.5]))
    assert torch.equal(layer.untouched_exp, torch.full((4,), 3.5))
    assert torch.equal(layer.mut_exp, torch.full((4,), 4.5))


@pytest.mark.parametrize("inside_inference", [False, True])
def test_cpu_failed_set_extra_state_rolls_back_incoming_inference_parameter(inside_inference):
    codes, scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    layer = _ExpandInferenceFP8Linear(codes, scale, mode=f8m.TENSOR_DYN, fail_extra=True, mutate_frozen_grad=False)
    held = _all_held(layer)
    other_codes, other_scale = f8m.quantize_weight(torch.randn(32, 64) * 0.02, False)
    with torch.inference_mode():
        incoming_param = nn.Parameter(torch.full((2,), 8.0), requires_grad=True)
    state = {
        "weight_bytes": other_codes.view(torch.uint8).clone(),
        "weight_scale": other_scale.clone(),
        "calibration": torch.arange(4.0) + 11.0,
        "cal": torch.tensor(12.0),
        "frozen": incoming_param,
        "_extra_state": {"tag": "new"},
    }
    if inside_inference:
        with torch.inference_mode():
            with pytest.raises(RuntimeError, match="mutated expand and inference buffers"):
                layer.load_state_dict(state, assign=True)
    else:
        with pytest.raises(RuntimeError, match="mutated expand and inference buffers"):
            layer.load_state_dict(state, assign=True)
    assert _all_kept(layer, held) and layer.buffers_valid()
    assert layer.tag == "init" and not hasattr(layer, "new_attr")
    assert layer.frozen.requires_grad is False
    assert incoming_param.is_inference() is True and incoming_param.requires_grad is True
    assert torch.equal(layer.scratch, torch.tensor([1.5, 2.5]))
    assert torch.equal(layer.untouched_exp, torch.full((4,), 3.5))
    assert torch.equal(layer.mut_exp, torch.full((4,), 4.5))


# ======================================================================================
# Schema v3: the GPT 6.2 Astra v2 RTX 5080 audit (pre-hook rejection, extra-state view rollback)
# ======================================================================================
def _graph_layer(layer, x):
    """Warm ``layer`` up and capture it: ``(replay, out)`` where ``replay()`` refreshes ``out["y"]``."""
    layer(x)
    out = {}
    replay = e2e.capture(lambda: out.update(y=layer(x)))
    replay()
    return replay, out


def _veto(module, state, prefix, meta, strict, missing, unexpected, errors):
    errors.append("checkpoint version rejected")
    state.pop(prefix + "input_scale", None)  # the static checkpoint's shared weights migrated to the dynamic schema


@needs_fp8
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("assign", [False, True])
def test_pre_hook_error_rejects_the_checkpoint_before_any_change(strict, assign):
    """Astra's ``hooks_v2.py`` veto: the graph, the eager output and the pointer keep the old weights."""
    x = torch.ones(17, 64, device="cuda")
    dst, src = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_STATIC, -1.0)
    replay, out = _graph_layer(dst, x)
    assert out["y"][0, 0].item() == 1.0
    held, snap = dst.weight_bytes, _snapshot(dst)
    dst.register_load_state_dict_pre_hook(_veto)
    with pytest.raises(RuntimeError, match="checkpoint version rejected"):
        dst.load_state_dict(src.state_dict(), strict=strict, assign=assign)
    replay()
    assert held.data_ptr() == dst.weight_bytes.data_ptr() and dst.weight_bytes is held and _unchanged(dst, snap)
    assert out["y"][0, 0].item() == 1.0 and dst(x)[0, 0].item() == 1.0 and dst.buffers_valid()


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
def test_diagnostic_only_pre_hook_rejects_an_exact_schema_load(assign):
    x = torch.ones(17, 64, device="cuda")
    dst, src = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_DYN, -1.0)
    replay, out = _graph_layer(dst, x)
    held, snap = dst.weight_bytes, _snapshot(dst)
    dst.register_load_state_dict_pre_hook(lambda *args: args[-1].append("calibration version mismatch"))
    with pytest.raises(RuntimeError, match="calibration version mismatch"):
        dst.load_state_dict(src.state_dict(), assign=assign)
    replay()
    assert held.data_ptr() == dst.weight_bytes.data_ptr() and _unchanged(dst, snap)
    assert out["y"][0, 0].item() == 1.0 and dst(x)[0, 0].item() == 1.0


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("which", ["missing", "unexpected"])
def test_pre_hook_reported_keys_reject_a_strict_load_and_are_kept_by_a_non_strict_one(assign, which):
    x = torch.ones(17, 64, device="cuda")

    def report(module, state, prefix, meta, strict, missing, unexpected, errors):
        (missing if which == "missing" else unexpected).append(prefix + "calibration_version")

    dst, src = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_DYN, -1.0)
    replay, out = _graph_layer(dst, x)
    held, snap = dst.weight_bytes, _snapshot(dst)
    dst.register_load_state_dict_pre_hook(report)
    with pytest.raises(RuntimeError, match="calibration_version"):
        dst.load_state_dict(src.state_dict(), strict=True, assign=assign)
    replay()
    assert held.data_ptr() == dst.weight_bytes.data_ptr() and _unchanged(dst, snap)
    assert out["y"][0, 0].item() == 1.0 and dst(x)[0, 0].item() == 1.0
    keys = dst.load_state_dict(src.state_dict(), strict=False, assign=assign)  # non-strict: loads, keeps the report
    assert getattr(keys, f"{which}_keys") == ["calibration_version"] and dst.buffers_valid()
    assert dst(x)[0, 0].item() == -1.0
    if not assign:  # loaded in place: the old graph replays the new weights
        replay()
        assert dst.weight_bytes is held and out["y"][0, 0].item() == -1.0


class _SiblingError(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_load_state_dict_pre_hook(lambda *args: args[-1].append("sibling refused"))


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
def test_an_earlier_sibling_error_does_not_veto_a_clean_layer_load_and_migration_hooks_load(assign):
    x = torch.ones(17, 64, device="cuda")
    model = nn.Sequential(_SiblingError(), _identity(f8m.TENSOR_DYN))
    src = _identity(f8m.TENSOR_DYN, -1.0)
    with pytest.raises(RuntimeError, match="sibling refused"):  # PyTorch raises for the sibling; the layer loads
        model.load_state_dict({f"1.{k}": v for k, v in src.state_dict().items()}, assign=assign)
    assert model[1].buffers_valid() and model[1](x)[0, 0].item() == -1.0
    # A migration hook that reports nothing loads a static checkpoint into a dynamic layer under strict=True.
    dst = _identity(f8m.TENSOR_DYN)
    replay, out = _graph_layer(dst, x)
    held = dst.weight_bytes
    dst.register_load_state_dict_pre_hook(
        lambda module, state, prefix, *args: state.pop(prefix + "input_scale", None))
    keys = dst.load_state_dict(_identity(f8m.TENSOR_STATIC, -1.0).state_dict(), strict=True, assign=assign)
    assert keys.missing_keys == [] and keys.unexpected_keys == [] and dst.buffers_valid()
    assert dst(x)[0, 0].item() == -1.0 and dst.input_scale is None
    replay()
    assert (dst.weight_bytes is held and out["y"][0, 0].item() == -1.0) if not assign else out["y"][0, 0].item() == 1.0


def _set_other(m):
    m.weight_bytes.set_(torch.zeros(64, 64, dtype=torch.uint8, device=m.weight_bytes.device))


def _inference_transpose(m):
    with torch.inference_mode():
        m.inf_grid.t_()


SETTER_MUTATIONS = {
    "transpose": lambda m: m.weight_bytes.t_(),
    "fill_and_transpose": lambda m: m.weight_bytes.fill_(0).t_(),
    "set_other": _set_other,
    "data_cpu_float": lambda m: setattr(m.weight_bytes, "data", torch.zeros(2, 2, dtype=torch.float32, device="cpu")),
    "resize_zero": lambda m: m.weight_bytes.resize_(0),
    "unsqueeze_scalar_scale": lambda m: m.weight_scale.unsqueeze_(0),
    "expand_transpose": lambda m: m.grid.t_(),
    "inference_transpose": _inference_transpose,
}


class _MutatingExtraFP8Linear(f8m.FP8Linear):
    """``hooks_v2.py``'s ``Extra``: ``set_extra_state`` changes a buffer's view (``SETTER_MUTATIONS``), then raises.
    Also holds a 0-stride ``expand()`` buffer and an inference-mode buffer."""

    mutation = "transpose"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        device = self.weight_bytes.device
        self.register_buffer("grid", torch.tensor([[0.5]], device=device).expand(4, 8), persistent=False)
        with torch.inference_mode():
            inference = torch.arange(6.0, device=device).reshape(2, 3)
        self.register_buffer("inf_grid", inference, persistent=False)

    def get_extra_state(self):
        return "format A"

    def set_extra_state(self, state):
        SETTER_MUTATIONS[self.mutation](self)
        raise ValueError("unknown orientation")


def _buffer_views(layer):
    """Identity, pointer, view metadata, flags and values of every buffer."""
    return {n: (t, t.data_ptr(), tuple(t.shape), t.stride(), t.storage_offset(), t.dtype, t.device, t.is_inference(),
                t.requires_grad, t.clone())
            for n, t in layer._buffers.items() if t is not None}


def _same_views(layer, views):
    now = {n: t for n, t in layer._buffers.items() if t is not None}
    return set(now) == set(views) and all(
        now[n] is t and (t.data_ptr(), tuple(t.shape), t.stride(), t.storage_offset(), t.dtype, t.device,
                         t.is_inference(), t.requires_grad) == tuple(rest[:8]) and torch.equal(t, rest[8])
        for n, (t, *rest) in views.items())


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("keep_vars", [False, True])
@pytest.mark.parametrize("inside_inference", [False, True])
@pytest.mark.parametrize("mutation", sorted(SETTER_MUTATIONS))
def test_failed_set_extra_state_restores_views_of_destination_and_source(mutation, assign, keep_vars,
                                                                         inside_inference):
    """The destination keeps its objects, pointers, strides and values (``buffers_valid``, graph and eager +1), and an
    assigned source (``keep_vars=True``: the very tensors the setter mutates) keeps its views too."""
    x = torch.ones(17, 64, device="cuda")
    w = torch.eye(64, device="cuda")
    dst, src = _MutatingExtraFP8Linear.from_weight(w, f8m.TENSOR_DYN), _MutatingExtraFP8Linear.from_weight(-w, f8m.TENSOR_DYN)
    dst.mutation = mutation
    replay, out = _graph_layer(dst, x)
    before, source = _buffer_views(dst), _buffer_views(src)
    assert before["weight_bytes"][3] == (64, 1)
    state = src.state_dict(keep_vars=keep_vars)
    with torch.inference_mode(inside_inference), pytest.raises(ValueError, match="unknown orientation"):
        dst.load_state_dict(state, assign=assign)
    assert _same_views(dst, before) and dst.buffers_valid() and dst.weight_bytes.stride() == (64, 1)
    assert _same_views(src, source) and src.buffers_valid() and src.weight_bytes.stride() == (64, 1)
    assert dst.mutation == mutation and "mutation" in dst.__dict__
    replay()
    assert out["y"][0, 0].item() == 1.0 and dst(x)[0, 0].item() == 1.0 and src(x)[0, 0].item() == -1.0
    if keep_vars:  # the caller's tensors themselves (installed with assign=True) are back as they were
        assert all(state[n] is src._buffers[n] for n in ("weight_bytes", "weight_scale"))


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("mutation", ["transpose", "set_other", "data_cpu_float", "resize_zero",
                                      "unsqueeze_scalar_scale", "expand_transpose", "inference_transpose"])
def test_cpu_failed_set_extra_state_restores_views(mutation, assign):
    codes, scale = f8m.quantize_weight(torch.randn(64, 64) * 0.02, False)
    dst, src = (_MutatingExtraFP8Linear(codes, s, mode=f8m.TENSOR_DYN) for s in (scale, scale * 2))
    dst.mutation = mutation
    before, source = _buffer_views(dst), _buffer_views(src)
    with pytest.raises(ValueError, match="unknown orientation"):
        dst.load_state_dict(src.state_dict(keep_vars=True), assign=assign)
    assert _same_views(dst, before) and dst.buffers_valid()
    assert _same_views(src, source) and src.buffers_valid()


@pytest.mark.parametrize("assign", [False, True])
def test_cpu_pre_hook_rejections_leave_the_layer_unchanged(assign):
    dst, src = _cpu_layer(f8m.TENSOR_DYN), _cpu_layer(f8m.TENSOR_STATIC, seed=3)
    held = _held(dst)
    handle = dst.register_load_state_dict_pre_hook(_veto)
    for strict in (True, False):
        with pytest.raises(RuntimeError, match="checkpoint version rejected"):
            dst.load_state_dict(src.state_dict(), strict=strict, assign=assign)
        assert _kept(dst, held)
    handle.remove()
    handle = dst.register_load_state_dict_pre_hook(lambda m, s, prefix, meta, strict, missing, *a:
                                                   missing.append(prefix + "v"))
    with pytest.raises(RuntimeError, match="Missing key"):
        dst.load_state_dict(_cpu_layer(f8m.TENSOR_DYN, seed=4).state_dict(), assign=assign)
    assert _kept(dst, held)
    handle.remove()


def test_external_evidence_complete_is_false_for_malformed_statuses(shakedown):
    want = b.expected_evidence_keys(shakedown)
    report = {"test_access_log": "verified", "claims_sha256": b.external_evidence_digest(shakedown),
              "checkpoints": dict.fromkeys(want["checkpoints"], "verified")}
    assert b.external_evidence_complete(report, shakedown)
    first = want["checkpoints"][0]
    for bad in ([], {}, ["verified"], 1, None, b"verified"):
        assert b.external_evidence_complete({**report, "checkpoints": {**report["checkpoints"], first: bad}},
                                            shakedown) is False
        assert b.external_evidence_complete({**report, "test_access_log": bad}, shakedown) is False



# ======================================================================================
# v3 commit 1b: the GPT 6.2 Astra live-GPU pre-regeneration signoff (pre-hook multiset veto, swap_tensors rollback)
# ======================================================================================
def _strict_post_hook_clears(model):
    """A parent post-hook that accepts the remaining missing and unexpected keys (a strict load then succeeds)."""
    def accept(module, keys):
        keys.missing_keys.clear()
        keys.unexpected_keys.clear()
    model.register_load_state_dict_post_hook(accept)


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
def test_pre_hook_removing_a_sibling_missing_key_does_not_veto_the_layer(assign):
    """Astra's reproducer: the layer's pre-hook removes the sibling's ``0.bias`` and the parent's post-hook removes
    ``0.weight``. The strict load succeeds, so the layer holds the new weights (eager, and the old graph in place)."""
    x = torch.ones(17, 64, device="cuda")
    dst, src = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_DYN, -1.0)
    replay, out = _graph_layer(dst, x)
    held, ptr = dst.weight_bytes, dst.weight_bytes.data_ptr()
    model = nn.Sequential(nn.Linear(1, 1), dst)
    dst.register_load_state_dict_pre_hook(lambda m, sd, prefix, meta, strict, missing, *a: missing.remove("0.bias"))
    model.register_load_state_dict_post_hook(lambda m, keys: keys.missing_keys.remove("0.weight"))
    keys = model.load_state_dict({f"1.{k}": v for k, v in src.state_dict().items()}, strict=True, assign=assign)
    assert keys.missing_keys == [] and keys.unexpected_keys == [] and dst.buffers_valid()
    assert dst(x)[0, 0].item() == -1.0
    replay()
    if not assign:
        assert dst.weight_bytes is held and held.data_ptr() == ptr and out["y"][0, 0].item() == -1.0


class _SiblingReports(nn.Module):
    """A sibling whose pre-hook reports two missing keys, two unexpected keys and (``errors``) two errors."""

    def __init__(self, errors: bool):
        super().__init__()

        def report(module, state, prefix, meta, strict, missing, unexpected, error_msgs):
            missing.extend([prefix + "b", prefix + "a"])
            unexpected.extend([prefix + "z", prefix + "y"])
            if errors:
                error_msgs.extend(["sibling b", "sibling a"])

        self.register_load_state_dict_pre_hook(report)


_INHERITED_EDITS = {
    "sort": lambda lst: lst.sort(),
    "reverse": lambda lst: lst.reverse(),
    "remove": lambda lst: lst.pop(0),
}


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("errors", [False, True])
@pytest.mark.parametrize("edit", sorted(_INHERITED_EDITS))
def test_pre_hook_reordering_or_removing_inherited_entries_does_not_veto_the_layer(edit, errors, assign):
    x = torch.ones(17, 64, device="cuda")
    dst, src = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_DYN, -1.0)
    replay, out = _graph_layer(dst, x)
    held = dst.weight_bytes
    model = nn.Sequential(_SiblingReports(errors), dst)

    def touch_inherited(module, state, prefix, meta, strict, missing, unexpected, error_msgs):
        for lst in (missing, unexpected, error_msgs):
            if lst:
                _INHERITED_EDITS[edit](lst)

    dst.register_load_state_dict_pre_hook(touch_inherited)
    _strict_post_hook_clears(model)
    state = {f"1.{k}": v for k, v in src.state_dict().items()}
    if errors:  # PyTorch raises for the sibling's (inherited) errors; the layer itself loads
        with pytest.raises(RuntimeError, match="sibling"):
            model.load_state_dict(state, strict=True, assign=assign)
    else:
        model.load_state_dict(state, strict=True, assign=assign)
    assert dst.buffers_valid() and dst(x)[0, 0].item() == -1.0
    replay()
    if not assign:
        assert dst.weight_bytes is held and out["y"][0, 0].item() == -1.0


@needs_fp8
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("which", ["error_msgs", "missing", "unexpected"])
def test_pre_hook_adding_a_duplicate_entry_still_vetoes_atomically(which, assign):
    """A duplicate of an inherited entry is an added entry: an error vetoes strict and non-strict loads, a missing or
    unexpected key vetoes a strict load (and a non-strict one loads)."""
    x = torch.ones(17, 64, device="cuda")
    dst, src = _identity(f8m.TENSOR_DYN), _identity(f8m.TENSOR_DYN, -1.0)
    replay, out = _graph_layer(dst, x)
    held, snap = dst.weight_bytes, _snapshot(dst)
    model = nn.Sequential(_SiblingReports(which == "error_msgs"), dst)

    def duplicate(module, state, prefix, meta, strict, missing, unexpected, error_msgs):
        lst = {"error_msgs": error_msgs, "missing": missing, "unexpected": unexpected}[which]
        lst.append(lst[0])

    dst.register_load_state_dict_pre_hook(duplicate)
    state = {f"1.{k}": v for k, v in src.state_dict().items()}
    for strict in (True, False) if which == "error_msgs" else (True,):
        with pytest.raises(RuntimeError):
            model.load_state_dict(state, strict=strict, assign=assign)
        replay()
        assert dst.weight_bytes is held and _unchanged(dst, snap) and dst.buffers_valid()
        assert out["y"][0, 0].item() == 1.0 and dst(x)[0, 0].item() == 1.0
    if which != "error_msgs":  # non-strict: the reported keys are returned and the layer loads
        model.load_state_dict(state, strict=False, assign=assign)
        assert dst.buffers_valid() and dst(x)[0, 0].item() == -1.0


def _grad_copy_view(m):
    m.vbuf.copy_(m.p[0])


def _inference_data(m):
    with torch.inference_mode():
        m.input_scale.data = torch.zeros_like(m.input_scale)


def _normal_data_on_inference_buffer(m):
    with torch.inference_mode(False):
        m.inf_grid.data = torch.zeros(2, 3, device=m.inf_grid.device)


def _float_requires_grad(m):
    m.weight_bytes.data = m.weight_bytes.float()
    m.weight_bytes.requires_grad_(True)


ROLLBACK_ROWS = {  # Astra's five setter failure rows (and their view and reverse variants)
    "1_float_requires_grad": _float_requires_grad,
    "2_scale_requires_grad": lambda m: m.input_scale.requires_grad_(True),
    "3_grad_copy": lambda m: m.weight_scale.copy_(m.p[0, 0]),
    "3_grad_copy_view": _grad_copy_view,
    "4_inference_data": _inference_data,
    "4_normal_data_on_inference_buffer": _normal_data_on_inference_buffer,
    "5_grow_storage": lambda m: m.weight_bytes.resize_(8192),
    "5_free_storage": lambda m: m.weight_bytes.untyped_storage().resize_(0),
}


class _RowFP8Linear(f8m.FP8Linear):
    """``set_extra_state`` runs one ``ROLLBACK_ROWS`` mutation, then raises. Holds a trainable ``Parameter`` ``p``,
    a non-persistent view buffer and a non-persistent inference-mode buffer."""

    row = "1_float_requires_grad"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        device = self.weight_bytes.device
        self.p = nn.Parameter(torch.full((2, 4), 3.0, device=device))
        self.register_buffer("vbuf", torch.zeros(2, 4, device=device)[1], persistent=False)
        with torch.inference_mode():
            inference = torch.arange(6.0, device=device).reshape(2, 3)
        self.register_buffer("inf_grid", inference, persistent=False)

    def get_extra_state(self):
        return "format A"

    def set_extra_state(self, state):
        ROLLBACK_ROWS[self.row](self)
        raise ValueError("original setter failure")


def _full_state(t):
    """Everything the rollback promises for one tensor."""
    return (id(t), t.data_ptr(), tuple(t.shape), t.stride(), t.storage_offset(), t.dtype,
            t.device, t.is_inference(), t.requires_grad, t.is_leaf, t.grad_fn is None, t.untyped_storage().nbytes(),
            t.detach().clone())


def _same_full_state(tensors: dict, saved: dict) -> bool:
    return set(tensors) == set(saved) and all(
        _full_state(t)[:-1] == saved[n][:-1] and torch.equal(t.detach(), saved[n][-1]) for n, t in tensors.items())


def _tensors(layer):
    return {n: t for n, t in (*layer._buffers.items(), *layer._parameters.items()) if t is not None}


@needs_fp8
@pytest.mark.parametrize("live_views", [False, True])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("keep_vars", [False, True])
@pytest.mark.parametrize("inside_inference", [False, True])
@pytest.mark.parametrize("row", sorted(ROLLBACK_ROWS))
def test_failed_setter_rows_roll_back_the_full_tensor_state(row, inside_inference, keep_vars, assign, live_views):
    """The original ``ValueError`` propagates with no note, and the destination, the source and the incoming
    checkpoint tensors keep their objects, pointers, storage sizes, views, dtypes, inference-ness, leaf status and
    ``requires_grad``: the setter only ever ran on staged copies (staging isolation), so even the storage
    reallocations (``resize_(8192)``, ``untyped_storage().resize_(0)``) leave the captured graph replaying the
    destination. ``live_views``: the caller holds a view of every tensor."""
    x = torch.ones(17, 64, device="cuda")
    w = torch.eye(64, device="cuda")
    scale = torch.tensor(0.1, device="cuda")
    dst = _RowFP8Linear.from_weight(w, f8m.TENSOR_STATIC, scale)
    src = _RowFP8Linear.from_weight(-w, f8m.TENSOR_STATIC, scale)
    with torch.no_grad():
        src.p.fill_(5.0)
    dst.row = row
    replay, out = _graph_layer(dst, x)
    before = {n: _full_state(t) for n, t in _tensors(dst).items()}
    source = {n: _full_state(t) for n, t in _tensors(src).items()}
    state = src.state_dict(keep_vars=keep_vars)
    incoming = {k: _full_state(v) for k, v in state.items() if isinstance(v, torch.Tensor)}
    tensors = (*_tensors(dst).values(), *_tensors(src).values(), *(v for v in state.values() if torch.is_tensor(v)))
    live = [t.view(-1)[:1] for t in tensors] * live_views
    with torch.inference_mode(inside_inference), pytest.raises(ValueError, match="original setter failure") as raised:
        dst.load_state_dict(state, assign=assign)
    notes = getattr(raised.value, "__notes__", None)
    del raised  # the traceback cycle would keep this test's CUDA graph alive until a GC inside a later capture
    assert not notes and len(live) == 16 * live_views
    assert _same_full_state(_tensors(dst), before) and _same_full_state(_tensors(src), source)
    assert _same_full_state({k: v for k, v in state.items() if isinstance(v, torch.Tensor)}, incoming)
    assert dst.buffers_valid() and src.buffers_valid() and dst.row == row
    wb = dst.weight_bytes
    assert wb.dtype == torch.uint8 and tuple(wb.shape) == (64, 64) and wb.stride() == (64, 1)
    assert wb.untyped_storage().nbytes() == 4096 and not wb.requires_grad and wb.is_leaf
    assert not dst.input_scale.requires_grad and dst.weight_scale.grad_fn is None and dst.vbuf.is_leaf
    assert not dst.input_scale.is_inference() and dst.inf_grid.is_inference()
    replay()  # every row, the storage reallocations included: the pre-load graph still reads the destination
    assert out["y"][0, 0].item() == 1.0 and dst.weight_bytes.data_ptr() == before["weight_bytes"][1]
    assert dst(x)[0, 0].item() == 1.0 and src(x)[0, 0].item() == -1.0


@pytest.mark.parametrize("live_views", [False, True])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("row", sorted(ROLLBACK_ROWS))
def test_cpu_failed_setter_rows_roll_back_the_full_tensor_state(row, assign, live_views):
    codes, scale = f8m.quantize_weight(torch.randn(64, 64) * 0.02, False)
    dst = _RowFP8Linear(codes, scale, mode=f8m.TENSOR_STATIC, input_scale=torch.tensor(0.1))
    src = _RowFP8Linear(codes, scale * 2, mode=f8m.TENSOR_STATIC, input_scale=torch.tensor(0.2))
    dst.row = row
    before = {n: _full_state(t) for n, t in _tensors(dst).items()}
    source = {n: _full_state(t) for n, t in _tensors(src).items()}
    live = [t.view(-1)[:1] for t in (*_tensors(dst).values(), *_tensors(src).values())] * live_views
    with pytest.raises(ValueError, match="original setter failure") as raised:
        dst.load_state_dict(src.state_dict(keep_vars=True), assign=assign)
    notes = getattr(raised.value, "__notes__", None)
    del raised  # the traceback cycle would keep this test's CUDA graph alive until a GC inside a later capture
    assert not notes and len(live) == 12 * live_views
    assert _same_full_state(_tensors(dst), before) and dst.buffers_valid()
    assert _same_full_state(_tensors(src), source) and src.buffers_valid()


# ======================================================================================
# v3 commit 1c: staging isolation of set_extra_state (Astra's three post-hoc rollback impossibilities)
# ======================================================================================
DEVICES = [pytest.param("cuda", marks=needs_fp8), "cpu"]


def _staged_pair(cls, device, row):
    """A destination and a source ``_RowFP8Linear`` subclass (identity weights, ``-1`` for the source), source
    ``p = 5``. On CUDA the destination is captured: ``(dst, src, replay, out)`` (``None`` on the CPU)."""
    w, scale = torch.eye(64, device=device), torch.tensor(0.1, device=device)
    dst, src = cls.from_weight(w, f8m.TENSOR_STATIC, scale), cls.from_weight(-w, f8m.TENSOR_STATIC, scale)
    with torch.no_grad():
        src.p.fill_(5.0)
    dst.row = row
    if device != "cuda":
        return dst, src, None, None
    x = torch.ones(17, 64, device="cuda")
    replay, out = _graph_layer(dst, x)
    out["x"] = x  # the captured input must outlive the capture
    return dst, src, replay, out


def _graph_reads(dst, replay, out, value):
    """The pre-load captured graph and the eager output give ``value`` (CUDA only)."""
    if replay is None:
        return True
    replay()
    return out["y"][0, 0].item() == value and dst(torch.ones(17, 64, device="cuda"))[0, 0].item() == value


def _raised_without_notes(load):
    with pytest.raises(ValueError) as raised:
        load()
    notes, message = getattr(raised.value, "__notes__", None), str(raised.value)
    del raised  # the traceback cycle would keep a CUDA graph alive until a GC inside a later capture
    return not notes and message


@pytest.mark.parametrize("device", DEVICES)
def test_failed_setter_never_touches_an_assigned_leaf_view_held_by_a_weakref(device):
    """Astra case 1: ``sd["weight_scale"]`` is a leaf view held by a weakref, loaded with ``assign=True``; the setter
    runs ``self.weight_scale.copy_(self.p[0, 0])`` and raises. The caller's tensor stays a leaf with its bytes."""
    dst, src, replay, out = _staged_pair(_RowFP8Linear, device, "3_grad_copy")
    before = {n: _full_state(t) for n, t in _tensors(dst).items()}
    sd = src.state_dict()
    sd["weight_scale"] = sd["weight_scale"].view(())
    ref, held = weakref.ref(sd["weight_scale"]), _full_state(sd["weight_scale"])
    assert _raised_without_notes(lambda: dst.load_state_dict(sd, assign=True)) == "original setter failure"
    ws = sd["weight_scale"]
    assert ref() is ws and ws.is_leaf is True and ws.requires_grad is False and ws.grad_fn is None
    assert _full_state(ws)[:-1] == held[:-1] and torch.equal(ws, held[-1])
    assert _same_full_state(_tensors(dst), before) and dst.buffers_valid() and dst.row == "3_grad_copy"
    assert _graph_reads(dst, replay, out, 1.0)


STAGED_ACTIONS = {
    "cache_detach": lambda m: m.cache.detach_(),
    "cache_backward": lambda m: m.cache.sum().backward(),
    "grad_zero": lambda m: m.p.grad.zero_(),
    "tag_only": lambda m: None,
    "scale_mul": lambda m: m.weight_scale.mul_(2.0),
}


class _StagedFP8Linear(_RowFP8Linear):
    """``set_extra_state`` records what it sees, runs one ``STAGED_ACTIONS`` entry, then raises unless ``fail`` is
    off."""

    fail = True

    def get_extra_state(self):
        return {"tag": "B"}

    def set_extra_state(self, state):
        self.tag = state["tag"]
        wb = self.weight_bytes
        y = self(torch.ones(17, 64, device=wb.device))[0, 0].item() if wb.is_cuda else None
        self.seen = {"valid": self.buffers_valid(), "ptr": wb.data_ptr(), "y": y}
        STAGED_ACTIONS[self.row](self)
        if self.fail:
            raise ValueError("staged setter failure")


def _with_cache(dst):
    dst.register_buffer("cache", dst.p * 2, persistent=False)  # a computed non-leaf (``MulBackward0``)
    return dst.cache


def _live_cache(dst, cache, p) -> bool:
    """``dst.cache`` is ``cache``, still ``MulBackward0`` of ``p``: a backward puts exactly 2 into ``p.grad``."""
    ok = (dst.cache is cache and not cache.is_leaf and cache.requires_grad is True
          and type(cache.grad_fn).__name__ == "MulBackward0")
    grad = None if p.grad is None else p.grad.clone()
    cache.sum().backward(retain_graph=True)
    gained = p.grad - (0 if grad is None else grad)
    return ok and torch.equal(gained, torch.full_like(p, 2.0))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("keep_vars", [False, True])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("action", ["cache_detach", "cache_backward"])
def test_failed_setter_never_touches_a_computed_non_leaf_buffer(action, assign, keep_vars, device):
    """Astra case 2: ``cache = dst.p * 2`` is a non-persistent buffer; the setter runs ``self.cache.detach_()`` (or a
    backward through it) and raises. ``dst.cache`` keeps its ``grad_fn`` and no gradient reached ``dst.p``."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, action)
    cache, p = _with_cache(dst), dst.p
    before = {n: _full_state(t) for n, t in _tensors(dst).items()}
    state = src.state_dict(keep_vars=keep_vars)
    assert _raised_without_notes(lambda: dst.load_state_dict(state, assign=assign)) == "staged setter failure"
    assert _same_full_state(_tensors(dst), before) and dst.p is p and p.grad is None and src.p.grad is None
    assert "tag" not in dst.__dict__ and "seen" not in dst.__dict__ and dst.buffers_valid()
    assert _graph_reads(dst, replay, out, 1.0)
    assert _live_cache(dst, cache, p)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("assign,keep_vars", [(False, False), (False, True), (True, True)])
def test_failed_setter_never_touches_grad_buffers(assign, keep_vars, device):
    """Astra case 3: ``dst.p.grad`` and ``src.p.grad`` are all ones; the setter zeroes ``self.p.grad`` and raises.
    Both gradients keep their objects, pointers and values (``assign=True, keep_vars=True``: the setter's
    ``self.p`` stands for ``src.p`` itself)."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, "grad_zero")
    dst.p.grad, src.p.grad = torch.ones_like(dst.p), torch.ones_like(src.p)
    grads = [(g, g.data_ptr()) for g in (dst.p.grad, src.p.grad)]
    before = {n: _full_state(t) for n, t in _tensors(dst).items()}
    state = src.state_dict(keep_vars=keep_vars)
    assert _raised_without_notes(lambda: dst.load_state_dict(state, assign=assign)) == "staged setter failure"
    for owner, (g, ptr) in zip((dst, src), grads):
        assert owner.p.grad is g and g.data_ptr() == ptr and torch.equal(g, torch.ones_like(g))
    assert _same_full_state(_tensors(dst), before) and _graph_reads(dst, replay, out, 1.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("keep_vars", [False, True])
@pytest.mark.parametrize("assign", [False, True])
def test_a_returning_setter_commits_to_the_real_tensors(assign, keep_vars, device):
    """A setter that only sets an attribute (and reads the staged layer: valid, already holding the loaded values)
    keeps the live pointers (``assign=False``: the old graph replays the loaded weights) or installs the exact
    incoming tensors (``assign=True``), and leaves the untouched ``cache`` (``MulBackward0``) and ``p.grad``."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, "tag_only")
    dst.fail = False
    cache, p = _with_cache(dst), dst.p
    dst.p.grad = torch.ones_like(dst.p)
    grad = dst.p.grad
    held = {n: (t, t.data_ptr()) for n, t in _tensors(dst).items()}
    state = src.state_dict(keep_vars=keep_vars)
    dst.load_state_dict(state, assign=assign)
    assert dst.tag == "B" and dst.seen["valid"] and dst.buffers_valid()
    assert dst.seen["y"] in (None, -1.0)  # the staged layer already computed with the loaded weights
    assert dst.seen["ptr"] != dst.weight_bytes.data_ptr()  # ... on staged copies
    if assign:
        assert all(dst._buffers[n] is state[n] for n in ("weight_bytes", "weight_scale", "input_scale"))
        assert dst.p is state["p"] if keep_vars else torch.equal(dst.p, state["p"])
        assert grad.data_ptr() == held["p"][0].grad.data_ptr() and torch.equal(grad, torch.ones_like(grad))
    else:
        assert all(_tensors(dst)[n] is t and t.data_ptr() == ptr for n, (t, ptr) in held.items())
        assert dst.p.grad is grad and torch.equal(grad, torch.ones_like(grad)) and torch.equal(dst.p, src.p)
        assert _graph_reads(dst, replay, out, -1.0)  # the pre-load graph replays the loaded weights in place
    assert torch.equal(dst.weight_bytes, src.weight_bytes) and (device == "cpu" or dst(
        torch.ones(17, 64, device="cuda"))[0, 0].item() == -1.0)
    assert _live_cache(dst, cache, p)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("assign", [False, True])
def test_a_returning_setter_commits_in_place_mutations(assign, device):
    """``self.weight_scale.mul_(2.0)`` in a returning setter: written into the live buffer in place
    (``assign=False``: same pointer, the old graph replays it) or installed as the staged copy (``assign=True``:
    the caller's tensor is not mutated)."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, "scale_mul")
    dst.fail = False
    scale, ptr = dst.weight_scale, dst.weight_scale.data_ptr()
    state = src.state_dict()
    incoming = state["weight_scale"].clone()
    dst.load_state_dict(state, assign=assign)
    assert torch.equal(dst.weight_scale, incoming * 2.0) and dst.buffers_valid()
    if assign:
        assert dst.weight_scale is not state["weight_scale"] and torch.equal(state["weight_scale"], incoming)
        assert dst.weight_bytes is state["weight_bytes"]
    else:
        assert dst.weight_scale is scale and scale.data_ptr() == ptr
        assert _graph_reads(dst, replay, out, -2.0)


def _registry_edits(m):
    m._buffers["vbuf"] = torch.full((4,), 7.0, device=m.p.device)
    m.register_buffer("fresh", torch.ones(3, device=m.p.device))
    m.p.grad.zero_()
    del m.inf_grid


STAGED_ACTIONS["registry_edits"] = _registry_edits


@pytest.mark.parametrize("device", DEVICES)
def test_a_returning_setter_commits_registry_edits_and_grad_updates(device):
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, "registry_edits")
    dst.fail = False
    dst.p.grad = torch.ones_like(dst.p)
    grad, ptr = dst.p.grad, dst.p.grad.data_ptr()
    dst.load_state_dict(src.state_dict())
    assert torch.equal(dst.vbuf, torch.full((4,), 7.0, device=device)) and "inf_grid" not in dst._buffers
    assert torch.equal(dst.fresh, torch.ones(3, device=device)) and "fresh" in dst.state_dict()
    assert dst.p.grad is grad and grad.data_ptr() == ptr and torch.equal(grad, torch.zeros_like(grad))
    assert dst.buffers_valid() and _graph_reads(dst, replay, out, -1.0)


class _TwoBufferFP8Linear(f8m.FP8Linear):
    """Two persistent subclass buffers, the second an inference tensor; no extra state."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        device = self.weight_bytes.device
        self.register_buffer("a", torch.zeros(3, device=device))
        with torch.inference_mode():
            frozen = torch.zeros(3, device=device)
        self.register_buffer("b", frozen)


@pytest.mark.parametrize("device", DEVICES)
def test_a_failing_subclass_buffer_copy_raises_before_any_write(device):
    """A copy into the inference buffer ``b`` outside inference mode fails: it is found on a staged copy before
    the FP8 buffers or ``a`` change."""
    w = torch.eye(64, device=device)
    dst, src = _TwoBufferFP8Linear.from_weight(w, f8m.TENSOR_DYN), _TwoBufferFP8Linear.from_weight(-w, f8m.TENSOR_DYN)
    x = torch.ones(17, 64, device=device)
    replay, out = _graph_layer(dst, x) if device == "cuda" else (None, None)
    held = _all_held(dst)
    state = {**src.state_dict(), "a": torch.full((3,), 4.0, device=device), "b": torch.full((3,), 5.0, device=device)}
    with pytest.raises(RuntimeError, match="[Ii]nference"):
        dst.load_state_dict(state)
    assert _all_kept(dst, held) and dst.buffers_valid() and _graph_reads(dst, replay, out, 1.0)
    with torch.inference_mode():  # inside inference mode the same load succeeds
        dst.load_state_dict(state)
    assert torch.equal(dst.a, state["a"]) and torch.equal(dst.b, state["b"]) and torch.equal(dst.weight_bytes,
                                                                                            src.weight_bytes)


# ======================================================================================
# v3 commit 1d: live aliases are staged too; elementwise write-back; retain_grad; native self-load
# ======================================================================================
def _alias_of(m):
    """The live alias of ``weight_scale`` a test wired: ``m.alias_attr`` or ``m.p.scale``."""
    return m.__dict__["alias_attr"] if "alias_attr" in m.__dict__ else m.p.scale


ALIAS_WIRINGS = {  # Astra reproducer 0 and its cousins: a live tensor attribute that aliases a loaded buffer
    "p_scale": lambda m: setattr(m.p, "scale", m.weight_scale),
    "p_scale_view": lambda m: setattr(m.p, "scale", m.weight_scale.view(-1)),
    "alias_attr": lambda m: setattr(m, "alias_attr", m.weight_scale),
}
STAGED_ACTIONS.update({
    "alias_zero": lambda m: _alias_of(m).zero_(),
    "siblings_fill": lambda m: (m.a.fill_(2.0), m.b.fill_(3.0)),
    "alias_fill": lambda m: m.alias.fill_(9.0),
    "pair_rebind": lambda m: m.pair.set_(torch.tensor([0.0, 0.0, 2.0, 3.0], device=m.pair.device).untyped_storage(),
                                         2, (2,), (1,)),
    "cache_grad_zero": lambda m: m.cache.grad.zero_(),
})


def _gain_double(m):
    with torch.no_grad():
        m.gain.mul_(2.0)


def _gain_grad(m):
    m.gain.grad = torch.ones_like(m.gain)


def _gain_tag(m):
    m.gain.tag = "t"


STAGED_ACTIONS.update(gain_double=_gain_double, gain_grad=_gain_grad, gain_tag=_gain_tag)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wiring,assign", [("p_scale", False), ("p_scale_view", False), ("alias_attr", False),
                                           ("alias_attr", True)])
def test_failed_setter_never_touches_a_live_alias_of_a_buffer(wiring, assign, device):
    """Astra 1c reproducer 0: ``dst.p.scale = dst.weight_scale`` (or a view of it, or a module attribute), and a
    cycle ``dst.p.self_ref = dst.p``; the setter zeroes the alias and raises. The alias was staged with the buffer
    (one staged storage), so no live tensor changed: the captured graph replays 1."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, "alias_zero")
    ALIAS_WIRINGS[wiring](dst)
    dst.p.self_ref = dst.p
    alias, scale = _alias_of(dst), dst.weight_scale.clone()
    before = {n: _full_state(t) for n, t in _tensors(dst).items()}
    assert _raised_without_notes(lambda: dst.load_state_dict(src.state_dict(), assign=assign)) == "staged setter failure"
    assert _same_full_state(_tensors(dst), before) and torch.equal(dst.weight_scale, scale)
    assert _alias_of(dst) is alias and torch.equal(alias.reshape(()), scale) and dst.p.self_ref is dst.p
    assert "tag" not in dst.__dict__ and dst.buffers_valid() and _graph_reads(dst, replay, out, 1.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wiring", sorted(ALIAS_WIRINGS))
def test_a_returning_setter_writes_a_live_alias_through_and_keeps_it(wiring, device):
    """The returning variant: the zero reaches the live ``weight_scale`` at its pointer (the old graph replays 0),
    and the untouched alias slots keep the live objects (``dst.p.scale is dst.weight_scale``), not staged copies."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, "alias_zero")
    dst.fail = False
    ALIAS_WIRINGS[wiring](dst)
    dst.p.self_ref = dst.p
    scale, ptr, alias, p = dst.weight_scale, dst.weight_scale.data_ptr(), _alias_of(dst), dst.p
    dst.load_state_dict(src.state_dict())
    assert dst.weight_scale is scale and scale.data_ptr() == ptr and scale.item() == 0.0
    assert _alias_of(dst) is alias and alias.data_ptr() == ptr and dst.p is p and p.self_ref is p
    assert (alias is scale) == (wiring != "p_scale_view") and dst.tag == "B" and dst.buffers_valid()
    assert _graph_reads(dst, replay, out, 0.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fail", [False, True])
def test_setter_alias_of_an_assigned_tensor_after_load_matches_native_or_rolls_back(fail, device):
    """``assign=True`` with a live attribute alias of the old ``weight_scale``: a failing setter leaves it, a
    returning one zeroes the old tensor (as natively: ``assign`` replaced the buffer, the alias still names the old
    one) while ``dst.weight_scale`` is the exact incoming tensor."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "alias_zero")
    dst.fail = fail
    old = dst.weight_scale
    dst.alias_attr, value = old, old.clone()
    sd = src.state_dict()
    incoming = sd["weight_scale"].clone()
    if fail:
        assert _raised_without_notes(lambda: dst.load_state_dict(sd, assign=True)) == "staged setter failure"
        assert dst.weight_scale is old and torch.equal(old, value)
    else:
        dst.load_state_dict(sd, assign=True)
        assert dst.weight_scale is sd["weight_scale"] and torch.equal(sd["weight_scale"], incoming)
        assert old.item() == 0.0
    assert dst.alias_attr is old and dst.buffers_valid()


SIBLINGS = {"strided": (slice(0, None, 2), slice(1, None, 2)), "overlapping": (slice(0, 4), slice(2, None))}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("siblings", sorted(SIBLINGS))
def test_a_returning_setter_writes_sibling_views_elementwise(siblings, assign, device):
    """Astra 1c reproducer 1: buffers ``a`` and ``b`` view one base (``base[::2]`` and ``base[1::2]``, or the
    overlapping ``base[:4]`` and ``base[2:]``); the setter fills ``a`` with 2 and ``b`` with 3. The base ends as
    natively (``[2, 3, 2, 3, 2, 3]`` / ``[2, 2, 3, 3, 3, 3]``): no gap of one view overwrites the other."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "siblings_fill")
    dst.fail = False
    base = torch.zeros(6, device=device)
    sa, sb = SIBLINGS[siblings]
    dst.register_buffer("a", base[sa], persistent=False)
    dst.register_buffer("b", base[sb], persistent=False)
    a, b = dst.a, dst.b
    native = torch.zeros(6, device=device)
    native[sa].fill_(2.0)
    native[sb].fill_(3.0)
    dst.load_state_dict(src.state_dict(), assign=assign)
    assert dst.a is a and dst.b is b and a.data_ptr() == base.data_ptr() and torch.equal(base, native)
    assert native.tolist() == ([2.0, 3.0] * 3 if siblings == "strided" else [2.0, 2.0, 3.0, 3.0, 3.0, 3.0])


@pytest.mark.parametrize("device", DEVICES)
def test_a_returning_setter_never_writes_an_assigned_caller_tensor_through_a_live_alias(device):
    """Astra 1c reproducer 2: a non-persistent ``alias = sd["weight_scale"].view(())`` and ``assign=True``; the
    setter fills ``self.alias`` with 9. The caller's ``sd["weight_scale"]`` keeps 1/448 and is installed as it is;
    the alias (which overlaps a caller tensor) is installed as its staged copy holding 9."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "alias_fill")
    dst.fail = False
    sd = src.state_dict()
    incoming = sd["weight_scale"].clone()
    dst.register_buffer("alias", sd["weight_scale"].view(()), persistent=False)
    dst.load_state_dict(sd, assign=True)
    assert torch.equal(sd["weight_scale"], incoming) and incoming.item() == pytest.approx(1 / 448)
    assert dst.weight_scale is sd["weight_scale"] and dst.alias.item() == 9.0 and dst.buffers_valid()
    assert not f8m._overlap(dst.alias, sd["weight_scale"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", ["gain_double", "gain_grad", "gain_tag"])
def test_a_returning_setter_advances_version_only_for_written_elements(action, device):
    """Astra 1c reproducer 3: ``y = x * gain`` saved ``gain`` for backward; a returning setter that doubles
    ``gain`` advances ``gain._version`` to 1 and ``y.backward()`` raises the in-place error, exactly as the native
    control; a setter that only sets a tag or a ``.grad`` writes no element, so the backward still works."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    dst.register_buffer("gain", torch.full((2,), 3.0, device=device, requires_grad=True), persistent=False)
    gain, x = dst.gain, torch.ones(2, device=device, requires_grad=True)
    y = (x * gain).sum()
    native, x2 = torch.full((2,), 3.0, device=device, requires_grad=True), torch.ones(2, device=device,
                                                                                         requires_grad=True)
    y2 = (x2 * native).sum()
    STAGED_ACTIONS[action](SimpleNamespace(gain=native))
    dst.load_state_dict(src.state_dict())
    assert dst.gain is gain and gain._version == native._version == (action == "gain_double")
    assert torch.equal(gain, native) and gain.is_leaf and gain.requires_grad
    if action == "gain_double":
        for out in (y, y2):
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                out.backward()
    else:
        assert getattr(gain, "tag", None) == getattr(native, "tag", None)
        assert (gain.grad is None) == (native.grad is None)
        y.backward()
        y2.backward()
        assert torch.equal(x.grad, x2.grad) and torch.equal(gain.grad, native.grad)


@pytest.mark.parametrize("device", DEVICES)
def test_a_returning_setter_that_rebinds_storage_installs_the_rebound_tensor(device):
    """Astra 1c reproducer 4: the setter ``set_()``s a 2-element buffer to offset 2 of fresh storage (same shape and
    stride). The commit keeps the rebinding (offset 2, the new storage, ``[2, 3]``), not a write into the old one."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "pair_rebind")
    dst.fail = False
    dst.register_buffer("pair", torch.zeros(2, device=device), persistent=False)
    old = dst.pair
    dst.load_state_dict(src.state_dict())
    pair = dst.pair
    assert pair.storage_offset() == 2 and pair.untyped_storage().nbytes() == 16 and pair.tolist() == [2.0, 3.0]
    assert pair.untyped_storage().data_ptr() != old.untyped_storage().data_ptr() and old.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("fail", [True, False])
def test_setter_on_a_retained_non_leaf_grad_rolls_back_or_commits_in_place(fail, assign, device):
    """Astra 1c reproducer 5: ``cache = p[0, :2] * 2`` with ``cache.retain_grad()`` and a backward, so
    ``cache.grad == [1, 1]``; the setter zeroes ``self.cache.grad``. A failing setter leaves it; a returning one
    zeroes the live ``cache.grad`` in place. ``cache`` keeps its ``grad_fn``, and no warning is raised."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "cache_grad_zero")
    dst.fail = fail
    dst.register_buffer("cache", dst.p[0, :2] * 2, persistent=False)
    cache = dst.cache
    cache.retain_grad()
    cache.sum().backward()
    grad, ptr, fn = cache.grad, cache.grad.data_ptr(), cache.grad_fn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if fail:
            assert _raised_without_notes(lambda: dst.load_state_dict(src.state_dict(), assign=assign)) == (
                "staged setter failure")
        else:
            dst.load_state_dict(src.state_dict(), assign=assign)
    assert dst.cache is cache and cache.grad_fn is fn and cache.retains_grad and not cache.is_leaf
    assert cache.grad is grad and grad.data_ptr() == ptr and grad.tolist() == ([1.0, 1.0] if fail else [0.0, 0.0])


class _ExpandBufferFP8Linear(f8m.FP8Linear):
    """A persistent ``expand()`` buffer ``b`` (an inference tensor with ``inference``), no extra state."""

    def __init__(self, *args, inference=False, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.inference_mode(inference):
            b = torch.ones(1, device=self.weight_bytes.device).expand(3)
        self.register_buffer("b", b)


def _native_expand(device, inference=False):
    m = nn.Module()
    with torch.inference_mode(inference):
        m.register_buffer("b", torch.ones(1, device=device).expand(3))
    return m


@pytest.mark.parametrize("device", DEVICES)
def test_a_self_load_of_a_persistent_expand_buffer_matches_native(device):
    """Astra 1c reproducer 6: ``m.load_state_dict(m.state_dict())`` with a persistent ``torch.ones(1).expand(3)``
    buffer succeeds as for a native ``nn.Module`` (the self-copy no-op, advancing ``_version`` alike); a load of
    distinct values into it raises as natively, before any FP8 buffer changes; so does an inference ``expand(3)``
    buffer outside inference mode."""
    w = torch.eye(64, device=device)
    dst = _ExpandBufferFP8Linear.from_weight(w, f8m.TENSOR_DYN)
    src = _ExpandBufferFP8Linear.from_weight(-w, f8m.TENSOR_DYN)
    native, b = _native_expand(device), dst.b
    versions = native.b._version, b._version
    native.load_state_dict(native.state_dict())
    dst.load_state_dict(dst.state_dict())
    assert dst.b is b and b.stride() == (0,) and b.tolist() == [1.0] * 3 and dst.buffers_valid()
    assert native.b._version - versions[0] == b._version - versions[1] == 1
    x = torch.ones(17, 64, device=device)
    replay, out = _graph_layer(dst, x) if device == "cuda" else (None, None)
    held = _all_held(dst)
    distinct = {**src.state_dict(), "b": torch.full((3,), 2.0, device=device)}
    with pytest.raises(RuntimeError, match="single memory location"):
        native.load_state_dict({"b": distinct["b"]})
    with pytest.raises(RuntimeError, match="single memory location"):
        dst.load_state_dict(distinct)
    assert _all_kept(dst, held) and dst.buffers_valid() and _graph_reads(dst, replay, out, 1.0)
    frozen, frozen_native = _ExpandBufferFP8Linear.from_weight(w, f8m.TENSOR_DYN, inference=True), _native_expand(
        device, inference=True)
    assert frozen.b.is_inference() and frozen_native.b.is_inference()
    held = _all_held(frozen)
    with pytest.raises(RuntimeError, match="[Ii]nference"):
        frozen_native.load_state_dict(frozen_native.state_dict())
    with pytest.raises(RuntimeError, match="[Ii]nference"):
        frozen.load_state_dict({**frozen.state_dict(), "weight_bytes": src.weight_bytes})
    assert _all_kept(frozen, held) and frozen.buffers_valid()


# ======================================================================================
# v3 commit 1e: exact non-leaf view staging; self-loads sharing a storage; new views rebind to live storage
# ======================================================================================
class _NonLeafExpandFP8Linear(f8m.FP8Linear):
    """A persistent non-leaf ``expand()`` buffer ``cache`` (``torch.ones(1, requires_grad=True).expand(3)``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("cache", torch.ones(1, device=self.weight_bytes.device, requires_grad=True).expand(3))


class _NonLeafExpandSetterFP8Linear(_NonLeafExpandFP8Linear):
    def get_extra_state(self):
        return "tag"

    def set_extra_state(self, state):
        self.tag = state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("setter", [False, True])
def test_a_load_into_a_non_leaf_expand_buffer_raises_before_any_write(setter, device):
    """Astra 1d finding 1: the staged copy of a non-leaf ``expand(3)`` buffer keeps its 0 stride, so loading distinct
    values into it raises the overlapping-write error on the staged copy, before ``_commit`` writes a byte (the
    captured graph still replays 1, ``cache`` keeps its view and ``grad_fn``); its self-load still succeeds."""
    cls = _NonLeafExpandSetterFP8Linear if setter else _NonLeafExpandFP8Linear
    w = torch.eye(64, device=device)
    dst, src = cls.from_weight(w, f8m.TENSOR_DYN), cls.from_weight(-w, f8m.TENSOR_DYN)
    native = nn.Module()
    native.register_buffer("cache", torch.ones(1, device=device, requires_grad=True).expand(3))
    native.load_state_dict(native.state_dict())
    cache = dst.cache
    dst.load_state_dict(dst.state_dict())
    fn = cache.grad_fn  # the self-copy regenerates a view's grad_fn, natively too
    assert type(fn) is type(native.cache.grad_fn) and native.cache.stride() == (0,)
    assert dst.cache is cache and cache.stride() == (0,) and cache.tolist() == [1.0] * 3 and not cache.is_leaf
    x = torch.ones(17, 64, device=device)
    replay, out = _graph_layer(dst, x) if device == "cuda" else (None, None)
    held = _all_held(dst)
    with pytest.raises(RuntimeError, match="single memory location"):
        dst.load_state_dict({**src.state_dict(), "cache": torch.arange(3.0, device=device)})
    assert _all_kept(dst, held) and dst.buffers_valid() and _graph_reads(dst, replay, out, 1.0)
    assert dst.cache is cache and cache.grad_fn is fn and cache.stride() == (0,) and cache.tolist() == [1.0] * 3


class _SharedSelfLoadFP8Linear(f8m.FP8Linear):
    """Two persistent buffers on one storage: ``a`` and ``b`` both ``base.expand(3)`` (``pair="expand"``), or
    ``a = base`` and ``b = base.expand(3)`` (``pair="base"``)."""

    def __init__(self, *args, pair="expand", **kwargs):
        super().__init__(*args, **kwargs)
        base = torch.ones(1, device=self.weight_bytes.device)
        self.register_buffer("a", base if pair == "base" else base.expand(3))
        self.register_buffer("b", base.expand(3))


class _SharedSelfLoadSetterFP8Linear(_SharedSelfLoadFP8Linear):
    def get_extra_state(self):
        return "tag"

    def set_extra_state(self, state):
        self.tag = state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("setter", [False, True])
@pytest.mark.parametrize("pair", ["expand", "base"])
def test_self_loads_of_buffers_sharing_a_storage_match_native(pair, setter, device):
    """Astra 1d finding 2: ``m.load_state_dict(m.state_dict())`` with two self-loaded buffers on one storage succeeds
    as for a native ``nn.Module`` (both views and the shared storage kept); loading new values into ``a`` while
    ``b`` self-loads raises as natively, before any FP8 buffer changes."""
    cls = _SharedSelfLoadSetterFP8Linear if setter else _SharedSelfLoadFP8Linear
    w = torch.eye(64, device=device)
    m, src = cls.from_weight(w, f8m.TENSOR_DYN, pair=pair), cls.from_weight(-w, f8m.TENSOR_DYN, pair=pair)
    native = nn.Module()
    native.register_buffer("a", m.a.clone() if pair == "base" else torch.ones(1, device=device).expand(3))
    native.register_buffer("b", native.a.expand(3))
    native.load_state_dict(native.state_dict())
    a, b = m.a, m.b
    m.load_state_dict(m.state_dict())
    assert m.a is a and m.b is b and b.stride() == (0,) and a.stride() == ((1,) if pair == "base" else (0,))
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr() and b.tolist() == [1.0] * 3
    assert torch.equal(m.weight_bytes, f8m.FP8Linear.from_weight(w, f8m.TENSOR_DYN).weight_bytes) and m.buffers_valid()
    if pair == "base":
        return
    x = torch.ones(17, 64, device=device)
    replay, out = _graph_layer(m, x) if device == "cuda" else (None, None)
    held = _all_held(m)
    new = torch.full((3,), 2.0, device=device)
    with pytest.raises(RuntimeError, match="single memory location"):
        native.load_state_dict({"a": new, "b": native.b})
    with pytest.raises(RuntimeError, match="single memory location"):
        m.load_state_dict({**src.state_dict(), "a": new, "b": m.b})
    assert _all_kept(m, held) and m.buffers_valid() and _graph_reads(m, replay, out, 1.0)


def _weight_scale_view(m):
    m.alias = m.weight_scale.view(-1)


def _twin_views(m):
    m.twin1 = m.twin2 = m.weight_scale.view(-1)


REBIND_WIRINGS = {  # where the setter stores its new view, and the view a test reads back
    "alias_attr": (_weight_scale_view, lambda m: m.alias),
    "alias_buffer": (lambda m: m.register_buffer("alias", m.weight_scale.view(-1)), lambda m: m._buffers["alias"]),
    "p_attr": (lambda m: setattr(m.p, "alias", m.weight_scale.view(-1)), lambda m: m.p.alias),
    "twin_attrs": (_twin_views, lambda m: m.twin1),
}
STAGED_ACTIONS.update({f"rebind_{k}": wire for k, (wire, _) in REBIND_WIRINGS.items()})
STAGED_ACTIONS.update({
    "rebind_vbuf_slice": lambda m: setattr(m, "alias", m.vbuf[1:]),
    "rebind_p_view": lambda m: setattr(m, "alias", m.p.view(-1)),
    "rebind_ws_attr_p_view": lambda m: setattr(m.weight_scale, "alias", m.p.view(-1)),
    "rebind_alias_fill": lambda m: (_weight_scale_view(m), m.alias.fill_(9.0)),
})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wiring", sorted(REBIND_WIRINGS))
def test_a_returning_setter_view_of_a_buffer_shares_the_live_buffer(wiring, device):
    """Astra 1d finding 3: a view of a staged buffer the setter stores (``self.alias = self.weight_scale.view(-1)``,
    a new buffer, an attribute of a ``Parameter``, two attributes at once) becomes the same view of the committed
    live buffer: zeroing it zeroes ``dst.weight_scale`` and the captured graph replays 0."""
    dst, src, replay, out = _staged_pair(_StagedFP8Linear, device, f"rebind_{wiring}")
    dst.fail = False
    scale, ptr = dst.weight_scale, dst.weight_scale.data_ptr()
    dst.load_state_dict(src.state_dict())
    alias = REBIND_WIRINGS[wiring][1](dst)
    assert dst.weight_scale is scale and alias.data_ptr() == ptr and alias.shape == (1,) and alias.is_leaf
    assert alias.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr()
    if wiring == "twin_attrs":
        assert dst.twin1 is dst.twin2
    assert _graph_reads(dst, replay, out, -1.0)  # the source's weights loaded
    alias.zero_()
    assert scale.item() == 0.0 and dst.buffers_valid() and _graph_reads(dst, replay, out, 0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_a_returning_setter_slice_of_a_strided_buffer_rebinds_at_its_offset(device):
    """``self.alias = self.vbuf[1:]`` (``vbuf`` is row 1 of a live ``2x4`` storage) views the live storage at
    ``vbuf``'s offset plus 1: a write through it reaches ``dst.vbuf``."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "rebind_vbuf_slice")
    dst.fail = False
    vbuf = dst.vbuf
    dst.load_state_dict(src.state_dict())
    alias = dst.alias
    assert dst.vbuf is vbuf and alias.untyped_storage().data_ptr() == vbuf.untyped_storage().data_ptr()
    assert alias.storage_offset() == vbuf.storage_offset() + 1 == 5 and alias.shape == (3,)
    alias.fill_(7.0)
    assert vbuf.tolist() == [0.0, 7.0, 7.0, 7.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", ["rebind_p_view", "rebind_ws_attr_p_view"])
def test_a_returning_setter_differentiable_view_of_a_parameter_reaches_it(action, device):
    """``self.alias = self.p.view(-1)`` (or the same view stored on ``weight_scale``, committed before ``p``) becomes
    a differentiable view of the live ``dst.p``: same storage, and a backward through it fills ``dst.p.grad``."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    p = dst.p
    dst.load_state_dict(src.state_dict())
    alias = dst.alias if action == "rebind_p_view" else dst.weight_scale.alias
    assert dst.p is p and alias.data_ptr() == p.data_ptr() and alias.shape == (8,) and not alias.is_leaf
    alias.sum().backward()
    assert p.grad is not None and torch.equal(p.grad, torch.ones_like(p))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", ["rebind_alias_attr", "rebind_alias_fill"])
def test_a_returning_setter_view_of_an_assigned_buffer_matches_native(action, device):
    """``assign=True``: an untouched view shares the installed caller ``sd["weight_scale"]`` (as natively); a view the
    setter wrote through stays on the installed staged copy with ``weight_scale`` (the caller tensor untouched)."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    sd = src.state_dict()
    incoming = sd["weight_scale"].clone()
    dst.load_state_dict(sd, assign=True)
    ws, alias = dst.weight_scale, dst.alias
    assert alias.untyped_storage().data_ptr() == ws.untyped_storage().data_ptr() and alias.data_ptr() == ws.data_ptr()
    assert torch.equal(sd["weight_scale"], incoming) and dst.buffers_valid()
    if action == "rebind_alias_attr":
        assert ws is sd["weight_scale"]
    else:
        assert ws is not sd["weight_scale"] and ws.item() == 9.0
        assert sd["weight_scale"].untyped_storage().data_ptr() != ws.untyped_storage().data_ptr()


@pytest.mark.parametrize("device", DEVICES)
def test_a_returning_setter_view_of_a_repaired_buffer_shares_it(device):
    """An inference-mode ``weight_scale`` cannot be written, so the load repairs it on fresh storage; the setter's
    ``self.alias = self.weight_scale.view(-1)`` shares the repaired live buffer."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "rebind_alias_attr")
    dst.fail = False
    with torch.inference_mode():
        dst._buffers["weight_scale"] = dst.weight_scale.clone()
    old = dst.weight_scale
    dst.load_state_dict(src.state_dict())
    ws, alias = dst.weight_scale, dst.alias
    assert ws is not old and not ws.is_inference() and alias.data_ptr() == ws.data_ptr() and dst.buffers_valid()
    assert torch.equal(ws, src.weight_scale)
    alias.zero_()
    assert ws.item() == 0.0
    if device == "cuda":
        assert dst(torch.ones(17, 64, device="cuda"))[0, 0].item() == 0.0


# ======================================================================================
# v3 commit 1f: caller attribute edits decided first; rebound views share the version counter; FP8 self-loads in
# the fixed point; bit-exact non-leaf view staging
# ======================================================================================
STAGED_ACTIONS.update({
    "ws_attr_alias": lambda m: setattr(m.weight_scale, "alias", m.weight_scale.view(-1)),
    "alias_then_tag": lambda m: (_weight_scale_view(m), setattr(m.weight_scale, "tag", 1)),
    "rebind_p_detached_view": lambda m: setattr(m, "alias", m.p.detach().view(-1)),
    "rebind_ws_int32": lambda m: setattr(m, "alias", m.weight_scale.view(torch.int32)),
})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", ["ws_attr_alias", "alias_then_tag"])
def test_a_setter_view_on_an_assigned_caller_tensor_stays_on_the_installed_copy(action, device):
    """Astra 1e finding 1: under ``assign=True`` the setter hangs a view on ``weight_scale``
    (``self.weight_scale.alias = self.weight_scale.view(-1)``, or ``self.alias = ...`` plus a ``tag``), so the
    caller's tensor cannot be installed. The view shares the installed staged copy: zeroing it zeroes
    ``dst.weight_scale`` and the caller's ``sd["weight_scale"]`` keeps ``1/448`` and its attributes."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    sd = src.state_dict()
    caller = sd["weight_scale"]
    assert caller.item() == torch.tensor(1 / 448).item()
    dst.load_state_dict(sd, assign=True)
    ws = dst.weight_scale
    alias = ws.alias if action == "ws_attr_alias" else dst.alias
    assert ws is not caller and ws.untyped_storage().data_ptr() != caller.untyped_storage().data_ptr()
    assert alias.untyped_storage().data_ptr() == ws.untyped_storage().data_ptr() and alias.data_ptr() == ws.data_ptr()
    assert "alias" not in caller.__dict__ and "tag" not in caller.__dict__
    if action == "alias_then_tag":
        assert ws.tag == 1
    alias.zero_()
    assert ws.item() == 0.0 and caller.item() == torch.tensor(1 / 448).item()


REBIND_VERSIONED = {  # action -> (the live tensor its view reads, the same view made natively from it)
    "rebind_alias_attr": ("weight_scale", lambda t: t.view(-1)),
    "rebind_p_detached_view": ("p", lambda t: t.detach().view(-1)),
    "rebind_vbuf_slice": ("vbuf", lambda t: t[1:]),
    "rebind_ws_int32": ("weight_scale", lambda t: t.view(torch.int32)),
}


def _inplace_backward_error(live, view) -> tuple[bool, str]:
    """Save ``live`` for backward, zero ``view`` in place, run the backward: (``live._version`` advanced, the
    error with version numbers masked)."""
    x = torch.ones(live.shape, device=live.device, requires_grad=True)
    loss = (x * live).sum()
    version = live._version
    view.zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation") as raised:
        loss.backward()
    message = re.sub(r"version \d+", "version N", str(raised.value))
    del raised
    return live._version > version, message


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", sorted(REBIND_VERSIONED))
def test_a_returning_setter_view_shares_the_live_version_counter(action, device):
    """Astra 1e finding 2: a view the setter stores (``self.alias = self.weight_scale.view(-1)``, a detached view of
    a ``Parameter``, the offset slice ``vbuf[1:]``, the cross-dtype ``view(torch.int32)``) becomes a real view of the
    live tensor: an in-place write through it advances the live ``_version``, so a backward that saved the live
    tensor raises PyTorch's in-place modification error exactly as through a native view."""
    owner, native_view = REBIND_VERSIONED[action]
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    live = getattr(dst, owner)
    dst.load_state_dict(src.state_dict())
    assert getattr(dst, owner) is live
    alias = dst.alias
    assert alias.untyped_storage().data_ptr() == live.untyped_storage().data_ptr()
    advanced, message = _inplace_backward_error(live, alias)
    assert advanced and torch.equal(alias, torch.zeros_like(alias))
    assert (advanced, message) == _inplace_backward_error(live, native_view(live))


class _CacheExpandFP8Linear(f8m.FP8Linear):
    """A persistent buffer ``cache = weight_scale.expand(3)`` on the FP8 scale's own storage."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("cache", self.weight_scale.expand(3))


class _CacheExpandSetterFP8Linear(_CacheExpandFP8Linear):
    def get_extra_state(self):
        return "tag"

    def set_extra_state(self, state):
        self.tag = state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("setter", [False, True])
def test_a_self_load_of_a_buffer_on_the_fp8_scale_matches_native(setter, device):
    """Astra 1e finding 3: ``m.load_state_dict(m.state_dict())`` with ``cache = weight_scale.expand(3)`` succeeds as
    natively (the self-copy of ``weight_scale`` writes nothing, so ``cache`` self-loads too), keeping the shared
    storage and the 0 stride; loading another ``weight_scale`` alongside the self-loaded ``cache`` raises before any
    FP8 buffer changes."""
    cls = _CacheExpandSetterFP8Linear if setter else _CacheExpandFP8Linear
    w = torch.eye(64, device=device)
    m, src = cls.from_weight(w, f8m.TENSOR_DYN), cls.from_weight(2 * w, f8m.TENSOR_DYN)
    native = nn.Module()
    native.register_buffer("weight_scale", m.weight_scale.clone())
    native.register_buffer("cache", native.weight_scale.expand(3))
    versions = native.weight_scale._version, m.weight_scale._version
    native.load_state_dict(native.state_dict())
    ws, cache, value = m.weight_scale, m.cache, m.weight_scale.item()
    m.load_state_dict(m.state_dict())
    assert m.weight_scale is ws and m.cache is cache and cache.stride() == (0,) and cache.data_ptr() == ws.data_ptr()
    assert cache.tolist() == [value] * 3 and m.buffers_valid()
    assert native.weight_scale._version - versions[0] == ws._version - versions[1]
    held = _all_held(m)
    with pytest.raises(RuntimeError, match="single memory location"):
        m.load_state_dict({**src.state_dict(), "cache": m.state_dict()["cache"]})
    assert _all_kept(m, held) and m.buffers_valid() and m.cache is cache and cache.stride() == (0,)


def _float_bits(bits: int, device) -> torch.Tensor:
    return torch.tensor([bits - (1 << 32) if bits >= 1 << 31 else bits], dtype=torch.int32, device=device).view(
        torch.float32)


class _BitCacheFP8Linear(f8m.FP8Linear):
    """A non-leaf view attribute ``cache = leaf.view(1)`` holding exact float bits; the setter stores
    ``self.alias = self.cache.view(-1)``."""

    def __init__(self, *args, bits=0x80000000, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = _float_bits(bits, self.weight_bytes.device).requires_grad_(True).view(1)

    def get_extra_state(self):
        return "tag"

    def set_extra_state(self, state):
        self.alias = self.cache.view(-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [0x80000000, 0x7F800001, 0xFFC00123], ids=["neg_zero", "snan", "nan_payload"])
def test_a_non_leaf_view_is_staged_bit_exact(bits, device):
    """Astra 1e finding 4: a non-leaf view ``cache`` holding ``-0.0`` (or a NaN payload) is staged bit for bit, so the
    setter's ``self.alias = self.cache.view(-1)`` rebinds to the committed ``cache``: both keep the exact bits and
    share its storage."""
    m = _BitCacheFP8Linear.from_weight(torch.eye(64, device=device), f8m.TENSOR_DYN, bits=bits)
    cache = m.cache
    m.load_state_dict(m.state_dict())
    alias = m.alias
    assert m.cache is cache and not cache.is_leaf and not alias.is_leaf
    assert alias.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr() and alias.data_ptr() == cache.data_ptr()
    for t in (cache, alias):
        assert t.detach().view(torch.int32).item() & 0xFFFFFFFF == bits


# ======================================================================================
# v3 commit 1g: every staged install/real decision is final before any attribute resolves (caller attribute chains
# at any depth); a cross-dtype rebound view slices only its own aligned byte span (any storage size)
# ======================================================================================
def _links(t, depth: int) -> list:
    """``[t, t.child]`` (depth 1), or ``[t, t.a, t.a.b, ...]``: every link of a chain ``depth`` attributes long."""
    out = [t]
    for name in ("child",) if depth == 1 else ("a", "b", "c")[:depth]:
        out.append(getattr(out[-1], name))
    return out


def _chain(t, depth: int):
    return _links(t, depth)[-1]


def _wire_chain(caller, depth: int) -> None:
    """``caller.child = caller.view(-1)`` (depth 1), or ``caller.a.b... = caller.view(-1)`` one per level."""
    node = caller
    for name in ("child",) if depth == 1 else ("a", "b", "c")[:depth]:
        setattr(node, name, caller.view(-1))
        node = getattr(node, name)


STAGED_ACTIONS.update({
    "chain1_alias": lambda m: setattr(_chain(m.weight_scale, 1), "alias", m.weight_scale.view(-1)),
    "chain2_alias": lambda m: setattr(_chain(m.weight_scale, 2), "alias", m.weight_scale.view(-1)),
    "chain3_alias": lambda m: setattr(_chain(m.weight_scale, 3), "alias", m.weight_scale.view(-1)),
    "chain1_zero": lambda m: _chain(m.weight_scale, 1).zero_(),
})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action,depth", [("chain1_alias", 1), ("chain2_alias", 2), ("chain3_alias", 3),
                                          ("chain1_zero", 1)])
def test_a_setter_edit_down_a_caller_attribute_chain_stays_on_the_installed_copies(action, depth, device):
    """Astra 1f finding 1: ``caller = sd["weight_scale"]`` carries ``caller.child = caller.view(-1)`` (or a chain
    ``caller.a.b...`` of such views) and ``assign=True``; the setter hangs ``self.weight_scale.view(-1)`` on the last
    link (or zeroes ``child``). Every link the edit reaches is installed as its staged copy on one isolated storage
    with ``weight_scale``: a write through the new view (or the zero) reaches ``dst.weight_scale``, while the caller
    keeps ``1/448`` and no link of the caller's chain gains an attribute."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    sd = src.state_dict()
    caller = sd["weight_scale"]
    _wire_chain(caller, depth)
    links = _links(caller, depth)
    attrs = [dict(t.__dict__) for t in links]
    value = torch.tensor(1 / 448).item()
    dst.load_state_dict(sd, assign=True)
    ws = dst.weight_scale
    assert ws is not caller and ws.untyped_storage().data_ptr() != caller.untyped_storage().data_ptr()
    last = _chain(ws, depth)
    if action != "chain1_zero":
        last.alias.zero_()
    assert ws.item() == 0.0  # the zero (or a write through the setter's view) reached ``dst.weight_scale``
    assert caller.item() == value and all(t.item() == value for t in links)
    assert [dict(t.__dict__) for t in links] == attrs and not hasattr(_chain(caller, depth), "alias")
    assert all(t.untyped_storage().data_ptr() == ws.untyped_storage().data_ptr() for t in _links(ws, depth))
    assert dst.buffers_valid()


def _cache3(m):
    m.register_buffer("cache", torch.ones(3, device=m.p.device))


def _cache5(m):
    m.register_buffer("cache", torch.ones(5, device=m.p.device))


def _odd_storage_scale(m):
    """``weight_scale`` reads the first 4 bytes of a 5-byte storage."""
    ws = m.weight_scale
    raw = torch.zeros(5, dtype=torch.uint8, device=ws.device)
    raw[:4] = ws.detach().reshape(1).view(torch.uint8)
    m._buffers["weight_scale"] = torch.empty(0, device=ws.device).set_(raw.untyped_storage(), 0, (), ())


CROSS_DTYPE_VIEWS = {  # action -> (setup, the live tensor its view reads, the same view made natively from it)
    "cache3_int64": (_cache3, "cache", lambda t: t[:2].view(torch.int64)),
    "cache5_offset_int64": (_cache5, "cache", lambda t: t[2:4].view(torch.int64)),
    "odd_ws_int32": (_odd_storage_scale, "weight_scale", lambda t: t.view(torch.int32)),
    "odd_ws_uint8": (_odd_storage_scale, "weight_scale", lambda t: t.view(-1).view(torch.uint8)[1:3]),
}
STAGED_ACTIONS.update({a: (lambda native, owner: lambda m: setattr(m, "alias", native(getattr(m, owner))))(n, o)
                       for a, (_, o, n) in CROSS_DTYPE_VIEWS.items()})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", sorted(CROSS_DTYPE_VIEWS))
def test_a_cross_dtype_setter_view_shares_the_live_version_counter_in_any_storage(action, device):
    """Astra 1f finding 2: a cross-dtype view the setter stores, in a storage whose size is no multiple of the view's
    element size (``ones(3)[:2].view(torch.int64)``, the offset ``ones(5)[2:4].view(torch.int64)``, the 4-byte
    ``weight_scale`` of a 5-byte storage viewed as ``int32`` or as a ``uint8`` slice), becomes a real view of the live
    tensor: zeroing it advances the live ``_version`` and a backward that saved the live tensor raises PyTorch's
    in-place modification error exactly as through the native view."""
    setup, owner, native_view = CROSS_DTYPE_VIEWS[action]
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    setup(dst)
    setup(src)  # a persistent ``cache`` on both sides
    live = getattr(dst, owner)
    nbytes = live.untyped_storage().nbytes()
    dst.load_state_dict(src.state_dict())
    assert getattr(dst, owner) is live and live.untyped_storage().nbytes() == nbytes
    alias = dst.alias
    expected = native_view(live)
    assert alias.untyped_storage().data_ptr() == live.untyped_storage().data_ptr()
    assert (alias.dtype, alias.shape, alias.stride(), alias.data_ptr()) == (
        expected.dtype, expected.shape, expected.stride(), expected.data_ptr())
    advanced, message = _inplace_backward_error(live, alias)
    assert advanced and torch.equal(alias, torch.zeros_like(alias))
    assert (advanced, message) == _inplace_backward_error(live, native_view(live))


# ======================================================================================
# v3 commit 1h: every staged copy of a caller tensor's descendants is a caller copy; an installed caller copy carries
# the caller copies on its staged storage; staged copies and rebound views keep the exact version-counter classes of
# the originals; staged storage slices start on a 16-byte boundary
# ======================================================================================
SCALE = torch.tensor(1 / 448).item()
STAGED_ACTIONS.update({
    "child_zero": lambda m: m.weight_scale.child.zero_(),
    "child_tag": lambda m: setattr(m.weight_scale.child, "tag", 1),
    "ref_zero": lambda m: m.weight_scale.ref.zero_(),
    "ws_tag": lambda m: setattr(m.weight_scale, "tag", 1),
    "a_tag": lambda m: setattr(m.weight_scale.a, "tag", 1),
    "child_alias": lambda m: setattr(m.weight_scale.child, "alias", m.weight_scale.view(-1)),
    "p_tag": lambda m: setattr(m.p, "tag", 1),
    "cache_int64": lambda m: setattr(m, "alias", m.cache[1:3].view(torch.int64)),
    "cache_c128": lambda m: setattr(m, "alias", m.cache[1:5].view(torch.complex128)),
    "b_int64": lambda m: setattr(m, "alias", m.b[:2].view(torch.int64)),
    "b_zero": lambda m: m.b.zero_(),
})


def test_same_version_counter_is_exact_and_changes_no_version():
    """``_same_version_counter`` tells a view, a ``detach()`` and a ``Parameter`` of a tensor (0-dim included) from a
    ``set_`` tensor on the same storage, an inference tensor and a non-tensor, and leaves every ``_version`` as it
    was."""
    x = torch.ones(3)
    x.add_(1)
    scalar = torch.tensor(1.0)
    with torch.inference_mode():
        inference = torch.ones(3)
    cases = [(x, x.view(-1), True), (x, x.detach(), True), (x, nn.Parameter(x), True), (scalar, scalar.view(-1), True),
             (x, torch.empty(0).set_(x.untyped_storage(), 0, (3,), (1,)), False), (x, torch.ones(3), False),
             (x, inference, False), (inference, inference, True), (x, 1.0, False)]
    for a, b, same in cases:
        versions = [t._version for t in (a, b) if isinstance(t, torch.Tensor) and not t.is_inference()]
        assert f8m._same_version_counter(a, b) is same and f8m._same_version_counter(b, a) is same
        assert [t._version for t in (a, b) if isinstance(t, torch.Tensor) and not t.is_inference()] == versions


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", ["child_zero", "child_tag"])
def test_a_setter_edit_of_a_caller_descendant_never_reaches_the_caller(action, device):
    """Astra 1g defect 1: the caller's ``c = sd["weight_scale"]`` carries an unrelated ``c.child = ones(1)``
    (``assign=True``); the setter zeroes ``self.weight_scale.child`` (or only tags it). ``c.child`` keeps ``[1.0]``
    and no attribute, ``c`` keeps 1/448; ``dst.weight_scale`` and its child are the installed staged copies holding
    the edit."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    sd = src.state_dict()
    caller = sd["weight_scale"]
    caller.child = child = torch.ones(1, device=device)
    dst.load_state_dict(sd, assign=True)
    ws = dst.weight_scale
    assert ws is not caller and ws.child is not child and caller.child is child and not f8m._overlap(ws.child, child)
    assert child.tolist() == [1.0] and child.__dict__ == {} and caller.item() == SCALE
    assert ws.child.tolist() == [0.0] if action == "child_zero" else (ws.child.tag == 1 and ws.child.tolist() == [1.0])
    assert dst.buffers_valid()


@pytest.mark.parametrize("device", DEVICES)
def test_a_caller_attribute_naming_a_live_tensor_is_still_written_in_place(device):
    """Control for defect 1: ``c.ref = dst.live_t`` names a live attribute; the setter zeroes
    ``self.weight_scale.ref``. The live tensor is zeroed in place (same object, storage, an advanced ``_version``)
    and the caller's ``c`` is installed as it is, its ``ref`` still the live tensor."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "ref_zero")
    dst.fail = False
    dst.live_t = live = torch.ones(2, device=device)
    ptr, version = live.data_ptr(), live._version
    sd = src.state_dict()
    caller = sd["weight_scale"]
    caller.ref = live
    dst.load_state_dict(sd, assign=True)
    assert dst.live_t is live and live.data_ptr() == ptr and live.tolist() == [0.0, 0.0] and live._version > version
    assert dst.weight_scale is caller and caller.ref is live and caller.item() == SCALE


def _caller_siblings(c):
    c.a = torch.ones(2, device=c.device)
    c.b = c.a.view(-1)


CALLER_STORAGE_WIRINGS = {  # action -> (wire the caller, the installed view a test zeroes, the copy it must reach)
    "ws_tag": (lambda c: setattr(c, "child", c.view(-1)), lambda ws: ws.child, lambda ws: ws),
    "a_tag": (_caller_siblings, lambda ws: ws.b, lambda ws: ws.a),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("action", sorted(CALLER_STORAGE_WIRINGS))
def test_an_installed_caller_copy_carries_the_caller_copies_on_its_storage(action, device):
    """Astra 1g defect 2: ``c.child = c.view(-1)`` and the setter only tags ``self.weight_scale`` (or siblings
    ``c.a = ones(2)``, ``c.b = c.a.view(-1)`` and the setter tags ``self.weight_scale.a``), ``assign=True``. The
    installed copy takes the caller copies on its staged storage with it: zeroing ``dst.weight_scale.child`` (or
    ``.b``) zeroes ``dst.weight_scale`` (or ``.a``), never the caller's tensors."""
    wire, view, owner = CALLER_STORAGE_WIRINGS[action]
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    sd = src.state_dict()
    caller = sd["weight_scale"]
    wire(caller)
    held = {k: v.detach().clone() for k, v in caller.__dict__.items()}
    dst.load_state_dict(sd, assign=True)
    ws = dst.weight_scale
    assert ws is not caller and view(ws).untyped_storage().data_ptr() == owner(ws).untyped_storage().data_ptr()
    assert not f8m._overlap(view(ws), caller) and all(not f8m._overlap(view(ws), t) for t in caller.__dict__.values())
    view(ws).zero_()
    assert torch.equal(owner(ws), torch.zeros_like(owner(ws)))
    assert caller.item() == SCALE and all(torch.equal(caller.__dict__[k], v) for k, v in held.items())
    if action == "a_tag":
        assert ws.a.tag == 1 and "tag" not in caller.a.__dict__


CALLER_CHILDREN = {  # how the caller's child reads the caller's storage, and whether it shares its version counter
    "view": (lambda c: c.view(-1), True),
    "set_": (lambda c: torch.empty(0, device=c.device).set_(c.untyped_storage(), 0, (1,), (1,)), False),
}


def _child_write_after_saving_scale(scale, child):
    """Save ``scale`` for backward (``x * scale``), zero ``child`` in place, run the backward: ``(raised, x.grad)``."""
    x = torch.tensor(2.0, device=scale.device, requires_grad=True)
    loss = x * scale
    child.zero_()
    try:
        loss.backward()
    except RuntimeError as error:
        assert "modified by an inplace operation" in str(error)
        return True, None
    return False, x.grad.item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", sorted(CALLER_CHILDREN))
def test_installed_caller_copies_keep_the_version_counters_of_the_caller(kind, device):
    """Astra 1g defect 3: ``c.child = c.view(-1)`` and the setter hangs ``self.weight_scale.view(-1)`` on
    ``self.weight_scale.child`` (``assign=True``), so both are installed. Zeroing ``dst.weight_scale.child`` after
    ``loss = x * dst.weight_scale`` makes the backward raise, as natively (one version counter). The converse
    ``c.child = empty(0).set_(c.untyped_storage(), ...)`` has its own counter: the backward runs, as natively."""
    make, shared = CALLER_CHILDREN[kind]
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "child_alias")
    dst.fail = False
    sd = src.state_dict()
    caller = sd["weight_scale"]
    caller.child = make(caller)
    native = caller.clone()
    native.child = make(native)
    dst.load_state_dict(sd, assign=True)
    ws = dst.weight_scale
    assert ws is not caller and ws.child.untyped_storage().data_ptr() == ws.untyped_storage().data_ptr()
    assert ws.child.alias.data_ptr() == ws.data_ptr() and not f8m._overlap(ws, caller)
    staged, natively = (_child_write_after_saving_scale(ws, ws.child),
                        _child_write_after_saving_scale(native, native.child))
    assert staged == natively == ((True, None) if shared else (False, 0.0))
    assert caller.item() == SCALE and caller.child.item() == SCALE


@pytest.mark.parametrize("device", DEVICES)
def test_an_assigned_parameter_child_view_stays_a_view_of_the_installed_copy(device):
    """A caller ``Parameter`` ``p = sd["p"]`` (``keep_vars=True``) carries ``p.child = p.view(-1)``; the setter tags
    ``self.p`` (``assign=True``). ``dst.p.child`` is a differentiable view of the installed ``dst.p`` (one storage,
    one version counter, gradients reach ``dst.p``) with no edge to the caller's ``p``."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "p_tag")
    dst.fail = False
    sd = src.state_dict(keep_vars=True)
    caller = sd["p"]
    caller.child = caller.view(-1)
    dst.load_state_dict(sd, assign=True)
    p = dst.p
    assert p is not caller and p.tag == 1 and "tag" not in caller.__dict__ and p.child._base is p
    assert p.child.untyped_storage().data_ptr() == p.untyped_storage().data_ptr() and not f8m._overlap(p, caller)
    version = p._version
    with torch.no_grad():
        p.child.zero_()
    assert p._version > version and torch.equal(p, torch.zeros_like(p)) and torch.equal(caller, torch.full_like(p, 5.0))
    p.child.sum().backward()
    assert torch.equal(p.grad, torch.ones_like(p)) and caller.grad is None


ALIGNED_CACHES = {  # case -> (action, the live cache, the setter's view made natively from it)
    "offset_int64": ("cache_int64", lambda d: torch.ones(4, device=d)[1:], lambda t: t[1:3].view(torch.int64)),
    "non_leaf_int64": ("cache_int64", lambda d: (torch.ones(4, device=d, requires_grad=True) * 2)[1:],
                       lambda t: t[1:3].view(torch.int64)),
    "offset_complex128": ("cache_c128", lambda d: torch.ones(10, device=d)[3:],
                          lambda t: t[1:5].view(torch.complex128)),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", sorted(ALIGNED_CACHES))
def test_a_setter_cross_dtype_view_at_an_offset_matches_native(case, device):
    """Astra 1g defect 4: ``dst.cache = ones(4)[1:]`` (also a non-leaf ``(ones(4, requires_grad=True) * 2)[1:]``)
    and the setter stores ``self.cache[1:3].view(torch.int64)`` (or ``ones(10)[3:]`` and
    ``[1:5].view(torch.complex128)``). Staged storage keeps every byte offset modulo 16, so the view is legal as
    natively and becomes the native view of the live cache, sharing its version counter."""
    action, make, native_view = ALIGNED_CACHES[case]
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, action)
    dst.fail = False
    dst.cache = cache = make(device)
    dst.load_state_dict(src.state_dict())
    alias, expected = dst.alias, native_view(cache)
    assert dst.cache is cache and alias.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
    assert (alias.dtype, alias.shape, alias.stride(), alias.data_ptr()) == (
        expected.dtype, expected.shape, expected.stride(), expected.data_ptr())
    advanced, message = _inplace_backward_error(cache, alias)
    assert advanced and torch.equal(alias, torch.zeros_like(alias))
    assert (advanced, message) == _inplace_backward_error(cache, native_view(cache))


def _twin_counters(owner, device, equal_versions: bool):
    """``owner.a = ones(3)`` and ``owner.b`` on its storage with a version counter of its own (``set_``); with
    ``equal_versions`` both are at version 1."""
    owner.a = torch.ones(3, device=device)
    owner.b = torch.empty(0, device=device).set_(owner.a.untyped_storage(), 0, (3,), (1,))
    if equal_versions:
        owner.a.add_(0)
    return owner.a, owner.b


def _alias_write_after_saving_b(a, b, alias):
    """Save ``b`` for backward, zero ``alias``, run the backward (it must raise): the ``(a, b)`` version advances."""
    x = torch.ones(3, device=b.device, requires_grad=True)
    loss = (x * b).sum()
    before = a._version, b._version
    alias.zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    return a._version - before[0], b._version - before[1]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("equal_versions", [False, True])
def test_a_setter_view_of_one_of_two_counters_on_a_storage_follows_its_own(equal_versions, device):
    """Astra 1g defect 5: ``dst.a = ones(3)`` and ``dst.b = empty(0).set_(dst.a.untyped_storage(), ...)`` share a
    storage with two version counters (also at equal versions); the setter stores ``self.b[:2].view(torch.int64)``
    (copy load). Zeroing it advances ``dst.b`` only, ``(0, 1)``, and a backward that saved ``dst.b`` raises, as
    natively; ``dst.a._version`` is not touched by the load."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "b_int64")
    dst.fail = False
    a, b = _twin_counters(dst, device, equal_versions)
    native = SimpleNamespace()
    native_a, native_b = _twin_counters(native, device, equal_versions)
    versions = a._version, b._version
    dst.load_state_dict(src.state_dict())
    assert dst.a is a and dst.b is b and (a._version, b._version) == versions
    assert dst.alias.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
    native_alias = native_b[:2].view(torch.int64)
    assert dst.alias.data_ptr() == a.data_ptr() and dst.alias.dtype == native_alias.dtype
    assert _alias_write_after_saving_b(a, b, dst.alias) == _alias_write_after_saving_b(
        native_a, native_b, native_alias) == (0, 1)


def _b_set_views(m):
    m.u = torch.empty(0, device=m.b.device).set_(m.b.untyped_storage(), 0, (3,), (1,))
    m.w = m.u.view(-1)


STAGED_ACTIONS["b_set_views"] = _b_set_views


@pytest.mark.parametrize("device", DEVICES)
def test_a_setter_set_view_of_a_shared_storage_keeps_a_counter_of_its_own(device):
    """With ``dst.a`` / ``dst.b`` as in defect 5, the setter stores ``self.u = empty(0).set_(self.b.untyped_storage(),
    ...)`` and ``self.w = self.u.view(-1)``. Both are rebound onto the live storage sharing one counter of their own:
    zeroing ``dst.w`` advances ``dst.u`` and neither ``dst.a`` nor ``dst.b``, as natively."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "b_set_views")
    dst.fail = False
    a, b = _twin_counters(dst, device, False)
    dst.load_state_dict(src.state_dict())
    u, w = dst.u, dst.w
    assert u.untyped_storage().data_ptr() == w.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
    versions = a._version, b._version, u._version
    w.zero_()
    assert (a._version, b._version, u._version) == (versions[0], versions[1], versions[2] + 1)
    assert a.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_setter_write_through_one_of_two_counters_advances_only_its_tensor(device):
    """With ``dst.a`` / ``dst.b`` as in defect 5, the setter runs ``self.b.zero_()``. The write-back advances
    ``dst.b._version`` and leaves ``dst.a._version`` as it was (both read the zeroed storage), as natively."""
    dst, src, _, _ = _staged_pair(_StagedFP8Linear, device, "b_zero")
    dst.fail = False
    a, b = _twin_counters(dst, device, False)
    native = SimpleNamespace()
    native_a, native_b = _twin_counters(native, device, False)
    STAGED_ACTIONS["b_zero"](native)
    dst.load_state_dict(src.state_dict())
    assert dst.a is a and dst.b is b and a.tolist() == native_a.tolist() == [0.0, 0.0, 0.0]
    assert (a._version, b._version) == (native_a._version, native_b._version) == (0, 2)
