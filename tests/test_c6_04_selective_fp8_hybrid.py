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
"""

import copy
import hashlib
import json
import math
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()
FP8_HW = CUDA and torch.cuda.get_device_capability() >= (12, 0)
needs_fp8 = pytest.mark.skipif(not FP8_HW, reason="needs a Blackwell sm_120+ GPU (native FP8 and NVFP4 GEMMs)")

if CUDA:
    from research.polar_opt.harness_tier2_lm import Transformer
    from research.quant_ptq import bench_c5_03_nvfp4_120m_fusion as c503
    from research.quant_ptq import bench_c6_03_selective_mixed_precision as c603
    from research.quant_ptq import bench_c6_04_selective_fp8_hybrid as b
    from research.quant_ptq import bench_nvfp4_e2e as e2e
    from research.quant_ptq import fp8_blackwell as f8m
    from research.quant_ptq import selective_nvfp4_blackwell as sel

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


@needs_fp8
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


def _model(layers=2, width=64, hidden=192):
    from research.polar_opt import harness_tier2_real as h
    config = h.ModelConfig(vocab_size=128, width=width, layers=layers, heads=4, hidden=hidden, sequence_length=32,
                           micro_batch=2, grad_accum=1)
    torch.manual_seed(0)
    with torch.device("cuda"):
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
@needs_fp8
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


@needs_fp8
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


@needs_fp8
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


@needs_fp8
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


@needs_fp8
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
@needs_fp8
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


@needs_fp8
def test_test_access_log_appends_and_reports_earlier_openings(tmp_path):
    log = tmp_path / "c6_04_test_access_log.jsonl"
    first = b.record_test_access({"git_sha": "a" * 40}, "1" * 16, "f" * 64, "fp8_rowwise_dyn", log, "label")
    second = b.record_test_access({"git_sha": "b" * 40}, "2" * 16, "e" * 64, "fp8_tensor_dyn", log, "label")
    assert first["prior_openings"] == [] and second["prior_openings"] == [first["this_opening"]]
    assert [json.loads(line) for line in log.read_text().splitlines()] == [first["this_opening"], second["this_opening"]]
    assert set(first["this_opening"]) == set(b.OPENING_KEYS)
    assert b._valid_opening(first["this_opening"], True) and not b._valid_opening({**first["this_opening"],
                                                                                    "primary_fp8_mode": "x"}, True)


@needs_fp8
def test_superseded_receipts_and_the_required_openings(tmp_path):
    (receipt,) = b.SUPERSEDED_RECEIPTS
    assert receipt["schema_version"] == "cycle6_c6_04.v1" and b.SCHEMA_VERSION == "cycle6_c6_04.v2"
    assert receipt["result_sha256"] == "6e97e11abd2bef7a3bca6ea9c367a1f13487defa0595eac93077f3d551424dd9"
    assert b.verify_superseded_receipts() == {f"{receipt['result_commit'][:7]}:{b.RESULT_REPO_PATH}": "verified"}
    log = tmp_path / "c6_04_test_access_log.jsonl"
    with pytest.raises(RuntimeError, match="superseded"):
        b.require_superseded_openings(log)
    log.write_text(json.dumps(receipt["test_opening"]) + "\n")
    assert hashlib.sha256(log.read_bytes()).hexdigest() == \
        "610ea95e886b2637424adfb18d6cc0b822a413039f85c300f7581872a281a540"  # the retained v1 log line
    b.require_superseded_openings(log)
    entry = b.record_test_access({"git_sha": "a" * 40}, "1" * 16, "f" * 64, "fp8_rowwise_dyn", log, "label")
    assert entry["prior_openings"] == [receipt["test_opening"]]


@pytest.fixture(scope="module")
def v1_result():
    """The superseded v1 canonical result, read from git (its unit, calibration and ledger schema is unchanged)."""
    (receipt,) = b.SUPERSEDED_RECEIPTS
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


@needs_fp8
def test_canonical_unit_checks_accept_v1_units_and_pin_every_gptq_digest(v1_result):
    for u in v1_result["units"]:
        b._validate_unit(u, v1_result, True)
    b._validate_calibration(v1_result, True)
    b._validate_ledger(v1_result["scoring_ledger"], b.expected_scorings(v1_result["protocol"]))
    for name, fn in V1_UNIT_TAMPERS.items():
        p = copy.deepcopy(v1_result)
        fn(p)
        with pytest.raises(ValueError, match="GPTQ|candidate|static global scale range"):
            for u in p["units"]:
                b._validate_unit(u, p, True)


@needs_fp8
@pytest.mark.parametrize("name", ["empty", "split", "seed", "sequences", "starts"])
def test_canonical_calibration_check(v1_result, name):
    p = copy.deepcopy(v1_result)
    c = p["calibration"]["512"]
    {"empty": lambda: p["calibration"].clear(), "split": lambda: c.update(split="val"),
     "seed": lambda: c.update(seed=c["seed"] + 1), "sequences": lambda: c.update(sequences=0, tokens=0, starts=[]),
     "starts": lambda: c["starts"].reverse()}[name]()
    with pytest.raises(ValueError, match="calibration"):
        b._validate_calibration(p, True)


@needs_fp8
@pytest.mark.parametrize("split,where,value", [("test", "split_reads_end", -111), ("test", "split_reads_end", 0),
                                               ("val", "split_reads_at_freeze", 0), ("train", "split_reads_end", 0),
                                               ("test", "split_reads_at_freeze", 1), ("val", "split_reads_end", True)])
def test_source_ledger_split_reads(v1_result, split, where, value):
    ledger = copy.deepcopy(v1_result["scoring_ledger"])
    ledger[where][split] = value
    with pytest.raises(ValueError, match="split reads"):
        b._validate_ledger(ledger, b.expected_scorings(v1_result["protocol"]))


# ======================================================================================
# The validator on a shakedown run
# ======================================================================================
@pytest.fixture(scope="module")
def shakedown(tmp_path_factory):
    out = tmp_path_factory.mktemp("c6_04") / "shakedown.json"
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
    "summary": (lambda p: p["summary"]["part_b"][next(iter(p["summary"]["part_b"]))].update(
        test_retention_pooled_ranked=1.0), "summary"),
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
}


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


@needs_fp8
def test_shakedown_is_valid_and_complete(shakedown):
    s = shakedown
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


@needs_fp8
@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_validator_rejects_tampering_of_a_shakedown(shakedown, name):
    fn, match = TAMPERS[name]
    payload = copy.deepcopy(shakedown)
    fn(payload)
    with pytest.raises(ValueError, match=match):
        b.validate_results(json.loads(json.dumps(payload)) if name != "nan" else payload, canonical=False)


@needs_fp8
def test_validator_refuses_a_shakedown_as_canonical(shakedown):
    with pytest.raises(ValueError):
        b.validate_results(copy.deepcopy(shakedown), canonical=True)


@needs_fp8
def test_external_evidence_of_a_shakedown(shakedown, tmp_path):
    out = Path(shakedown["meta"]["argv"][shakedown["meta"]["argv"].index("--output") + 1])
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
    if CANONICAL_SHA256 is None:  # the producer commit, before its canonical run
        pytest.skip("the canonical result is pinned in the commit that adds it")
    data = CANONICAL_RESULT.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CANONICAL_SHA256
    return json.loads(data)


@needs_fp8
def test_committed_canonical_result_is_pinned_and_valid(canonical):
    payload = b.validate_results(copy.deepcopy(canonical), canonical=True, output=b.CANONICAL_OUTPUT)
    assert payload["meta"]["git_sha"] == CANONICAL_PRODUCER and payload["schema_version"] == b.SCHEMA_VERSION
    assert payload["schedules_sha256"] == C6_03_SCHEDULES_SHA256
    assert payload["data"]["test_access"]["c6_03_openings"] == b.c6_03_openings()
    assert payload["data"]["test_access"]["prior_openings"] == [r["test_opening"] for r in b.SUPERSEDED_RECEIPTS]
    assert payload["meta"]["superseded_receipts"] == list(b.SUPERSEDED_RECEIPTS)


@needs_fp8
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


@needs_fp8
def test_canonical_part_c_covers_three_models_with_every_cell(canonical):
    models = canonical["part_c"]["models"]
    assert list(models) == ["50m", "120m", "w2048_6l"] and models["w2048_6l"]["weights"]["kind"] == "random_rtn"
    for row in models.values():
        assert len(row["timing"]) == 66 and all(row["checks"].values())
    assert set(canonical["pareto"]) == {"50m", "120m"}


@needs_fp8
@pytest.mark.parametrize("name", ["val_nll", "primary_mode", "census_fp8_modules", "bf16_fallback", "emulation_gap",
                                  "schedule", "test_opening_mode", "ledger", "part_c_kernels", "caveat", "summary",
                                  "pareto", "code_sha", "rel_l2_negative", "profile_erased", "profile_negative_count",
                                  "bf16_gemm_in_fp8_gemm_only_tensor", "calibration_empty", "ledger_end_negative_both",
                                  "superseded_receipts"])
def test_validator_rejects_tampering_of_the_canonical_result(canonical, name):
    fn, match = TAMPERS[name]
    payload = copy.deepcopy(canonical)
    fn(payload)
    with pytest.raises(ValueError, match=match + "|producer|git"):
        b.validate_results(json.loads(json.dumps(payload)), canonical=True)


@needs_fp8
@pytest.mark.parametrize("name", sorted(V1_UNIT_TAMPERS))
def test_validator_rejects_a_canonical_gptq_digest_mismatch(canonical, name):
    payload = copy.deepcopy(canonical)
    V1_UNIT_TAMPERS[name](payload)
    with pytest.raises(ValueError, match="GPTQ|candidate|static global scale range|timed weights"):
        b.validate_results(payload, canonical=True)


@needs_fp8
def test_validator_requires_the_superseded_opening(canonical):
    payload = copy.deepcopy(canonical)
    payload["data"]["test_access"]["prior_openings"] = []
    with pytest.raises(ValueError, match="superseded run|caveats"):
        b.validate_results(payload, canonical=True)


@needs_fp8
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


@needs_fp8
def test_canonical_external_evidence(canonical):
    report = b.verify_external_evidence(canonical)
    assert report["test_access_log"] in ("verified", "absent")
    assert set(report["checkpoints"].values()) <= {"verified", "absent"}
    if (ROOT / b.TEST_ACCESS_LOG_REPO_PATH).is_file():
        assert report["test_access_log"] == "verified"
