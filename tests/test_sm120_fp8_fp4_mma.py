"""Unit & Live Blackwell (sm_120) Hardware Regression Tests for Bit-Exact
FP8 (m16n8k32) and Block-Scaled FP4 (MXFP4 & NVFP4 m16n8k64) Tensor-Core MMA Models.

CPU oracle tests run unconditionally. Hardware witness tests run automatically on
Blackwell sm_120 GPUs (RTX 5080) and skip gracefully on non-sm_120 environments.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from research.blackwell_mma_spec.sm120_fp8_fp4_model import (
    FP4_ALIGN_EMIN,
    FP4_GUARD,
    FP8_ALIGN_EMIN,
    FP8_GUARD,
    NAN_BITS,
    decode_ue4m3_byte,
    decode_ue8m0_byte,
    f32_bits,
    sm120_fp8_accumulate,
    sm120_fp8_mma_group,
    sm120_mxfp4_accumulate,
    sm120_mxfp4_mma_group,
    sm120_nvfp4_accumulate,
    sm120_nvfp4_mma_group,
)


def _is_sm120() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) == (12, 0)


requires_sm120 = pytest.mark.skipif(not _is_sm120(), reason="Requires live Blackwell sm_120 GPU")


# ======================================================================================
# 1. Pure-CPU Oracle Invariant Tests
# ======================================================================================
def test_oracle_constants_and_decoders() -> None:
    assert FP8_GUARD == 2
    assert FP8_ALIGN_EMIN == -133
    assert FP4_GUARD == 12
    assert FP4_ALIGN_EMIN == -139

    # UE8M0 decoder: 0..254 -> 2^(u-127), 255 -> NaN
    assert decode_ue8m0_byte(127) == (False, 0)
    assert decode_ue8m0_byte(0) == (False, -127)
    assert decode_ue8m0_byte(254) == (False, 127)
    assert decode_ue8m0_byte(255)[0] is True

    # UE4M3 decoder: bit 7 ignored for finite scales, 0x7f / 0xff -> NaN
    assert decode_ue4m3_byte(0x38) == decode_ue4m3_byte(0xB8)  # +1.0 vs -1.0 byte
    assert decode_ue4m3_byte(0x7F)[0] is True
    assert decode_ue4m3_byte(0xFF)[0] is True
    is_nan_sub, val_sub, e_sub = decode_ue4m3_byte(0x01)
    assert not is_nan_sub and e_sub == -6 and val_sub > 0


def test_oracle_fp8_guard_and_field_exponent() -> None:
    # 26-bit aligned accumulator: 1.0 + 4 * 2^-25 = 1 + 2^-23 (kept!), 1.0 + 4 * 2^-26 = 1.0 (dropped!)
    a = [1.0] + [2.0**-6] * 4 + [0.0] * 27
    b_keep = [1.0] + [2.0**-19] * 4 + [0.0] * 27  # e5m2 reaches 2^-19? Wait: e5m2 subnormal reaches 2^-16; test with scaled terms:
    # Use 128.0 + 4 * 2^-18 (s=25) vs 4 * 2^-19 (s=26) in exact float:
    a_k = [16.0] + [2.0**-6] * 4 + [0.0] * 27
    b_k = [8.0] + [2.0**-12] * 4 + [0.0] * 27  # prod0 = 128 (E=7), prod1..4 = 2^-18 = 2^(7-25) -> 4*2^-18 = 2^-16 = 1 ULP(128)!
    b_d = [8.0] + [2.0**-13] * 4 + [0.0] * 27  # prod1..4 = 2^-19 = 2^(7-26) -> truncated to 0!
    assert sm120_fp8_mma_group(a_k, b_k, 0.0, fmt_a="e4m3", fmt_b="e5m2") == 128.0 + 2.0**-16
    assert sm120_fp8_mma_group(a_k, b_d, 0.0, fmt_a="e4m3", fmt_b="e5m2") == 128.0

    # Field-exponent witness: 96*96 = 9216 has e_field = 6+6 = 12 (NOT binade 13!), so grid = 2^(12-25) = 2^-13!
    # 8 * 2^-13 = 2^-10 = 1 ULP(9216) is KEPT when from 96*96, DROPPED when from C=9216 (e_field=13)!
    a_fe = [96.0] + [2.0**-6] * 8 + [0.0] * 23
    b_fe = [96.0] + [2.0**-7] * 8 + [0.0] * 23
    assert sm120_fp8_mma_group(a_fe, b_fe, 0.0, fmt_a="e4m3", fmt_b="e5m2") == 9216.0 + 2.0**-10
    a_c = [0.0] + [2.0**-6] * 8 + [0.0] * 23
    b_c = [0.0] + [2.0**-7] * 8 + [0.0] * 23
    assert sm120_fp8_mma_group(a_c, b_c, 9216.0, fmt_a="e4m3", fmt_b="e5m2") == 9216.0


def test_oracle_fp4_4x16_and_specials() -> None:
    # Exact zero returns +0.0 even when C = -0.0
    assert f32_bits(sm120_fp8_mma_group([0.0] * 32, [0.0] * 32, -0.0)) == 0x00000000
    assert f32_bits(sm120_mxfp4_mma_group([0] * 64, [0] * 64, [127, 127], [127, 127], -0.0)) == 0x00000000
    assert f32_bits(sm120_nvfp4_mma_group([0] * 64, [0] * 64, [0x38] * 4, [0x38] * 4, -0.0)) == 0x00000000

    # Canonical NaN 0x7fffffff on NaN scale even with all-zero elements
    assert f32_bits(sm120_mxfp4_mma_group([0] * 64, [0] * 64, [255, 127], [127, 127], 0.0)) == NAN_BITS
    assert f32_bits(sm120_nvfp4_mma_group([0] * 64, [0] * 64, [0x7F, 0x38, 0x38, 0x38], [0x38] * 4, 0.0)) == NAN_BITS


# ======================================================================================
# 2. Live Blackwell sm_120 (RTX 5080) Silicon Witness & Stress Tests
# ======================================================================================
@requires_sm120
def test_live_sm120_fp8_witnesses() -> None:
    from research.blackwell_mma_spec.probe_sm120_fp8_fp4 import run_fp8_batch

    # Witness A: NO Hopper 13-bit FP22 truncation! Full 26-bit aligned accumulator (GUARD=2).
    # Row 0: 96*96 (e_field=12) + 8*2^-13 -> +1 ULP (9216 + 2^-10)
    # Row 1: C=9216 (e_field=13) + 8*2^-13 -> 0 ULP (9216.0)
    A = torch.zeros((2, 32), dtype=torch.float8_e4m3fn, device="cuda")
    B = torch.zeros((2, 32), dtype=torch.float8_e5m2, device="cuda")
    C = torch.tensor([0.0, 9216.0], dtype=torch.float32, device="cuda")
    A[0, 0] = 96.0
    B[0, 0] = 96.0
    A[:, 1:9] = 2.0**-6
    B[:, 1:9] = 2.0**-7
    D, ptx = run_fp8_batch(A, B, C)
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32" in ptx
    assert f32_bits(D[0].item()) == f32_bits(9216.0 + 2.0**-10)
    assert f32_bits(D[1].item()) == f32_bits(9216.0)


@requires_sm120
def test_live_sm120_mxfp4_4x16_and_guard12_witnesses() -> None:
    from research.blackwell_mma_spec.probe_sm120_fp8_fp4 import run_mxfp4_batch

    # Row 0: Smoking-gun 4x16 sub-block truncation witness (+2048.0 vs naive 2x32 0.0)
    # Row 1: GUARD_FP4 = 12 cliff (C=1.0, active block at E=0, -2^-35 drops 1.0 to 1 - 2^-24)
    # Row 2: GUARD_FP4 = 12 cliff cutoff (-2^-36 is dropped -> stays 1.0)
    # Row 3: ALIGN_EMIN_FP4 = -139 (-2^-174 lowers +2^-149 to 0.0)
    # Row 4: ALIGN_EMIN_FP4 = -139 cutoff (-2^-175 leaves +2^-149 unchanged)
    # Row 5: Parallel active-block gate (canceling +1-1=0 at scale 2^40 wipes out C=1.0!)
    a = np.zeros((6, 64), dtype=np.uint8)
    b = np.zeros((6, 64), dtype=np.uint8)
    sa = np.full((6, 2), 127, dtype=np.uint8)
    sb = np.full((6, 2), 127, dtype=np.uint8)
    c = torch.zeros((6,), dtype=torch.float32, device="cuda")

    # Row 0: 4x16 sub-block witness
    a[0, 0], b[0, 0] = 4, 2       # sub-block 0: +2.0
    a[0, 16], b[0, 16] = 12, 2    # sub-block 1: -2.0 (cancels, raising E=46 -> grid 2048)
    a[0, 32], b[0, 32] = 14, 2    # sub-block 2: -4.0
    a[0, 33], b[0, 33] = 10, 2    # sub-block 2: -1.0 -> total -5.0 * 256 = -1280 -> trunc 0
    a[0, 48], b[0, 48] = 6, 4     # sub-block 3: +8.0
    a[0, 49], b[0, 49] = 1, 2     # sub-block 3: +0.5 -> total +8.5 * 256 = +2176 -> trunc +2048!
    sa[0] = [150, 131]
    sb[0] = [150, 131]

    # Row 1 & 2: GUARD=12 cliff at C=1.0 (e2m1: 10=-1.0, 2=+1.0)
    c[1] = 1.0
    a[1, 0], b[1, 0] = 10, 2      # -1.0 * 2^-35
    sa[1, 0], sb[1, 0] = 127 - 35, 127
    c[2] = 1.0
    a[2, 0], b[2, 0] = 10, 2      # -1.0 * 2^-36 (dropped!)
    sa[2, 0], sb[2, 0] = 127 - 36, 127

    # Row 3 & 4: ALIGN_EMIN = -139 (with C=0 so e_field(C)=-126 does NOT raise E!
    # Block 0 = +1 * 2^-149 (sc0=-149), Block 1 = -1 * 2^-174 (kept -> 0.0) vs -1 * 2^-175 (dropped -> +2^-149)!)
    sub_min = float(math.ldexp(1.0, -149))
    c[3] = 0.0
    a[3, 0], b[3, 0] = 2, 2       # Block 0: +1.0 * 2^-149
    sa[3, 0], sb[3, 0] = 127 - 75, 127 - 74
    a[3, 32], b[3, 32] = 10, 2    # Block 1: -1.0 * 2^-174 = -1.0 * 2^(-87) * 2^(-87)
    sa[3, 1], sb[3, 1] = 127 - 87, 127 - 87
    c[4] = 0.0
    a[4, 0], b[4, 0] = 2, 2       # Block 0: +1.0 * 2^-149
    sa[4, 0], sb[4, 0] = 127 - 75, 127 - 74
    a[4, 32], b[4, 32] = 10, 2    # Block 1: -1.0 * 2^-175 (dropped!)
    sa[4, 1], sb[4, 1] = 127 - 88, 127 - 87

    # Row 5: Canceling block (+1 - 1 = 0) at 2^40 raises E=40 -> grid=2^5=32 -> wipes out C=1.0!
    c[5] = 1.0
    a[5, 0], b[5, 0] = 2, 2       # +1
    a[5, 1], b[5, 1] = 10, 2      # -1
    sa[5, 0], sb[5, 0] = 147, 147  # 2^20 * 2^20 = 2^40

    D, ptx = run_mxfp4_batch(
        torch.from_numpy(a).cuda(),
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(b).cuda(),
        torch.from_numpy(sb).cuda(),
        c,
    )
    assert "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0" in ptx

    expected = [
        2048.0,
        float(np.float32(1.0 - 2.0**-24)),
        1.0,
        0.0,
        sub_min,
        0.0,
    ]
    for idx, exp_val in enumerate(expected):
        gpu_val = float(D[idx].item())
        ref_val = sm120_mxfp4_mma_group(a[idx], b[idx], sa[idx], sb[idx], float(c[idx].item()))
        assert f32_bits(gpu_val) == f32_bits(exp_val), f"Row {idx}: gpu={gpu_val} != expected={exp_val}"
        assert f32_bits(gpu_val) == f32_bits(ref_val), f"Row {idx}: gpu={gpu_val} != oracle={ref_val}"


@requires_sm120
def test_live_sm120_nvfp4_witnesses() -> None:
    from research.blackwell_mma_spec.probe_sm120_fp8_fp4 import run_nvfp4_scaled_mm_batch

    # Row 0: .ue4m3 bit-7 ignored (negative float8_e4m3fn scale -2.0 acts as +2.0 -> 2*2*1 = +4.0!)
    # Row 1: .ue4m3 NaN scale 0x7f with all-zero data still yields canonical NaN 0x7fffffff
    # Row 2: Active-block cancel-to-zero at huge scale (256*256 = 2^16) with small block 1 (2^-20)
    #        Wait: 2^16 -> grid = 2^(16-35) = 2^-19 -> wipes out +1 * 2^-20 (2^-20 < 2^-19)!
    # Row 3: Same with block 1 at +1 * 2^-19 -> KEPT as +2^-19!
    a = np.zeros((4, 64), dtype=np.uint8)
    b = np.zeros((4, 64), dtype=np.uint8)
    sa_raw = np.full((4, 4), 0x38, dtype=np.uint8)  # +1.0
    sb_raw = np.full((4, 4), 0x38, dtype=np.uint8)  # +1.0

    # Row 0: sa0 = -2.0 (0xC0), sb0 = +2.0 (0x40), a0=1.0 (2), b0=1.0 (2) -> +4.0
    a[0, 0], b[0, 0] = 2, 2
    sa_raw[0, 0] = 0xC0  # -2.0 in e4m3fn -> +2.0 in .ue4m3!
    sb_raw[0, 0] = 0x40  # +2.0

    # Row 1: NaN scale 0x7f with zero data
    sa_raw[1, 0] = 0x7F

    # Row 2: Block 0 (+1 - 1 = 0) at 256*256 = 2^16 (0x78=256.0 -> E=16 -> grid 2^-19),
    # Block 1 (+1 * 2^-10 * 2^-10? Wait: ue4m3 min is 2^-9 -> 2^-9 * 2^-9 = 2^-18;
    # use 256*256=2^16 and 0.5*0.5 * 2^-9 * 2^-9 = 2^-20 < 2^-19 -> WIPED OUT to 0.0!)
    a[2, 0], b[2, 0] = 2, 2    # +1
    a[2, 1], b[2, 1] = 10, 2   # -1 (cancels!)
    sa_raw[2, 0], sb_raw[2, 0] = 0x78, 0x78  # 256 * 256 -> E = 16 -> grid 2^-19
    a[2, 16], b[2, 16] = 1, 1  # 0.5 * 0.5 = 2^-2
    sa_raw[2, 1], sb_raw[2, 1] = 0x01, 0x01  # 2^-9 * 2^-9 = 2^-18 -> product = 2^-20 < 2^-19 -> 0.0!

    # Row 3: Same, but a[3,16]=2 (1.0), b[3,16]=1 (0.5) -> product = 2^-19 == grid -> KEPT!
    a[3, 0], b[3, 0] = 2, 2
    a[3, 1], b[3, 1] = 10, 2
    sa_raw[3, 0], sb_raw[3, 0] = 0x78, 0x78
    a[3, 16], b[3, 16] = 2, 1  # 1.0 * 0.5 = 2^-1
    sa_raw[3, 1], sb_raw[3, 1] = 0x01, 0x01  # product = 2^-19 -> KEPT!

    D = run_nvfp4_scaled_mm_batch(
        torch.from_numpy(a).cuda(),
        torch.from_numpy(sa_raw).view(torch.float8_e4m3fn).cuda(),
        torch.from_numpy(b).cuda(),
        torch.from_numpy(sb_raw).view(torch.float8_e4m3fn).cuda(),
    )
    expected_bits = [f32_bits(4.0), NAN_BITS, f32_bits(0.0), f32_bits(2.0**-19)]
    for idx, exp_b in enumerate(expected_bits):
        gpu_b = f32_bits(float(D[idx].item()))
        ref_b = f32_bits(sm120_nvfp4_mma_group(a[idx], b[idx], sa_raw[idx], sb_raw[idx], 0.0))
        assert gpu_b == exp_b, f"NVFP4 Row {idx}: gpu=0x{gpu_b:08x} != exp=0x{exp_b:08x}"
        assert gpu_b == ref_b, f"NVFP4 Row {idx}: gpu=0x{gpu_b:08x} != ref=0x{ref_b:08x}"


@requires_sm120
def test_live_sm120_mxfp6_and_sparse24_regression() -> None:
    """Verify MXFP6 (e3m2/e2m3, 26-bit G=2, E_min=-133) and 2:4 Sparse FP16/BF16/FP8 on RTX 5080."""
    from research.blackwell_mma_spec.verify_sm120_fp6_sparse import (
        stress_mxfp6,
        stress_sparse24_f16,
        stress_sparse24_fp8,
    )

    for res in [
        stress_mxfp6("e3m2", "e3m2", 2000, seed=911),
        stress_mxfp6("e2m3", "e2m3", 2000, seed=912),
        stress_mxfp6("e3m2", "e2m3", 1000, seed=913),
        stress_sparse24_f16("f16", 2000, seed=914),
        stress_sparse24_f16("bf16", 2000, seed=915),
        stress_sparse24_fp8("e4m3", "e4m3", 2000, seed=916),
        stress_sparse24_fp8("e5m2", "e5m2", 2000, seed=917),
    ]:
        assert res["mismatches"] == 0, f"{res['suite']} had mismatches: {res}"


@requires_sm120
def test_live_sm120_random_bitwise_regression() -> None:
    """Quick 2,000-row per-format live RTX 5080 bitwise regression across FP8, MXFP4, and NVFP4."""
    from research.blackwell_mma_spec.verify_sm120_stress import (
        stress_fp8,
        stress_mxfp4,
        stress_nvfp4,
    )

    for res in [
        stress_fp8("e4m3", "e4m3", 32, 2000, seed=901),
        stress_fp8("e5m2", "e4m3", 32, 2000, seed=902),
        stress_mxfp4(64, 2000, seed=903),
        stress_mxfp4(128, 1000, seed=904),
        stress_nvfp4(64, 2000, seed=905),
        stress_nvfp4(128, 1000, seed=906),
    ]:
        assert res["mismatches"] == 0, f"{res['suite']} had mismatches: {res['sample_mismatches']}"
