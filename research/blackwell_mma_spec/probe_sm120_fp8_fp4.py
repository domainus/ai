"""Live Blackwell (sm_120 / RTX 5080) Tensor-Core MMA Microarchitectural Probe Suite
for FP8 (e4m3fn, e5m2, mixed) and Block-Scaled FP4 (MXFP4 e2m1+e8m0, NVFP4 e2m1+ue4m3).

Probes:
  1. Emitted PTX instructions from Triton 3.8 (`tl.dot` for FP8 m16n8k32, `tl.dot_scaled`
     for MXFP4 m16n8k64) and PyTorch/cuBLASLt `F.scaled_mm` for NVFP4 m16n8k64.
  2. Internal accumulator precision (exact guard bits / mantissa truncation width —
     directly answering whether Blackwell sm_120 FP8/FP4 uses Hopper-style ~14-bit
     reduced-precision accumulation or full FP32+G accumulation!).
  3. Subgroup structure & lane-permutation invariance (k=32 monolithic vs 2xk16 vs 4xk8
     for FP8; k=64 block-16/block-32 subgrouping for MXFP4/NVFP4).
  4. Alignment exponent rule (field exponent e(a)+e(b) vs product binade floor(log2|ab|))
     and alignment floor ALIGN_EMIN.
  5. Sticky bit presence, rounding mode (RTZ vs RNE), zero sign (+0 vs -0), overflow
     behavior (+-inf vs FLT_MAX), and NaN/Inf canonicalization (0x7fffffff vs 0x7fc00000).
"""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def f32_hex(x: float) -> str:
    return f"0x{f32_bits(x):08x}"


# ======================================================================================
# Triton kernels for single-instruction FP8 (m16n8k32) and MXFP4 (m16n8k64) probing
# ======================================================================================
@triton.jit
def _fp8_dot_k32_kernel(
    a_ptr, b_ptr, c_ptr, d_ptr,
    N_ROWS: tl.constexpr,
):
    """Batched 16x16x32 FP8 tl.dot -> FP32 (one m16n8k32 MMA per output half-tile).
    Row 0..15 of tile `pid` each compute one independent 32-term dot product:
      D[pid*16 + m, 0] = C[pid*16 + m] + sum_{k=0}^{31} A[pid*16 + m, k] * B[pid*16 + m, k]
    Wait: to run 16 independent dot products per pid in one 16x16x32 tl.dot,
    put row m of A as A_tile[m, :], and put B_tile[:, n] = B_row[n, :] so the diagonal
    D_tile[m, m] gives dot(A_row[m], B_row[m]) + C_diag[m, m]!
    """
    pid = tl.program_id(0)
    rm = pid * 16 + tl.arange(0, 16)
    rk = tl.arange(0, 32)
    rn = tl.arange(0, 16)
    mask_m = rm < N_ROWS

    # Load A_tile (16, 32) and B_tile (32, 16) where B_tile[k, n] = B[pid*16 + n, k]
    a = tl.load(a_ptr + rm[:, None] * 32 + rk[None, :], mask=mask_m[:, None], other=0.0)
    b_rows = pid * 16 + rn
    mask_n = b_rows < N_ROWS
    b = tl.load(b_ptr + b_rows[None, :] * 32 + rk[:, None], mask=mask_n[None, :], other=0.0)

    # Diagonal accumulator C_tile (16, 16)
    c_vec = tl.load(c_ptr + rm, mask=mask_m, other=0.0).to(tl.float32)
    eye = tl.arange(0, 16)[:, None] == tl.arange(0, 16)[None, :]
    c_tile = tl.where(eye, c_vec[:, None], 0.0)

    d_tile = tl.dot(a, b, acc=c_tile, out_dtype=tl.float32)
    # Extract diagonal
    d_diag = tl.sum(tl.where(eye, d_tile, 0.0), axis=1)
    # Wait: tl.sum across 15 zeros could touch -0.0 or NaN! Extract via store+diagonal instead!
    tl.store(
        d_ptr + (rm[:, None] * 16 + rn[None, :]),
        d_tile,
        mask=mask_m[:, None],
    )


@triton.jit
def _fp8_dot_k_chain_kernel(
    a_ptr, b_ptr, c_ptr, d_ptr,
    N_ROWS: tl.constexpr,
    K: tl.constexpr,
):
    """Single 16x16xK FP8 tl.dot -> full 16x16 output tile (no reduction on output)."""
    pid = tl.program_id(0)
    rm = pid * 16 + tl.arange(0, 16)
    rk = tl.arange(0, K)
    rn = tl.arange(0, 16)
    mask_m = rm < N_ROWS
    b_rows = pid * 16 + rn
    mask_n = b_rows < N_ROWS

    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :], mask=mask_m[:, None], other=0.0)
    b = tl.load(b_ptr + b_rows[None, :] * K + rk[:, None], mask=mask_n[None, :], other=0.0)
    c_vec = tl.load(c_ptr + rm, mask=mask_m, other=0.0).to(tl.float32)
    eye = tl.arange(0, 16)[:, None] == tl.arange(0, 16)[None, :]
    c_tile = tl.where(eye, c_vec[:, None], 0.0)

    d_tile = tl.dot(a, b, acc=c_tile, out_dtype=tl.float32)
    tl.store(d_ptr + (rm[:, None] * 16 + rn[None, :]), d_tile, mask=mask_m[:, None])


@triton.jit
def _mxfp4_dot_scaled_kernel(
    a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr, d_ptr,
    N_ROWS: tl.constexpr,
    K_PACK: tl.constexpr,
    K_SCALE: tl.constexpr,
):
    """Batched 16x16xK MXFP4 (e2m1 + e8m0 group-32) via tl.dot_scaled -> FP32.
    a_ptr: (N_ROWS, K_PACK) uint8 (K = 2*K_PACK packed e2m1 nibbles per row)
    sa_ptr: (N_ROWS, K_SCALE) uint8 (e8m0 scales, 1 per 32 elements)
    b_ptr: (N_ROWS, K_PACK) uint8 -> loaded as rhs (K_PACK, 16) with rhs_k_pack=True!
    sb_ptr: (N_ROWS, K_SCALE) uint8 -> loaded as rhs_scale (16, K_SCALE)
    """
    pid = tl.program_id(0)
    rm = pid * 16 + tl.arange(0, 16)
    rn = tl.arange(0, 16)
    rk_pack = tl.arange(0, K_PACK)
    rs = tl.arange(0, K_SCALE)
    mask_m = rm < N_ROWS
    b_rows = pid * 16 + rn
    mask_n = b_rows < N_ROWS

    lhs = tl.load(a_ptr + rm[:, None] * K_PACK + rk_pack[None, :], mask=mask_m[:, None], other=0)
    lhs_scale = tl.load(sa_ptr + rm[:, None] * K_SCALE + rs[None, :], mask=mask_m[:, None], other=127)
    rhs = tl.load(b_ptr + b_rows[None, :] * K_PACK + rk_pack[:, None], mask=mask_n[None, :], other=0)
    rhs_scale = tl.load(sb_ptr + b_rows[:, None] * K_SCALE + rs[None, :], mask=mask_n[:, None], other=127)

    c_vec = tl.load(c_ptr + rm, mask=mask_m, other=0.0).to(tl.float32)
    eye = tl.arange(0, 16)[:, None] == tl.arange(0, 16)[None, :]
    c_tile = tl.where(eye, c_vec[:, None], 0.0)

    d_tile = tl.dot_scaled(lhs, lhs_scale, "e2m1", rhs, rhs_scale, "e2m1", acc=c_tile, out_dtype=tl.float32)
    tl.store(d_ptr + (rm[:, None] * 16 + rn[None, :]), d_tile, mask=mask_m[:, None])


def run_fp8_batch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, str]:
    """Run batched FP8 dot products of width K in {32, 64} and return (D_fp32 (N,), ptx_mma_lines)."""
    N, K = a.shape
    pad_n = ((N + 15) // 16) * 16
    if pad_n != N:
        a_p = torch.zeros((pad_n, K), dtype=a.dtype, device="cuda")
        b_p = torch.zeros((pad_n, K), dtype=b.dtype, device="cuda")
        c_p = torch.zeros((pad_n,), dtype=torch.float32, device="cuda")
        a_p[:N] = a
        b_p[:N] = b
        c_p[:N] = c
    else:
        a_p, b_p, c_p = a.contiguous(), b.contiguous(), c.contiguous()
    d_full = torch.empty((pad_n, 16), dtype=torch.float32, device="cuda")
    grid = (pad_n // 16,)
    compiled = _fp8_dot_k_chain_kernel[grid](a_p, b_p, c_p, d_full, N_ROWS=pad_n, K=K)
    torch.cuda.synchronize()
    ptx = compiled.asm.get("ptx", "")
    mma_lines = "\n".join(line.strip() for line in ptx.splitlines() if "mma.sync" in line)
    idx = torch.arange(N, device="cuda")
    out = d_full[idx, idx % 16]
    return out, mma_lines


def pack_e2m1_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Pack (..., 2*M) uint8 4-bit E2M1 codes into (..., M) uint8 (even in low nibble)."""
    c = codes.to(torch.uint8) & 0x0F
    return (c[..., 0::2] | (c[..., 1::2] << 4)).contiguous()


def run_mxfp4_batch(
    a_codes: torch.Tensor,
    sa_e8m0: torch.Tensor,
    b_codes: torch.Tensor,
    sb_e8m0: torch.Tensor,
    c: torch.Tensor,
) -> Tuple[torch.Tensor, str]:
    """Run batched K in {64, 128} MXFP4 (e2m1 + e8m0 group-32) dot products via Triton tl.dot_scaled."""
    N, K = a_codes.shape
    K_pack = K // 2
    K_scale = K // 32
    pad_n = ((N + 15) // 16) * 16
    ap = pack_e2m1_nibbles(a_codes)
    bp = pack_e2m1_nibbles(b_codes)
    a_p = torch.zeros((pad_n, K_pack), dtype=torch.uint8, device="cuda")
    b_p = torch.zeros((pad_n, K_pack), dtype=torch.uint8, device="cuda")
    sa_p = torch.full((pad_n, K_scale), 127, dtype=torch.uint8, device="cuda")
    sb_p = torch.full((pad_n, K_scale), 127, dtype=torch.uint8, device="cuda")
    c_p = torch.zeros((pad_n,), dtype=torch.float32, device="cuda")
    a_p[:N] = ap
    b_p[:N] = bp
    sa_p[:N] = sa_e8m0
    sb_p[:N] = sb_e8m0
    c_p[:N] = c
    d_full = torch.empty((pad_n, 16), dtype=torch.float32, device="cuda")
    compiled = _mxfp4_dot_scaled_kernel[(pad_n // 16,)](
        a_p, sa_p, b_p, sb_p, c_p, d_full,
        N_ROWS=pad_n, K_PACK=K_pack, K_SCALE=K_scale,
    )
    torch.cuda.synchronize()
    ptx = compiled.asm.get("ptx", "")
    mma_lines = "\n".join(line.strip() for line in ptx.splitlines() if "mma.sync" in line)
    idx = torch.arange(N, device="cuda")
    return d_full[idx, idx % 16], mma_lines


def to_cublas_swizzle_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    """Convert (M, K_g) float8_e4m3fn scales to cuBLASLt SWIZZLE_32_4_4 blocked layout."""
    M, Kg = scales.shape
    pr = ((M + 127) // 128) * 128
    pc = ((Kg + 3) // 4) * 4
    padded = torch.zeros((pr, pc), dtype=scales.dtype, device=scales.device)
    padded[:M, :Kg] = scales
    # Reshape (pr//128, 4, 32, pc//4, 4) -> permute(0, 3, 2, 1, 4) -> flatten
    t = padded.view(pr // 128, 4, 32, pc // 4, 4)
    return t.permute(0, 3, 2, 1, 4).contiguous().view(-1)


def run_nvfp4_scaled_mm_batch(
    a_codes: torch.Tensor,
    sa_ue4m3: torch.Tensor,
    b_codes: torch.Tensor,
    sb_ue4m3: torch.Tensor,
) -> torch.Tensor:
    """Run batched K=64 NVFP4 (e2m1 + float8_e4m3fn group-16) dot products via PyTorch/cuBLASLt F.scaled_mm.
    Note: F.scaled_mm returns matmul A @ B^T (no arbitrary C accumulator), outputting FP32.
    For N <= 128 rows, pads to (128, 64) and takes the diagonal [i, i]!
    """
    N, K = a_codes.shape
    assert K % 64 == 0
    Kg = K // 16
    M_pad = ((N + 127) // 128) * 128
    ap = torch.zeros((M_pad, K // 2), dtype=torch.uint8, device="cuda")
    bp = torch.zeros((M_pad, K // 2), dtype=torch.uint8, device="cuda")
    ap[:N] = pack_e2m1_nibbles(a_codes)
    bp[:N] = pack_e2m1_nibbles(b_codes)
    sa_pad = torch.zeros((M_pad, Kg), dtype=torch.float8_e4m3fn, device="cuda")
    sb_pad = torch.zeros((M_pad, Kg), dtype=torch.float8_e4m3fn, device="cuda")
    sa_pad[:N] = sa_ue4m3
    sb_pad[:N] = sb_ue4m3

    a_fp4 = ap.view(torch.float4_e2m1fn_x2)
    b_fp4_t = bp.view(torch.float4_e2m1fn_x2).t()
    sa_sw = to_cublas_swizzle_32_4_4(sa_pad)
    sb_sw = to_cublas_swizzle_32_4_4(sb_pad)
    out = F.scaled_mm(
        a_fp4,
        b_fp4_t,
        scale_a=sa_sw,
        scale_recipe_a=F.ScalingType.BlockWise1x16,
        scale_b=sb_sw,
        scale_recipe_b=F.ScalingType.BlockWise1x16,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.float32,
    )
    torch.cuda.synchronize()
    idx = torch.arange(N, device="cuda")
    return out[idx, idx]


def probe_fp8_guard_and_subgroups(dtype_a, dtype_b, name: str) -> Dict[str, Any]:
    """Probe exact internal accumulator precision (effective mantissa + guard bits),
    subgroup boundaries (k=8/16/32), alignment rule, sticky bit, rounding mode, and specials!
    """
    dev = "cuda"
    res: Dict[str, Any] = {"name": name}

    # 1. Exact mantissa/guard bits relative to C = 2^E!
    # Put C = 1.0 (E = 0), and add m lanes of value 2^{-s} for s in 1..28.
    # For each s, check the smallest m in {1, 2, 4, 8, 16, 31} that produces D > 1.0!
    # If hardware keeps B total fractional bits below 2^E (e.g. FP32=23, +G guard bits => B = 23 + G;
    # Hopper FP22 has B = 13!), then:
    #   - If s <= B: 1 lane of 2^{-s} survives alignment; 2^{max(0, s-23)} lanes increment 1.0 (or 1 lane if s <= 23).
    #   - If s > B: EVERY lane of 2^{-s} is truncated to 0 BEFORE summation, so even 16 or 31 lanes give D == 1.0!
    # Wait: test BOTH C = 2^12 (so 2^{12-s} is representable in FP8!) and C = 2^6!
    # In e4m3fn, representable powers of 2 span 2^{-9} .. 2^{8}; products span 2^{-18} .. 2^{16}!
    # So pick C = 2^{12} (E = 12): products 2^{12 - s} for s in 0..30 (down to 2^{-18}) are ALL exact in e4m3fn*e4m3fn!
    E = 12
    C_val = float(2.0 ** E)
    precision_probe = []
    for s in range(10, 31):
        # Factor 2^{E - s} = 2^{p1} * 2^{p2} with p1, p2 in [-9, 8] (valid for both e4m3fn and e5m2)
        exp_prod = E - s
        p1 = max(-9, min(8, exp_prod // 2))
        p2 = exp_prod - p1
        if not (-9 <= p2 <= 8):
            continue
        v1, v2 = 2.0 ** p1, 2.0 ** p2
        # Test 1 lane, 2 lanes, 4 lanes, 8 lanes, 16 lanes, 32 lanes!
        row_counts = [1, 2, 4, 8, 16, 32]
        A = torch.zeros((len(row_counts), 32), dtype=dtype_a, device=dev)
        B = torch.zeros((len(row_counts), 32), dtype=dtype_b, device=dev)
        C = torch.full((len(row_counts),), C_val, dtype=torch.float32, device=dev)
        for idx, cnt in enumerate(row_counts):
            A[idx, :cnt] = v1
            B[idx, :cnt] = v2
        D, mma_ptx = run_fp8_batch(A, B, C)
        res["ptx_mma"] = mma_ptx
        diffs_ulp = [int(f32_bits(float(d)) - f32_bits(C_val)) for d in D.cpu().tolist()]
        precision_probe.append({"shift_s": s, "prod_exp": exp_prod, "counts": row_counts, "delta_fp32_ulps": diffs_ulp})
    res["precision_probe_C_2p12"] = precision_probe

    # 2. Check product-only accumulation (C = 0) with lane 0 = 2^12 and lanes 1..31 = 2^{12-s}!
    # This separates C-accumulator precision from product-tree precision (Hopper had 13-bit product adder + FP32 C add)!
    prod_only_probe = []
    for s in range(10, 30):
        exp_prod = E - s
        p1 = max(-9, min(8, exp_prod // 2))
        p2 = exp_prod - p1
        if not (-9 <= p2 <= 8):
            continue
        v1, v2 = 2.0 ** p1, 2.0 ** p2
        # Lane 0 = 2^6 * 2^6 = 2^12; lanes 1..cnt = 2^{12-s}
        # Test placing the small terms in: (a) lanes 1..cnt (same half), (b) lanes 16..16+cnt-1 (second half),
        # (c) lanes 8..8+cnt-1 (second quarter)!
        cases = [
            ("all_1_31", list(range(1, 32))),
            ("low_1_15", list(range(1, 16))),
            ("hi_16_31", list(range(16, 32))),
            ("q1_1_7", list(range(1, 8))),
            ("q2_8_15", list(range(8, 16))),
            ("q3_16_23", list(range(16, 24))),
            ("q4_24_31", list(range(24, 32))),
        ]
        A = torch.zeros((len(cases), 32), dtype=dtype_a, device=dev)
        B = torch.zeros((len(cases), 32), dtype=dtype_b, device=dev)
        C = torch.zeros((len(cases),), dtype=torch.float32, device=dev)
        for idx, (_, lanes) in enumerate(cases):
            A[idx, 0] = 64.0
            B[idx, 0] = 64.0
            for ln in lanes:
                A[idx, ln] = v1
                B[idx, ln] = v2
        D, _ = run_fp8_batch(A, B, C)
        diffs = {cname: int(f32_bits(float(d)) - f32_bits(C_val)) for (cname, _), d in zip(cases, D.cpu().tolist())}
        prod_only_probe.append({"shift_s": s, "delta_fp32_ulps": diffs})
    res["prod_only_subgroup_probe"] = prod_only_probe

    # 3. Exact cancellation test across subgroups: lane 0 = +2^12, lane k = -2^12, lane m = 1.0!
    # If all 32 lanes share ONE adder: +2^12 - 2^12 + 1.0 = 1.0 (or truncated by E=12 -> still exact since 1.0 = 2^{12-12}!).
    # Test with tiny residual 2^{-10} (s = 22) and 2^{-12} (s = 24) and 2^{-13} (s = 25) and 2^{-14} (s = 26)!
    cancel_probe = []
    for k_neg in [1, 4, 8, 16, 31]:
        for s in [12, 13, 14, 22, 23, 24, 25, 26, 27]:
            exp_prod = E - s
            p1 = max(-9, min(8, exp_prod // 2))
            p2 = exp_prod - p1
            if not (-9 <= p2 <= 8):
                continue
            A = torch.zeros((2, 32), dtype=dtype_a, device=dev)
            B = torch.zeros((2, 32), dtype=dtype_b, device=dev)
            C = torch.zeros((2,), dtype=torch.float32, device=dev)
            # Case 0: small in lane 2 (first half); Case 1: small in lane 17 (second half)
            for row, slane in [(0, 2 if k_neg != 2 else 3), (1, 17 if k_neg != 17 else 18)]:
                A[row, 0] = 64.0; B[row, 0] = 64.0
                A[row, k_neg] = -64.0; B[row, k_neg] = 64.0
                A[row, slane] = 2.0 ** p1; B[row, slane] = 2.0 ** p2
            D, _ = run_fp8_batch(A, B, C)
            dvals = [float(x) for x in D.cpu().tolist()]
            cancel_probe.append({"k_neg": k_neg, "shift_s": s, "expected": 2.0 ** exp_prod, "got_low": dvals[0], "got_hi": dvals[1]})
    res["cancel_probe"] = cancel_probe

    # 4. Rounding mode (RTZ vs RNE) & sticky bit & zero sign & specials!
    # Check C = 2^12 + 0.5 ULP (= 2^{-12}) vs 0.75 ULP (= 2^{-12} + 2^{-13}) vs 1.0 ULP (= 2^{-11})
    # Note: ULP of 2^12 in FP32 is 2^{12 - 23} = 2^{-11}!
    # Half-ULP is 2^{-12}, quarter-ULP is 2^{-13}.
    A = torch.zeros((6, 32), dtype=dtype_a, device=dev)
    B = torch.zeros((6, 32), dtype=dtype_b, device=dev)
    C = torch.full((6,), C_val, dtype=torch.float32, device=dev)
    # Row 0: +0.5 ULP (2^{-12} = 2^{-6} * 2^{-6}) -> RNE to even gives 0 ULP; RTZ gives 0 ULP
    A[0, 0] = 2.0**-6; B[0, 0] = 2.0**-6
    # Row 1: C = 2^12 + 1 ULP (odd mantissa!) + 0.5 ULP -> RNE gives +1 ULP; RTZ gives 0 ULP!
    C[1] = bits_f32(f32_bits(C_val) + 1)
    A[1, 0] = 2.0**-6; B[1, 0] = 2.0**-6
    # Row 2: C = 2^12 + 0.75 ULP (2^{-12} + 2^{-13}) -> RNE gives +1 ULP; RTZ gives 0 ULP!
    A[2, 0] = 2.0**-6; B[2, 0] = 2.0**-6
    A[2, 1] = 2.0**-7; B[2, 1] = 2.0**-6
    # Row 3: C = -0.0, all products 0 -> check sign of zero (+0 vs -0)!
    C[3] = -0.0
    # Row 4: C = NaN (0x7fc00000) -> check output NaN bits!
    C[4] = float("nan")
    # Row 5: C = +inf, A[5,0]*B[5,0] = 0 -> check +inf; vs C = +inf + (-inf) -> check NaN bits!
    C[5] = float("inf")
    D, _ = run_fp8_batch(A, B, C)
    res["rounding_and_specials"] = {
        "even_plus_half_ulp_delta": int(f32_bits(float(D[0])) - f32_bits(C_val)),
        "odd_plus_half_ulp_delta": int(f32_bits(float(D[1])) - (f32_bits(C_val) + 1)),
        "even_plus_0p75_ulp_delta": int(f32_bits(float(D[2])) - f32_bits(C_val)),
        "neg_zero_acc_bits": f32_hex(float(D[3])),
        "nan_acc_bits": f32_hex(float(D[4])),
        "inf_acc_bits": f32_hex(float(D[5])),
    }
    return res


def probe_mxfp4_and_nvfp4() -> Dict[str, Any]:
    """Probe MXFP4 (e2m1 + e8m0 group-32 via Triton tl.dot_scaled) and
    NVFP4 (e2m1 + ue4m3 group-16 via PyTorch/cuBLASLt F.scaled_mm) on sm_120!
    """
    dev = "cuda"
    out: Dict[str, Any] = {}

    # E2M1 4-bit code table:
    # 0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0 (bit 3 = sign!)
    # 1. MXFP4 (e2m1 + e8m0 group-32) guard-bit & subgroup probe!
    # Block 0 (lanes 0..31): scale_a=2^E0, scale_b=2^0, lane 0 = 1.0*1.0 -> product = 2^E0.
    # Block 1 (lanes 32..63): scale_a=2^{E0-s}, scale_b=2^0, k lanes of 1.0*1.0 -> k * 2^{E0-s}!
    # Also test C = 2^20 + Block 0 (scale 2^{20-s})!
    mx_c_probe = []
    E = 20
    C_val = float(2.0 ** E)
    for s in range(10, 31):
        # 1 lane of 1.0*1.0 in block 0, scale_a = 127 + (E - s), scale_b = 127
        sa_val = 127 + (E - s)
        if not (0 <= sa_val <= 254):
            continue
        counts = [1, 2, 4, 8, 16, 32]
        a_c = torch.zeros((len(counts), 64), dtype=torch.uint8, device=dev)
        b_c = torch.zeros((len(counts), 64), dtype=torch.uint8, device=dev)
        sa = torch.full((len(counts), 2), 127, dtype=torch.uint8, device=dev)
        sb = torch.full((len(counts), 2), 127, dtype=torch.uint8, device=dev)
        C = torch.full((len(counts),), C_val, dtype=torch.float32, device=dev)
        for idx, cnt in enumerate(counts):
            a_c[idx, :cnt] = 2  # 1.0
            b_c[idx, :cnt] = 2  # 1.0
            sa[idx, 0] = sa_val
        D, mma_ptx = run_mxfp4_batch(a_c, sa, b_c, sb, C)
        out["mxfp4_ptx_mma"] = mma_ptx
        diffs = [int(f32_bits(float(d)) - f32_bits(C_val)) for d in D.cpu().tolist()]
        mx_c_probe.append({"shift_s": s, "counts": counts, "delta_fp32_ulps": diffs})
    out["mxfp4_C_probe"] = mx_c_probe

    # MXFP4 inter-block (block 0 vs block 1) precision probe with C = 0!
    mx_blk_probe = []
    for s in range(10, 31):
        sa_b1 = 127 + (E - s)
        a_c = torch.zeros((3, 64), dtype=torch.uint8, device=dev)
        b_c = torch.zeros((3, 64), dtype=torch.uint8, device=dev)
        sa = torch.full((3, 2), 127, dtype=torch.uint8, device=dev)
        sb = torch.full((3, 2), 127, dtype=torch.uint8, device=dev)
        C = torch.zeros((3,), dtype=torch.float32, device=dev)
        # Row 0: block 0 lane 0 = 2^20; block 1 has 1 lane of 2^{20-s}
        # Row 1: block 0 lane 0 = 2^20; block 1 has 16 lanes of 2^{20-s}
        # Row 2: block 0 lane 0 = 2^20; block 1 has 32 lanes of 2^{20-s}
        for row, cnt in [(0, 1), (1, 16), (2, 32)]:
            a_c[row, 0] = 2; b_c[row, 0] = 2; sa[row, 0] = 127 + E
            a_c[row, 32:32+cnt] = 2; b_c[row, 32:32+cnt] = 2; sa[row, 1] = sa_b1
        D, _ = run_mxfp4_batch(a_c, sa, b_c, sb, C)
        diffs = [int(f32_bits(float(d)) - f32_bits(C_val)) for d in D.cpu().tolist()]
        mx_blk_probe.append({"shift_s": s, "counts_b1": [1, 16, 32], "delta_fp32_ulps": diffs})
    out["mxfp4_block0_vs_block1_probe"] = mx_blk_probe

    # 2. NVFP4 (e2m1 + float8_e4m3fn group-16) inter-block precision probe via cuBLASLt F.scaled_mm!
    # Block 0 (lanes 0..15): sa=2^8, sb=2^8, lane 0 = 1.0*1.0 -> 2^16!
    # Block 1 (lanes 16..31): sa*sb = 2^{16-s}, cnt lanes of 1.0*1.0 -> cnt * 2^{16-s}!
    # Note: float8_e4m3fn powers of 2 span 2^{-9} .. 2^{8}, so sa*sb spans 2^{-18} .. 2^{16}!
    nv_probe = []
    E_nv = 16
    C_nv = float(2.0 ** E_nv)
    for s in range(10, 31):
        exp_p = E_nv - s
        p1 = max(-9, min(8, exp_p // 2))
        p2 = exp_p - p1
        if not (-9 <= p2 <= 8):
            continue
        a_c = torch.zeros((4, 64), dtype=torch.uint8, device=dev)
        b_c = torch.zeros((4, 64), dtype=torch.uint8, device=dev)
        sa = torch.zeros((4, 4), dtype=torch.float8_e4m3fn, device=dev)
        sb = torch.zeros((4, 4), dtype=torch.float8_e4m3fn, device=dev)
        # Test small terms in block 1 (lanes 16..31) and block 2 (lanes 32..47) with 1 or 16 lanes!
        for row, (blk, cnt) in enumerate([(1, 1), (1, 16), (2, 1), (2, 16)]):
            a_c[row, 0] = 2; b_c[row, 0] = 2
            sa[row, 0] = 256.0; sb[row, 0] = 256.0  # 2^8 * 2^8 = 2^16
            a_c[row, blk*16 : blk*16 + cnt] = 2
            b_c[row, blk*16 : blk*16 + cnt] = 2
            sa[row, blk] = 2.0 ** p1
            sb[row, blk] = 2.0 ** p2
        D = run_nvfp4_scaled_mm_batch(a_c, sa, b_c, sb)
        diffs = [int(f32_bits(float(d)) - f32_bits(C_nv)) for d in D.cpu().tolist()]
        nv_probe.append({"shift_s": s, "cases": ["b1_1", "b1_16", "b2_1", "b2_16"], "delta_fp32_ulps": diffs})
    out["nvfp4_interblock_probe"] = nv_probe

    # 3. NVFP4 scale-product rounding probe:
    # Block 0 has scale_a = 1.875 (e4m3fn exact: 15/8), scale_b = 1.875 -> exact product 225/64 (8-bit mantissa!)
    # Does hardware multiply exact (sa*sb) * (sum_16 e2m1*e2m1), or round sa*sb to lower precision first?
    a_c = torch.zeros((4, 64), dtype=torch.uint8, device=dev)
    b_c = torch.zeros((4, 64), dtype=torch.uint8, device=dev)
    sa = torch.zeros((4, 4), dtype=torch.float8_e4m3fn, device=dev)
    sb = torch.zeros((4, 4), dtype=torch.float8_e4m3fn, device=dev)
    # Row 0: sa=1.875, sb=1.875, 1 lane 1.5*1.5=2.25 -> exact = 225/64 * 9/4 = 2025/256 = 7.91015625
    a_c[0, 0] = 3; b_c[0, 0] = 3; sa[0, 0] = 1.875; sb[0, 0] = 1.875
    # Row 1: sa=1.875, sb=1.75, 16 lanes of 6.0*6.0 = 576 -> exact = 1.875*1.75*576 = 1890.0
    a_c[1, :16] = 7; b_c[1, :16] = 7; sa[1, 0] = 1.875; sb[1, 0] = 1.75
    # Row 2: Block 0 cancellation +2^16, Block 1 -2^16, Block 2 tiny 2^{-10}
    a_c[2, 0] = 2; b_c[2, 0] = 2; sa[2, 0] = 256.0; sb[2, 0] = 256.0
    a_c[2, 16] = 10; b_c[2, 16] = 2; sa[2, 1] = 256.0; sb[2, 1] = 256.0  # code 10 = -1.0
    a_c[2, 32] = 2; b_c[2, 32] = 2; sa[2, 2] = 2.0**-5; sb[2, 2] = 2.0**-5
    # Row 3: Same with Block 2 = 2^{-10} and Block 0/1 in same 32-element half vs split
    a_c[3, 0] = 2; b_c[3, 0] = 2; sa[3, 0] = 256.0; sb[3, 0] = 256.0
    a_c[3, 32] = 10; b_c[3, 32] = 2; sa[3, 2] = 256.0; sb[3, 2] = 256.0
    a_c[3, 16] = 2; b_c[3, 16] = 2; sa[3, 1] = 2.0**-5; sb[3, 1] = 2.0**-5
    D_nv = run_nvfp4_scaled_mm_batch(a_c, sa, b_c, sb).cpu().tolist()
    out["nvfp4_exact_and_cancel"] = {
        "row0_exact_7p91015625": D_nv[0],
        "row1_exact_1890": D_nv[1],
        "row2_cancel_b0_b1_small_b2": D_nv[2],
        "row3_cancel_b0_b2_small_b1": D_nv[3],
    }
    return out


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for live sm_120 probe"
    props = torch.cuda.get_device_properties(0)
    print(f"Probing GPU: {props.name} (sm_{props.major}{props.minor})", flush=True)
    t0 = time.perf_counter()

    results = {
        "gpu": {"name": props.name, "cc": f"sm_{props.major}{props.minor}", "torch": torch.__version__, "triton": triton.__version__},
        "fp8_e4m3_e4m3": probe_fp8_guard_and_subgroups(torch.float8_e4m3fn, torch.float8_e4m3fn, "e4m3_e4m3"),
        "fp8_e5m2_e5m2": probe_fp8_guard_and_subgroups(torch.float8_e5m2, torch.float8_e5m2, "e5m2_e5m2"),
        "fp8_e4m3_e5m2": probe_fp8_guard_and_subgroups(torch.float8_e4m3fn, torch.float8_e5m2, "e4m3_e5m2"),
        "fp4_block_scaled": probe_mxfp4_and_nvfp4(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_dir = Path("research/blackwell_mma_spec/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sm120_fp8_fp4_raw_probes.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved raw sm_120 probes to {out_path} in {results['elapsed_sec']}s", flush=True)

    # Print executive summary
    for k in ["fp8_e4m3_e4m3", "fp8_e5m2_e5m2", "fp8_e4m3_e5m2"]:
        r = results[k]
        print(f"\n=== {k} ===", flush=True)
        print("  PTX:", r.get("ptx_mma", "").splitlines()[:2], flush=True)
        print("  Rounding/Specials:", r["rounding_and_specials"], flush=True)
        for row in r["precision_probe_C_2p12"]:
            if any(u != 0 for u in row["delta_fp32_ulps"]) or row["shift_s"] in (13, 14, 15, 24, 25, 26, 27, 28):
                print(f"  C=2^12 s={row['shift_s']:2d}: ulps={row['delta_fp32_ulps']}", flush=True)

    fp4 = results["fp4_block_scaled"]
    print("\n=== MXFP4 (e2m1+e8m0) ===", flush=True)
    print("  PTX:", fp4.get("mxfp4_ptx_mma", "").splitlines()[:2], flush=True)
    for row in fp4["mxfp4_C_probe"]:
        if row["shift_s"] in (13, 14, 15, 23, 24, 25, 26, 27, 28):
            print(f"  C=2^20 s={row['shift_s']:2d}: ulps={row['delta_fp32_ulps']}", flush=True)
    print("\n=== NVFP4 (e2m1+ue4m3) ===", flush=True)
    for row in fp4["nvfp4_interblock_probe"]:
        if row["shift_s"] in (13, 14, 15, 23, 24, 25, 26, 27, 28):
            print(f"  NVFP4 E=16 s={row['shift_s']:2d}: ulps={row['delta_fp32_ulps']}", flush=True)
    print("  NVFP4 exact/cancel:", fp4["nvfp4_exact_and_cancel"], flush=True)


if __name__ == "__main__":
    main()
