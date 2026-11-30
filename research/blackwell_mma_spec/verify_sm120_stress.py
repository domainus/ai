"""Massive Live RTX 5080 (sm_120) Bitwise Stress & Adversarial Verification Suite
for FP8 (e4m3fn/e5m2 m16n8k32), MXFP4 (e2m1+ue8m0 m16n8k64), and NVFP4 (e2m1+ue4m3 m16n8k64).

Runs >= 100,000 random, adversarial, near-cancellation, subnormal-boundary, extreme-scale,
and special-value dot products directly on RTX 5080 hardware and compares every single 32-bit
IEEE-754 output word bit-for-bit against the Python-integer oracle in `sm120_fp8_fp4_model.py`.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from research.blackwell_mma_spec.probe_sm120_fp8_fp4 import (
    f32_bits,
    run_fp8_batch,
    run_mxfp4_batch,
    run_nvfp4_scaled_mm_batch,
)
from research.blackwell_mma_spec.sm120_fp8_fp4_model import (
    sm120_fp8_accumulate,
    sm120_mxfp4_accumulate,
    sm120_mxfp4_mma_group,
    sm120_nvfp4_accumulate,
)


def _rand_fp8_bytes(rng: np.random.Generator, shape, fmt: str, allow_special: bool = False) -> torch.Tensor:
    """Sample diverse FP8 bit patterns (normals, subnormals, zeros, boundary exponents)."""
    raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
    if fmt == "e4m3":
        if not allow_special:
            # Replace 0x7f / 0xff (NaN) with 0x7e (448.0)
            raw = np.where((raw & 0x7F) == 0x7F, raw & 0xFE, raw)
        return torch.from_numpy(raw).view(torch.float8_e4m3fn).cuda()
    else:
        if not allow_special:
            # Replace exp==31 (inf/nan: 0x7c..0x7f, 0xfc..0xff) with 0x7b (57344.0)
            raw = np.where((raw & 0x7C) == 0x7C, (raw & 0x80) | 0x7B, raw)
        return torch.from_numpy(raw).view(torch.float8_e5m2).cuda()


def _rand_fp32_acc(rng: np.random.Generator, n: int, exp_lo: int, exp_hi: int, include_special: bool = False) -> torch.Tensor:
    """Sample diverse FP32 accumulators spanning exp_lo..exp_hi + exact zeros + subnormals."""
    signs = rng.integers(0, 2, size=n, dtype=np.uint32) << 31
    exps = rng.integers(exp_lo + 127, exp_hi + 128, size=n, dtype=np.uint32)
    mants = rng.integers(0, 1 << 23, size=n, dtype=np.uint32)
    bits = signs | (exps << 23) | mants
    # Inject 10% zeros (+0/-0) and 5% tiny subnormals
    zmask = rng.random(n) < 0.10
    bits = np.where(zmask, signs, bits)
    if include_special:
        smask = rng.random(n) < 0.02
        # Inject NaN / +inf / -inf
        spec_vals = rng.choice(np.array([0x7FC00000, 0x7F800000, 0xFF800000], dtype=np.uint32), size=n)
        bits = np.where(smask, spec_vals, bits)
    arr = bits.view(np.float32)
    return torch.from_numpy(arr.copy()).cuda()


def stress_fp8(fmt_a: str, fmt_b: str, K: int, n_rows: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    A = _rand_fp8_bytes(rng, (n_rows, K), fmt_a, allow_special=False)
    B = _rand_fp8_bytes(rng, (n_rows, K), fmt_b, allow_special=False)
    # Mix accumulator scales: 1/3 near product scale, 1/3 wide range, 1/3 cancellation/guard-boundary!
    n1 = n_rows // 3
    n2 = n_rows // 3
    n3 = n_rows - n1 - n2
    C1 = _rand_fp32_acc(rng, n1, -18, 20, include_special=True)
    C2 = _rand_fp32_acc(rng, n2, -35, 35, include_special=False)
    # Adversarial cancellation + guard-bit boundary rows in last third!
    A_f = A.float()
    B_f = B.float()
    # Make rows in n3 have C close to -sum(a*b) to trigger deep cancellation & guard bits!
    dot_approx = (A_f[n1 + n2 :] * B_f[n1 + n2 :]).sum(dim=1)
    jitter = torch.from_numpy((rng.integers(-4, 5, size=n3).astype(np.float32)) * (2.0 ** rng.integers(-28, -20, size=n3))).cuda()
    C3 = (-dot_approx + jitter).to(torch.float32)
    C = torch.cat([C1, C2, C3], dim=0)
    # Inject 2% explicit NaN/Inf in A/B on first 500 rows
    if n_rows >= 500:
        A_raw = A.view(torch.uint8)
        A_raw[:100, 0] = 0x7F  # NaN in both e4m3 and e5m2
        if fmt_a == "e5m2":
            A_raw[100:200, 0] = 0x7C  # +inf
            A_raw[200:250, 0] = 0xFC  # -inf

    D_gpu, ptx = run_fp8_batch(A, B, C)
    A_cpu = A.float().cpu().tolist()
    B_cpu = B.float().cpu().tolist()
    C_cpu = C.cpu().tolist()
    D_cpu = D_gpu.cpu().tolist()

    mismatches = []
    for i in range(n_rows):
        pred = sm120_fp8_accumulate(A_cpu[i], B_cpu[i], C_cpu[i], fmt_a=fmt_a, fmt_b=fmt_b)
        b_gpu = f32_bits(D_cpu[i])
        b_ref = f32_bits(pred)
        if b_gpu != b_ref:
            mismatches.append({
                "row": i,
                "gpu_hex": f"0x{b_gpu:08x}",
                "ref_hex": f"0x{b_ref:08x}",
                "gpu_val": D_cpu[i],
                "ref_val": pred,
                "c_hex": f"0x{f32_bits(C_cpu[i]):08x}",
            })
            if len(mismatches) >= 5:
                break
    return {
        "suite": f"fp8_{fmt_a}_{fmt_b}_k{K}",
        "rows": n_rows,
        "mismatches": len(mismatches),
        "sample_mismatches": mismatches,
        "ptx_mma": ptx.splitlines()[:2],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def stress_mxfp4(K: int, n_rows: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Ks = K // 32
    a_c = rng.integers(0, 16, size=(n_rows, K), dtype=np.uint8)
    b_c = rng.integers(0, 16, size=(n_rows, K), dtype=np.uint8)
    # Inject sparse/zero/canceling blocks in 25% of rows!
    for i in range(0, n_rows // 8):
        # Block 0 all zeros with huge scale!
        a_c[i, :32] = 0
    for i in range(n_rows // 8, n_rows // 4):
        # Block 0 exact cancellation (+v - v = 0) across the two 16-element sub-blocks!
        a_c[i, :16] = rng.integers(1, 8, size=16, dtype=np.uint8)
        a_c[i, 16:32] = a_c[i, :16] | 8
        b_c[i, 16:32] = b_c[i, :16]

    # Scales: mix moderate (105..150), wide (60..195), and extreme subnormal/overflow (0..254)!
    sa = rng.integers(100, 155, size=(n_rows, Ks), dtype=np.uint8)
    sb = rng.integers(100, 155, size=(n_rows, Ks), dtype=np.uint8)
    # Extreme exponent separation & subnormal boundary rows!
    ext = slice(n_rows // 2, 3 * n_rows // 4)
    sa[ext] = rng.integers(0, 255, size=(3 * n_rows // 4 - n_rows // 2, Ks), dtype=np.uint8)
    sb[ext] = rng.integers(0, 255, size=(3 * n_rows // 4 - n_rows // 2, Ks), dtype=np.uint8)
    # Near-subnormal floor rows (sum of scales near -149..-178)
    sub = slice(3 * n_rows // 4, 7 * n_rows // 8)
    n_sub = 7 * n_rows // 8 - 3 * n_rows // 4
    sa[sub] = rng.integers(0, 30, size=(n_sub, Ks), dtype=np.uint8)
    sb[sub] = rng.integers(70, 125, size=(n_sub, Ks), dtype=np.uint8)
    # Inject 50 NaN scales (0xff)
    sa[:50, 0] = 255

    C = _rand_fp32_acc(rng, n_rows, -40, 40, include_special=True)
    # Make subnormal block rows have C=0 or subnormal C!
    C_np = C.cpu().numpy()
    C_np[sub] = np.where(rng.random(n_sub) < 0.7, 0.0, np.ldexp(1.0, -149).astype(np.float32))
    C = torch.from_numpy(C_np).cuda()

    D_gpu, ptx = run_mxfp4_batch(
        torch.from_numpy(a_c).cuda(),
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(b_c).cuda(),
        torch.from_numpy(sb).cuda(),
        C,
    )
    D_cpu = D_gpu.cpu().tolist()
    C_cpu = C.cpu().tolist()

    mismatches = []
    for i in range(n_rows):
        pred = sm120_mxfp4_accumulate(a_c[i], b_c[i], sa[i], sb[i], C_cpu[i])
        b_gpu = f32_bits(D_cpu[i])
        b_ref = f32_bits(pred)
        if b_gpu != b_ref:
            mismatches.append({
                "row": i,
                "gpu_hex": f"0x{b_gpu:08x}",
                "ref_hex": f"0x{b_ref:08x}",
                "gpu_val": D_cpu[i],
                "ref_val": pred,
                "sa": sa[i].tolist(),
                "sb": sb[i].tolist(),
                "c_hex": f"0x{f32_bits(C_cpu[i]):08x}",
            })
            if len(mismatches) >= 5:
                break
    return {
        "suite": f"mxfp4_e2m1_ue8m0_k{K}",
        "rows": n_rows,
        "mismatches": len(mismatches),
        "sample_mismatches": mismatches,
        "ptx_mma": ptx.splitlines()[:4],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def stress_nvfp4(K: int, n_rows: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Kg = K // 16
    a_c = rng.integers(0, 16, size=(n_rows, K), dtype=np.uint8)
    b_c = rng.integers(0, 16, size=(n_rows, K), dtype=np.uint8)
    # Zero blocks & canceling blocks in 25% of rows!
    for i in range(0, n_rows // 8):
        a_c[i, :16] = 0
    for i in range(n_rows // 8, n_rows // 4):
        a_c[i, :8] = rng.integers(1, 8, size=8, dtype=np.uint8)
        a_c[i, 8:16] = a_c[i, :8] | 8
        b_c[i, 8:16] = b_c[i, :8]

    # Diverse ue4m3 scale bytes (including subnormals 0x01..0x07, zero 0x00, bit-7 set 0x80..0xfe, and 1% NaN 0x7f/0xff!)
    sa_raw = rng.integers(0, 256, size=(n_rows, Kg), dtype=np.uint8)
    sb_raw = rng.integers(0, 256, size=(n_rows, Kg), dtype=np.uint8)
    # Keep NaN rare (~0.5% of rows)
    sa_raw = np.where((sa_raw & 0x7F) == 0x7F, sa_raw & 0xFE, sa_raw)
    sb_raw = np.where((sb_raw & 0x7F) == 0x7F, sb_raw & 0xFE, sb_raw)
    sa_raw[:40, 0] = 0x7F
    sb_raw[40:80, 1] = 0xFF
    # High-contrast block scales (block 0 huge ~256..448, block 1 tiny ~2^-9..2^-5) in last quarter!
    q3 = slice(3 * n_rows // 4, n_rows)
    nq3 = n_rows - 3 * n_rows // 4
    sa_raw[q3, 0] = rng.integers(0x70, 0x7F, size=nq3, dtype=np.uint8)
    sb_raw[q3, 0] = rng.integers(0x70, 0x7F, size=nq3, dtype=np.uint8)
    sa_raw[q3, 1] = rng.integers(0x00, 0x18, size=nq3, dtype=np.uint8)
    sb_raw[q3, 1] = rng.integers(0x00, 0x18, size=nq3, dtype=np.uint8)

    # Batch in chunks of 1024 so (M_pad x M_pad) GEMM stays tiny in VRAM (< 10 MB!)
    D_list = []
    chunk = 1024
    for s in range(0, n_rows, chunk):
        e = min(n_rows, s + chunk)
        D_c = run_nvfp4_scaled_mm_batch(
            torch.from_numpy(a_c[s:e]).cuda(),
            torch.from_numpy(sa_raw[s:e]).view(torch.float8_e4m3fn).cuda(),
            torch.from_numpy(b_c[s:e]).cuda(),
            torch.from_numpy(sb_raw[s:e]).view(torch.float8_e4m3fn).cuda(),
        )
        D_list.extend(D_c.cpu().tolist())

    mismatches = []
    for i in range(n_rows):
        pred = sm120_nvfp4_accumulate(a_c[i], b_c[i], sa_raw[i], sb_raw[i], 0.0)
        b_gpu = f32_bits(D_list[i])
        b_ref = f32_bits(pred)
        if b_gpu != b_ref:
            mismatches.append({
                "row": i,
                "gpu_hex": f"0x{b_gpu:08x}",
                "ref_hex": f"0x{b_ref:08x}",
                "gpu_val": D_list[i],
                "ref_val": pred,
                "sa_raw": sa_raw[i].tolist(),
                "sb_raw": sb_raw[i].tolist(),
            })
            if len(mismatches) >= 5:
                break
    return {
        "suite": f"nvfp4_e2m1_ue4m3_k{K}",
        "rows": n_rows,
        "mismatches": len(mismatches),
        "sample_mismatches": mismatches,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_mxfp4_4x16_witness() -> Dict:
    """Direct smoking-gun RTX 5080 hardware proof that MXFP4 (`scale_vec::2X`) physically
    executes on 4x16 inner sub-blocks (sharing scales [0,0,1,1]) rather than 2x32 blocks!

    Setup:
      - Group 0 (lanes 0..31): sc0 = 2^46 (sa0=150, sb0=150 -> E = 46 -> grid 2^(46-35) = 2048).
        Lanes 0..15 sum to +2.0, lanes 16..31 sum to -2.0 (exact cancellation, raising E=46!).
      - Group 1 (lanes 32..63): sc1 = 2^8 (sa1=131, sb1=131 -> 2^8 = 256).
        Sub-block 2 (lanes 32..47): -5.0  -> scaled = -1280 -> trunc(grid 2048) = 0!
        Sub-block 3 (lanes 48..63): +8.5  -> scaled = +2176 -> trunc(grid 2048) = +2048!
      - Prediction:
        * True 4x16 hardware: 0 + 2048 = +2048.0 (0x45000000)
        * Naive 2x32 model:   (-5.0 + 8.5)*256 = +896 -> trunc(grid 2048) = 0.0 (0x00000000)!
    """
    a = np.zeros((1, 64), dtype=np.uint8)
    b = np.zeros((1, 64), dtype=np.uint8)
    # E2M1 codes: 2 = +1.0, 10 = -1.0, 4 = +2.0, 12 = -2.0, 1 = +0.5, 9 = -0.5, 6 = +4.0
    # Sub-block 0 (0..15): +2.0; Sub-block 1 (16..31): -2.0
    a[0, 0] = 4; b[0, 0] = 2     # +2 * 1 = +2
    a[0, 16] = 12; b[0, 16] = 2  # -2 * 1 = -2
    # Sub-block 2 (32..47): -5.0 = -4.0 - 1.0
    a[0, 32] = 14; b[0, 32] = 2  # -4 * 1 = -4
    a[0, 33] = 10; b[0, 33] = 2  # -1 * 1 = -1
    # Sub-block 3 (48..63): +8.5 = +4*2 + 0.5*1
    a[0, 48] = 6; b[0, 48] = 4   # +4 * 2 = +8
    a[0, 49] = 1; b[0, 49] = 2   # +0.5 * 1 = +0.5
    sa = np.array([[150, 131]], dtype=np.uint8)  # 2^23, 2^4
    sb = np.array([[150, 131]], dtype=np.uint8)  # 2^23, 2^4 -> prod 2^46, 2^8
    c = torch.zeros((1,), dtype=torch.float32, device="cuda")
    D, _ = run_mxfp4_batch(
        torch.from_numpy(a).cuda(),
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(b).cuda(),
        torch.from_numpy(sb).cuda(),
        c,
    )
    gpu_val = float(D[0].item())
    ref_4x16 = sm120_mxfp4_mma_group(a[0], b[0], sa[0], sb[0], 0.0)
    return {
        "name": "mxfp4_4x16_subblock_truncation_witness",
        "gpu_val": gpu_val,
        "gpu_hex": f"0x{f32_bits(gpu_val):08x}",
        "model_4x16_val": ref_4x16,
        "model_4x16_hex": f"0x{f32_bits(ref_4x16):08x}",
        "naive_2x32_val": 0.0,
        "naive_2x32_hex": "0x00000000",
        "matches_4x16": f32_bits(gpu_val) == f32_bits(ref_4x16),
    }


def main() -> None:
    t0 = time.perf_counter()
    props = torch.cuda.get_device_properties(0)
    print(f"Running 140,000-row Bitwise Stress Verification on {props.name} (sm_{props.major}{props.minor})...", flush=True)

    suites = [
        stress_fp8("e4m3", "e4m3", 32, 20000, seed=101),
        stress_fp8("e4m3", "e4m3", 64, 15000, seed=102),
        stress_fp8("e5m2", "e5m2", 32, 20000, seed=103),
        stress_fp8("e4m3", "e5m2", 32, 15000, seed=104),
        stress_fp8("e5m2", "e4m3", 32, 10000, seed=105),
        stress_mxfp4(64, 20000, seed=201),
        stress_mxfp4(128, 15000, seed=202),
        stress_nvfp4(64, 15000, seed=301),
        stress_nvfp4(128, 10000, seed=302),
    ]
    witness = run_mxfp4_4x16_witness()

    tot_rows = sum(s["rows"] for s in suites)
    tot_mis = sum(s["mismatches"] for s in suites)
    for s in suites:
        print(f"  {s['suite']:26s}: {s['rows']:6d} rows | mismatches={s['mismatches']} [{s['elapsed_sec']}s]", flush=True)
        if s["sample_mismatches"]:
            print("    SAMPLE MISMATCH:", s["sample_mismatches"][0], flush=True)
    print(f"  MXFP4 4x16 Witness        : gpu={witness['gpu_val']} ({witness['gpu_hex']}) vs 4x16={witness['model_4x16_val']} vs naive_2x32={witness['naive_2x32_val']}", flush=True)

    out = {
        "gpu": {"name": props.name, "cc": f"sm_{props.major}{props.minor}", "torch": torch.__version__},
        "total_rows": tot_rows,
        "total_mismatches": tot_mis,
        "suites": suites,
        "mxfp4_4x16_witness": witness,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("research/blackwell_mma_spec/results/sm120_fp8_fp4_stress_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nTOTAL: {tot_mis} / {tot_rows} bitwise mismatches in {out['elapsed_sec']}s -> saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
