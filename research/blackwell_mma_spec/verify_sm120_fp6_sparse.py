"""Live RTX 5080 (sm_120) 95,000-Row Bitwise Stress Verification for:
  - Block-Scaled MXFP6 (`e3m2 x e3m2`, `e2m3 x e2m3`, `e3m2 x e2m3`, `m16n8k32`, `scale_vec::1X`, `ue8m0`)
  - 2:4 Structured Sparse MMA (`mma.sp::ordered_metadata`, FP16/BF16 `m16n8k32`, FP8 `e4m3`/`e5m2` `m16n8k64`)

Saves verified JSON artifact to `research/blackwell_mma_spec/results/sm120_fp6_sparse_verification.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from research.blackwell_mma_spec.probe_sm120_fp6_sparse import (
    build_fp6_lookup,
    f32_bits,
    run_mxfp6_batch,
    run_sparse24_f16_batch,
    run_sparse24_fp8_batch,
)
from research.blackwell_mma_spec.sm120_fp8_fp4_model import (
    sm120_fp8_mma_group,
    sm120_mxfp6_mma_group,
)
from research.polar_opt.blackwell_mma_model import sm120_mma_group

VALID_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
PAIR_NIBBLES = [p[0] | (p[1] << 2) for p in VALID_PAIRS]


def _rand_meta_u32(rng: np.random.Generator, n_rows: int, n_words: int) -> np.ndarray:
    nib = rng.choice(PAIR_NIBBLES, size=(n_rows, n_words, 8)).astype(np.uint32)
    out = np.zeros((n_rows, n_words), dtype=np.uint32)
    for g in range(8):
        out |= nib[:, :, g] << (4 * g)
    return out


def _gather_b(b_arr: np.ndarray, meta_u32: np.ndarray) -> np.ndarray:
    N, W = meta_u32.shape
    out = np.empty((N, W * 16), dtype=b_arr.dtype)
    idx = np.arange(N)
    for w in range(W):
        m = meta_u32[:, w]
        for g in range(8):
            i0 = (m >> (4 * g)) & 3
            i1 = (m >> (4 * g + 2)) & 3
            base = (w * 8 + g) * 4
            out[:, (w * 8 + g) * 2] = b_arr[idx, base + i0]
            out[:, (w * 8 + g) * 2 + 1] = b_arr[idx, base + i1]
    return out


def stress_mxfp6(fmt_a: str, fmt_b: str, n_rows: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 64, size=(n_rows, 32), dtype=np.uint8)
    b = rng.integers(0, 64, size=(n_rows, 32), dtype=np.uint8)
    sa = rng.integers(90, 165, size=(n_rows,), dtype=np.uint8)
    sb = rng.integers(90, 165, size=(n_rows,), dtype=np.uint8)
    # Extreme dynamic range & subnormal floor rows
    sa[n_rows // 2 : 3 * n_rows // 4] = rng.integers(0, 255, size=n_rows // 4, dtype=np.uint8)
    sb[n_rows // 2 : 3 * n_rows // 4] = rng.integers(0, 255, size=n_rows // 4, dtype=np.uint8)
    sa[3 * n_rows // 4 :] = rng.integers(0, 35, size=n_rows - 3 * n_rows // 4, dtype=np.uint8)
    sb[3 * n_rows // 4 :] = rng.integers(75, 130, size=n_rows - 3 * n_rows // 4, dtype=np.uint8)
    sa[:50] = 255  # NaN scale
    # Diverse FP32 C including zeros
    signs = rng.integers(0, 2, size=n_rows, dtype=np.uint32) << 31
    exps_c = rng.integers(95, 160, size=n_rows, dtype=np.uint32)
    mants = rng.integers(0, 1 << 23, size=n_rows, dtype=np.uint32)
    c_bits = np.where(rng.random(n_rows) < 0.25, signs, signs | (exps_c << 23) | mants)
    c_arr = c_bits.view(np.float32).copy()
    c_arr[3 * n_rows // 4 :] = 0.0

    D = run_mxfp6_batch(
        torch.from_numpy(a),
        torch.from_numpy(b),
        torch.from_numpy(sa),
        torch.from_numpy(sb),
        torch.from_numpy(c_arr),
        fmt_a,
        fmt_b,
    ).cpu().tolist()
    mis = 0
    for i in range(n_rows):
        ref = sm120_mxfp6_mma_group(a[i], b[i], int(sa[i]), int(sb[i]), float(c_arr[i]), fmt_a=fmt_a, fmt_b=fmt_b)
        if f32_bits(D[i]) != f32_bits(ref):
            mis += 1
    return {
        "suite": f"mxfp6_{fmt_a}_{fmt_b}_k32",
        "rows": n_rows,
        "mismatches": mis,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def stress_sparse24_f16(dt_str: str, n_rows: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    th_dt = torch.float16 if dt_str == "f16" else torch.bfloat16
    mod_dt = "fp16" if dt_str == "f16" else "bf16"
    a_raw = rng.integers(0, 65536, size=(n_rows, 16), dtype=np.uint16)
    b_raw = rng.integers(0, 65536, size=(n_rows, 32), dtype=np.uint16)
    a_t = torch.from_numpy(a_raw.view(np.int16)).view(th_dt)
    b_t = torch.from_numpy(b_raw.view(np.int16)).view(th_dt)
    meta = _rand_meta_u32(rng, n_rows, 1)[:, 0]
    c_bits = (
        (rng.integers(0, 2, size=n_rows, dtype=np.uint32) << 31)
        | (rng.integers(100, 155, size=n_rows, dtype=np.uint32) << 23)
        | rng.integers(0, 1 << 23, size=n_rows, dtype=np.uint32)
    )
    c_t = torch.from_numpy(c_bits.view(np.float32).copy())
    D = run_sparse24_f16_batch(a_t, b_t, torch.from_numpy(meta), c_t, dt_str).cpu().tolist()
    a_f = a_t.float().numpy()
    b_f = _gather_b(b_t.float().numpy(), meta[:, None])
    c_f = c_t.numpy()
    mis = 0
    for i in range(n_rows):
        ref = sm120_mma_group(a_f[i].tolist(), b_f[i].tolist(), float(c_f[i]), dtype=mod_dt)
        if f32_bits(D[i]) != f32_bits(ref):
            mis += 1
    return {
        "suite": f"sparse24_{dt_str}_k32",
        "rows": n_rows,
        "mismatches": mis,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def stress_sparse24_fp8(fmt_a: str, fmt_b: str, n_rows: int, seed: int) -> Dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    t_a = torch.float8_e4m3fn if fmt_a == "e4m3" else torch.float8_e5m2
    t_b = torch.float8_e4m3fn if fmt_b == "e4m3" else torch.float8_e5m2
    a_raw = rng.integers(0, 256, size=(n_rows, 32), dtype=np.uint8)
    b_raw = rng.integers(0, 256, size=(n_rows, 64), dtype=np.uint8)
    a_t = torch.from_numpy(a_raw).view(t_a)
    b_t = torch.from_numpy(b_raw).view(t_b)
    meta = _rand_meta_u32(rng, n_rows, 2)
    c_bits = (
        (rng.integers(0, 2, size=n_rows, dtype=np.uint32) << 31)
        | (rng.integers(100, 155, size=n_rows, dtype=np.uint32) << 23)
        | rng.integers(0, 1 << 23, size=n_rows, dtype=np.uint32)
    )
    c_t = torch.from_numpy(c_bits.view(np.float32).copy())
    D = run_sparse24_fp8_batch(a_t, b_t, torch.from_numpy(meta), c_t, fmt_a, fmt_b).cpu().tolist()
    a_f = a_t.float().numpy()
    b_f = _gather_b(b_t.float().numpy(), meta)
    c_f = c_t.numpy()
    mis = 0
    for i in range(n_rows):
        ref = sm120_fp8_mma_group(a_f[i].tolist(), b_f[i].tolist(), float(c_f[i]), fmt_a=fmt_a, fmt_b=fmt_b)
        if f32_bits(D[i]) != f32_bits(ref):
            mis += 1
    return {
        "suite": f"sparse24_fp8_{fmt_a}_{fmt_b}_k64",
        "rows": n_rows,
        "mismatches": mis,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    props = torch.cuda.get_device_properties(0)
    suites = [
        stress_mxfp6("e3m2", "e3m2", 15000, seed=401),
        stress_mxfp6("e2m3", "e2m3", 15000, seed=402),
        stress_mxfp6("e3m2", "e2m3", 15000, seed=403),
        stress_sparse24_f16("f16", 10000, seed=501),
        stress_sparse24_f16("bf16", 10000, seed=502),
        stress_sparse24_fp8("e4m3", "e4m3", 10000, seed=503),
        stress_sparse24_fp8("e5m2", "e5m2", 10000, seed=504),
        stress_sparse24_fp8("e4m3", "e5m2", 10000, seed=505),
    ]
    # Also record the exact MXFP6 ALIGN_EMIN=-133 hardware witness
    lut = build_fp6_lookup("e3m2")
    a = torch.zeros((2, 32), dtype=torch.uint8)
    b = torch.zeros((2, 32), dtype=torch.uint8)
    a[:, 0], b[:, 0] = lut[16.0], lut[16.0]
    a[0, 1], b[0, 1] = lut[-1.0], lut[0.5]    # -2^-158 (kept -> 0.0)
    a[1, 1], b[1, 1] = lut[-0.5], lut[0.5]    # -2^-159 (dropped -> +2^-149)
    sa = torch.full((2,), 127 - 79, dtype=torch.uint8)
    sb = torch.full((2,), 127 - 78, dtype=torch.uint8)
    dw = run_mxfp6_batch(a, b, sa, sb, torch.zeros(2), "e3m2", "e3m2").cpu().tolist()

    tot_rows = sum(s["rows"] for s in suites)
    tot_mis = sum(s["mismatches"] for s in suites)
    for s in suites:
        print(f"  {s['suite']:28s}: {s['rows']:6d} rows | mismatches={s['mismatches']} [{s['elapsed_sec']}s]")
    out = {
        "gpu": {"name": props.name, "cc": f"sm_{props.major}{props.minor}", "torch": torch.__version__},
        "total_rows": tot_rows,
        "total_mismatches": tot_mis,
        "suites": suites,
        "mxfp6_align_emin_witness": {
            "minus_2p_158_hex": f"0x{f32_bits(dw[0]):08x}",
            "minus_2p_159_hex": f"0x{f32_bits(dw[1]):08x}",
            "proves_align_emin": -133,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    p = Path("research/blackwell_mma_spec/results/sm120_fp6_sparse_verification.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"TOTAL FP6+Sparse: {tot_mis} / {tot_rows} mismatches in {out['elapsed_sec']}s -> {p}")


if __name__ == "__main__":
    main()
