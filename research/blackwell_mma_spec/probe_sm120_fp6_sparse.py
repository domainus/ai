"""Live Blackwell (sm_120 / RTX 5080) Raw-PTX Microarchitectural Probe & Verification
for:
  1. Block-Scaled MXFP6 (`mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{e3m2,e2m3}.{e3m2,e2m3}.f32.ue8m0`)
  2. 2:4 Structured Sparse MMA (`mma.sp::ordered_metadata.sync.aligned.m16n8k32...f16/bf16` and `m16n8k64...e4m3/e5m2`)

Assembles raw `sm_120a` PTX directly with Triton's bundled `ptxas-blackwell` and launches
via `libcuda.so.1` on the active PyTorch CUDA context (zero external `nvcc` required).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import triton

# Locate ptxas-blackwell shipped with Triton 3.8
_TRITON_DIR = Path(triton.__file__).resolve().parent
PTXAS_BLACKWELL = str(_TRITON_DIR / "backends" / "nvidia" / "bin" / "ptxas-blackwell")

# Minimal libcuda driver wrapper on top of active PyTorch CUDA context
_libcuda = ctypes.CDLL("libcuda.so.1")
_libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
_libcuda.cuModuleLoadData.restype = ctypes.c_int
_libcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
_libcuda.cuModuleGetFunction.restype = ctypes.c_int
_libcuda.cuLaunchKernel.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
]
_libcuda.cuLaunchKernel.restype = ctypes.c_int


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


_MODULE_CACHE: Dict[str, Tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def compile_and_load_ptx(ptx_src: str, entry: str) -> ctypes.c_void_p:
    key = f"{entry}:{hash(ptx_src)}"
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key][1]
    # Ensure PyTorch CUDA context is initialized
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")

    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx_src)
        ptx_path = f.name
    cubin_path = ptx_path + ".cubin"
    try:
        res = subprocess.run(
            [PTXAS_BLACKWELL, "-arch=sm_120a", ptx_path, "-o", cubin_path],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ptxas-blackwell failed:\n{res.stderr}\nPTX:\n{ptx_src}")
        cubin = Path(cubin_path).read_bytes()
    finally:
        for p in (ptx_path, cubin_path):
            if os.path.exists(p):
                os.unlink(p)

    mod = ctypes.c_void_p()
    buf = ctypes.create_string_buffer(cubin)
    err = _libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError(f"cuModuleLoadData failed with error {err}")
    func = ctypes.c_void_p()
    err = _libcuda.cuModuleGetFunction(ctypes.byref(func), mod, entry.encode("utf-8"))
    if err != 0:
        raise RuntimeError(f"cuModuleGetFunction({entry}) failed with error {err}")
    _MODULE_CACHE[key] = (mod, func)
    return func


def launch_1d(func: ctypes.c_void_p, grid_x: int, block_x: int, ptrs: List[int]) -> None:
    c_vals = [ctypes.c_uint64(p) for p in ptrs]
    arg_ptrs = (ctypes.c_void_p * len(c_vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_vals])
    stream = torch.cuda.current_stream().cuda_stream
    err = _libcuda.cuLaunchKernel(
        func,
        grid_x, 1, 1,
        block_x, 1, 1,
        0, ctypes.c_void_p(stream),
        arg_ptrs, None,
    )
    if err != 0:
        raise RuntimeError(f"cuLaunchKernel failed with error {err}")
    torch.cuda.synchronize()


# ======================================================================================
# 1. Exact FP6 Codecs (OCP E3M2 and E2M3)
# ======================================================================================
def decode_fp6_e3m2(code: int) -> float:
    """Decode 6-bit OCP E3M2 (1 sign, 3 exp bias=3, 2 mantissa; no Inf/NaN).
    Range: +-0, subnormals +-0.0625..+-0.1875, normals +-0.25..+-28.0.
    """
    c = code & 0x3F
    s = -1.0 if (c & 0x20) else 1.0
    exp = (c >> 2) & 0x7
    mant = c & 0x3
    if exp == 0:
        return 0.0 if mant == 0 else s * (mant * 2.0**-4)
    return s * ((4 + mant) * 2.0 ** (exp - 3 - 2))


def decode_fp6_e2m3(code: int) -> float:
    """Decode 6-bit OCP E2M3 (1 sign, 2 exp bias=1, 3 mantissa; no Inf/NaN).
    Range: +-0, subnormals +-0.125..+-0.875, normals +-1.0..+-7.5.
    """
    c = code & 0x3F
    s = -1.0 if (c & 0x20) else 1.0
    exp = (c >> 3) & 0x3
    mant = c & 0x7
    if exp == 0:
        return 0.0 if mant == 0 else s * (mant * 2.0**-3)
    return s * ((8 + mant) * 2.0 ** (exp - 1 - 3))


def build_fp6_lookup(fmt: str) -> Dict[float, int]:
    dec = decode_fp6_e3m2 if fmt == "e3m2" else decode_fp6_e2m3
    out = {}
    for c in range(64):
        v = dec(c)
        if v not in out or (v == 0.0 and c == 0):
            out[v] = c
    return out


# ======================================================================================
# 2. Raw PTX Kernels for MXFP6 (m16n8k32, scale_vec::1X, ue8m0)
# ======================================================================================
# PTX 8.7 m16n8k32 fragment layout (row.col):
# For row 0, col 0 (thread 0 holds d0 = D[0,0], c0 = C[0,0]):
#   Threads t in {0, 1, 2, 3} hold A[0, k]:
#     a0: k = 4*t + 0..3 (low 16 of K: 0..15)
#     a2: k = 4*t + 16..19 (high 16 of K: 16..31)
#   Threads t in {0, 1, 2, 3} hold B[k, 0]:
#     b0: k = 4*t + 0..3 (0..15)
#     b1: k = 4*t + 16..19 (16..31)
#   Scale registers for scale_vec::1X, {0, 0}:
#     Every thread t with (t % 4 == 0) supplies scale byte 0 (for row t//4, col t//4);
#     putting sa_byte in all 4 bytes of %sa and sb_byte in all 4 bytes of %sb guarantees
#     the exact chosen scale for row 0 / col 0 regardless of byte selector!
def _mxfp6_ptx(fmt_a: str, fmt_b: str) -> str:
    return f"""
.version 8.7
.target sm_120a
.address_size 64

.visible .entry mxfp6_{fmt_a}_{fmt_b}_batch(
    .param .u64 a_ptr,   // (N, 32) uint8 (low 6 bits = {fmt_a})
    .param .u64 b_ptr,   // (N, 32) uint8 (low 6 bits = {fmt_b})
    .param .u64 sa_ptr,  // (N,) uint8 (ue8m0)
    .param .u64 sb_ptr,  // (N,) uint8 (ue8m0)
    .param .u64 c_ptr,   // (N,) f32
    .param .u64 d_ptr    // (N,) f32
) {{
    .reg .u32 %r_tid, %row, %lane4;
    .reg .u64 %pa, %pb, %psa, %psb, %pc, %pd, %off32, %off4, %off1;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %c0, %c1, %c2, %c3, %d0, %d1, %d2, %d3;
    .reg .b32 %sa, %sb, %sa_b, %sb_b;
    .reg .pred %p_lane0, %p_t0;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %row, %ctaid.x;
    and.b32 %lane4, %r_tid, 3;

    ld.param.u64 %pa, [a_ptr];
    ld.param.u64 %pb, [b_ptr];
    ld.param.u64 %psa, [sa_ptr];
    ld.param.u64 %psb, [sb_ptr];
    ld.param.u64 %pc, [c_ptr];
    ld.param.u64 %pd, [d_ptr];

    mul.wide.u32 %off32, %row, 32;
    mul.wide.u32 %off4, %lane4, 4;
    add.u64 %pa, %pa, %off32;
    add.u64 %pa, %pa, %off4;
    add.u64 %pb, %pb, %off32;
    add.u64 %pb, %pb, %off4;

    // Load 4 bytes for k = 4*lane4 .. 4*lane4+3 and k = 16 + 4*lane4 .. 16 + 4*lane4+3
    ld.global.b32 %a0, [%pa];
    ld.global.b32 %a2, [%pa + 16];
    mov.b32 %a1, 0;
    mov.b32 %a3, 0;

    ld.global.b32 %b0, [%pb];
    ld.global.b32 %b1, [%pb + 16];

    // Broadcast ue8m0 scale byte into all 4 byte lanes of %sa, %sb
    cvt.u64.u32 %off1, %row;
    add.u64 %psa, %psa, %off1;
    add.u64 %psb, %psb, %off1;
    ld.global.u8 %sa_b, [%psa];
    ld.global.u8 %sb_b, [%psb];
    mul.lo.u32 %sa, %sa_b, 0x01010101;
    mul.lo.u32 %sb, %sb_b, 0x01010101;

    // Load C[row] into %c0 for thread 0 (row 0, col 0)
    mul.wide.u32 %off4, %row, 4;
    add.u64 %pc, %pc, %off4;
    ld.global.b32 %c0, [%pc];
    mov.b32 %c1, 0;
    mov.b32 %c2, 0;
    mov.b32 %c3, 0;

    mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{fmt_a}.{fmt_b}.f32.ue8m0
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}}, %sa, {{0, 0}}, %sb, {{0, 0}};

    setp.eq.u32 %p_t0, %r_tid, 0;
    @%p_t0 add.u64 %pd, %pd, %off4;
    @%p_t0 st.global.b32 [%pd], %d0;
    ret;
}}
"""


def run_mxfp6_batch(
    a_codes: torch.Tensor,
    b_codes: torch.Tensor,
    sa_e8m0: torch.Tensor,
    sb_e8m0: torch.Tensor,
    c: torch.Tensor,
    fmt_a: str = "e3m2",
    fmt_b: str = "e3m2",
) -> torch.Tensor:
    N = a_codes.shape[0]
    assert a_codes.shape == (N, 32) and b_codes.shape == (N, 32)
    a_c = (a_codes.to(torch.uint8) & 0x3F).contiguous().cuda()
    b_c = (b_codes.to(torch.uint8) & 0x3F).contiguous().cuda()
    sa_c = sa_e8m0.to(torch.uint8).contiguous().cuda()
    sb_c = sb_e8m0.to(torch.uint8).contiguous().cuda()
    c_c = c.to(torch.float32).contiguous().cuda()
    d_out = torch.empty((N,), dtype=torch.float32, device="cuda")
    entry = f"mxfp6_{fmt_a}_{fmt_b}_batch"
    func = compile_and_load_ptx(_mxfp6_ptx(fmt_a, fmt_b), entry)
    launch_1d(func, N, 32, [a_c.data_ptr(), b_c.data_ptr(), sa_c.data_ptr(), sb_c.data_ptr(), c_c.data_ptr(), d_out.data_ptr()])
    return d_out


# ======================================================================================
# 3. Raw PTX Kernels for 2:4 Structured Sparse MMA
# ======================================================================================
# (A) 2:4 Sparse FP16/BF16: mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.{f16,bf16}.{f16,bf16}.f32
#   For row 0, col 0 (t in 0..3):
#     Compressed A (16 nonzero elements across K=32):
#       a0: 2 elements for k-group 0..3 (t=0), 4..7 (t=1), 8..11 (t=2), 12..15 (t=3)
#       a2: 2 elements for k-group 16..19 (t=0), 20..23 (t=1), 24..27 (t=2), 28..31 (t=3)
#     Dense B (32 elements in B[:, 0]):
#       b0: k=0..1 (t=0), 2..3 (t=1), 4..5 (t=2), 6..7 (t=3)  -> 8 elements
#       b1: k=8..9..15                                       -> 8 elements
#       b2: k=16..23                                         -> 8 elements
#       b3: k=24..31                                         -> 8 elements
#     Metadata e (32-bit, psel=0x0): 2-bit indices per surviving A element (8 groups of 2x2 bits = 32 bits for row 0 in t=0 and t=1)
def _sparse_f16_ptx(dtype: str) -> str:
    return f"""
.version 8.7
.target sm_120a
.address_size 64

.visible .entry sparse24_{dtype}_batch(
    .param .u64 a_ptr,   // (N, 16) {dtype} compressed (2 nonzeros per 4-elem group)
    .param .u64 b_ptr,   // (N, 32) {dtype} dense
    .param .u64 e_ptr,   // (N,) u32 ordered 2:4 metadata (same 32-bit word for row 0)
    .param .u64 c_ptr,   // (N,) f32
    .param .u64 d_ptr    // (N,) f32
) {{
    .reg .u32 %r_tid, %row, %lane4;
    .reg .u64 %pa, %pb, %pe, %pc, %pd, %off32, %off64, %off4;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %e, %c0, %c1, %c2, %c3, %d0, %d1, %d2, %d3;
    .reg .pred %p_t0;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %row, %ctaid.x;
    and.b32 %lane4, %r_tid, 3;

    ld.param.u64 %pa, [a_ptr];
    ld.param.u64 %pb, [b_ptr];
    ld.param.u64 %pe, [e_ptr];
    ld.param.u64 %pc, [c_ptr];
    ld.param.u64 %pd, [d_ptr];

    // Compressed A: 16 half/bf16 = 32 bytes per row
    mul.wide.u32 %off32, %row, 32;
    mul.wide.u32 %off4, %lane4, 4;
    add.u64 %pa, %pa, %off32;
    add.u64 %pa, %pa, %off4;
    ld.global.b32 %a0, [%pa];
    ld.global.b32 %a2, [%pa + 16];
    mov.b32 %a1, 0;
    mov.b32 %a3, 0;

    // Dense B: 32 half/bf16 = 64 bytes per row
    mul.wide.u32 %off64, %row, 64;
    add.u64 %pb, %pb, %off64;
    add.u64 %pb, %pb, %off4;
    ld.global.b32 %b0, [%pb];
    ld.global.b32 %b1, [%pb + 16];
    ld.global.b32 %b2, [%pb + 32];
    ld.global.b32 %b3, [%pb + 48];

    // Metadata E for psel=0x0: lane4=0 holds groups 0..3 in low 16 bits; lane4=1 holds groups 4..7 in low 16 bits!
    // Put groups 0..3 in low 16 bits of e_ptr[row] and groups 4..7 in high 16 bits -> shift right by 16*(lane4 & 1)!
    mul.wide.u32 %off4, %row, 4;
    add.u64 %pe, %pe, %off4;
    ld.global.b32 %e, [%pe];
    and.b32 %r_tid, %lane4, 1;
    shl.b32 %r_tid, %r_tid, 4;
    shr.b32 %e, %e, %r_tid;
    mov.u32 %r_tid, %tid.x;

    // C[row]
    add.u64 %pc, %pc, %off4;
    ld.global.b32 %c0, [%pc];
    mov.b32 %c1, 0;
    mov.b32 %c2, 0;
    mov.b32 %c3, 0;

    mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.{dtype}.{dtype}.f32
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1, %b2, %b3}}, {{%c0, %c1, %c2, %c3}}, %e, 0x0;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @%p_t0 add.u64 %pd, %pd, %off4;
    @%p_t0 st.global.b32 [%pd], %d0;
    ret;
}}
"""


# (B) 2:4 Sparse FP8: mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32
#   Compressed A: 32 bytes per row (a0: 0..15, a2: 16..31 across t=0..3)
#   Dense B: 64 bytes per row (b0: 0..15, b1: 16..31, b2: 32..47, b3: 48..63 across t=0..3)
#   Metadata e: 64 bits across t=0 (low 32 bits for k=0..31) and t=1 (high 32 bits for k=32..63)!
def _sparse_fp8_ptx(fmt_a: str, fmt_b: str) -> str:
    return f"""
.version 8.7
.target sm_120a
.address_size 64

.visible .entry sparse24_{fmt_a}_{fmt_b}_batch(
    .param .u64 a_ptr,   // (N, 32) uint8 compressed FP8
    .param .u64 b_ptr,   // (N, 64) uint8 dense FP8
    .param .u64 e_ptr,   // (N, 2) u32 ordered 2:4 metadata (e[0] for k=0..31, e[1] for k=32..63)
    .param .u64 c_ptr,   // (N,) f32
    .param .u64 d_ptr    // (N,) f32
) {{
    .reg .u32 %r_tid, %row, %lane4, %e_idx;
    .reg .u64 %pa, %pb, %pe, %pc, %pd, %off32, %off64, %off4, %off8;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %e, %c0, %c1, %c2, %c3, %d0, %d1, %d2, %d3;
    .reg .pred %p_t0;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %row, %ctaid.x;
    and.b32 %lane4, %r_tid, 3;

    ld.param.u64 %pa, [a_ptr];
    ld.param.u64 %pb, [b_ptr];
    ld.param.u64 %pe, [e_ptr];
    ld.param.u64 %pc, [c_ptr];
    ld.param.u64 %pd, [d_ptr];

    mul.wide.u32 %off32, %row, 32;
    mul.wide.u32 %off4, %lane4, 4;
    add.u64 %pa, %pa, %off32;
    add.u64 %pa, %pa, %off4;
    ld.global.b32 %a0, [%pa];
    ld.global.b32 %a2, [%pa + 16];
    mov.b32 %a1, 0;
    mov.b32 %a3, 0;

    mul.wide.u32 %off64, %row, 64;
    add.u64 %pb, %pb, %off64;
    add.u64 %pb, %pb, %off4;
    ld.global.b32 %b0, [%pb];
    ld.global.b32 %b1, [%pb + 16];
    ld.global.b32 %b2, [%pb + 32];
    ld.global.b32 %b3, [%pb + 48];

    // Metadata E: e[row, 0] for lane4 in {0,1} (groups 0..7), e[row, 1] for lane4 in {2,3} (groups 8..15)
    mul.wide.u32 %off8, %row, 8;
    shr.u32 %e_idx, %lane4, 1;
    mul.wide.u32 %off4, %e_idx, 4;
    add.u64 %pe, %pe, %off8;
    add.u64 %pe, %pe, %off4;
    ld.global.b32 %e, [%pe];

    mul.wide.u32 %off4, %row, 4;
    add.u64 %pc, %pc, %off4;
    ld.global.b32 %c0, [%pc];
    mov.b32 %c1, 0;
    mov.b32 %c2, 0;
    mov.b32 %c3, 0;

    mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.{fmt_a}.{fmt_b}.f32
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1, %b2, %b3}}, {{%c0, %c1, %c2, %c3}}, %e, 0x0;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @%p_t0 add.u64 %pd, %pd, %off4;
    @%p_t0 st.global.b32 [%pd], %d0;
    ret;
}}
"""


def run_sparse24_f16_batch(a_comp: torch.Tensor, b_dense: torch.Tensor, meta: torch.Tensor, c: torch.Tensor, dtype: str = "f16") -> torch.Tensor:
    N = a_comp.shape[0]
    a_c = a_comp.contiguous().cuda()
    b_c = b_dense.contiguous().cuda()
    e_c = meta.to(torch.uint32).contiguous().cuda()
    c_c = c.to(torch.float32).contiguous().cuda()
    d_out = torch.empty((N,), dtype=torch.float32, device="cuda")
    func = compile_and_load_ptx(_sparse_f16_ptx(dtype), f"sparse24_{dtype}_batch")
    launch_1d(func, N, 32, [a_c.data_ptr(), b_c.data_ptr(), e_c.data_ptr(), c_c.data_ptr(), d_out.data_ptr()])
    return d_out


def run_sparse24_fp8_batch(a_comp: torch.Tensor, b_dense: torch.Tensor, meta: torch.Tensor, c: torch.Tensor, fmt_a: str = "e4m3", fmt_b: str = "e4m3") -> torch.Tensor:
    N = a_comp.shape[0]
    a_c = a_comp.view(torch.uint8).contiguous().cuda()
    b_c = b_dense.view(torch.uint8).contiguous().cuda()
    e_c = meta.to(torch.uint32).contiguous().cuda()
    c_c = c.to(torch.float32).contiguous().cuda()
    d_out = torch.empty((N,), dtype=torch.float32, device="cuda")
    func = compile_and_load_ptx(_sparse_fp8_ptx(fmt_a, fmt_b), f"sparse24_{fmt_a}_{fmt_b}_batch")
    launch_1d(func, N, 32, [a_c.data_ptr(), b_c.data_ptr(), e_c.data_ptr(), c_c.data_ptr(), d_out.data_ptr()])
    return d_out


# ======================================================================================
# 4. Run Microarchitectural Characterization Probes on Live RTX 5080
# ======================================================================================
def main() -> None:
    props = torch.cuda.get_device_properties(0)
    print(f"=== Live Raw-PTX MXFP6 & 2:4 Sparse MMA Probes on {props.name} (sm_{props.major}{props.minor}) ===")

    # ------------------------------------------------------------------
    # A. Sanity check fragment mapping for MXFP6 e3m2 & e2m3
    # ------------------------------------------------------------------
    e3m2_lut = build_fp6_lookup("e3m2")
    e2m3_lut = build_fp6_lookup("e2m3")

    # Test every single lane k=0..31 independently: a[k]=2.0, b[k]=1.0 -> expect 2.0!
    a_id = torch.zeros((32, 32), dtype=torch.uint8)
    b_id = torch.zeros((32, 32), dtype=torch.uint8)
    for k in range(32):
        a_id[k, k] = e3m2_lut[2.0]
        b_id[k, k] = e3m2_lut[1.0]
    sa = torch.full((32,), 127, dtype=torch.uint8)
    sb = torch.full((32,), 127, dtype=torch.uint8)
    c0 = torch.zeros((32,), dtype=torch.float32)
    d_e3m2 = run_mxfp6_batch(a_id, b_id, sa, sb, c0, "e3m2", "e3m2").cpu().tolist()
    print("MXFP6 e3m2 lane mapping (all 32 == 2.0?):", all(x == 2.0 for x in d_e3m2), d_e3m2[:4], d_e3m2[16:20])

    # Probe MXFP6 guard bits: C = 1.0, single negative product -1.0 * 2^-s via ue8m0 scale!
    # Also positive sum: C = 2^12, 32 terms of 2^(12-s)!
    shifts = list(range(18, 39))
    a_g = torch.zeros((len(shifts), 32), dtype=torch.uint8)
    b_g = torch.zeros((len(shifts), 32), dtype=torch.uint8)
    a_g[:, 0] = e3m2_lut[-1.0]
    b_g[:, 0] = e3m2_lut[1.0]
    sa_g = torch.tensor([127 - s for s in shifts], dtype=torch.uint8)
    sb_g = torch.full((len(shifts),), 127, dtype=torch.uint8)
    c_g = torch.ones((len(shifts),), dtype=torch.float32)
    d_g_e3m2 = run_mxfp6_batch(a_g, b_g, sa_g, sb_g, c_g, "e3m2", "e3m2").cpu().tolist()
    print("\nMXFP6 e3m2 negative-borrow guard probe (C=1.0, prod=-2^-s via scale):")
    for s, v in zip(shifts, d_g_e3m2):
        if 22 <= s <= 37:
            print(f"  s={s:2d}: D={v!r} (0x{f32_bits(v):08x}) dropped={v == 1.0}")

    # Repeat for e2m3!
    a_g2 = torch.zeros((len(shifts), 32), dtype=torch.uint8)
    b_g2 = torch.zeros((len(shifts), 32), dtype=torch.uint8)
    a_g2[:, 0] = e2m3_lut[-1.0]
    b_g2[:, 0] = e2m3_lut[1.0]
    d_g_e2m3 = run_mxfp6_batch(a_g2, b_g2, sa_g, sb_g, c_g, "e2m3", "e2m3").cpu().tolist()
    print("\nMXFP6 e2m3 negative-borrow guard probe (C=1.0, prod=-2^-s via scale):")
    for s, v in zip(shifts, d_g_e2m3):
        if 22 <= s <= 37:
            print(f"  s={s:2d}: D={v!r} (0x{f32_bits(v):08x}) dropped={v == 1.0}")

    # Probe MXFP6 inner vs outer structure:
    # Does MXFP6 sum all 32 terms EXACTLY in fixed point, or truncate each lane, or 2x16 sub-blocks?!
    # Test 1: C = 1.0, sc = 2^-26 (below G=2!), 32 terms of +1.0 -> sum = 32 * 2^-26 = 2^-21 = +4 ULPs of 1.0!
    #   If per-lane truncation at G=2 -> 0 ULP! If exact inner 16 or 32 dot -> +4 ULPs!
    # Test 2: C = 1.0, sc = 2^-27, lanes 0..15 = -1.0 (-16*2^-27=-2^-23), lanes 16..31 = +1.5 (+24*2^-27)
    # Test 3: Cancel-to-zero active-block gating: C = 1.0, sc = 2^40, a[0]=+1, a[1]=-1, b[0]=b[1]=1!
    # Test 4: Scale exponent vs operand field exponent: C = 1.0, sc = 2^-20, a[0] = -0.0625 (2^-4), b[0] = 0.0625 (2^-4) -> prod = -2^-28!
    # Test 5: ALIGN_EMIN probe: C = 0.0, a[0]=+1*2^-149? Wait: single scale for all 32 lanes!
    #   Test with C = 2^-149 (subnormal) and prod = -2^-s (s=150..180) vs C = 0 and a[0]=+1, a[1]=-0.0625 with sc = 2^-149!
    a_t = torch.zeros((8, 32), dtype=torch.uint8)
    b_t = torch.zeros((8, 32), dtype=torch.uint8)
    sa_t = torch.full((8,), 127, dtype=torch.uint8)
    sb_t = torch.full((8,), 127, dtype=torch.uint8)
    c_t = torch.zeros((8,), dtype=torch.float32)

    # Row 0: C=1.0, sc=2^-26, 32 lanes of +1*1 -> +32 * 2^-26 = +2^-21 = +4 ULPs?
    c_t[0] = 1.0; sa_t[0] = 127 - 26; a_t[0, :] = e3m2_lut[1.0]; b_t[0, :] = e3m2_lut[1.0]
    # Row 1: C=1.0, sc=2^-28, 32 lanes of +1*1 -> +32 * 2^-28 = +2^-23 = +1 ULP?
    c_t[1] = 1.0; sa_t[1] = 127 - 28; a_t[1, :] = e3m2_lut[1.0]; b_t[1, :] = e3m2_lut[1.0]
    # Row 2: C=1.0, sc=2^40, lanes 0..1 cancel (+1-1=0) -> does it wipe out C=1.0?!
    c_t[2] = 1.0; sa_t[2] = 127 + 20; sb_t[2] = 127 + 20
    a_t[2, 0] = e3m2_lut[1.0]; b_t[2, 0] = e3m2_lut[1.0]
    a_t[2, 1] = e3m2_lut[-1.0]; b_t[2, 1] = e3m2_lut[1.0]
    # Row 3: C=1.0, sc=2^40, all zeros -> keeps C=1.0?
    c_t[3] = 1.0; sa_t[3] = 127 + 20; sb_t[3] = 127 + 20
    # Row 4: C=1.0, sc=2^0, a[0]=28.0, b[0]=28.0 (+784), a[1]=-28.0, b[1]=28.0 (-784), a[2]=-1, b[2]=1*sc?
    # Wait: test whether E uses operand field exp! C=0, sc=1.0, a[0]=28, b[0]=28 (+784, exp=9), a[1]=-28, b[1]=28 (-784), a[2]=0.0625, b[2]=0.0625 (+2^-8)
    c_t[4] = 0.0; a_t[4, 0] = e3m2_lut[28.0]; b_t[4, 0] = e3m2_lut[28.0]
    a_t[4, 1] = e3m2_lut[-28.0]; b_t[4, 1] = e3m2_lut[28.0]
    a_t[4, 2] = e3m2_lut[0.0625]; b_t[4, 2] = e3m2_lut[0.0625]
    # Row 5: Test 2x16 sub-block vs 1x32 monolithic inside MXFP6!
    # C = 2^35 (so if G=12 -> grid=1.0; if G=2 -> grid=2^10=1024). Put sc = 2^0,
    # lanes 0..15 = -0.5, lanes 16..31 = +1.25 (at C=2^35 with G=12 -> grid=1.0:
    # 2x16 truncates -0.5->0, +1.25->+1 => +1! 1x32 sums to +0.75 -> truncates to 0!)
    # Wait: test at C = 2^25 (grid=1.0 for G=2) AND C = 2^35 (grid=1.0 for G=12)!
    c_t[5] = float(2.0**25)
    a_t[5, 0] = e3m2_lut[-0.5]; b_t[5, 0] = e3m2_lut[1.0]
    a_t[5, 16] = e3m2_lut[1.25]; b_t[5, 16] = e3m2_lut[1.0]
    c_t[6] = float(2.0**35)
    a_t[6, 0] = e3m2_lut[-0.5]; b_t[6, 0] = e3m2_lut[1.0]
    a_t[6, 16] = e3m2_lut[1.25]; b_t[6, 16] = e3m2_lut[1.0]
    # Row 7: NaN scale 0xff with all zero data
    sa_t[7] = 255

    d_t = run_mxfp6_batch(a_t, b_t, sa_t, sb_t, c_t, "e3m2", "e3m2").cpu().tolist()
    print("\nMXFP6 e3m2 structural witnesses:")
    names = [
        "R0: C=1 + 32*2^-26",
        "R1: C=1 + 32*2^-28",
        "R2: C=1 + (+1-1)*2^40",
        "R3: C=1 + (0)*2^40",
        "R4: (28*28 - 28*28 + 2^-8)",
        "R5: C=2^25 + (B0=-0.5, B1=+1.25)",
        "R6: C=2^35 + (B0=-0.5, B1=+1.25)",
        "R7: NaN scale 0xff + zeros",
    ]
    for nm, v, ci in zip(names, d_t, c_t.tolist()):
        print(f"  {nm:35s} -> {v!r} (0x{f32_bits(v):08x}), delta_ulps={(f32_bits(v)-f32_bits(ci)) if math.isfinite(v) else 'NaN'}")

    # ------------------------------------------------------------------
    # B. Sanity check & guard probes for 2:4 Structured Sparse FP16 & FP8
    # ------------------------------------------------------------------
    # FP16 m16n8k32 sparse: metadata = 0x44444444 selects (0, 1) of every 4-elem group in B!
    a_sp16 = torch.zeros((32, 16), dtype=torch.float16)
    b_sp16 = torch.zeros((32, 32), dtype=torch.float16)
    meta16 = torch.full((32,), 0x44444444, dtype=torch.uint32)
    # Test every single compressed lane j=0..15 maps to B[4*(j//2) + (j%2)]
    for j in range(16):
        a_sp16[j, j] = 2.0
        b_sp16[j, 4 * (j // 2) + (j % 2)] = 1.0
    # Test metadata = 0xEEEEEEEE selects (2, 3) of every 4-elem group!
    meta16[16:32] = 0xEEEEEEEE
    for j in range(16):
        a_sp16[16 + j, j] = 3.0
        b_sp16[16 + j, 4 * (j // 2) + 2 + (j % 2)] = 1.0
    c_sp16 = torch.zeros((32,), dtype=torch.float32)
    d_sp16 = run_sparse24_f16_batch(a_sp16, b_sp16, meta16, c_sp16, "f16").cpu().tolist()
    print("\n2:4 Sparse FP16 lane mapping:")
    print("  meta=0x44444444 (all 16 == 2.0?):", all(x == 2.0 for x in d_sp16[:16]), d_sp16[:4])
    print("  meta=0xEEEEEEEE (all 16 == 3.0?):", all(x == 3.0 for x in d_sp16[16:]), d_sp16[16:20])

    # 2:4 Sparse FP16 negative-borrow guard probe: C = 1.0, -2^-s for s=22..29
    sp_shifts = list(range(22, 30))
    a_sg = torch.zeros((len(sp_shifts), 16), dtype=torch.float16)
    b_sg = torch.zeros((len(sp_shifts), 32), dtype=torch.float16)
    m_sg = torch.full((len(sp_shifts),), 0x44444444, dtype=torch.uint32)
    c_sg = torch.ones((len(sp_shifts),), dtype=torch.float32)
    for idx, s in enumerate(sp_shifts):
        # Product = -2^-s = -(2^-14) * (2^-(s-14)) -> fits in FP16 subnormals down to 2^-24!
        a_sg[idx, 0] = -float(2.0**-14)
        b_sg[idx, 0] = float(2.0 ** (-(s - 14)))
    d_sg = run_sparse24_f16_batch(a_sg, b_sg, m_sg, c_sg, "f16").cpu().tolist()
    print("2:4 Sparse FP16 guard probe (C=1.0, -2^-s):")
    for s, v in zip(sp_shifts, d_sg):
        print(f"  s={s:2d}: D={v!r} (0x{f32_bits(v):08x}) dropped={v == 1.0}")

    # 2:4 Sparse FP8 e4m3 m16n8k64 lane mapping + guard probe!
    a_sp8 = torch.zeros((32, 32), dtype=torch.float8_e4m3fn)
    b_sp8 = torch.zeros((32, 64), dtype=torch.float8_e4m3fn)
    meta8 = torch.full((32, 2), 0x44444444, dtype=torch.uint32)
    for j in range(32):
        a_sp8[j, j] = 2.0
        b_sp8[j, 4 * (j // 2) + (j % 2)] = 1.0
    d_sp8 = run_sparse24_fp8_batch(a_sp8, b_sp8, meta8, torch.zeros((32,)), "e4m3", "e4m3").cpu().tolist()
    print("\n2:4 Sparse FP8 e4m3 lane mapping (all 32 == 2.0?):", all(x == 2.0 for x in d_sp8), d_sp8[:4], d_sp8[16:20])

    # 2:4 Sparse FP8 e4m3 guard probe: C = 2^12, 32 terms of 2^(12-s) for s=23..27
    sp8_s = list(range(23, 28))
    a_s8 = torch.zeros((len(sp8_s), 32), dtype=torch.float8_e4m3fn)
    b_s8 = torch.zeros((len(sp8_s), 64), dtype=torch.float8_e4m3fn)
    m_s8 = torch.full((len(sp8_s), 2), 0x44444444, dtype=torch.uint32)
    c_s8 = torch.full((len(sp8_s),), float(2.0**12), dtype=torch.float32)
    for idx, s in enumerate(sp8_s):
        # Product = 2^(12-s) -> split into a=2^-6, b=2^(18-s) (for s=23..27, b=2^-5..2^-9, all exact in e4m3fn!)
        a_s8[idx, :] = float(2.0**-6)
        for j in range(32):
            b_s8[idx, 4 * (j // 2) + (j % 2)] = float(2.0 ** (18 - s))
    d_s8 = run_sparse24_fp8_batch(a_s8, b_s8, m_s8, c_s8, "e4m3", "e4m3").cpu().tolist()
    print("2:4 Sparse FP8 e4m3 guard probe (C=2^12, 32 terms of 2^(12-s)):")
    for s, v in zip(sp8_s, d_s8):
        print(f"  s={s:2d}: delta_ulps={f32_bits(v) - f32_bits(4096.0)}")


if __name__ == "__main__":
    main()
