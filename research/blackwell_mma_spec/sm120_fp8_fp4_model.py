"""Unified Bit-Exact Python-Integer Model of Blackwell (sm_120 / RTX 5080) Tensor-Core MMA
Arithmetic for FP8 (m16n8k32) and Block-Scaled FP4 (MXFP4 & NVFP4 m16n8k64).

Extends the C5-01 FP16/BF16 m16n8k16 specification (`research/polar_opt/blackwell_mma_model.py`)
to the complete low-precision Blackwell Tensor-Core family:

1. FP8 (`mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32`):
   - NO Hopper-style 13-bit FP22 truncation! Full 26-bit aligned accumulation (`GUARD = 2`,
     24 FP32 significand bits + 2 guard bits, hard cutoff at `2^(E - 25)`).
   - Monolithic 33-term exact adder across all 32 products + FP32 accumulator C (no k16/k8
     subgroups; 100% lane-permutation invariant).
   - Alignment exponent: `E = max(e_field(C), max_{k: a_k b_k != 0} (e_field(a_k) + e_field(b_k)), -133)`
     where `e_field` is `max(floor(log2|x|), emin)` (`e4m3fn: -6`, `e5m2: -14`, `fp32: -126`).
   - Truncation toward zero (RTZ) on alignment and output; no sticky bit; exact zero is `+0.0`;
     overflow >= 2^128 gives `+-inf`; canonical NaN is `0x7fffffff`.

2. Block-Scaled FP4 (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.*`):
   - Covers both MXFP4 (`scale_vec::2X`, 2 `ue8m0` scale groups of 32 `e2m1`) and
     NVFP4 (`scale_vec::4X`, 4 `ue4m3` scale groups of 16 `e2m1`, bit 7 ignored for
     finite scales, `bits & 0x7f == 0x7f` is NaN).
   - Stage 1 (Unified 4x16 Exact Inner Fixed-Point Sub-Block Dots): BOTH NVFP4 AND MXFP4
     physically execute on the SAME four 16-element fixed-point inner-product units
     (`lanes 0..15`, `16..31`, `32..47`, `48..63`). MXFP4 simply broadcasts its 2 `ue8m0`
     scales across pairs of sub-blocks (`scale_idx = blk // 2`, i.e., `[0, 0, 1, 1]`).
     Each 16-element sub-block sums its 16 unscaled `e2m1 * e2m1` products EXACTLY in fixed
     point (multiples of 1/4) before multiplying by its exact scale product `s_{a,g} * s_{b,g}`.
   - Stage 2 (Monolithic 36-Bit Outer Adder, `GUARD_FP4 = 12`):
     All active 16-element sub-block scale exponents participate in parallel with Stage 1 via
     the fast active-sub-block gate:
         `active(blk) = (s_{a,g} != 0) and (s_{b,g} != 0) and any(a_i != 0 and b_i != 0 for i in blk)`
     (crucially: sub-blocks whose nonzero products cancel to 0 STILL raise `E`!).
     Alignment exponent:
         `E = max(e_field(C), max_{blk active} (e_field(s_{a,g}) + e_field(s_{b,g})), -139)`
     where `ALIGN_EMIN_FP4 = -139` (minimum kept bit `2^(-139 - 35) = 2^-174`).
     Each of the four scaled 16-element sub-block sums and C is truncated toward zero to a
     multiple of `2^(E - 35)` (24 + 12 = 36 significant bits, no sticky bit), summed exactly
     in one monolithic 5-term adder, and truncated toward zero (RTZ) to FP32 (`+-inf` on
     `|total| >= 2^128`, `+0.0` on exact zero, canonical NaN `0x7fffffff` if any NaN scale or
     NaN C or `+-inf` conflict).
"""

from __future__ import annotations

import math
import struct
from typing import Iterable, Sequence, Tuple

FP32_EMIN = -126
FP8_EMIN = {"e4m3": -6, "e5m2": -14}
FP6_EMIN = {"e3m2": -2, "e2m3": 0}
FP8_GUARD = 2
FP8_ALIGN_EMIN = -133
FP8_GROUP = 32

FP4_GUARD = 12
FP4_ALIGN_EMIN = -139
FP4_GROUP = 64
UE4M3_EMIN = -6

NAN_BITS = 0x7FFFFFFF
_NAN_FLOAT = struct.unpack("<f", struct.pack("<I", NAN_BITS))[0]

# Exact integer scaling unit 2^-320: exact for all FP8, FP32 (down to 2^-149),
# and MXFP4/NVFP4 scaled products (e8m0 reaches 2^-127 * 2^-127 * 2^-2 = 2^-256!).
_U = 320

# Exact 4-bit E2M1 lookup table (code 0..15 -> numerator over 2, i.e., value = num / 2)
_E2M1_NUM2 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _to_int(x: float) -> int:
    num, den = float(x).as_integer_ratio()
    return (num << _U) // den


def _field_exp(x: float, emin: int) -> int:
    return max(math.frexp(abs(x))[1] - 1, emin)


def _rz(value: int, shift: int) -> int:
    if shift <= 0:
        return value
    return ((abs(value) >> shift) << shift) * (1 if value >= 0 else -1)


def _finalize_fp32(total: int) -> float:
    if total == 0:
        return 0.0
    shift = max(abs(total).bit_length() - 24, _U - 149)
    val = _rz(total, shift)
    if val == 0:
        return 0.0
    if abs(val) >= (1 << (_U + 128)):
        return math.copysign(math.inf, val)
    return val / float(1 << _U)


# ======================================================================================
# 1. FP8 m16n8k32 Exact Python-Integer Model
# ======================================================================================
def _fp8_special(a: Sequence[float], b: Sequence[float], acc: float) -> float | None:
    if math.isnan(acc) or any(math.isnan(x) or math.isnan(y) for x, y in zip(a, b)):
        return _NAN_FLOAT
    signs = set()
    if math.isinf(acc):
        signs.add(acc > 0)
    for x, y in zip(a, b):
        if math.isinf(x) or math.isinf(y):
            if x == 0.0 or y == 0.0:
                return _NAN_FLOAT
            signs.add((x > 0) == (y > 0))
    if len(signs) == 2:
        return _NAN_FLOAT
    if signs == {True}:
        return math.inf
    if signs == {False}:
        return -math.inf
    return None


def sm120_fp8_mma_group(
    a: Sequence[float],
    b: Sequence[float],
    acc: float = 0.0,
    *,
    fmt_a: str = "e4m3",
    fmt_b: str = "e4m3",
) -> float:
    """Exact model of one sm_120 `mma.sync.aligned.m16n8k32.row.col.f32.{fmt_a}.{fmt_b}.f32`."""
    sp = _fp8_special(a, b, acc)
    if sp is not None:
        return sp
    emin_a, emin_b = FP8_EMIN[fmt_a], FP8_EMIN[fmt_b]
    terms, exps = [], []
    for x, y in zip(a, b):
        if x != 0.0 and y != 0.0:
            terms.append((_to_int(x) * _to_int(y)) >> _U)
            exps.append(_field_exp(x, emin_a) + _field_exp(y, emin_b))
    if acc != 0.0:
        terms.append(_to_int(acc))
        exps.append(_field_exp(acc, FP32_EMIN))
    if not terms:
        return 0.0
    E = max(*exps, FP8_ALIGN_EMIN)
    shift = _U + E - 23 - FP8_GUARD
    total = sum(_rz(t, shift) for t in terms)
    return _finalize_fp32(total)


def sm120_fp8_accumulate(
    a: Sequence[float],
    b: Sequence[float],
    acc: float = 0.0,
    *,
    fmt_a: str = "e4m3",
    fmt_b: str = "e4m3",
) -> float:
    a_f = [float(x) for x in a]
    b_f = [float(y) for y in b]
    for s in range(0, len(a_f), FP8_GROUP):
        acc = sm120_fp8_mma_group(a_f[s : s + FP8_GROUP], b_f[s : s + FP8_GROUP], acc, fmt_a=fmt_a, fmt_b=fmt_b)
    return float(acc)


# ======================================================================================
# 2. Block-Scaled FP4 (MXFP4 & NVFP4) m16n8k64 Exact Python-Integer Model
# ======================================================================================
def decode_ue4m3_byte(byte_val: int) -> Tuple[bool, int, int]:
    """Decode unsigned Blackwell `.ue4m3` scale byte (bit 7 ignored for finite magnitudes).
    Returns `(is_nan, scaled_int_at_U, field_exp)` where `value = scaled_int_at_U * 2^-_U`.
    """
    u = byte_val & 0x7F
    if u == 0x7F:
        return True, 0, 0
    if u == 0:
        return False, 0, UE4M3_EMIN
    exp_bits = (u >> 3) & 0xF
    mant = u & 0x7
    if exp_bits == 0:
        # Subnormal: mant * 2^-9, field_exp = -6
        return False, mant << (_U - 9), UE4M3_EMIN
    # Normal: (8 + mant) * 2^(exp_bits - 7 - 3) = (8 + mant) * 2^(exp_bits - 10)
    e_field = exp_bits - 7
    return False, (8 + mant) << (_U + e_field - 3), e_field


def decode_ue8m0_byte(byte_val: int) -> Tuple[bool, int]:
    """Decode MXFP4 `.ue8m0` scale byte: 0xff is NaN; 0..254 is exact 2^(byte_val - 127)."""
    u = byte_val & 0xFF
    if u == 0xFF:
        return True, 0
    return False, u - 127


def sm120_mxfp4_mma_group(
    a_codes: Sequence[int],
    b_codes: Sequence[int],
    sa_bytes: Sequence[int],
    sb_bytes: Sequence[int],
    acc: float = 0.0,
) -> float:
    """Exact model of one sm_120 `mma.sync.aligned.m16n8k64...scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`.
    `a_codes`, `b_codes`: length-64 E2M1 4-bit codes (0..15).
    `sa_bytes`, `sb_bytes`: length-2 UE8M0 bytes (group size 32).
    """
    if math.isnan(acc):
        return _NAN_FLOAT
    # Check UE8M0 NaN scales (even if e2m1 elements are 0, hardware returns 0x7fffffff!)
    sa_exps, sb_exps = [], []
    for k in range(2):
        na, ea = decode_ue8m0_byte(int(sa_bytes[k]))
        nb, eb = decode_ue8m0_byte(int(sb_bytes[k]))
        if na or nb:
            return _NAN_FLOAT
        sa_exps.append(ea)
        sb_exps.append(eb)
    if math.isinf(acc):
        return float(acc)

    terms, exps = [], []
    # Hardware proof (RTX 5080 sm_120): MXFP4 physically executes on the SAME 4x16
    # sub-block datapath as NVFP4, sharing scales [0, 0, 1, 1] across the four 16-element
    # inner fixed-point accumulators, truncating each 16-element sub-block independently!
    for blk in range(4):
        sc_idx = blk >> 1
        lo, hi = blk * 16, (blk + 1) * 16
        inner_num4 = 0
        any_prod_nz = False
        for i in range(lo, hi):
            va = _E2M1_NUM2[int(a_codes[i]) & 0xF]
            vb = _E2M1_NUM2[int(b_codes[i]) & 0xF]
            if va != 0 and vb != 0:
                any_prod_nz = True
                inner_num4 += va * vb
        if any_prod_nz:
            sc_exp = sa_exps[sc_idx] + sb_exps[sc_idx]
            exps.append(sc_exp)
            # Value = inner_num4 * 2^(sc_exp - 2) = inner_num4 << (_U + sc_exp - 2)
            shift_in = _U + sc_exp - 2
            if shift_in >= 0:
                terms.append(inner_num4 << shift_in)
            else:
                # Exact even for extreme 2^-256 since _U = 320 -> shift_in >= 64!
                terms.append(_rz(inner_num4, -shift_in))
    if acc != 0.0:
        terms.append(_to_int(acc))
        exps.append(_field_exp(acc, FP32_EMIN))
    if not exps:
        return 0.0
    E = max(*exps, FP4_ALIGN_EMIN)
    shift = _U + E - 23 - FP4_GUARD  # _U + E - 35
    total = sum(_rz(t, shift) for t in terms)
    return _finalize_fp32(total)


def sm120_mxfp4_accumulate(
    a_codes: Sequence[int],
    b_codes: Sequence[int],
    sa_bytes: Sequence[int],
    sb_bytes: Sequence[int],
    acc: float = 0.0,
) -> float:
    for s in range(0, len(a_codes), FP4_GROUP):
        g = s // 32
        acc = sm120_mxfp4_mma_group(
            a_codes[s : s + FP4_GROUP],
            b_codes[s : s + FP4_GROUP],
            sa_bytes[g : g + 2],
            sb_bytes[g : g + 2],
            acc,
        )
    return float(acc)


def sm120_nvfp4_mma_group(
    a_codes: Sequence[int],
    b_codes: Sequence[int],
    sa_bytes: Sequence[int],
    sb_bytes: Sequence[int],
    acc: float = 0.0,
) -> float:
    """Exact model of one sm_120 `mma.sync.aligned.m16n8k64...scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`.
    `a_codes`, `b_codes`: length-64 E2M1 4-bit codes (0..15).
    `sa_bytes`, `sb_bytes`: length-4 UE4M3 bytes (group size 16; bit 7 ignored for finite values).
    """
    if math.isnan(acc):
        return _NAN_FLOAT
    sa_dec = [decode_ue4m3_byte(int(sa_bytes[k])) for k in range(4)]
    sb_dec = [decode_ue4m3_byte(int(sb_bytes[k])) for k in range(4)]
    if any(x[0] for x in sa_dec) or any(x[0] for x in sb_dec):
        return _NAN_FLOAT
    if math.isinf(acc):
        return float(acc)

    terms, exps = [], []
    for blk in range(4):
        _, sa_int, ea = sa_dec[blk]
        _, sb_int, eb = sb_dec[blk]
        if sa_int == 0 or sb_int == 0:
            continue
        lo, hi = blk * 16, (blk + 1) * 16
        inner_num4 = 0
        any_prod_nz = False
        for i in range(lo, hi):
            va = _E2M1_NUM2[int(a_codes[i]) & 0xF]
            vb = _E2M1_NUM2[int(b_codes[i]) & 0xF]
            if va != 0 and vb != 0:
                any_prod_nz = True
                inner_num4 += va * vb
        if any_prod_nz:
            exps.append(ea + eb)
            # Exact product (sa_int * sb_int >> _U) * inner_num4 >> 2
            # Note: sa_int and sb_int are exact multiples of 2^(_U - 9), so (sa_int*sb_int) is exact multiple of 2^(2*_U - 18)
            scale_prod_int = (sa_int * sb_int) >> _U  # exact at 2^-_U (actually multiple of 2^(_U - 18))
            terms.append((scale_prod_int * inner_num4) >> 2)
    if acc != 0.0:
        terms.append(_to_int(acc))
        exps.append(_field_exp(acc, FP32_EMIN))
    if not exps:
        return 0.0
    E = max(*exps, FP4_ALIGN_EMIN)
    shift = _U + E - 23 - FP4_GUARD  # _U + E - 35
    total = sum(_rz(t, shift) for t in terms)
    return _finalize_fp32(total)


def sm120_nvfp4_accumulate(
    a_codes: Sequence[int],
    b_codes: Sequence[int],
    sa_bytes: Sequence[int],
    sb_bytes: Sequence[int],
    acc: float = 0.0,
) -> float:
    for s in range(0, len(a_codes), FP4_GROUP):
        g = s // 16
        acc = sm120_nvfp4_mma_group(
            a_codes[s : s + FP4_GROUP],
            b_codes[s : s + FP4_GROUP],
            sa_bytes[g : g + 4],
            sb_bytes[g : g + 4],
            acc,
        )
    return float(acc)


# ======================================================================================
# 3. Block-Scaled MXFP6 (e3m2 / e2m3, m16n8k32, scale_vec::1X, ue8m0) Exact Model
# ======================================================================================
def decode_fp6_e3m2(code: int) -> float:
    c = code & 0x3F
    s = -1.0 if (c & 0x20) else 1.0
    exp = (c >> 2) & 0x7
    mant = c & 0x3
    if exp == 0:
        return 0.0 if mant == 0 else s * (mant * 2.0**-4)
    return s * ((4 + mant) * 2.0 ** (exp - 5))


def decode_fp6_e2m3(code: int) -> float:
    c = code & 0x3F
    s = -1.0 if (c & 0x20) else 1.0
    exp = (c >> 3) & 0x3
    mant = c & 0x7
    if exp == 0:
        return 0.0 if mant == 0 else s * (mant * 2.0**-3)
    return s * ((8 + mant) * 2.0 ** (exp - 4))


_FP6_E3M2_VALS = tuple(decode_fp6_e3m2(c) for c in range(64))
_FP6_E2M3_VALS = tuple(decode_fp6_e2m3(c) for c in range(64))


def sm120_mxfp6_mma_group(
    a_codes: Sequence[int],
    b_codes: Sequence[int],
    sa_byte: int,
    sb_byte: int,
    acc: float = 0.0,
    *,
    fmt_a: str = "e3m2",
    fmt_b: str = "e3m2",
) -> float:
    """Exact model of one sm_120 MXFP6 instruction:
    `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{fmt_a}.{fmt_b}.f32.ue8m0`.

    Hardware discovery (RTX 5080 sm_120): MXFP6 executes on the SAME 26-bit monolithic
    adder datapath as FP8 (`GUARD = 2`, `ALIGN_EMIN = -133`, per-lane truncation to
    `2^(E - 25)`), folding `sc_a + sc_b` directly into each active lane's field exponent!
    """
    if math.isnan(acc):
        return _NAN_FLOAT
    na, ea = decode_ue8m0_byte(int(sa_byte))
    nb, eb = decode_ue8m0_byte(int(sb_byte))
    if na or nb:
        return _NAN_FLOAT
    if math.isinf(acc):
        return float(acc)

    sc_exp = ea + eb
    va_lut = _FP6_E3M2_VALS if fmt_a == "e3m2" else _FP6_E2M3_VALS
    vb_lut = _FP6_E3M2_VALS if fmt_b == "e3m2" else _FP6_E2M3_VALS
    emin_a, emin_b = FP6_EMIN[fmt_a], FP6_EMIN[fmt_b]
    terms, exps = [], []
    for ca, cb in zip(a_codes, b_codes):
        x = va_lut[int(ca) & 0x3F]
        y = vb_lut[int(cb) & 0x3F]
        if x != 0.0 and y != 0.0:
            prod_int = (_to_int(x) * _to_int(y)) >> _U
            if sc_exp >= 0:
                t = prod_int << sc_exp
            else:
                t = (abs(prod_int) >> (-sc_exp)) * (1 if prod_int >= 0 else -1)
            terms.append(t)
            exps.append(_field_exp(x, emin_a) + _field_exp(y, emin_b) + sc_exp)
    if acc != 0.0:
        terms.append(_to_int(acc))
        exps.append(_field_exp(acc, FP32_EMIN))
    if not terms:
        return 0.0
    E = max(*exps, FP8_ALIGN_EMIN)
    shift = _U + E - 23 - FP8_GUARD
    total = sum(_rz(t, shift) for t in terms)
    return _finalize_fp32(total)


def gather_sparse24_b(b_dense: Sequence[float], meta_words: Sequence[int]) -> list[float]:
    """Gather the surviving 2:4 elements of dense B selected by PTX ordered metadata."""
    out: list[float] = []
    for w, m in enumerate(meta_words):
        mw = int(m)
        for g in range(8):
            i0 = (mw >> (4 * g)) & 0x3
            i1 = (mw >> (4 * g + 2)) & 0x3
            base = (w * 8 + g) * 4
            out.append(float(b_dense[base + i0]))
            out.append(float(b_dense[base + i1]))
    return out
