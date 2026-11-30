"""Native Blackwell FP8 (``float8_e4m3fn`` W8A8) linear layers for sm_120 (Cycle 6 C6-04).

``FP8Linear`` replaces a BF16 ``nn.Linear`` (no bias) by an FP8 weight, an online FP8 activation quantizer
(Triton) and the native FP8 tensor-core GEMM of ``torch._scaled_mm`` (FP32 accumulation, BF16 output).

Modes (``MODES``)
    ``fp8_rowwise_dyn``    one FP32 scale per activation row (computed per call) and one per weight row
                           (output channel). One fused Triton launch (row amax, scale, codes) and the PyTorch
                           CUTLASS sm_120 row-wise FP8 GEMM.
    ``fp8_tensor_dyn``     one FP32 scale for the activation tensor (computed per call) and one for the weight.
                           Two Triton launches (deterministic partial maxima, no atomics; then the scale and the
                           codes) and the cuBLASLt FP8 GEMM (``nvjet ... qq``).
    ``fp8_tensor_static``  a pre-calibrated FP32 activation scale and a per-tensor weight scale. One Triton
                           launch (codes) and the cuBLASLt FP8 GEMM. Values beyond the calibrated range saturate.

Numerics (bit for bit equal to ``quantize_activation_ref``; the tests check it)
    ``scale = max(amax, MIN_AMAX) / 448`` and ``code = e4m3(clamp(x / scale, -448, 448))``, with IEEE
    division (``div_rn``) and round-to-nearest-even conversion; FP contraction is off in every launch. The
    weight uses the same rule (``quantize_weight``). The GEMM computes ``(sum a_q w_q) * s_a * s_w`` in FP32
    and rounds to BF16. Finite inputs only: an ``inf`` or ``nan`` input is outside the contract.

GEMM choice
    ``torch._scaled_mm`` reaches the cuBLASLt FP8 kernel for per-tensor scales with no further launch (the scale
    pointers go to cuBLASLt directly; no ``aten::mul`` as for NVFP4), and the CUTLASS sm_120 row-wise kernel for
    row scales. A direct ``cublasLtMatmul`` call would only save host time, which CUDA graphs remove, so this
    module has no cuBLASLt plan cache and no plan lock. At some row counts (measured on sm_120: M <= 128 and
    M = 1000; none at multiples of 256 rows) the PyTorch row-wise path adds one device-to-device copy; the
    C6-04 benchmark reports it as the ``memcpy`` kernel kind.

Buffers and layout (``BUFFERS``)
    ``weight_bytes`` (N, K) ``uint8`` holds the E4M3 bits (``.to(dtype)`` would cast an FP8 tensor),
    ``weight_scale`` FP32 (N,) row-wise or () per tensor, ``input_scale`` FP32 () for the static mode only.
    ``torch._scaled_mm`` reads ``weight_bytes`` through ``.t()`` as a column-major (K, N) operand (TMA in the
    CUTLASS row-wise kernel, cuBLASLt for per-tensor scales) and the Triton quantizer reads ``input_scale``
    through a raw pointer, so every buffer must be a plain dense ``Tensor`` in contiguous row-major storage,
    aligned (``ALIGNMENT``: 16 bytes for ``weight_bytes`` and a row-wise ``weight_scale``, 4 bytes for a scalar
    scale) and not overlapping another buffer. ``forward`` raises ``RuntimeError`` before any launch when a buffer
    has another dtype, shape, stride, alignment or device, has no storage (meta, sparse, nested), overlaps another
    buffer, is a view with a conj or neg bit, a ``Tensor`` subclass, is not registered as a persistent buffer or is
    shadowed by a plain attribute, a ``Parameter`` or a child module of its name, when the mode is not one of
    ``MODES``, and when a dynamic layer holds anything under ``input_scale`` (its slot must stay the empty
    buffer). These are metadata checks only: no kernel, no allocation, no synchronization, and they run before
    the input is reshaped. ``buffers_valid`` is the same check as a Boolean and never raises (``module_census``
    counts only valid modules). The constructor unwraps a ``Tensor`` subclass, resolves a lazy view and refuses a
    tensor without storage, so it never returns an invalid layer.

Inputs
    ``quantize_activation`` and ``forward`` resolve a lazy neg or conj view (``torch._neg_view``) before any
    raw-pointer read, of the activation and of a static ``input_scale`` (a copy only for such a view or for a
    scale off its 4-byte alignment; an ordinary tensor is read in place); a ``Tensor`` subclass is refused. An
    empty input (M = 0 or K = 0) launches no Triton kernel (``quantizer_plan`` reports 0 launches): a row-wise
    input with K = 0 gets the floor scale by a fill, and ``forward`` returns zeros (an empty sum) without a GEMM.
    ``EmulatedFP8Linear`` takes the same input shapes and reads the current buffers of its layer at every call.

``.to()`` and ``load_state_dict``
    The FP32 scales stay FP32 (value for value) under ``.bfloat16()`` / ``.half()`` / ``.to(dtype)``; device and
    storage operations (``.to(device)``, ``share_memory_()``, ``to_empty(device=...)``) apply to them as to
    ``weight_bytes``. The decision reads each converted scale, so a callback that casts only some tensors cannot
    leave a cast scale. A conversion that raises restores every buffer registration.

    ``load_state_dict`` reaches a layer through the ordinary ``nn.Module`` traversal (a root layer or one nested
    in a model, under its prefix). The layer keeps the key rules of ``nn.Module._load_from_state_dict``: its load
    pre-hooks run first (a hook may migrate old keys; a hook that adds an error to ``error_msgs`` rejects the
    checkpoint, and so, under a strict load, does one that adds a missing or unexpected key: the layer then
    returns before any check or change and ``load_state_dict`` raises; an added entry is a new one or a duplicate,
    while a hook that removes or reorders entries already in the lists, such as a sibling module's, does not veto
    and the layer loads), a buffer key matches exactly (a dotted key such as ``weight_bytes.x`` is unexpected
    unless its head is a child module), and ``<prefix>_extra_state`` is unexpected unless a subclass overrides
    ``set_extra_state`` (then it is loaded, or reported missing). The
    layer then inspects every key under its prefix before it changes anything; atomicity is layer-local (PyTorch
    itself loads module by module, so another module of a model may change before a strict load raises):

    1. Every incoming expected key must have the buffer's dtype and shape (``ValueError``: a silent cast of FP8
       bytes or of a scale would change the layer) and hold values (not meta, sparse or nested). With
       ``assign=True`` every incoming buffer must also be a plain contiguous row-major tensor, aligned, on one
       device, and not overlap another incoming buffer or a buffer that the load keeps (``ValueError``): an
       assigned layout is never left for ``forward`` to refuse.
    2. ``strict=True``: a missing expected key or an unexpected key (for example ``input_scale`` between the
       static and a dynamic mode) is reported and nothing is repaired, copied or assigned, so
       ``load_state_dict`` raises ``RuntimeError`` with every buffer (bytes, ``data_ptr``) and every captured
       CUDA graph unchanged. (PyTorch hands every module ``strict=True`` and applies the caller's flag at the
       end; the layer reads the caller's flag from the enclosing ``nn.Module.load_state_dict`` call.)
    3. ``strict=False`` loads the expected keys that are present and returns the missing and the unexpected
       keys in ``IncompatibleKeys``. An omitted key keeps the target's buffer (repaired when needed), so a
       non-strict load of a dynamic state dict into a static layer keeps the target's ``input_scale``, and an
       unexpected ``input_scale`` (static into dynamic) is ignored. An omitted buffer that cannot be rebuilt
       value for value (missing, meta, sparse, nested, another dtype or size) is a ``ValueError`` before any
       change.
    4. The complete buffer set after the load is planned before the first write. Every buffer that cannot be
       written in place (another layout, alignment or device, no storage, a subclass, an inference tensor, a
       shadowing attribute, ``Parameter`` or child module, storage that overlaps another buffer) is replaced by
       a fresh contiguous tensor on the layer's device (that of ``weight_bytes``; when it has no storage, that
       of a surviving scale, then of the incoming tensors, else the CPU), and the healthy buffers are written in
       place: a CUDA graph captured before the load replays the loaded values bit for bit, and only repaired
       buffers get new storage. An incoming tensor that shares storage with a buffer written in place is copied
       aside first (loading swapped scales gives the swapped values). ``assign=True`` and device moves replace
       storage: capture again.
    5. A subclass's own persistent parameters and buffers load under their names as in ``nn.Module`` (copied in
       place, or installed with ``assign=True``, where a ``Parameter`` keeps the destination's ``requires_grad``;
       a missing one is reported, a tensor of another shape is a ``ValueError`` before any change), after the FP8
       buffers and before ``set_extra_state``. Incoming sources overlapping any destination buffer or parameter
       are staged aside before the first write. When a step after the first write raises (one of these loads or
       ``set_extra_state``), the layer rolls back and the original exception propagates (the rollback never
       replaces it; a rollback step that fails is added to it as a note). It restores the instance attributes
       (``__dict__``) and registries, and, on the same tensor objects, every plain buffer and parameter and, with ``assign=True``, every installed incoming tensor (the
       caller's own tensors with ``state_dict(keep_vars=True)``): the storage binding and storage byte size, the
       view metadata (sizes, strides, offset, dtype, device, neg and conj bits), inference-ness, leaf status,
       ``.grad`` and ``requires_grad`` (``torch.utils.swap_tensors`` with a saved alias, so a ``t_()``, ``set_()``,
       ``.data =``, ``requires_grad_()``, a grad-recording ``copy_`` or an inference-mode ``.data =`` in the setter
       is undone), and the readable values (including non-persistent, ``expand()``/strided and inference-mode
       buffers). Every in-place change of values, view, dtype, device or metadata is undone at the original
       ``data_ptr``, so the layer is unchanged (bytes and ``data_ptr``) and a captured CUDA graph still replays
       it. One exception: when the setter reallocates a storage in place (``Tensor.resize_()`` past its capacity,
       ``untyped_storage().resize_()``), the rollback restores the storage's byte size, the values, shape,
       strides and ``buffers_valid()`` on the same tensor object, but the allocator may give it a new
       ``data_ptr``, so a CUDA graph captured before such a failure must be captured again. Mutable Python
       containers modified in place inside ``set_extra_state`` are outside tensor/attribute rollback.

Every launch runs on the current stream without a host synchronization or a device-to-host copy, so the
module is CUDA-graph capturable. Warm up each shape eagerly once before capture (the first call compiles the
Triton kernels). The module keeps no tensor between calls, so concurrent calls on several streams are safe.
"""

from __future__ import annotations

import math
import sys

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from research.quant_ptq import nvfp4_inference_blackwell as nb
from research.quant_ptq import selective_nvfp4_blackwell as sel

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
MIN_AMAX = 1e-12  # floor of an amax before the scale division: an all-zero row or tensor keeps zero codes
ROWWISE, TENSOR_DYN, TENSOR_STATIC = MODES = ("fp8_rowwise_dyn", "fp8_tensor_dyn", "fp8_tensor_static")
ROWWISE_MODES = (ROWWISE,)
STATIC_MODES = (TENSOR_STATIC,)
OUT_DTYPE = torch.bfloat16
INPUT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
MAX_SINGLE_PASS_K = 8192  # the row kernel holds one power-of-two row in registers up to this K
MAX_PARTIALS = 256  # partial maxima of the per-tensor dynamic pass
TENSOR_BLOCK = 1024  # elements per iteration of the per-tensor kernels
KERNELS_PER_MODE = {ROWWISE: {"fp8_quant": 1, "fp8_amax": 0}, TENSOR_DYN: {"fp8_quant": 1, "fp8_amax": 1},
                    TENSOR_STATIC: {"fp8_quant": 1, "fp8_amax": 0}}
CENSUS_KEYS = (*sel.CENSUS_KEYS, "fp8_modules", "fp8_emulated_modules")
GEMM_ALIGNMENT = 16  # bytes: the TMA descriptor and cuBLASLt FP8 operand alignment


# ======================================================================================
# Triton kernels
# ======================================================================================
@triton.jit
def _fp8_row_kernel(x_ptr, q_ptr, s_ptr, M, K, stride_m, ROWS: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr,
                    MIN_A: tl.constexpr, QMAX: tl.constexpr):
    """Row amax, FP32 row scale and E4M3 codes of ``ROWS`` rows. ``NCH == 1``: the row in registers (one read);
    otherwise ``NCH`` chunks of ``CH`` columns, read twice (amax, then codes; the second read hits L2)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < M
    rows64 = rows.to(tl.int64)
    if NCH == 1:
        cols = tl.arange(0, CH)
        mask = rmask[:, None] & (cols[None, :] < K)
        x = tl.load(x_ptr + rows64[:, None] * stride_m + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        scale = tl.math.div_rn(tl.maximum(tl.max(tl.abs(x), axis=1), MIN_A), QMAX)
        y = tl.minimum(tl.maximum(tl.math.div_rn(x, scale[:, None]), -QMAX), QMAX)
        tl.store(q_ptr + rows64[:, None] * K + cols[None, :], y.to(tl.float8e4nv), mask=mask)
    else:
        m = tl.zeros([ROWS, CH], dtype=tl.float32)
        for c in tl.static_range(NCH):
            cols = c * CH + tl.arange(0, CH)
            mask = rmask[:, None] & (cols[None, :] < K)
            x = tl.load(x_ptr + rows64[:, None] * stride_m + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            m = tl.maximum(m, tl.abs(x))
        scale = tl.math.div_rn(tl.maximum(tl.max(m, axis=1), MIN_A), QMAX)
        for c in tl.static_range(NCH):
            cols = c * CH + tl.arange(0, CH)
            mask = rmask[:, None] & (cols[None, :] < K)
            x = tl.load(x_ptr + rows64[:, None] * stride_m + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            y = tl.minimum(tl.maximum(tl.math.div_rn(x, scale[:, None]), -QMAX), QMAX)
            tl.store(q_ptr + rows64[:, None] * K + cols[None, :], y.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + rows, scale, mask=rmask)


@triton.jit
def _fp8_amax_kernel(x_ptr, part_ptr, numel, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    """Pass 1 of the per-tensor dynamic mode: the amax of one chunk (one partial per program, no atomics)."""
    pid = tl.program_id(0)
    start = pid.to(tl.int64) * CHUNK
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(CHUNK // BLOCK):
        offs = start + i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs, mask=offs < numel, other=0.0).to(tl.float32)
        m = tl.maximum(m, tl.abs(x))
    tl.store(part_ptr + pid, tl.max(m, axis=0))


@triton.jit
def _fp8_tensor_kernel(x_ptr, q_ptr, s_ptr, part_ptr, numel, n_part, CHUNK: tl.constexpr, BLOCK: tl.constexpr,
                       BP: tl.constexpr, DYNAMIC: tl.constexpr, MIN_A: tl.constexpr, QMAX: tl.constexpr):
    """E4M3 codes of one chunk with one tensor scale: reduced from the partials (dynamic, written by program 0)
    or read from ``s_ptr`` (static)."""
    pid = tl.program_id(0)
    if DYNAMIC:
        p = tl.arange(0, BP)
        amax = tl.max(tl.load(part_ptr + p, mask=p < n_part, other=0.0), axis=0)
        scale = tl.math.div_rn(tl.maximum(amax, MIN_A), QMAX)
        if pid == 0:
            tl.store(s_ptr, scale)
    else:
        scale = tl.load(s_ptr)
    start = pid.to(tl.int64) * CHUNK
    for i in tl.static_range(CHUNK // BLOCK):
        offs = start + i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.minimum(tl.maximum(tl.math.div_rn(x, scale), -QMAX), QMAX)
        tl.store(q_ptr + offs, y.to(tl.float8e4nv), mask=mask)


KERNEL_NAMES = {"fp8_quant": (_fp8_row_kernel.fn.__name__, _fp8_tensor_kernel.fn.__name__),
                "fp8_amax": (_fp8_amax_kernel.fn.__name__,)}
_CONSTANTS = (MIN_AMAX, FP8_MAX)


# ======================================================================================
# Launch plans
# ======================================================================================
def row_plan(M: int, K: int) -> dict:
    """Tile of the row kernel (swept on the RTX 5080 at the C6-02 shapes): a power-of-two K up to
    ``MAX_SINGLE_PASS_K`` stays in registers (one row per program); any other K runs in chunks of its largest
    power-of-two divisor up to 512 columns (512 with masking when that needs more than 64 chunks). An empty input
    (M = 0 or K = 0) has no program: K = 0 rows get the floor scale by a fill, not by the kernel."""
    if K == 0:
        return {"rows": 1, "chunk": 0, "chunks": 0, "warps": 0, "programs": 0}
    if K & (K - 1) == 0 and K <= MAX_SINGLE_PASS_K:
        ch, nch, rows = K, 1, 1
        warps = min(max(K // 512, 2), 8)
    else:
        ch = min(512, K & -K)
        if K // ch > 64:
            ch = 512
        nch, rows = triton.cdiv(K, ch), max(1, 256 // ch)
        warps = 4 if rows * ch >= 256 else 2
    return {"rows": rows, "chunk": ch, "chunks": nch, "warps": warps, "programs": triton.cdiv(M, rows)}


def tensor_plan(numel: int) -> dict:
    """The two per-tensor kernels (swept on the RTX 5080): the amax pass over chunks of power-of-two blocks with at
    most ``MAX_PARTIALS`` partials, and the code pass over chunks of 1, 2 or 4 blocks by input size. An empty
    input has no program."""
    if numel <= 0:
        return {"block": TENSOR_BLOCK, "amax_chunk": TENSOR_BLOCK, "amax_programs": 0, "quant_chunk": TENSOR_BLOCK,
                "quant_programs": 0, "warps": 4}
    blocks = triton.cdiv(numel, TENSOR_BLOCK)
    amax_chunk = triton.next_power_of_2(triton.cdiv(blocks, MAX_PARTIALS)) * TENSOR_BLOCK
    quant_chunk = (1 if numel <= 1 << 21 else 2 if numel <= 1 << 23 else 4) * TENSOR_BLOCK
    return {"block": TENSOR_BLOCK, "amax_chunk": amax_chunk, "amax_programs": triton.cdiv(numel, amax_chunk),
            "quant_chunk": quant_chunk, "quant_programs": triton.cdiv(numel, quant_chunk), "warps": 4}


def quantizer_plan(M: int, K: int, mode: str) -> dict:
    """Triton launches of the activation quantizer of one (M, K) input (none for an empty input)."""
    empty = M == 0 or K == 0
    if mode == ROWWISE:
        return {"mode": mode, "launches": 0 if empty else 1, "row": row_plan(M, K)}
    _mode(mode)
    return {"mode": mode, "launches": 0 if empty else 2 if mode == TENSOR_DYN else 1, "tensor": tensor_plan(M * K)}


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown FP8 mode {mode!r} (one of {MODES})")
    return mode


def quantize_activation(x2: Tensor, mode: str, input_scale: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """E4M3 codes (M, K) and the FP32 scale ((M, 1) row-wise, () per tensor) of a contiguous (M, K) input.

    ``input_scale`` (static mode only): the FP32 () scale, read on the device (no synchronization).
    """
    _mode(mode)
    if (not _readable(x2) or x2.dim() != 2 or not x2.is_cuda or x2.dtype not in INPUT_DTYPES
            or not x2.is_contiguous()):
        raise ValueError("the FP8 quantizer needs a contiguous 2-D CUDA float32, bfloat16 or float16 input")
    x2 = _resolved(x2)  # the kernels read storage: a lazy neg view would give the codes of -x
    if not _plain(x2):
        raise ValueError("the FP8 quantizer reads a plain dense tensor through a raw pointer (no Tensor subclass)")
    M, K = x2.shape
    q = torch.empty((M, K), dtype=FP8, device=x2.device)
    if mode == ROWWISE:
        scale = torch.empty((M, 1), dtype=torch.float32, device=x2.device)
        if M and not K:  # an empty row: the floor scale (as the reference), no codes to write
            return q, scale.fill_(MIN_AMAX / FP8_MAX)
        if M:
            p = row_plan(M, K)
            nb._launch(_fp8_row_kernel, (p["programs"], 1, 1), (x2, q, scale), (M, K, x2.stride(0)),
                       (p["rows"], p["chunk"], p["chunks"], *_CONSTANTS), p["warps"])
        return q, scale
    numel = M * K
    p = tensor_plan(numel)
    if mode == TENSOR_STATIC:
        scale = static_input_scale(input_scale, x2.device)
        if numel:
            nb._launch(_fp8_tensor_kernel, (p["quant_programs"], 1, 1), (x2, q, scale, scale), (numel, 1),
                       (p["quant_chunk"], p["block"], 1, False, *_CONSTANTS), p["warps"])
        return q, scale
    scale = torch.empty((), dtype=torch.float32, device=x2.device)
    if not numel:
        return q, scale.fill_(MIN_AMAX / FP8_MAX)
    part = torch.empty((p["amax_programs"],), dtype=torch.float32, device=x2.device)
    nb._launch(_fp8_amax_kernel, (p["amax_programs"], 1, 1), (x2, part), (numel,), (p["amax_chunk"], p["block"]),
               p["warps"])
    nb._launch(_fp8_tensor_kernel, (p["quant_programs"], 1, 1), (x2, q, scale, part), (numel, p["amax_programs"]),
               (p["quant_chunk"], p["block"], triton.next_power_of_2(p["amax_programs"]), True, *_CONSTANTS),
               p["warps"])
    return q, scale


def static_input_scale(input_scale, device: torch.device) -> Tensor:
    """The FP32 () static scale that the code kernel reads through a raw pointer: a plain data-bearing tensor on
    ``device`` with its natural 4-byte alignment. A lazy neg or conj view, or an unaligned scalar, is copied to
    fresh storage; an ordinary scale is read in place (metadata checks only)."""
    if not (_readable(input_scale) and input_scale.dtype == torch.float32 and input_scale.numel() == 1
            and input_scale.device == device):
        raise ValueError("the static FP8 mode needs an FP32 scalar input scale on the input's device")
    scale = _resolved(input_scale)
    if not _plain(scale):
        raise ValueError("the static FP8 input scale must be a plain dense tensor (no Tensor subclass)")
    scale = scale.reshape(())
    return scale if scale.data_ptr() % 4 == 0 else scale.clone()


# ======================================================================================
# Reference (PyTorch) quantization: the weight path and the bit-exact check of the kernels
# ======================================================================================
def scale_of(amax: Tensor) -> Tensor:
    """FP32 ``max(amax, MIN_AMAX) / 448`` with IEEE division (a tensor divisor: PyTorch turns a Python-scalar
    divisor into a product with its reciprocal, which rounds differently)."""
    a = amax.float().clamp_min(MIN_AMAX)
    return a / torch.full_like(a, FP8_MAX)


def codes_of(x: Tensor, scale: Tensor) -> Tensor:
    """E4M3 ``clamp(x / scale, -448, 448)`` (IEEE division, round to nearest even)."""
    return (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)


def quantize_activation_ref(x2: Tensor, mode: str, input_scale: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """``quantize_activation`` in PyTorch operations (equal codes and scales, bit for bit)."""
    _mode(mode)
    x = x2.float()
    if mode == ROWWISE:
        scale = scale_of(x.abs().amax(dim=1, keepdim=True) if x.shape[1] else x.new_zeros(x.shape[0], 1))
    elif mode == TENSOR_DYN:
        scale = scale_of(x.abs().amax() if x.numel() else x.new_zeros(()))
    else:
        scale = input_scale.float().reshape(())
    return codes_of(x, scale), scale


def quantize_weight(W: Tensor, rowwise: bool) -> tuple[Tensor, Tensor]:
    """E4M3 codes (N, K) of ``W`` and its FP32 scale ((N,) per output row, or () per tensor). An empty row or
    weight gets the floor scale (as an all-zero one)."""
    w = W.detach().float()
    if rowwise:
        scale = scale_of(w.abs().amax(dim=1) if w.shape[1] else w.new_zeros(w.shape[0]))
    else:
        scale = scale_of(w.abs().amax() if w.numel() else w.new_zeros(()))
    return codes_of(w, scale[:, None] if rowwise else scale), scale


def static_scale(amax: Tensor) -> Tensor:
    """The FP32 () static activation scale of a calibrated amax."""
    return scale_of(amax.reshape(()))


def dequantized(codes: Tensor, scale: Tensor, rowwise: bool) -> Tensor:
    """FP32 values of E4M3 codes with their scale (row-wise: one scale per row)."""
    return codes.float() * (scale.reshape(-1, 1) if rowwise else scale)


# ======================================================================================
# The module
# ======================================================================================
def _resolved(t: Tensor) -> Tensor:
    """``t`` with any lazy neg or conj bit materialized (``t`` itself when it has none: no copy)."""
    return t.resolve_neg().resolve_conj()


def _readable(t) -> bool:
    """A strided ``Tensor`` with storage (any subclass; not meta, sparse or nested): its values can be copied."""
    return (isinstance(t, Tensor) and not getattr(t, "is_nested", False) and t.layout == torch.strided
            and not t.is_meta)


def _plain(t) -> bool:
    """A plain dense ``Tensor`` with storage (no subclass, strided, not meta or nested, no conj or neg bit)."""
    return type(t) is Tensor and _readable(t) and not t.is_conj() and not t.is_neg()


def _source(t, what: str) -> Tensor:
    """A constructor input as a plain tensor (a subclass is unwrapped, a lazy neg or conj view resolved)."""
    if not _readable(t):
        raise ValueError(f"FP8Linear needs a strided {what} tensor with storage (not meta, sparse or nested)")
    t = t.detach()
    return _resolved(t if type(t) is Tensor else t.as_subclass(Tensor))


_LOAD_STATE_DICT = nn.Module.load_state_dict.__code__


def _requested_strict() -> bool:
    """The ``strict`` argument of the enclosing ``nn.Module.load_state_dict`` call (``True`` without one).

    PyTorch passes ``strict=True`` to every ``_load_from_state_dict`` and applies the caller's flag only after
    every module has loaded, so a layer that must stay unchanged when a strict load raises reads the flag here."""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code is _LOAD_STATE_DICT:
            return bool(frame.f_locals.get("strict", True))
        frame = frame.f_back
    return True


def _span(t: Tensor) -> tuple:
    """(device, first byte, end byte) of the storage a strided tensor can read, from its sizes and strides
    (metadata only; a padded or transposed view spans more than ``numel`` elements)."""
    low = high = 0
    for size, stride in zip(t.shape, t.stride()):
        reach = (size - 1) * stride
        low, high = (low + reach, high) if reach < 0 else (low, high + reach)
    start, size = t.data_ptr(), t.element_size()
    return t.device, start + low * size, start + (high + 1) * size


def _storage_view(t: Tensor) -> tuple[Tensor, Tensor, bool] | None:
    """Contiguous uint8 view of the storage byte span ``t`` reads, a copy of those bytes, and whether writing
    them back needs ``torch.inference_mode`` (works for ``expand()`` / overlapping views, subclasses,
    ``Parameter``s, and inference tensors)."""
    if not _readable(t) or t.numel() == 0:
        return None
    is_inf = bool(t.is_inference())
    base = t.detach()
    if type(base) is not Tensor:
        base = base.as_subclass(Tensor)
    st = base.untyped_storage()
    if st.nbytes() == 0:
        return None
    low = high = 0
    for size, stride in zip(base.shape, base.stride()):
        reach = (size - 1) * stride
        low, high = (low + reach, high) if reach < 0 else (low, high + reach)
    es = base.element_size()
    start = base.storage_offset() * es + low * es
    nbytes = (high - low + 1) * es
    with torch.inference_mode(is_inf), torch.no_grad():  # the view is an inference tensor exactly when ``t`` is
        view = torch.empty(0, dtype=torch.uint8, device=base.device).set_(st, start, (nbytes,), (1,))
        return view, view.clone(), is_inf


def _view_meta(t: Tensor) -> tuple:
    """``(t, alias, storage, storage bytes, offset, sizes, strides, is_inference, is_leaf, requires_grad)``: what
    ``FP8Linear._restore`` needs to put ``t`` (same object) back. ``alias`` is a fresh tensor of ``t``'s class with its
    storage, view, dtype, device, neg and conj bits, inference-ness, ``requires_grad``, ``.grad`` and instance
    attributes: ``torch.utils.swap_tensors(t, alias)`` restores all of them at once on ``t``. It also keeps the
    storage alive if ``t`` is moved off it."""
    is_inf = bool(t.is_inference())
    st = t.untyped_storage()
    off, size, stride = t.storage_offset(), tuple(t.size()), tuple(t.stride())
    was_leaf = bool(t.is_leaf)
    had_grad = bool(t.requires_grad)
    saved_grad = t.grad if was_leaf else None
    with torch.inference_mode(is_inf), torch.no_grad():
        alias = torch.empty(0, dtype=t.dtype, device=t.device).set_(st, off, size, stride)
        if t.is_neg():
            alias = torch._neg_view(alias)
        if t.is_conj():
            alias = alias.conj()
        if isinstance(t, nn.Parameter):
            alias = nn.Parameter(alias, requires_grad=had_grad)
        elif had_grad:
            alias.requires_grad_(True)
        if saved_grad is not None:
            alias.grad = saved_grad
    alias.__dict__.update(t.__dict__)  # a swap moves the instance attributes too: keep ``t``'s own
    return t, alias, st, st.nbytes(), off, size, stride, is_inf, was_leaf, had_grad


def _added_entry(before: list, after: list) -> bool:
    """Whether ``after`` holds an entry not accounted for in ``before`` (multiset surplus: a new or a duplicate entry
    is ``True``; removing or reordering entries that were already there is ``False``). Tensors match by identity."""
    remaining = list(before)
    for item in after:
        for i, prev in enumerate(remaining):
            if prev is item or (not isinstance(prev, Tensor) and not isinstance(item, Tensor) and prev == item):
                remaining.pop(i)
                break
        else:
            return True
    return False


def _overlap(a, b) -> bool:
    """Two non-empty tensors with storage can read overlapping bytes of one device (metadata only)."""
    if not (_readable(a) and _readable(b)) or a.numel() == 0 or b.numel() == 0:
        return False
    (da, sa, ea), (db, sb, eb) = _span(a), _span(b)
    return da == db and sa < eb and sb < ea


def _row_major_stride(shape: tuple) -> tuple:
    stride, out = 1, []
    for size in reversed(shape):
        out.append(stride)
        stride *= max(size, 1)
    return tuple(reversed(out))


def _dtype_preserving(fn, t: Tensor) -> Tensor:
    """``fn(t)`` for an FP32 scale: a storage or device operation (``.to(device)``, ``share_memory_()``,
    ``to_empty``) applies as it is; a dtype cast (``.half()``, ``.to(torch.bfloat16)``) only moves the FP32 values
    to the device it targets. The decision reads the converted scale itself, so a callback that casts only some
    tensors (only non-empty ones, say) cannot leave a cast scale."""
    out = fn(t)
    return out if out.dtype == t.dtype else t.to(out.device)


class FP8Linear(nn.Module):
    """W8A8 ``float8_e4m3fn`` linear layer: ``forward(x) = Q(x) Q(W)^T`` on the FP8 tensor cores (BF16 out)."""

    _FP32_BUFFERS = ("weight_scale", "input_scale")
    _NAMES = ("weight_bytes", *_FP32_BUFFERS)

    def __init__(self, weight_codes: Tensor, weight_scale: Tensor, *, mode: str, input_scale: Tensor | None = None,
                 out_dtype: torch.dtype = OUT_DTYPE):
        super().__init__()
        self.mode = _mode(mode)
        weight_codes, weight_scale = _source(weight_codes, "weight code"), _source(weight_scale, "weight scale")
        input_scale = None if input_scale is None else _source(input_scale, "input scale")
        if weight_codes.dim() != 2:
            raise ValueError(f"FP8Linear needs (N, K) weight codes, not {tuple(weight_codes.shape)}")
        N, K = weight_codes.shape
        if K % 16 or N % 16:
            raise ValueError(f"the FP8 GEMM needs K and N to be multiples of 16, not ({N}, {K})")
        if weight_codes.dtype not in (FP8, torch.uint8):
            raise ValueError("FP8Linear needs float8_e4m3fn (or uint8) weight codes")
        if out_dtype not in INPUT_DTYPES:
            raise ValueError("FP8Linear writes float32, bfloat16 or float16")
        if (mode in STATIC_MODES) != (input_scale is not None):
            raise ValueError(f"{mode} {'needs' if mode in STATIC_MODES else 'has no'} input scale")
        self.in_features, self.out_features, self.out_dtype = K, N, out_dtype
        self.register_buffer("weight_bytes", weight_codes.view(torch.uint8).contiguous().clone())
        device = self.weight_bytes.device
        want = self._shapes()["weight_scale"]
        self.register_buffer("weight_scale", weight_scale.float().reshape(want).to(device).contiguous().clone())
        self.register_buffer("input_scale", None if input_scale is None else
                             input_scale.float().reshape(()).to(device).contiguous().clone())
        if not self.buffers_valid():
            raise ValueError("FP8Linear: the constructed buffers are not the layout the kernels read")

    @classmethod
    def from_weight(cls, W: Tensor, mode: str, input_scale: Tensor | None = None, **kwargs) -> "FP8Linear":
        """Round-to-nearest FP8 of an (N, K) weight (row scales for the row-wise mode, else one scale)."""
        codes, scale = quantize_weight(W, _mode(mode) in ROWWISE_MODES)
        return cls(codes, scale, mode=mode, input_scale=input_scale, **kwargs)

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str, input_scale: Tensor | None = None) -> "FP8Linear":
        if linear.bias is not None:
            raise ValueError("FP8Linear has no bias")
        return cls.from_weight(linear.weight, mode, input_scale)

    @property
    def rowwise(self) -> bool:
        return self.mode in ROWWISE_MODES

    @property
    def weight_fp8(self) -> Tensor:
        return self.weight_bytes.view(FP8)

    def _shapes(self) -> dict:
        """Expected shape of every buffer (``input_scale``: static mode only)."""
        out = {"weight_bytes": (self.out_features, self.in_features),
               "weight_scale": (self.out_features,) if self.rowwise else ()}
        if self.mode in STATIC_MODES:
            out["input_scale"] = ()
        return out

    @staticmethod
    def _dtype(name: str) -> torch.dtype:
        return torch.uint8 if name == "weight_bytes" else torch.float32

    @staticmethod
    def _alignment(name: str, shape: tuple) -> int:
        """Byte alignment of a buffer: the GEMM operands (``weight_bytes``, a row-wise ``weight_scale``) 16, a
        scalar FP32 scale its natural 4."""
        return GEMM_ALIGNMENT if name == "weight_bytes" or len(shape) else 4

    def _layout_ok(self, name: str, t, shape: tuple) -> bool:
        """``t`` is a plain contiguous row-major tensor of the buffer's dtype and shape, aligned for the kernels."""
        return (_plain(t) and t.dtype == self._dtype(name) and tuple(t.shape) == tuple(shape)
                and t.is_contiguous() and t.stride() == _row_major_stride(shape)
                and t.data_ptr() % self._alignment(name, shape) == 0)

    def _registered(self, name: str) -> bool:
        """``name`` lives in ``_buffers`` only (a persistent buffer): no attribute, ``Parameter`` or child module of
        that name hides or replaces it in attribute lookup or in the state dict."""
        return (name in self._buffers and name not in self.__dict__ and name not in self._parameters
                and name not in self._modules and name not in self._non_persistent_buffers_set)

    def _healthy(self, name: str, shape: tuple, device: torch.device | None, writable: bool = False) -> bool:
        """The buffer is a plain contiguous row-major aligned tensor of the expected dtype and shape on ``device``,
        registered and not shadowed. ``writable``: also not an inference tensor (``load_state_dict`` copies
        into it outside inference mode)."""
        t = self._buffers.get(name)
        return (self._layout_ok(name, t, shape) and not (writable and t.is_inference()) and self._registered(name)
                and (device is None or t.device == device))

    def buffers_valid(self, device: torch.device | None = None) -> bool:
        """The mode is one of ``MODES``; every buffer is the plain contiguous row-major aligned tensor that the
        kernels read, on one device (``device`` when given), registered as a buffer only (no attribute,
        ``Parameter`` or child module under its name); no two buffers overlap; a static layer has its input scale
        and a dynamic layer has the empty ``input_scale`` slot (``None``) and nothing else under that name."""
        if self.__dict__.get("mode") not in MODES:
            return False
        weight = self._buffers.get("weight_bytes")
        if not _plain(weight):
            return False
        device = weight.device if device is None else device
        shapes = self._shapes()
        if any(not self._healthy(n, s, device) for n, s in shapes.items()):
            return False
        if self.mode not in STATIC_MODES and not (self._registered("input_scale")
                                                  and self._buffers["input_scale"] is None):
            return False
        held = [self._buffers[n] for n in shapes]
        return not any(_overlap(a, b) for i, a in enumerate(held) for b in held[i + 1:])

    def _check(self, device: torch.device) -> None:
        """``buffers_valid`` as a ``RuntimeError`` before any launch (metadata only)."""
        if not self.buffers_valid(device):
            raise RuntimeError(f"FP8Linear ({self.mode}): a buffer is not the contiguous row-major tensor of the "
                               f"expected dtype and shape on {device} (reload the state dict to rebuild it)")

    def _apply(self, fn, recurse=True):
        # ``model.to(torch.bfloat16)`` must not cast the FP32 scales, while device and storage operations
        # (``.to(device)``, ``share_memory_()``, ``to_empty``) apply to them as to the uint8 weight bytes. A failed
        # conversion restores every registration.
        scales = {id(t) for n in self._FP32_BUFFERS if isinstance(t := self._buffers.get(n), Tensor)}
        saved = dict(self._buffers), dict(self._parameters)
        try:
            return super()._apply(lambda t: _dtype_preserving(fn, t) if id(t) in scales else fn(t), recurse)
        except BaseException:
            for registry, held in zip((self._buffers, self._parameters), saved):
                registry.clear()
                registry.update(held)
            raise

    def _device(self, incoming: dict) -> torch.device:
        """The layer's device: that of ``weight_bytes``, else of a surviving scale, else of the incoming tensors,
        else the CPU (a meta, sparse or nested tensor has no storage to follow)."""
        shapes = self._shapes()
        names = ("weight_bytes", *(n for n in self._FP32_BUFFERS if n in shapes))
        for t in (*(self._buffers.get(n) for n in names), *incoming.values()):
            if _readable(t):
                return t.device
        return torch.device("cpu")

    def _surviving(self, name: str):
        """The current values of a buffer that a load does not replace: the tensor in ``_buffers``, else one a
        ``Parameter`` or attribute holds under the name (``None`` when nothing readable is there)."""
        for registry in (self._buffers, self._parameters, self.__dict__):
            t = registry.get(name)
            if _readable(t):
                return t
        return None

    def _plan(self, incoming: dict, assign: bool, where: str) -> tuple[dict, dict, torch.device]:
        """The complete buffer set after a load, decided before any change: ``final`` maps every buffer to the
        tensor it keeps or is assigned (``None``: fresh storage on the device) and ``sources`` to the values
        copied into it. Raises ``ValueError`` when the set cannot be built value for value."""
        shapes = self._shapes()
        device = next(iter(incoming.values())).device if assign and incoming else self._device(incoming)
        final = {n: incoming[n] for n in shapes if assign and n in incoming}
        sources = {}
        for name, shape in shapes.items():
            if name in final:
                continue
            current = self._buffers.get(name)
            keep = (self._healthy(name, shape, device, writable=True)
                    and not any(_overlap(current, t) for t in final.values() if t is not None))
            final[name] = current if keep else None
            if name in incoming:
                sources[name] = incoming[name]
            elif not keep:  # an omitted key (strict=False): rebuild the current values in fresh storage
                old = self._surviving(name)
                if old is None or old.dtype != self._dtype(name) or old.numel() != math.prod(shape):
                    raise ValueError(f"{where}: {name} is not in the state dict and its current buffer cannot be "
                                     "rebuilt value for value (missing, meta, sparse, nested, or another dtype or "
                                     "size); load a state dict that holds it")
                sources[name] = old.detach().reshape(shape)
        if assign:
            kept = [self._surviving(n) for n in shapes if n not in incoming]
            if any(_overlap(incoming[n], k) for n in incoming for k in kept):
                raise ValueError(f"{where}: assign=True would install a buffer that shares storage with a buffer "
                                 "the load keeps; load with assign=False to copy it")
        return final, sources, device

    def _commit(self, final: dict, sources: dict, device: torch.device) -> None:
        """Install a ``_plan``: copy the sources (a source that overlaps a kept buffer is copied aside first, so a
        swap of two buffers loads both), then register every buffer under its name only. A dynamic layer keeps the
        empty ``input_scale`` slot."""
        shapes = self._shapes()
        kept = [t for t in final.values() if t is not None]
        sources = {n: s.detach().clone() if any(_overlap(s, k) for k in kept) else s for n, s in sources.items()}
        staged = {n: torch.empty(s, dtype=self._dtype(n), device=device) if final[n] is None else final[n]
                  for n, s in shapes.items()}
        order = sorted(sources, key=lambda n: final[n] is not None)  # fresh storage first, live buffers last
        with torch.no_grad():
            for name in order:
                staged[name].copy_(sources[name])
        for name in self._NAMES:
            self.__dict__.pop(name, None)
            self._parameters.pop(name, None)
            self._modules.pop(name, None)
            self._non_persistent_buffers_set.discard(name)
        self._buffers.update(staged)
        if self.mode not in STATIC_MODES:
            self._buffers["input_scale"] = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        """The ``load_state_dict`` contract of the module docstring: run the load pre-hooks, validate every key,
        then (strict) refuse an incompatible schema without any change, else plan the complete buffer set and
        install it.

        A pre-hook that adds an error (``load_state_dict`` raises whenever ``error_msgs`` is non-empty, strict or
        not) leaves the layer untouched; so does, under a strict load, a hook that adds a missing or unexpected key.
        Only added entries count (a new one or a duplicate): a hook that removes or reorders entries that were
        already in the lists (an earlier sibling module's) does not veto this layer."""
        errors_before, missing_before, unexpected_before = list(error_msgs), list(missing_keys), list(unexpected_keys)
        for hook in self._load_state_dict_pre_hooks.values():  # as nn.Module: a hook may migrate old keys first
            hook(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        if _added_entry(errors_before, error_msgs):  # a hook reported a new error: load_state_dict raises
            return
        hook_incompat = _added_entry(missing_before, missing_keys) or _added_entry(unexpected_before, unexpected_keys)
        _mode(self.mode)
        where = f"FP8Linear ({self.mode}) at {prefix!r}"
        assign = bool(local_metadata.get("assign_to_params_buffers", False))
        shapes = self._shapes()
        incoming = {n: state_dict[prefix + n] for n in shapes if prefix + n in state_dict}
        for name, value in incoming.items():
            shape = shapes[name]
            if isinstance(value, Tensor) and not _readable(value):  # checked first: a nested tensor has no shape
                raise ValueError(f"{where}: {name} is a meta, sparse or nested tensor (no values to load)")
            if not isinstance(value, Tensor) or value.dtype != self._dtype(name) or tuple(value.shape) != shape:
                raise ValueError(f"{where}: {name} must be {self._dtype(name)} {shape}, not "
                                 f"{getattr(value, 'dtype', type(value))} {tuple(getattr(value, 'shape', ()))} "
                                 "(no silent cast of FP8 bytes or scales)")
        if assign:
            values = list(incoming.values())
            bad = [n for n, v in incoming.items() if not self._layout_ok(n, v, shapes[n])]
            if bad or len({v.device for v in values}) > 1 or any(
                    _overlap(a, b) for i, a in enumerate(values) for b in values[i + 1:]):
                raise ValueError(f"{where}: assign=True needs plain contiguous row-major, aligned, non-overlapping "
                                 f"buffers on one device (not {bad or 'these'}); load with assign=False to copy them")
        others = self._other_state()
        given = {n: state_dict[prefix + n] for n in others if prefix + n in state_dict}
        for name, value in given.items():  # PyTorch's shape rule for the persistent state of a subclass
            if not (_readable(value) and tuple(value.shape) == tuple(others[name].shape)):
                raise ValueError(f"{where}: {name} must be a tensor of shape {tuple(others[name].shape)}, not "
                                 f"{getattr(value, 'dtype', type(value))} {tuple(getattr(value, 'shape', ()))}")
        extra = prefix + nn.modules.module._EXTRA_STATE_KEY_SUFFIX
        has_extra = type(self).set_extra_state is not nn.Module.set_extra_state

        def expected(key: str) -> bool:  # the key rule of nn.Module._load_from_state_dict
            if key == extra:
                return has_extra
            local = key[len(prefix):]
            head, dot, _ = local.partition(".")
            return head in self._modules if dot else local in shapes or local in others

        missing = [prefix + n for n in (*shapes, *others) if n not in incoming and n not in given] + (
            [extra] if has_extra and extra not in state_dict else [])
        unexpected = [k for k in state_dict if k.startswith(prefix) and not expected(k)]
        if missing or unexpected or hook_incompat:
            missing_keys.extend(missing)
            unexpected_keys.extend(unexpected)
            if strict and _requested_strict():  # load_state_dict raises; nothing has changed
                return
        final, sources, device = self._plan(incoming, assign, where)
        full_state = has_extra and extra in state_dict
        # A step after the first write can still raise (a subclass's state, ``set_extra_state``): keep what is
        # needed to put the layer back, so a failed load leaves it as it was (registrations, values, pointers).
        rollback = self._snapshot(final, sources, given, assign, full_state=full_state) if given or full_state else None
        if not assign and (sources or given):
            dests = ([t for t in final.values() if t is not None]
                     + [self._parameters[n] if n in self._parameters else self._buffers[n] for n in given])
            sources = {n: s.detach().clone() if any(_overlap(s, d) for d in dests) else s for n, s in sources.items()}
            given = {n: v.detach().clone() if any(_overlap(v, d) for d in dests) else v for n, v in given.items()}
        try:
            self._commit(final, sources, device)
            self._load_other_state(given, assign)
            if full_state:
                self.set_extra_state(state_dict[extra])
        except BaseException as error:
            if rollback is not None:
                try:
                    self._restore(rollback)
                except Exception as undo:  # never replace the caller's error with a rollback error
                    error.add_note(f"{where}: the rollback after this error was incomplete: {undo!r}")
            raise

    def _other_state(self) -> dict:
        """The persistent parameters and buffers of a subclass besides the FP8 buffers (``nn.Module`` saves and
        loads them under their names)."""
        out = {n: p for n, p in self._parameters.items() if p is not None and n not in self._NAMES}
        out.update({n: b for n, b in self._buffers.items() if b is not None and n not in self._NAMES
                    and n not in self._non_persistent_buffers_set})
        return out

    def _load_other_state(self, given: dict, assign: bool) -> None:
        """Load a subclass's own parameters and buffers as ``nn.Module`` does: copied in place, or (``assign``)
        installed, a ``Parameter`` keeping the destination's ``requires_grad``."""
        for name, value in given.items():
            if name in self._parameters:
                old = self._parameters[name]
                if assign:
                    if isinstance(value, nn.Parameter):
                        value.requires_grad_(old.requires_grad)
                        self._parameters[name] = value
                    else:
                        self._parameters[name] = nn.Parameter(value, requires_grad=old.requires_grad)
                else:
                    with torch.no_grad():
                        old.copy_(value)
            elif assign:
                self._buffers[name] = value
            else:
                with torch.no_grad():
                    self._buffers[name].copy_(value)

    def _snapshot(self, final: dict, sources: dict, given: dict, assign: bool, *, full_state: bool = False) -> tuple:
        """Instance attributes, registries, the full tensor state (``_view_meta``: storage binding and size, view
        metadata, inference-ness, leaf status, ``requires_grad``, ``.grad``) of every plain buffer and parameter and,
        with ``assign``, of the incoming tensors the load installs, readable destination/subclass storage byte spans
        (with ``full_state``: every buffer and parameter, including non-persistent, ``expand()`` / strided and
        inference-mode ones, and the installed incoming tensors), and ``requires_grad`` of the remaining leaves
        (``Tensor`` subclasses, which ``_view_meta`` does not cover)."""
        buffers = dict(self._buffers)
        parameters = dict(self._parameters)
        non_persistent = set(self._non_persistent_buffers_set)
        modules = dict(self._modules)
        attrs = dict(self.__dict__)
        installed = ([t for t in (*final.values(), *given.values()) if t is not None]
                     if assign and (full_state or given) else [])
        targets = [final[n] for n in sources if final[n] is not None]
        if full_state:
            targets.extend(t for t in (*buffers.values(), *parameters.values(), *installed) if t is not None)
        elif not assign:
            targets.extend(parameters[n] if n in parameters else buffers[n] for n in given)
        seen, values = {}, []
        for t in targets:
            entry = _storage_view(t)
            if entry is None:
                continue
            view, saved, is_inf = entry
            key = (view.device, view.data_ptr(), view.numel())
            if key in seen:
                idx = seen[key]
                if is_inf and not values[idx][2]:
                    values[idx] = (values[idx][0], values[idx][1], True)
            else:
                seen[key] = len(values)
                values.append((view, saved, is_inf))
        seen_meta, meta = set(), []
        for t in (*buffers.values(), *parameters.values(), *installed):
            if _readable(t) and type(t) in (Tensor, nn.Parameter) and id(t) not in seen_meta:
                seen_meta.add(id(t))
                meta.append(_view_meta(t))
        seen_params, param_grads = set(seen_meta), []
        for p in (*(v for v in given.values() if assign and isinstance(v, nn.Parameter)),
                  *(t for t in (*buffers.values(), *parameters.values())
                    if full_state and isinstance(t, Tensor) and t.is_leaf)):
            if id(p) not in seen_params:
                seen_params.add(id(p))
                param_grads.append((p, p.requires_grad))
        return (buffers, parameters, non_persistent, modules, attrs), meta, values, param_grads

    def _restore(self, snapshot: tuple) -> None:
        """Undo a failed load: registries, then each tensor's storage size and full state (``_restore_tensor``),
        then the saved bytes, then ``requires_grad`` of the remaining leaves. A tensor that cannot be restored does
        not stop the others; it is raised at the end, and the caller adds it to the original error as a note."""
        (buffers, parameters, non_persistent, modules, attrs), meta, values, param_grads = snapshot
        self.__dict__.clear()
        self.__dict__.update(attrs)
        for registry, held in ((self._buffers, buffers), (self._parameters, parameters), (self._modules, modules)):
            registry.clear()
            registry.update(held)
        self._non_persistent_buffers_set.clear()
        self._non_persistent_buffers_set.update(non_persistent)
        failed = []
        for t, alias, st, nbytes, off, size, stride, is_inf, was_leaf, had_grad in meta:
            try:
                self._restore_tensor(t, alias, st, nbytes, off, size, stride, is_inf, was_leaf, had_grad)
            except Exception as error:  # restore the other tensors, then report this one
                failed.append(error)
        for view, saved, is_inf in values:
            with torch.inference_mode(is_inf), torch.no_grad():
                if not torch.equal(view, saved):
                    view.copy_(saved)
        for p, req in param_grads:
            if p.requires_grad != req:
                with torch.inference_mode(p.is_inference()):
                    p.requires_grad_(req)
        if failed:
            raise RuntimeError(f"could not restore {len(failed)} tensor(s): {failed!r}")

    @staticmethod
    def _restore_tensor(t, alias, st, nbytes, off, size, stride, is_inf, was_leaf, had_grad) -> None:
        """Put one ``_view_meta`` tensor back. A changed leaf takes the saved alias's ``TensorImpl``
        (``torch.utils.swap_tensors``: one atomic step, the same object and the pointer of the saved view). A
        non-leaf, or a leaf whose ``TensorImpl`` has another owner (a live view of it, a weakref), is put back step by
        step in place: detached, rebound (``.data =`` also restores dtype, device and inference-ness; ``set_`` the
        view), then ``requires_grad`` and ``.grad``."""
        if st.nbytes() != nbytes:  # a shrunk (``resize_(0)``) or grown (``resize_(8192)``) storage: its old size
            with torch.inference_mode(is_inf), torch.no_grad():
                st.resize_(nbytes)
        with torch.inference_mode(False), torch.no_grad():
            bound = _readable(t) and ((t.dtype, t.device, t.is_neg(), t.is_conj())
                                      == (alias.dtype, alias.device, alias.is_neg(), alias.is_conj()))
            view_ok = bound and (t.untyped_storage().data_ptr() == st.data_ptr() and t.storage_offset() == off
                                 and tuple(t.size()) == size and tuple(t.stride()) == stride)
            if view_ok and t.is_inference() == is_inf and (not was_leaf or (
                    t.is_leaf and t.requires_grad == had_grad and t.grad is alias.grad)):
                return
            if was_leaf:
                try:
                    torch.utils.swap_tensors(t, alias)
                    return
                except Exception:  # another owner holds t's TensorImpl, or an inference leaf: put it back in place
                    pass
            if was_leaf and t.requires_grad and not (had_grad and t.is_leaf):
                with torch.inference_mode(t.is_inference()):  # no requires_grad (``.data =`` of an integer dtype)
                    t.requires_grad_(False) if t.is_leaf else t.detach_()  # a non-leaf becomes a leaf again
            if not bound or t.is_inference() != is_inf:
                t.data = alias
            elif not view_ok:
                with torch.inference_mode(t.is_inference()):
                    t.set_(st, off, size, stride)
            if was_leaf:
                if t.requires_grad != had_grad:
                    with torch.inference_mode(t.is_inference()):
                        t.requires_grad_(had_grad)
                if t.grad is not alias.grad:
                    t.grad = alias.grad

    def quantize_input(self, x2: Tensor) -> tuple[Tensor, Tensor]:
        return quantize_activation(x2, self.mode, self.input_scale)

    def forward(self, x: Tensor) -> Tensor:
        # Metadata guards first: a reshape of a non-contiguous input would copy before a damaged layer is refused.
        if not isinstance(x, Tensor) or not x.is_cuda or x.dtype not in INPUT_DTYPES:
            raise ValueError("FP8Linear needs a CUDA float32, bfloat16 or float16 input")
        if x.dim() < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"FP8Linear needs an input of shape (..., {self.in_features}), not {tuple(x.shape)}")
        self._check(x.device)
        x = _resolved(x)
        lead = x.shape[:-1]
        rows = math.prod(lead)
        if rows == 0 or self.in_features == 0 or self.out_features == 0:  # an empty sum: zeros, no GEMM
            return x.new_zeros((*lead, self.out_features), dtype=self.out_dtype)
        x2 = x.reshape(rows, self.in_features)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        a, scale_a = quantize_activation(x2, self.mode, self.input_scale)
        scale_b = self.weight_scale.view(1, self.out_features) if self.rowwise else self.weight_scale
        out = torch._scaled_mm(a, self.weight_fp8.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=self.out_dtype)
        return out.reshape(*lead, self.out_features)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}"


class EmulatedFP8Linear(nn.Module):
    """FP32 emulation of an ``FP8Linear``: the same codes and scales (PyTorch reference quantizer), an FP32
    GEMM of the dequantized operands, rounded to the layer's output dtype; no FP8 hardware. The dequantized
    weight is computed from ``layer`` at every call, so a later ``layer.load_state_dict`` is followed."""

    def __init__(self, layer: FP8Linear):
        super().__init__()
        self.layer = layer

    @property
    def weight_values(self) -> Tensor:
        """FP32 (N, K) dequantized weight of the current ``layer`` buffers."""
        return dequantized(self.layer.weight_fp8, self.layer.weight_scale, self.layer.rowwise)

    def forward(self, x: Tensor) -> Tensor:
        layer = self.layer
        if not isinstance(x, Tensor) or x.dim() < 1 or x.shape[-1] != layer.in_features:
            raise ValueError(f"EmulatedFP8Linear needs an input of shape (..., {layer.in_features}), not "
                             f"{tuple(getattr(x, 'shape', ()))}")
        layer._check(x.device)
        lead = x.shape[:-1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            x2 = x.reshape(math.prod(lead), layer.in_features)
            codes, scale = quantize_activation_ref(x2, layer.mode, layer.input_scale)
            values = dequantized(codes, scale, layer.rowwise)
            return (values @ self.weight_values.T).to(layer.out_dtype).reshape(*lead, layer.out_features)


# ======================================================================================
# Model-level helpers
# ======================================================================================
def fp8_layers(linears: dict[str, nn.Linear], mode: str, input_scales: dict[str, Tensor] | None = None) -> dict:
    """``blocks.i.kind`` -> ``FP8Linear`` of every BF16 linear (static mode: its calibrated input scale)."""
    static = _mode(mode) in STATIC_MODES
    if static and (input_scales is None or not set(linears) <= set(input_scales)):
        raise ValueError("the static FP8 mode needs an input scale for every layer")
    return {n: FP8Linear.from_linear(m, mode, input_scales[n] if static else None) for n, m in linears.items()}


@torch.no_grad()
def calibrate_input_amax(model, names: list[str], windows, batch: int, device) -> dict[str, Tensor]:
    """FP32 amax of the input of every layer in ``names`` over calibration windows (forward pre-hooks;
    inference mode, no autocast: the scored forward of a BF16-cast model)."""
    import numpy as np

    modules = dict(model.named_modules())
    amax = {n: torch.zeros((), dtype=torch.float32, device=device) for n in names}

    def hook(name):
        def record(module, inputs):
            amax[name] = torch.maximum(amax[name], inputs[0].detach().float().abs().amax())
        return record

    handles = [modules[n].register_forward_pre_hook(hook(n)) for n in names]
    try:
        with torch.inference_mode():
            for first in range(0, len(windows), batch):
                model(torch.from_numpy(np.asarray(windows[first:first + batch], dtype=np.int64)).to(device))
    finally:
        for handle in handles:
            handle.remove()
    return {n: a.clone() for n, a in amax.items()}


def _slots(block) -> list:
    """The modules in the five block-linear slots of a plain block or of a ``sel.SharedMLPBlock``."""
    if isinstance(block, sel.SharedMLPBlock):
        return [block.qkv, block.out, block.down]  # gate and up of a shared block are NVFP4 by construction
    return [getattr(block, kind, None) for kind in sel.LINEAR_KINDS]


def module_census(model) -> dict:
    """``sel.module_census`` with the FP8 slots counted: ``fp8_modules`` (valid ``FP8Linear``) and
    ``fp8_emulated_modules``; an invalid ``FP8Linear`` stays in ``other_modules`` (where ``sel`` puts every
    module it does not know). ``fp8_modes`` counts the valid FP8 modules per mode."""
    counts = sel.module_census(model)
    valid = emulated = 0
    modes = dict.fromkeys(MODES, 0)
    for block in model.blocks:
        for m in _slots(block):
            if isinstance(m, FP8Linear) and m.buffers_valid():
                valid += 1
                modes[m.mode] += 1
            elif isinstance(m, EmulatedFP8Linear):
                emulated += 1
    counts["other_modules"] -= valid + emulated
    return {**counts, "fp8_modules": valid, "fp8_emulated_modules": emulated, "fp8_modes": modes}


__all__ = ["FP8Linear", "EmulatedFP8Linear", "quantize_activation", "quantize_activation_ref", "quantize_weight",
           "static_scale", "dequantized", "scale_of", "codes_of", "fp8_layers", "calibrate_input_amax",
           "module_census", "quantizer_plan", "row_plan", "tensor_plan", "MODES", "ROWWISE", "TENSOR_DYN",
           "TENSOR_STATIC", "FP8", "FP8_MAX", "MIN_AMAX", "KERNEL_NAMES", "KERNELS_PER_MODE", "CENSUS_KEYS",
           "GEMM_ALIGNMENT", "static_input_scale"]
