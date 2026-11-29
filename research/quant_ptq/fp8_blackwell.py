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
    ``torch._scaled_mm`` reads ``weight_bytes`` through ``.t()`` as a column-major (K, N) operand and the Triton
    quantizer reads ``input_scale`` through a raw pointer, so every buffer must be a plain dense ``Tensor`` in
    contiguous row-major storage. ``forward`` raises ``RuntimeError`` before any launch when a buffer has another
    dtype, shape, stride or device, is a view with a conj or neg bit, a ``Tensor`` subclass, or is shadowed by a
    plain attribute (metadata checks only: no kernel, no allocation, no synchronization). ``buffers_valid`` is
    the same check as a Boolean (``module_census`` counts only valid modules).

``.to()`` and ``load_state_dict``
    The FP32 scales stay FP32 under ``.bfloat16()`` / ``.half()`` / ``.to(dtype)`` and follow the device of
    ``weight_bytes``. ``load_state_dict`` checks the dtype and shape of every incoming buffer first and raises
    ``ValueError`` before any buffer changes (a silent cast of FP8 bytes or of a scale would change the layer).
    It then repairs every buffer that cannot be written in place (another layout, a subclass, an inference
    tensor, a shadowing attribute, another device than ``weight_bytes``) with a fresh contiguous tensor, and
    copies into the healthy buffers in place: a CUDA graph captured before the load replays the loaded values
    bit for bit, and only repaired buffers get new storage. ``assign=True`` and device moves replace storage:
    capture again.

Every launch runs on the current stream without a host synchronization or a device-to-host copy, so the
module is CUDA-graph capturable. Warm up each shape eagerly once before capture (the first call compiles the
Triton kernels). The module keeps no tensor between calls, so concurrent calls on several streams are safe.
"""

from __future__ import annotations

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
    power-of-two divisor up to 512 columns (512 with masking when that needs more than 64 chunks)."""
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
    most ``MAX_PARTIALS`` partials, and the code pass over chunks of 1, 2 or 4 blocks by input size."""
    blocks = triton.cdiv(numel, TENSOR_BLOCK)
    amax_chunk = triton.next_power_of_2(triton.cdiv(blocks, MAX_PARTIALS)) * TENSOR_BLOCK
    quant_chunk = (1 if numel <= 1 << 21 else 2 if numel <= 1 << 23 else 4) * TENSOR_BLOCK
    return {"block": TENSOR_BLOCK, "amax_chunk": amax_chunk, "amax_programs": triton.cdiv(numel, amax_chunk),
            "quant_chunk": quant_chunk, "quant_programs": triton.cdiv(numel, quant_chunk), "warps": 4}


def quantizer_plan(M: int, K: int, mode: str) -> dict:
    """Launches of the activation quantizer of one (M, K) input."""
    if mode == ROWWISE:
        return {"mode": mode, "launches": 1, "row": row_plan(M, K)}
    _mode(mode)
    return {"mode": mode, "launches": 2 if mode == TENSOR_DYN else 1, "tensor": tensor_plan(M * K)}


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown FP8 mode {mode!r} (one of {MODES})")
    return mode


def quantize_activation(x2: Tensor, mode: str, input_scale: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """E4M3 codes (M, K) and the FP32 scale ((M, 1) row-wise, () per tensor) of a contiguous (M, K) input.

    ``input_scale`` (static mode only): the FP32 () scale, read on the device (no synchronization).
    """
    _mode(mode)
    if x2.dim() != 2 or not x2.is_cuda or x2.dtype not in INPUT_DTYPES or not x2.is_contiguous():
        raise ValueError("the FP8 quantizer needs a contiguous 2-D CUDA float32, bfloat16 or float16 input")
    M, K = x2.shape
    q = torch.empty((M, K), dtype=FP8, device=x2.device)
    if mode == ROWWISE:
        scale = torch.empty((M, 1), dtype=torch.float32, device=x2.device)
        if M:
            p = row_plan(M, K)
            nb._launch(_fp8_row_kernel, (p["programs"], 1, 1), (x2, q, scale), (M, K, x2.stride(0)),
                       (p["rows"], p["chunk"], p["chunks"], *_CONSTANTS), p["warps"])
        return q, scale
    numel = M * K
    p = tensor_plan(max(numel, 1))
    if mode == TENSOR_STATIC:
        if input_scale is None or input_scale.dtype != torch.float32 or input_scale.numel() != 1 \
                or input_scale.device != x2.device:
            raise ValueError("the static FP8 mode needs an FP32 scalar input scale on the input's device")
        scale = input_scale.reshape(())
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
    """E4M3 codes (N, K) of ``W`` and its FP32 scale ((N,) per output row, or () per tensor)."""
    w = W.detach().float()
    scale = scale_of(w.abs().amax(dim=1)) if rowwise else scale_of(w.abs().amax())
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
def _plain(t) -> bool:
    """A plain dense ``Tensor`` (no subclass, strided, no conj or neg bit)."""
    return type(t) is Tensor and t.layout == torch.strided and not t.is_conj() and not t.is_neg()


def _row_major_stride(shape: tuple) -> tuple:
    stride, out = 1, []
    for size in reversed(shape):
        out.append(stride)
        stride *= max(size, 1)
    return tuple(reversed(out))


class FP8Linear(nn.Module):
    """W8A8 ``float8_e4m3fn`` linear layer: ``forward(x) = Q(x) Q(W)^T`` on the FP8 tensor cores (BF16 out)."""

    _FP32_BUFFERS = ("weight_scale", "input_scale")

    def __init__(self, weight_codes: Tensor, weight_scale: Tensor, *, mode: str, input_scale: Tensor | None = None,
                 out_dtype: torch.dtype = OUT_DTYPE):
        super().__init__()
        self.mode = _mode(mode)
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
        self.register_buffer("weight_bytes", weight_codes.detach().view(torch.uint8).contiguous().clone())
        device = self.weight_bytes.device
        want = self._shapes()["weight_scale"]
        self.register_buffer("weight_scale", weight_scale.detach().float().reshape(want).to(device).contiguous().clone())
        self.register_buffer("input_scale", None if input_scale is None else
                             input_scale.detach().float().reshape(()).to(device).contiguous().clone())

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

    def _healthy(self, name: str, shape: tuple, device: torch.device | None, writable: bool = False) -> bool:
        """The buffer is a plain contiguous row-major tensor of the expected dtype and shape on ``device``,
        registered and not shadowed. ``writable``: also not an inference tensor (``load_state_dict`` copies
        into it outside inference mode)."""
        t = self._buffers.get(name)
        return (_plain(t) and t.dtype == self._dtype(name) and tuple(t.shape) == tuple(shape)
                and t.is_contiguous() and t.stride() == _row_major_stride(shape)
                and not (writable and t.is_inference())
                and name not in self.__dict__ and (device is None or t.device == device))

    def buffers_valid(self, device: torch.device | None = None) -> bool:
        """Every buffer is the plain contiguous row-major tensor that the kernels read, on one device
        (``device`` when given), and a static layer has its input scale."""
        weight = self._buffers.get("weight_bytes")
        if not _plain(weight):
            return False
        device = weight.device if device is None else device
        if any(not self._healthy(n, s, device) for n, s in self._shapes().items()):
            return False
        return self.mode in STATIC_MODES or self._buffers.get("input_scale") is None

    def _check(self, device: torch.device) -> None:
        """``buffers_valid`` as a ``RuntimeError`` before any launch (metadata only)."""
        if not self.buffers_valid(device):
            raise RuntimeError(f"FP8Linear ({self.mode}): a buffer is not the contiguous row-major tensor of the "
                               f"expected dtype and shape on {device} (reload the state dict to rebuild it)")

    def _apply(self, fn, recurse=True):
        # ``model.to(torch.bfloat16)`` must not cast the FP32 scales: hold them out of ``fn`` and follow the
        # device of the (never dtype-cast) uint8 weight bytes.
        held = {n: self._buffers.pop(n) for n in self._FP32_BUFFERS if self._buffers.get(n) is not None}
        try:
            super()._apply(fn, recurse)
        finally:
            for name, value in held.items():
                self._buffers[name] = value.to(self.weight_bytes.device)
        return self

    def _repair(self) -> None:
        """Replace every buffer that cannot be written in place by a fresh contiguous tensor (same values when
        they fit) on the device of ``weight_bytes``; healthy buffers keep their storage."""
        weight = self._buffers.get("weight_bytes")
        device = weight.device if isinstance(weight, Tensor) else torch.device("cpu")
        for name, shape in self._shapes().items():
            if self._healthy(name, shape, device, writable=True):
                continue
            current = self._buffers.get(name)
            fresh = torch.zeros(shape, dtype=self._dtype(name), device=device)
            if isinstance(current, Tensor) and current.dtype == fresh.dtype and current.numel() == fresh.numel():
                fresh.copy_(current.detach().as_subclass(Tensor).reshape(shape))
            self.__dict__.pop(name, None)
            self._buffers.pop(name, None)
            self.register_buffer(name, fresh)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name, shape in self._shapes().items():
            value = state_dict.get(prefix + name)
            if value is None:
                continue
            if not isinstance(value, Tensor) or value.dtype != self._dtype(name) or tuple(value.shape) != shape:
                raise ValueError(f"FP8Linear ({self.mode}) at {prefix!r}: {name} must be {self._dtype(name)} "
                                 f"{shape}, not {getattr(value, 'dtype', type(value))} "
                                 f"{tuple(getattr(value, 'shape', ()))} (no silent cast of FP8 bytes or scales)")
        self._repair()  # before the copy: an inference tensor or a strided view cannot be written in place
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def quantize_input(self, x2: Tensor) -> tuple[Tensor, Tensor]:
        return quantize_activation(x2, self.mode, self.input_scale)

    def forward(self, x: Tensor) -> Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        if not x2.is_cuda or x2.dtype not in INPUT_DTYPES:
            raise ValueError("FP8Linear needs a CUDA float32, bfloat16 or float16 input")
        self._check(x2.device)
        if x2.shape[0] == 0:
            return x.new_empty(*lead, self.out_features, dtype=self.out_dtype)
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
    GEMM of the dequantized operands, rounded to the layer's output dtype; no FP8 hardware."""

    def __init__(self, layer: FP8Linear):
        super().__init__()
        self.layer = layer
        self.register_buffer("weight_values", dequantized(layer.weight_fp8, layer.weight_scale, layer.rowwise))

    def _apply(self, fn, recurse=True):
        held = self._buffers.pop("weight_values")
        try:
            super()._apply(fn, recurse)
        finally:
            self._buffers["weight_values"] = held.to(self.layer.weight_bytes.device)
        return self

    def forward(self, x: Tensor) -> Tensor:
        lead = x.shape[:-1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            x2 = x.reshape(-1, self.layer.in_features)
            codes, scale = quantize_activation_ref(x2, self.layer.mode, self.layer.input_scale)
            values = dequantized(codes, scale, self.layer.rowwise)
            return (values @ self.weight_values.T).to(self.layer.out_dtype).reshape(*lead, -1)


# ======================================================================================
# Model-level helpers
# ======================================================================================
def fp8_layers(linears: dict[str, nn.Linear], mode: str, input_scales: dict[str, Tensor] | None = None) -> dict:
    """``blocks.i.kind`` -> ``FP8Linear`` of every BF16 linear (static mode: its calibrated input scale)."""
    static = _mode(mode) in STATIC_MODES
    if static and (input_scales is None or set(input_scales) < set(linears)):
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
           "TENSOR_STATIC", "FP8", "FP8_MAX", "MIN_AMAX", "KERNEL_NAMES", "KERNELS_PER_MODE", "CENSUS_KEYS"]
