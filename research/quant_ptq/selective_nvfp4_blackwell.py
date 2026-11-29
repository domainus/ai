"""Selective mixed-precision NVFP4 W4A4 placement and a shared gate/up cross-block mix (sm_120; Cycle 6 C6-03).

Two model-level changes on top of the unchanged C5-03 / C6-02 kernels (``nvfp4_inference_blackwell``,
``nvfp4_small_shape_blackwell``; their bytes are pinned by the earlier validators):

Selective placement (``selective_swap`` / ``selective_restore``)
    A schedule names the block linears that stay BF16 (``blocks.i.kind``). Every other block linear runs as
    hardware NVFP4 W4A4 (``FastNVFP4Linear``, with its cross-block mix for the C6-01 wide rotations). A model
    with ``k`` retained layers launches ``5 L - k`` FP4 GEMMs and ``k`` more BF16 GEMMs per forward
    (``expected_kernels``; ``module_census`` counts the modules that are installed).

Shared gate/up mix (``SharedGateUpCrossInput`` inside ``SharedMLPBlock``)
    A Transformer MLP block computes ``down(silu(gate(h)) * up(h))``: ``gate`` and ``up`` read the same
    tensor ``h``. The C6-01 / C6-02 wide path mixes it twice (one ``FastCrossInput`` per layer). The cross-block
    mix ``C`` depends on the width only, so ``C h`` is the same FP32 tensor for both layers. The shared module
    computes it once and feeds both ``FastNVFP4Linear`` layers: one ``cross_mix`` kernel launch less per MLP
    block (12 per 12-layer forward). It inherits ``FastCrossInput.mixed``, so the mixed FP32 bits are those of
    the unshared path by construction (the tests and the C6-03 benchmark check the outputs bit for bit).

Ownership of the mix (schema v2, after the GPT 6.2 Astra audit of v1)
    ``SharedGateUpCrossInput.forward(x)`` returns the pair ``(gate(C x), up(C x))``. The mixed tensor is a local
    variable of that one call. The module keeps no tensor and no counter between calls, so an in-place change of
    ``x`` after a call, forwards on several CUDA streams or threads, and an exception inside ``gate`` cannot
    leave or reuse a stale mix. The v1 design (a ``gate`` slot that kept ``(x, C x)`` for a later ``up`` slot)
    is removed. ``SharedMLPBlock`` wraps one ``harness_tier2_lm.Block`` and calls the pair once per forward.

Sharing contract inside one call (schema v3, after the Astra audit of v2; ``SHARING_CONTRACT``)
    Without hooks, one call gives the same tensor ``C x`` to ``gate`` and to ``up``. This is correct for a pure
    ``gate`` layer (``FastNVFP4Linear`` or ``nn.Linear``): its ``forward`` changes neither its input (the mixed
    tensor) nor ``x`` in place. A forward hook or forward pre-hook can change them. When one is registered on
    ``gate``, on a submodule of ``gate``, or globally, the call computes a fresh mix of ``x`` for ``up`` after
    ``gate`` has returned (one more ``cross_mix`` launch, as the unshared path). Both outputs then equal one
    ``FastCrossInput`` per layer bit for bit, also when the hook negates its input (``inputs[0].neg_()``) or
    changes ``x`` (the block activation ``h``) in place. A custom ``gate`` module whose ``forward`` changes its
    input in place without a hook is outside the contract.

Kernel order (schema v3)
    ``SharedMLPBlock`` asks the pair for ``silu(gate(C h))`` (``silu_gate=True``). The pair launches SiLU as
    soon as ``gate`` returns, before the kernels of ``up``: the launch order of ``Block.forward``
    (``gate -> silu -> up -> mul -> down``) without the second mix. The v2 block launched SiLU after ``up``.

Buffer layout (schema v4, after the Astra re-check of v3)
    The fused ``cross_mix`` kernel reads ``h`` and ``mix`` through raw pointers: ``h[a, c]`` at
    ``h_ptr + a * groups + c`` and ``mix[i, j]`` at ``m_ptr + i * blocks + j``. Both matrices must therefore be
    plain FP32 tensors in contiguous row-major storage. A padded, transposed or row-strided view (and a negated
    view) has the same logical values and gives other outputs. Three guards (``_row_major``): ``module_census``
    counts a shared pair and an unshared ``FastCrossInput`` only when every derived buffer has that layout;
    ``SharedGateUpCrossInput.mixed`` raises ``RuntimeError`` before the kernel launch when ``h`` or ``mix`` has
    another layout or ``mix`` is missing (Python checks only: no kernel, no allocation); and the refresh after
    every ``load_state_dict`` replaces a buffer with another layout by a contiguous one.

Deployment scope
    Qualified: eager forwards and CUDA-graph capture and replay. ``torch.compile(fullgraph=True)`` traces a
    ``SharedGateUpCrossInput(exact=True)`` around ``nn.Linear`` layers without a graph break (the module has no
    Python state to guard). Full-graph compilation of the native ``FastNVFP4Linear`` path (Triton launches and
    direct cuBLASLt calls) is not qualified: Dynamo cannot trace it. Default ``torch.compile`` runs that path
    through graph breaks.

State dict
    A shared block and an unshared block have different ``state_dict`` layouts
    (``blocks.i.gate_up.{layer,up}.*`` and ``blocks.i.gate_up.cross_signature`` against
    ``blocks.i.{gate,up}.layer.*``): load a checkpoint into a model with the same placement.
"""

from __future__ import annotations

import contextlib
import hashlib
import struct
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules import module as _nn_module

from research.polar_opt import harness_tier2_lm as lm
from research.quant_ptq import bench_nvfp4_e2e as e2e
from research.quant_ptq import micro_rotated_ptq as q
from research.quant_ptq import nvfp4_inference_blackwell as nb
from research.quant_ptq import nvfp4_small_shape_blackwell as fs
from research.quant_ptq import rotated_qat as rq

LINEAR_KINDS = q.LINEAR_KINDS
SHARED_KINDS = ("gate", "up")  # the two block linears that read the same MLP input
CENSUS_KEYS = ("nvfp4_modules", "bf16_block_linears", "cross_mix_modules", "shared_gate_up_modules",
               "emulated_modules", "other_modules")
COMPILE_QUALIFICATION = (
    "eager and CUDA-graph deployment are qualified; torch.compile(fullgraph=True) is qualified only for "
    "SharedGateUpCrossInput(exact=True) around nn.Linear layers; full-graph compilation of the native "
    "FastNVFP4Linear path (Triton launches, direct cuBLASLt) is not qualified")
SHARING_CONTRACT = (
    "Without hooks, one call of SharedGateUpCrossInput computes one mix C x and gives the same tensor to gate and "
    "up. This assumes a pure gate layer (FastNVFP4Linear or nn.Linear): its forward() changes neither its input "
    "(the mixed tensor) nor x in place. With a forward hook or forward pre-hook on gate, on a submodule of gate, or "
    "registered globally, the call computes a fresh mix of x for up after gate has returned: both outputs then "
    "equal one FastCrossInput per layer bit for bit, also when the hook negates its input (inputs[0].neg_()) or "
    "changes x (the block activation h) in place. A custom gate module whose forward() changes its input in place "
    "without a hook is outside this contract.")
# Dtype of every derived buffer (``module_census`` checks them against the cross-block mix of the module).
BUFFER_DTYPES = {"h": torch.float32, "mix": torch.float32, "cross_signature": torch.uint8}


def layer_names(layers: int) -> list[str]:
    """``blocks.i.kind`` of every block linear, in forward order."""
    return [f"blocks.{i}.{kind}" for i in range(layers) for kind in LINEAR_KINDS]


def _same_mix(a: rq.CrossMix, b: rq.CrossMix) -> bool:
    if a is b:
        return True
    if (a.n, a.block) != (b.n, b.block) or (a._mix is None) != (b._mix is None):
        return False
    return a._mix is None or torch.equal(a._mix, b._mix)


def cross_signature(cross: rq.CrossMix) -> Tensor:
    """SHA-256 of ``(n, block, has_mix, FP32 bytes of the block mix)`` as 32 ``uint8`` values (CPU)."""
    has_mix = cross._mix is not None
    digest = hashlib.sha256(struct.pack("<qq?", cross.n, cross.block, has_mix))
    if has_mix:
        digest.update(cross._mix.float().contiguous().cpu().numpy().tobytes())
    return torch.frombuffer(bytearray(digest.digest()), dtype=torch.uint8).clone()


def mix_matrices(cross: rq.CrossMix) -> dict[str, Tensor | None]:
    """``h`` and ``mix`` of a ``FastCrossInput`` for ``cross`` (FP32, CPU), as its ``__init__`` builds them."""
    groups = cross.block // 16
    h = q.fwht(torch.eye(groups, dtype=torch.float64), groups).float().contiguous()
    return {"h": h, "mix": None if cross._mix is None else cross._mix.float().contiguous()}


def _row_major(t, stride: tuple[int, ...]) -> bool:
    """``t`` is a plain dense ``Tensor`` in contiguous row-major storage with ``stride``, not a conj or neg view.

    The layout that the fused ``cross_mix`` kernel assumes for ``h`` and ``mix`` (it reads them through raw
    pointers). A view with another stride holds the same logical values at other addresses.
    """
    return (type(t) is Tensor and t.layout == torch.strided and t.is_contiguous() and t.stride() == tuple(stride)
            and not t.is_conj() and not t.is_neg())


def _mixing_cross(m) -> bool:
    """``m`` holds a mixing ``rotated_qat.CrossMix`` and a Boolean ``exact`` flag, as ``FastCrossInput`` builds them."""
    cross = getattr(m, "cross", None)
    return isinstance(cross, rq.CrossMix) and not cross.identity and isinstance(getattr(m, "exact", None), bool)


def _infer_device(gate: nn.Module, up: nn.Module, buffers: Iterable[Tensor | None] = ()) -> torch.device | None:
    """The one device of the parameters and buffers of ``gate`` and ``up``.

    ``buffers`` (the owner's own buffers) decide only when neither layer holds a tensor. ``ValueError`` when
    the layers are on different devices; ``None`` when nothing holds a tensor.
    """
    found = {}
    for name, layer in (("gate", gate), ("up", up)):
        devices = {t.device for t in (*layer.parameters(), *layer.buffers())}
        if len(devices) > 1:
            raise ValueError(f"the {name} layer is on several devices: {sorted(map(str, devices))}")
        found[name] = next(iter(devices), None)
    if None not in found.values() and found["gate"] != found["up"]:
        raise ValueError(f"gate and up are on different devices ({found['gate']} and {found['up']})")
    for device in found.values():
        if device is not None:
            return device
    return next((b.device for b in buffers if b is not None), None)


def _refresh_after_load(module, incompatible_keys) -> None:
    module._refresh_matrices()


class SharedGateUpCrossInput(fs.FastCrossInput):
    """One FP32 cross-block mix ``C x`` for the ``gate`` and ``up`` layers of an MLP block.

    ``forward(x) = (gate(C x), up(C x))``; ``both`` is the same method. The mix is local to the call (no state
    between calls). ``silu_gate=True`` returns ``(silu(gate(C x)), up(C x))`` and launches SiLU before the
    kernels of ``up`` (the order of ``Block.forward``). ``exact`` selects the reference mix of
    ``rotated_qat.CrossInput`` (FP32, autocast disabled for the mix only: both inner layers run in the caller's
    autocast context), as ``FastCrossInput(exact=True)``.

    Sharing contract (``SHARING_CONTRACT``). Without hooks, ``gate`` and ``up`` read the same mixed tensor: the
    ``gate`` layer must be pure (``FastNVFP4Linear`` or ``nn.Linear``: no in-place change of its input or of
    ``x``). With a forward hook or forward pre-hook on ``gate``, on a submodule of ``gate``, or a global one
    (``_has_gate_hooks``), the call computes a fresh mix of ``x`` for ``up`` after ``gate`` has returned. A hook
    that changes the mixed tensor (``inputs[0].neg_()``) or ``x`` in place then gives the outputs of the unshared
    path, bit for bit. A custom ``gate`` whose ``forward`` changes its input in place without a hook is outside
    the contract.

    Buffers. ``h`` and ``mix`` are the non-persistent FP32 matrices of ``FastCrossInput``: they stay FP32 under
    ``.bfloat16()`` / ``.half()`` / ``.to(dtype)``, follow device moves, and are rebuilt from ``cross`` after
    every ``load_state_dict`` on the device of the two layers (their parameters and buffers). The fused kernel
    reads them through raw pointers, so they must be contiguous row-major tensors: ``mixed`` raises
    ``RuntimeError`` for another layout (a padded, transposed, row-strided or negated view) and for a ``mix``
    that is missing or extra, and the rebuild after a load replaces such a buffer. ``cross_signature``
    is persistent: a state dict whose signature differs from this module's ``cross`` raises ``ValueError``
    before any buffer of this module changes, with ``strict=True`` and ``strict=False`` (a parent model may
    already have loaded earlier modules). ``strict=True`` also reports a missing signature.

    CUDA graphs. The default ``load_state_dict`` (``assign=False``) copies in place, so a graph captured before
    the load replays the loaded values. ``assign=True`` and device moves replace storage: capture again. A load
    that repairs a damaged buffer (another layout, shadowed, an inference tensor) replaces that buffer as well.
    """

    def __init__(self, gate: nn.Module, up: nn.Module, cross: rq.CrossMix, exact: bool = False,
                 up_cross: rq.CrossMix | None = None):
        super().__init__(gate, cross, exact)
        for name, layer in (("gate", gate), ("up", up)):
            n = getattr(layer, "in_features", None)
            if n != cross.n:
                raise ValueError(f"the {name} layer reads {n} inputs, the cross-block mix {cross.n}")
        if up_cross is not None and not _same_mix(cross, up_cross):
            raise ValueError("gate and up need the same cross-block mix to share it")
        self.up = up
        self.register_buffer("cross_signature", cross_signature(cross), persistent=True)
        self._refresh_matrices()  # ``FastCrossInput`` follows the first buffer of ``gate`` only
        self.register_load_state_dict_post_hook(_refresh_after_load)

    @property
    def gate(self) -> nn.Module:
        return self.layer

    def _matrices(self) -> dict[str, Tensor | None]:
        """The derived buffers of ``cross`` on the CPU (``FastCrossInput.__init__`` and the signature)."""
        return {**mix_matrices(self.cross), "cross_signature": cross_signature(self.cross)}

    def _refresh_matrices(self) -> None:
        """Rebuild ``h``, ``mix`` and the signature from ``cross`` on the device of the layers.

        A registered buffer with the right shape, dtype, device and contiguous row-major layout is overwritten
        in place (earlier CUDA-graph captures read the restored values). Any other one is replaced by a fresh
        contiguous tensor: a missing, cast or misplaced buffer, a view with another stride (padded, transposed,
        row-strided), a conj or neg view, an inference tensor (it cannot be written outside inference mode) and
        a buffer that a plain attribute of the same name shadows (the attribute is removed).
        """
        device = _infer_device(self.layer, self.up, self._buffers.values()) or torch.device("cpu")
        for name, value in self._matrices().items():
            current = self._buffers.get(name)
            if value is None:
                self.__dict__.pop(name, None)
                self._buffers[name] = None
            elif _row_major(current, value.stride()) and current.shape == value.shape \
                    and current.dtype == value.dtype and current.device == device \
                    and not current.is_inference() and name not in self.__dict__:
                with torch.no_grad():
                    current.copy_(value)
            else:
                self.__dict__.pop(name, None)
                self._buffers.pop(name, None)
                self.register_buffer(name, value.to(device).contiguous(), persistent=name == "cross_signature")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        theirs = state_dict.get(prefix + "cross_signature")
        if theirs is not None:
            ours = cross_signature(self.cross)
            if theirs.shape != ours.shape or theirs.dtype != ours.dtype or not torch.equal(theirs.cpu(), ours):
                raise ValueError(f"cross-block mix mismatch: the state dict at {prefix!r} was saved with another "
                                 f"cross-block mix than this module's (n={self.n}, block={self.cross.block})")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def mixed(self, x: Tensor) -> Tensor:
        """``FastCrossInput.mixed`` behind a layout guard of the fused path (``exact=False``).

        The fused kernel reads ``h`` as ``h_ptr + a * groups + c`` and ``mix`` as ``m_ptr + i * blocks + j``.
        ``RuntimeError`` before the launch unless ``h`` (groups x groups) and, for a full mix, ``mix``
        (blocks x blocks) are plain FP32 tensors in contiguous row-major storage (``_row_major``) and ``mix`` is
        present exactly when the cross-block mix has a block matrix. The guard reads tensor metadata only: it
        adds no CUDA kernel, no allocation and no synchronization. It does not compare values (``module_census``
        does).
        """
        if not self.exact:
            mix = getattr(self, "mix", None)
            if (mix is None) != (self.cross._mix is None):
                raise RuntimeError(f"SharedGateUpCrossInput: the mix buffer is {'missing' if mix is None else 'extra'} "
                                   "for this cross-block mix (reload the state dict to rebuild it)")
            matrices = [("h", getattr(self, "h", None), self.groups)]
            if mix is not None:
                matrices.append(("mix", mix, self.blocks))
            for name, t, size in matrices:
                if not (_row_major(t, (size, 1)) and t.dtype == torch.float32 and tuple(t.shape) == (size, size)):
                    raise RuntimeError(
                        f"SharedGateUpCrossInput: the {name} buffer must be a contiguous row-major float32 "
                        f"({size}, {size}) tensor with stride ({size}, 1) for the fused mix kernel (reload the "
                        "state dict to rebuild it)")
        return super().mixed(x)

    def _mix_input(self, x: Tensor) -> Tensor:
        if self.exact:  # ``rotated_qat.CrossInput``: FP32 mix without autocast; the layers run outside this block
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self.cross.forward(x.float())
        return self.mixed(x).reshape(*x.shape[:-1], self.n)

    def _has_gate_hooks(self) -> bool:
        """A forward hook or forward pre-hook can run inside ``gate``: one on ``gate``, on a submodule of
        ``gate``, or a global one (``register_module_forward_hook`` / ``register_module_forward_pre_hook``)."""
        if _nn_module._global_forward_hooks or _nn_module._global_forward_pre_hooks:
            return True
        return any(m._forward_hooks or m._forward_pre_hooks for m in self.layer.modules())

    def forward(self, x: Tensor, *, silu_gate: bool = False) -> tuple[Tensor, Tensor]:
        mixed = self._mix_input(x)  # local to this call: nothing outlives it
        hooked = self._has_gate_hooks()  # before ``gate``: a hook can remove itself while it runs
        gate_out = self.layer(mixed)
        if silu_gate:  # ``Block.forward`` launches SiLU here, before the kernels of ``up``
            gate_out = F.silu(gate_out)
        # A hook in ``gate`` can change ``mixed`` or ``x`` in place: ``up`` then reads a fresh mix of ``x``, as
        # the unshared path does. Without hooks both layers read the one mix (``SHARING_CONTRACT``).
        up_mixed = self._mix_input(x) if hooked or self._has_gate_hooks() else mixed
        return gate_out, self.up(up_mixed)

    both = forward

    def extra_repr(self) -> str:
        return f"n={self.n}, block={self.cross.block}, exact={self.exact}"


class SharedMLPBlock(nn.Module):
    """A ``harness_tier2_lm.Block`` whose ``gate`` and ``up`` run as one ``SharedGateUpCrossInput``.

    It registers the modules of ``block`` that it calls (``attn_norm``, ``qkv``, ``out``, ``mlp_norm``, ``down``)
    and ``gate_up``; the ``gate`` and ``up`` linears of ``block`` are not part of it. ``forward`` is
    ``Block.forward`` with ``a, u = gate_up(h, silu_gate=True)`` in place of ``silu(gate(h))`` and ``up(h)``.
    ``gate_up`` is called as a module, so its own hooks run. The CUDA kernels launch in the order of
    ``Block.forward`` (``gate -> silu -> up -> mul -> down``) without the mix of ``up``: no added kernel, no
    copy, no tensor kept between calls. The hook contract of the pair applies (``SHARING_CONTRACT``): a hook on
    the inner ``gate`` that changes ``h`` or the mixed tensor in place gives the output of the unshared block.
    """

    def __init__(self, block: nn.Module, gate_up: SharedGateUpCrossInput):
        super().__init__()
        if not isinstance(gate_up, SharedGateUpCrossInput):
            raise TypeError("SharedMLPBlock needs a SharedGateUpCrossInput")
        self.heads = block.heads
        self.attn_norm, self.qkv, self.out = block.attn_norm, block.qkv, block.out
        self.mlp_norm, self.gate_up, self.down = block.mlp_norm, gate_up, block.down

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, sequence, width = x.shape
        head_dim = width // self.heads
        qh, kh, vh = self.qkv(self.attn_norm(x)).view(
            batch, sequence, 3, self.heads, head_dim
        ).permute(2, 0, 3, 1, 4).unbind()
        qh = lm._rope(F.rms_norm(qh, (head_dim,), eps=1e-5), cos, sin)
        kh = lm._rope(F.rms_norm(kh, (head_dim,), eps=1e-5), cos, sin)
        attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(batch, sequence, width))
        a, u = self.gate_up(self.mlp_norm(x), silu_gate=True)  # a = silu(gate(C h)), launched before up
        return x + self.down(a * u)


def selective_modules(layers: dict[str, nn.Module], crosses: dict | None = None, bf16: Iterable[str] = (), *,
                      shared: bool = False, exact: bool = False) -> tuple[dict[str, nn.Module], dict[int, nn.Module]]:
    """``(slots, pairs)`` of a schedule: the modules of the single W4A4 slots and the shared gate/up pairs.

    ``layers``: ``blocks.i.kind`` -> NVFP4 layer of every block linear. ``crosses``: the cross-block mix of each
    layer (None or absent for a block-16 rotation). ``bf16``: the layers that stay BF16 (left out, so the model
    keeps its own ``nn.Linear`` there). ``shared``: block index -> ``SharedGateUpCrossInput`` for every block
    whose ``gate`` and ``up`` are both W4A4 and mixed; otherwise one ``FastCrossInput`` per mixed layer (C6-02).
    """
    bf16 = set(bf16)
    unknown = bf16 - set(layers)
    if unknown:
        raise ValueError(f"unknown BF16 layers {sorted(unknown)}")
    crosses = crosses or {}
    slots: dict[str, nn.Module] = {}
    pairs: dict[int, nn.Module] = {}
    for name, layer in layers.items():
        if name in bf16:
            continue
        cross = crosses.get(name)
        if cross is None:
            slots[name] = layer
            continue
        block, kind = name.rsplit(".", 1)
        partner = f"{block}.{SHARED_KINDS[1 - SHARED_KINDS.index(kind)]}" if kind in SHARED_KINDS else None
        if shared and partner in layers and partner not in bf16 and crosses.get(partner) is not None:
            if kind == SHARED_KINDS[0]:
                pairs[int(block.split(".")[1])] = SharedGateUpCrossInput(layer, layers[partner], cross, exact,
                                                                         up_cross=crosses[partner])
            continue
        slots[name] = fs.FastCrossInput(layer, cross, exact)
    return slots, pairs


def selective_swap(model, layers: dict[str, nn.Module], crosses: dict | None = None, bf16: Iterable[str] = (), *,
                   shared: bool = False, exact: bool = False) -> dict:
    """Install a schedule in ``model`` and return what ``selective_restore`` needs to undo it.

    Single slots are replaced in place (``bench_nvfp4_e2e._swap``). A shared pair replaces ``model.blocks[i]``
    by a ``SharedMLPBlock`` around the same ``Block``; the returned record keeps that ``Block`` (with its own
    ``gate`` and ``up`` linears) and the previous module of every slot. Every module is built before the model
    changes. Do not convert or move the model between the swap and the restore: the kept modules are outside it.
    """
    slots, pairs = selective_modules(layers, crosses, bf16, shared=shared, exact=exact)
    touched = {int(name.split(".")[1]) for name in slots} | set(pairs)
    for i in sorted(touched):
        if not all(hasattr(model.blocks[i], kind) for kind in LINEAR_KINDS):
            raise ValueError(f"blocks.{i} is not a plain block (restore the earlier swap first)")
    previous = {"linears": e2e._swap(model, slots), "blocks": {}}
    for i, pair in pairs.items():
        previous["blocks"][i] = model.blocks[i]
        model.blocks[i] = SharedMLPBlock(model.blocks[i], pair)
    return previous


def selective_restore(model, previous: dict) -> None:
    """Undo ``selective_swap``: the original blocks first, then the previous module of every slot."""
    for i, block in previous["blocks"].items():
        model.blocks[i] = block
    e2e._swap(model, previous["linears"])


@contextlib.contextmanager
def selective(model, layers: dict[str, nn.Module], crosses: dict | None = None, bf16: Iterable[str] = (), *,
              shared: bool = False, exact: bool = False):
    """``selective_swap`` for the body of a ``with`` block, restored on exit."""
    previous = selective_swap(model, layers, crosses, bf16, shared=shared, exact=exact)
    try:
        yield model
    finally:
        selective_restore(model, previous)


def _buffers_match(m: nn.Module, want: dict[str, Tensor | None], device: torch.device | None) -> bool:
    """Every derived buffer of ``m`` is the one that its cross-block mix gives (``want``, on the CPU).

    ``m`` holds a mixing ``rotated_qat.CrossMix`` and a Boolean ``exact`` flag (``_mixing_cross``). Per buffer:
    registered and not shadowed by a plain attribute, present exactly when ``want`` holds a tensor (a full mix
    needs ``mix``; a Hadamard-only mix has none), the shape and dtype of ``want`` (``BUFFER_DTYPES``), equal
    values, and the contiguous row-major layout of ``want`` (``_row_major``: a plain strided ``Tensor``,
    contiguous, the strides of ``want``, no conj or neg view). The layout is part of the contract because the
    fused kernel reads ``h`` and ``mix`` through raw pointers: a padded, transposed or row-strided view with
    equal logical values gives other outputs. All buffers are on one device: ``device`` when the layers hold a
    tensor. Used for the shared pair (``_valid_shared``) and the unshared wrapper (``_valid_cross_input``).
    """
    if not _mixing_cross(m):
        return False
    cross = m.cross
    if (m.n, m.groups, m.blocks) != (cross.n, cross.block // 16, cross.n // cross.block):
        return False
    devices = set()
    for name, value in want.items():
        if name not in m._buffers or getattr(m, name, None) is not m._buffers[name]:
            return False
        buffer = m._buffers[name]
        if (buffer is None) != (value is None):
            return False
        if buffer is None:
            continue
        if not _row_major(buffer, value.stride()) or buffer.shape != value.shape \
                or not buffer.dtype == value.dtype == BUFFER_DTYPES[name]:
            return False
        devices.add(buffer.device)
        if not torch.equal(buffer.cpu(), value):
            return False
    return len(devices) == 1 and (device is None or devices == {device})


def _valid_shared(m) -> bool:
    """A ``SharedGateUpCrossInput`` whose ``h``, ``mix`` and ``cross_signature`` are those of its ``cross`` in
    contiguous row-major storage, on the one device of its two layers."""
    if not isinstance(m, SharedGateUpCrossInput) or not _mixing_cross(m):
        return False
    try:
        device = _infer_device(m.layer, m.up)
    except ValueError:
        return False
    return _buffers_match(m, m._matrices(), device)


def _valid_cross_input(m: fs.FastCrossInput) -> bool:
    """An unshared ``FastCrossInput`` whose ``h`` and ``mix`` are those of its ``cross`` in contiguous row-major
    storage, on its layer's device."""
    if not _mixing_cross(m):
        return False
    try:
        device = _infer_device(m.layer, m.layer)
    except ValueError:
        return False
    return _buffers_match(m, mix_matrices(m.cross), device)


def module_census(model) -> dict:
    """What runs in the block linear slots (the cross-mix wrappers are looked through).

    ``cross_mix_modules`` is the number of modules that compute a mix per forward: one per ``FastCrossInput`` or
    ``rotated_qat.CrossInput`` and one per valid shared gate/up pair. ``bf16_block_linears`` counts plain
    ``nn.Linear`` modules with BF16 weights only. Anything else is ``other_modules``: an FP32 or FP16
    ``nn.Linear``, an unknown module, a shared pair outside a ``SharedMLPBlock``, both slots of an invalid pair
    and the slot of an invalid ``FastCrossInput``. A pair or a ``FastCrossInput`` is invalid when a derived
    buffer is not the one of its cross-block mix (``_buffers_match``: ``h``, ``mix`` and, for a pair,
    ``cross_signature``; missing, extra, another shape, dtype or value), when a derived buffer is not a plain
    tensor in contiguous row-major storage (a padded, transposed or row-strided view, a conj or neg view: the
    fused kernel reads ``h`` and ``mix`` through raw pointers), or when its tensors are on several devices.
    """
    counts = dict.fromkeys(CENSUS_KEYS, 0)
    for block in model.blocks:
        if isinstance(block, SharedMLPBlock):
            pair = block.gate_up
            if _valid_shared(pair):
                counts["shared_gate_up_modules"] += 1
                counts["cross_mix_modules"] += 1
                slots = [block.qkv, block.out, pair.layer, pair.up, block.down]
            else:
                counts["other_modules"] += len(SHARED_KINDS)
                slots = [block.qkv, block.out, block.down]
        else:
            slots = [getattr(block, kind, None) for kind in LINEAR_KINDS]
        for m in slots:
            if isinstance(m, SharedGateUpCrossInput):  # a pair has no meaning in a single slot
                counts["other_modules"] += 1
                continue
            if isinstance(m, fs.FastCrossInput) and not _valid_cross_input(m):  # a damaged mix buffer
                counts["other_modules"] += 1
                continue
            if isinstance(m, (fs.FastCrossInput, rq.CrossInput)):
                counts["cross_mix_modules"] += 1
                m = m.layer
            if isinstance(m, nb.NVFP4Linear):
                counts["nvfp4_modules"] += 1
            elif type(m) is nn.Linear and m.weight.dtype == torch.bfloat16:
                counts["bf16_block_linears"] += 1
            elif isinstance(m, e2e.EmulatedW4A4Linear):
                counts["emulated_modules"] += 1
            else:
                counts["other_modules"] += 1
    return counts


def shared_modules(model) -> list[SharedGateUpCrossInput]:
    return [block.gate_up for block in model.blocks if isinstance(block, SharedMLPBlock)]


def expected_kernels(config: dict, rows: int, rotation: str, bf16: Iterable[str], *, wide: bool, shared: bool,
                     static: bool) -> dict:
    """Kernel launches per forward of a schedule, from the model shape alone (the validator's reference).

    ``config``: ``layers``, ``width`` and ``hidden`` of the model; ``rows``: tokens per forward (the M of every
    block linear); ``rotation``: the in-kernel block-16 rotation. ``delegated``: W4A4 layers that C6-02 hands to
    the C5-03 path by design (``fs.delegated``): each adds the ``aten::mul`` scale product of
    ``torch._scaled_mm_v2``. ``shared_pairs``: blocks whose ``gate`` and ``up`` share one mix.
    """
    names = layer_names(config["layers"])
    bf16 = set(bf16)
    if not bf16 <= set(names):
        raise ValueError(f"unknown BF16 layers {sorted(bf16 - set(names))}")
    w4a4 = [n for n in names if n not in bf16]
    width = {kind: config["hidden"] if kind == "down" else config["width"] for kind in LINEAR_KINDS}
    pairs = sum(all(f"blocks.{i}.{kind}" not in bf16 for kind in SHARED_KINDS) for i in range(config["layers"])) \
        if wide and shared else 0
    return {"fp4_gemm": len(w4a4), "bf16_block_gemm": len(bf16), "quant": len(w4a4),
            "amax": 0 if static else len(w4a4), "cross_mix": (len(w4a4) - pairs) if wide else 0,
            "shared_pairs": pairs,
            "delegated": sum(fs.delegated(rows, width[n.rsplit(".", 1)[1]], rotation) for n in w4a4)}


__all__ = ["SharedGateUpCrossInput", "SharedMLPBlock", "selective_modules", "selective_swap", "selective_restore",
           "selective", "module_census", "shared_modules", "expected_kernels", "layer_names", "cross_signature",
           "mix_matrices", "LINEAR_KINDS", "SHARED_KINDS", "CENSUS_KEYS", "BUFFER_DTYPES", "COMPILE_QUALIFICATION",
           "SHARING_CONTRACT"]
