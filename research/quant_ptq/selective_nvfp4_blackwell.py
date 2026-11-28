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
    between calls). ``exact`` selects the reference mix of ``rotated_qat.CrossInput`` (FP32, autocast disabled
    for the mix only: both inner layers run in the caller's autocast context), as ``FastCrossInput(exact=True)``.

    Buffers. ``h`` and ``mix`` are the non-persistent FP32 matrices of ``FastCrossInput``: they stay FP32 under
    ``.bfloat16()`` / ``.half()`` / ``.to(dtype)``, follow device moves, and are rebuilt from ``cross`` after
    every ``load_state_dict`` on the device of the two layers (their parameters and buffers). ``cross_signature``
    is persistent: a state dict whose signature differs from this module's ``cross`` raises ``ValueError``
    before any buffer of this module changes, with ``strict=True`` and ``strict=False`` (a parent model may
    already have loaded earlier modules). ``strict=True`` also reports a missing signature.

    CUDA graphs. The default ``load_state_dict`` (``assign=False``) copies in place, so a graph captured before
    the load replays the loaded values. ``assign=True`` and device moves replace storage: capture again.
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
        h = q.fwht(torch.eye(self.groups, dtype=torch.float64), self.groups).float().contiguous()
        mix = None if self.cross._mix is None else self.cross._mix.float().contiguous()
        return {"h": h, "mix": mix, "cross_signature": cross_signature(self.cross)}

    def _refresh_matrices(self) -> None:
        """Rebuild ``h``, ``mix`` and the signature from ``cross`` on the device of the layers.

        A buffer with the right shape, dtype and device is overwritten in place (earlier CUDA-graph captures
        read the restored values); a missing, cast or misplaced one is replaced.
        """
        device = _infer_device(self.layer, self.up, self._buffers.values()) or torch.device("cpu")
        for name, value in self._matrices().items():
            current = self._buffers.get(name)
            if value is None:
                self._buffers[name] = None
            elif current is not None and current.shape == value.shape and current.dtype == value.dtype \
                    and current.device == device:
                with torch.no_grad():
                    current.copy_(value)
            else:
                self._buffers.pop(name, None)
                self.register_buffer(name, value.to(device), persistent=name == "cross_signature")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        theirs = state_dict.get(prefix + "cross_signature")
        if theirs is not None:
            ours = cross_signature(self.cross)
            if theirs.shape != ours.shape or theirs.dtype != ours.dtype or not torch.equal(theirs.cpu(), ours):
                raise ValueError(f"cross-block mix mismatch: the state dict at {prefix!r} was saved with another "
                                 f"cross-block mix than this module's (n={self.n}, block={self.cross.block})")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _mix_input(self, x: Tensor) -> Tensor:
        if self.exact:  # ``rotated_qat.CrossInput``: FP32 mix without autocast; the layers run outside this block
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self.cross.forward(x.float())
        return self.mixed(x).reshape(*x.shape[:-1], self.n)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mixed = self._mix_input(x)  # local to this call: nothing outlives it
        return self.layer(mixed), self.up(mixed)

    both = forward

    def extra_repr(self) -> str:
        return f"n={self.n}, block={self.cross.block}, exact={self.exact}"


class SharedMLPBlock(nn.Module):
    """A ``harness_tier2_lm.Block`` whose ``gate`` and ``up`` run as one ``SharedGateUpCrossInput``.

    It registers the modules of ``block`` that it calls (``attn_norm``, ``qkv``, ``out``, ``mlp_norm``, ``down``)
    and ``gate_up``; the ``gate`` and ``up`` linears of ``block`` are not part of it. ``forward`` is
    ``Block.forward`` with ``g, u = gate_up(h)`` in place of ``gate(h)`` and ``up(h)``.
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
        g, u = self.gate_up(self.mlp_norm(x))
        return x + self.down(F.silu(g) * u)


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


def _valid_shared(m) -> bool:
    """A ``SharedGateUpCrossInput`` whose signature is that of its ``cross`` and whose tensors share a device."""
    if not isinstance(m, SharedGateUpCrossInput):
        return False
    try:
        device = _infer_device(m.layer, m.up)
    except ValueError:
        return False
    own = [b for b in m._buffers.values() if b is not None]
    signature = m._buffers.get("cross_signature")
    return (m._buffers.get("h") is not None and signature is not None
            and all(device is None or b.device == device for b in own) and len({b.device for b in own}) == 1
            and torch.equal(signature.cpu(), cross_signature(m.cross)))


def module_census(model) -> dict:
    """What runs in the block linear slots (the cross-mix wrappers are looked through).

    ``cross_mix_modules`` is the number of modules that compute a mix per forward: one per ``FastCrossInput`` or
    ``rotated_qat.CrossInput`` and one per valid shared gate/up pair. ``bf16_block_linears`` counts plain
    ``nn.Linear`` modules with BF16 weights only. Anything else is ``other_modules``: an FP32 or FP16
    ``nn.Linear``, an unknown module, a shared pair outside a ``SharedMLPBlock`` and both slots of an invalid
    pair (wrong type, a signature that differs from its mix, or tensors on several devices).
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
           "LINEAR_KINDS", "SHARED_KINDS", "CENSUS_KEYS", "COMPILE_QUALIFICATION"]
