"""Selective mixed-precision NVFP4 W4A4 placement and a shared gate/up cross-block mix (sm_120; Cycle 6 C6-03).

Two model-level changes on top of the unchanged C5-03 / C6-02 kernels (``nvfp4_inference_blackwell``,
``nvfp4_small_shape_blackwell``; their bytes are pinned by the earlier validators):

Selective placement (``selective_modules``)
    A schedule names the block linears that stay BF16 (``blocks.i.kind``). Every other block linear runs as
    hardware NVFP4 W4A4 (``FastNVFP4Linear``, with its cross-block mix for the C6-01 wide rotations). A model
    with ``k`` retained layers launches ``5 L - k`` FP4 GEMMs and ``k`` more BF16 GEMMs per forward
    (``expected_kernels``; ``module_census`` counts the modules that are installed).

Shared gate/up mix (``SharedGateUpCrossInput``)
    A Transformer MLP block computes ``down(silu(gate(h)) * up(h))``: ``gate`` and ``up`` read the same
    tensor ``h``. The C6-01 / C6-02 wide path mixes it twice (one ``FastCrossInput`` per layer). The cross-block
    mix ``C`` depends on the width only, so ``C h`` is the same FP32 tensor for both layers. The shared module
    computes it once and feeds both ``FastNVFP4Linear`` layers: one ``cross_mix`` kernel launch less per MLP
    block (12 per 12-layer forward). It inherits ``FastCrossInput.mixed``, so the mixed FP32 bits are those of
    the unshared path by construction (the tests and the C6-03 benchmark check the outputs bit for bit).

    The module sits in the ``gate`` slot of the block and owns both layers; ``SharedUpPort`` sits in the ``up``
    slot. ``gate`` runs first and keeps ``(h, C h)``; ``up`` takes the kept mix when it is called with the same
    tensor object (and the same version, outside inference mode). Any other call order or input recomputes the
    mix (correct, one more launch; counted in ``unshared_up_calls``). One forward at a time per module: the kept
    mix is module state, so concurrent forwards on the same module instance may lose the sharing, never the result.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from research.quant_ptq import bench_nvfp4_e2e as e2e
from research.quant_ptq import micro_rotated_ptq as q
from research.quant_ptq import nvfp4_inference_blackwell as nb
from research.quant_ptq import nvfp4_small_shape_blackwell as fs
from research.quant_ptq import rotated_qat as rq

LINEAR_KINDS = q.LINEAR_KINDS
SHARED_KINDS = ("gate", "up")  # the two block linears that read the same MLP input
CENSUS_KEYS = ("nvfp4_modules", "bf16_block_linears", "cross_mix_modules", "shared_gate_up_modules",
               "emulated_modules", "other_modules")


def layer_names(layers: int) -> list[str]:
    """``blocks.i.kind`` of every block linear, in forward order."""
    return [f"blocks.{i}.{kind}" for i in range(layers) for kind in LINEAR_KINDS]


def _version(x: Tensor):
    """The in-place version of ``x`` (inference tensors have none: their identity is the only key)."""
    return None if x.is_inference() else x._version


def _same_mix(a: rq.CrossMix, b: rq.CrossMix) -> bool:
    if a is b:
        return True
    if (a.n, a.block) != (b.n, b.block) or (a._mix is None) != (b._mix is None):
        return False
    return a._mix is None or torch.equal(a._mix, b._mix)


class SharedGateUpCrossInput(fs.FastCrossInput):
    """One FP32 cross-block mix ``C x`` for the ``gate`` and ``up`` layers of an MLP block.

    ``forward(x) = gate(C x)`` (the ``gate`` slot); ``forward_up(x) = up(C x)`` reuses the mix that ``forward``
    kept for the same ``x`` (the ``up`` slot, through ``SharedUpPort``); ``both(x)`` returns the pair.
    ``exact`` selects the reference mix of ``rotated_qat.CrossInput`` (FP32, autocast disabled for the mix only:
    both inner layers run in the caller's autocast context), as ``FastCrossInput(exact=True)``.

    ``h`` and ``mix`` are the non-persistent FP32 matrices of ``FastCrossInput``: they stay FP32 under
    ``.bfloat16()`` / ``.half()`` / ``.to(dtype)``, follow device moves, are not part of the state dict, and are
    rebuilt from ``cross`` (in place) after ``load_state_dict``. A conversion or a load drops the kept mix.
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
        self._stash: tuple | None = None
        self.shared_up_calls = 0  # ``up`` calls that reused the mix of ``gate``
        self.unshared_up_calls = 0  # ``up`` calls that computed their own mix

    @property
    def gate(self) -> nn.Module:
        return self.layer

    def _matrices(self) -> dict[str, Tensor | None]:
        """The FP32 mix matrices of ``cross`` (``FastCrossInput.__init__``)."""
        h = q.fwht(torch.eye(self.groups, dtype=torch.float64), self.groups).float().contiguous()
        mix = None if self.cross._mix is None else self.cross._mix.float().contiguous()
        return {"h": h, "mix": mix}

    def _refresh_matrices(self) -> None:
        for name, value in self._matrices().items():
            current = self._buffers.get(name)
            if value is None:
                self._buffers[name] = None
            elif current is not None and current.shape == value.shape and current.dtype == torch.float32:
                with torch.no_grad():
                    current.copy_(value)  # in place: earlier CUDA-graph captures read the restored values
            else:
                device = self._buffers["h"].device if self._buffers.get("h") is not None else value.device
                self._buffers[name] = value.to(device)

    def _apply(self, fn, recurse=True):
        self._stash = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._stash = None
        self._refresh_matrices()  # derived from ``cross``, never loaded: a load cannot leave them stale or cast

    def _mix_input(self, x: Tensor) -> Tensor:
        if self.exact:  # ``rotated_qat.CrossInput``: FP32 mix without autocast; the layers run outside this block
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self.cross.forward(x.float())
        return self.mixed(x).reshape(*x.shape[:-1], self.n)

    def forward(self, x: Tensor) -> Tensor:
        mixed = self._mix_input(x)
        self._stash = (x, _version(x), mixed)
        return self.layer(mixed)

    def forward_up(self, x: Tensor) -> Tensor:
        stash, self._stash = self._stash, None
        if stash is not None and stash[0] is x and stash[1] == _version(x):
            self.shared_up_calls += 1
            mixed = stash[2]
        else:
            self.unshared_up_calls += 1
            mixed = self._mix_input(x)
        return self.up(mixed)

    def both(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """``(gate(C x), up(C x))`` with one mix."""
        mixed = self._mix_input(x)
        self._stash = None
        return self.layer(mixed), self.up(mixed)

    def extra_repr(self) -> str:
        return f"n={self.n}, block={self.cross.block}, exact={self.exact}"


class SharedUpPort(nn.Module):
    """The ``up`` slot of a block whose ``gate`` slot holds a ``SharedGateUpCrossInput``.

    The shared module is a plain attribute here, not a registered child: the ``gate`` slot owns its buffers
    (one entry per tensor in ``state_dict``; ``.to`` reaches them through the ``gate`` slot).
    """

    def __init__(self, shared: SharedGateUpCrossInput):
        super().__init__()
        if not isinstance(shared, SharedGateUpCrossInput):
            raise TypeError("SharedUpPort needs a SharedGateUpCrossInput")
        object.__setattr__(self, "shared", shared)

    def forward(self, x: Tensor) -> Tensor:
        return self.shared.forward_up(x)


def selective_modules(layers: dict[str, nn.Module], crosses: dict | None = None, bf16: Iterable[str] = (), *,
                      shared: bool = False, exact: bool = False) -> dict[str, nn.Module]:
    """The modules of the W4A4 block-linear slots of a schedule (for ``bench_nvfp4_e2e._swap``).

    ``layers``: ``blocks.i.kind`` -> NVFP4 layer of every block linear. ``crosses``: the cross-block mix of each
    layer (None or absent for a block-16 rotation). ``bf16``: the layers that stay BF16 (left out of the result,
    so the model keeps its own ``nn.Linear`` there). ``shared``: one mix for ``gate`` and ``up`` of a block when
    both are W4A4 and mixed (``SharedGateUpCrossInput`` + ``SharedUpPort``); otherwise one ``FastCrossInput``
    per mixed layer, as C6-02.
    """
    bf16 = set(bf16)
    unknown = bf16 - set(layers)
    if unknown:
        raise ValueError(f"unknown BF16 layers {sorted(unknown)}")
    crosses = crosses or {}
    out: dict[str, nn.Module] = {}
    for name, layer in layers.items():
        if name in bf16:
            continue
        cross = crosses.get(name)
        if cross is None:
            out[name] = layer
            continue
        block, kind = name.rsplit(".", 1)
        partner = f"{block}.{SHARED_KINDS[1 - SHARED_KINDS.index(kind)]}" if kind in SHARED_KINDS else None
        if shared and partner in layers and partner not in bf16 and crosses.get(partner) is not None:
            if kind == SHARED_KINDS[0]:
                module = SharedGateUpCrossInput(layer, layers[partner], cross, exact, up_cross=crosses[partner])
                out[name], out[partner] = module, SharedUpPort(module)
            continue
        out[name] = fs.FastCrossInput(layer, cross, exact)
    return out


def module_census(model) -> dict:
    """What runs in the block linear slots (the cross-mix wrappers are looked through).

    ``cross_mix_modules`` is the number of modules that compute a mix per forward: one per ``FastCrossInput`` or
    ``rotated_qat.CrossInput`` and one per shared gate/up pair.
    """
    counts = dict.fromkeys(CENSUS_KEYS, 0)
    for block in model.blocks:
        for kind in LINEAR_KINDS:
            m = getattr(block, kind)
            if isinstance(m, SharedUpPort):
                m = m.shared.up
            elif isinstance(m, SharedGateUpCrossInput):
                counts["shared_gate_up_modules"] += 1
                counts["cross_mix_modules"] += 1
                m = m.layer
            elif isinstance(m, (fs.FastCrossInput, rq.CrossInput)):
                counts["cross_mix_modules"] += 1
                m = m.layer
            if isinstance(m, nb.NVFP4Linear):
                counts["nvfp4_modules"] += 1
            elif type(m) is nn.Linear:
                counts["bf16_block_linears"] += 1
            elif isinstance(m, e2e.EmulatedW4A4Linear):
                counts["emulated_modules"] += 1
            else:
                counts["other_modules"] += 1
    return counts


def shared_modules(model) -> list[SharedGateUpCrossInput]:
    return [m for block in model.blocks for m in [getattr(block, SHARED_KINDS[0])]
            if isinstance(m, SharedGateUpCrossInput)]


def expected_kernels(config: dict, rows: int, rotation: str, bf16: Iterable[str], *, wide: bool, shared: bool,
                     static: bool) -> dict:
    """Kernel launches per forward of a schedule, from the model shape alone (the validator's reference).

    ``config``: ``layers``, ``width`` and ``hidden`` of the model; ``rows``: tokens per forward (the M of every
    block linear); ``rotation``: the in-kernel block-16 rotation. ``delegated``: W4A4 layers that C6-02 hands to
    the C5-03 path by design (``fs.delegated``): each adds the ``aten::mul`` scale product of
    ``torch._scaled_mm_v2``.
    """
    names = layer_names(config["layers"])
    bf16 = set(bf16)
    if not bf16 <= set(names):
        raise ValueError(f"unknown BF16 layers {sorted(bf16 - set(names))}")
    w4a4 = [n for n in names if n not in bf16]
    width = {kind: config["hidden"] if kind == "down" else config["width"] for kind in LINEAR_KINDS}
    pairs = sum(all(f"blocks.{i}.{kind}" not in bf16 for kind in SHARED_KINDS) for i in range(config["layers"]))
    return {"fp4_gemm": len(w4a4), "bf16_block_gemm": len(bf16), "quant": len(w4a4),
            "amax": 0 if static else len(w4a4),
            "cross_mix": (len(w4a4) - (pairs if shared else 0)) if wide else 0,
            "delegated": sum(fs.delegated(rows, width[n.rsplit(".", 1)[1]], rotation) for n in w4a4)}


__all__ = ["SharedGateUpCrossInput", "SharedUpPort", "selective_modules", "module_census", "shared_modules",
           "expected_kernels", "layer_names", "LINEAR_KINDS", "SHARED_KINDS", "CENSUS_KEYS"]
