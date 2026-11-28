"""Checks for Cycle 6 C6-03: selective mixed-precision NVFP4 placement and the shared gate/up cross-block mix.

Module tests compare ``SharedGateUpCrossInput`` bit for bit with one ``FastCrossInput`` per layer (fused and
exact mixes, dtype conversions, state-dict loads, the fallback for another input, CUDA graphs and kernel
launch counts) and check the selective placement helpers against CUPTI. Driver tests cover the schedule and
statistics functions, the split ledger, the CLI and writer guards, the validator (on a shakedown run, with
tampering probes) and the committed canonical result, whose SHA-256 and producer commit are pinned here.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()
FP4 = CUDA and hasattr(F, "scaled_mm") and torch.cuda.get_device_capability()[0] >= 10
needs_fp4 = pytest.mark.skipif(not FP4, reason="needs native NVFP4 scaled_mm (sm_100+)")

if CUDA:
    from research.polar_opt import harness_tier2_real as h
    from research.polar_opt.harness_tier2_lm import Transformer
    from research.quant_ptq import bench_c5_03_nvfp4_120m_fusion as c503
    from research.quant_ptq import bench_c6_02_nvfp4_small_shape_fusion as c602
    from research.quant_ptq import bench_c6_03_selective_mixed_precision as b
    from research.quant_ptq import bench_isoloss_ptq as c4
    from research.quant_ptq import bench_nvfp4_e2e as e2e
    from research.quant_ptq import micro_rotated_ptq as q
    from research.quant_ptq import nvfp4_inference_blackwell as nb
    from research.quant_ptq import nvfp4_small_shape_blackwell as fs
    from research.quant_ptq import rotated_qat as rq
    from research.quant_ptq import selective_nvfp4_blackwell as sel

CANONICAL_RESULT = ROOT / "results" / "cycle6_c6_03_selective_mixed_precision.json"
# The canonical result and its producer commit. ``None`` only in the producer commit itself, before the
# canonical run (the result file does not exist there); the result commit pins both.
CANONICAL_SHA256 = "32d260157a6dc4b9e3ea58116f65b983af1a3a265dc751919ce6e284109b7caa"
CANONICAL_PRODUCER = "bbbcc0ad287ec85ac522ee24abe0a6b5a5848ccf"
WIDE = ("hadamard_b64", "kron_hadamard_full", "cross_b64_butterfly_b16", "cross_full_butterfly_b16")


def _bits(a, b_):
    return c503._bitwise_equal(a, b_)


def _layer(cross, family, N, seed):
    """A fast NVFP4 layer of ``family`` for the mixed weight ``C W`` (the C6-01 hardware construction)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rot = rq.kernel_rotation(family)
    W = torch.randn(N, cross.n, generator=g, device="cuda") * 0.02
    angles = torch.rand(cross.n // 16, 4, 8, generator=g, device="cuda") * 2 * math.pi \
        if rot == "adaptive_butterfly_b16" else None
    return fs.FastNVFP4Linear.from_layer(nb.NVFP4Linear.from_weight(cross.forward(W), rot, angles))


def _pair(family, K=512, N=1408, exact=False):
    cross = rq.make_cross(rq.FAMILIES[family][0], K)
    gate, up = _layer(cross, family, N, 1), _layer(cross, family, N, 2)
    return sel.SharedGateUpCrossInput(gate, up, cross, exact), gate, up, cross


# ------------------------------------------------------------------ pinned inputs
@needs_fp4
def test_pinned_inputs_are_unchanged():
    """The three kernel / rotation modules and the three earlier canonical results are untouched."""
    assert b.pinned_inputs() == b.PINNED_INPUTS
    assert set(b.PINNED_INPUTS) == {
        "research/quant_ptq/nvfp4_inference_blackwell.py", "research/quant_ptq/nvfp4_small_shape_blackwell.py",
        "research/quant_ptq/rotated_qat.py", b.C5_03_RESULT, b.C6_01_RESULT, b.C6_02_RESULT}
    assert b.PINNED_INPUTS["research/quant_ptq/nvfp4_inference_blackwell.py"] == c602.PINNED_INPUTS[
        "research/quant_ptq/nvfp4_inference_blackwell.py"]
    assert b.PINNED_INPUTS[b.C6_01_RESULT] == c602.PINNED_INPUTS[c602.C6_01_RESULT]
    assert set(b.SUMMARY_MODULES) <= set(b.code_modules()) and b.DRIVER_MODULE in b.SUMMARY_MODULES


# ------------------------------------------------------------------ shared gate/up cross-mix
@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
@pytest.mark.parametrize("family", WIDE)
@pytest.mark.parametrize("K,N,M", [(64, 192, 128), (512, 1408, 1024), (768, 2048, 512), (1408, 512, 257)])
def test_shared_mix_equals_one_mix_per_layer_bit_for_bit(K, N, M, family, exact):
    shared, gate, up, cross = _pair(family, K, N, exact)
    port = sel.SharedUpPort(shared)
    want = fs.FastCrossInput(gate, cross, exact), fs.FastCrossInput(up, cross, exact)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        x = (torch.randn(2, M, K, device="cuda") * 2).to(dtype)
        assert _bits(shared(x), want[0](x)) and _bits(port(x), want[1](x)), (family, dtype)
        a, c = shared.both(x)
        assert _bits(a, want[0](x)) and _bits(c, want[1](x))
        with torch.inference_mode():  # inference tensors have no version counter: identity is the key
            y = (torch.randn(M, K, device="cuda") * 2).to(dtype)
            assert _bits(shared(y), want[0](y)) and _bits(port(y), want[1](y))
    assert shared.shared_up_calls == 6 and shared.unshared_up_calls == 0
    assert _bits(shared.mixed(x), want[0].mixed(x)) and shared.gate is gate and shared.up is up


@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
def test_up_recomputes_the_mix_for_another_or_a_modified_input(exact):
    shared, gate, up, cross = _pair("kron_hadamard_full", exact=exact)
    port, want = sel.SharedUpPort(shared), fs.FastCrossInput(up, cross, exact)
    x = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    shared(x)
    other = x.clone()
    assert _bits(port(other), want(other)) and (shared.shared_up_calls, shared.unshared_up_calls) == (0, 1)
    shared(x)
    x.mul_(2.0)  # same object, new version: the kept mix is stale
    assert _bits(port(x), want(x)) and (shared.shared_up_calls, shared.unshared_up_calls) == (0, 2)
    assert _bits(port(x), want(x)) and shared.unshared_up_calls == 3  # no gate call before it
    shared(x)
    assert _bits(port(x), want(x)) and shared.shared_up_calls == 1
    assert _bits(port(x), want(x)) and shared.unshared_up_calls == 4  # the kept mix is used once


@needs_fp4
def test_shared_matrices_stay_fp32_under_dtype_and_device_conversion():
    shared, gate, up, cross = _pair("kron_hadamard_full", 1408, 256)
    x = torch.randn(1024, 1408, device="cuda").to(torch.bfloat16)
    want = shared(x), sel.SharedUpPort(shared)(x)
    conversions = (lambda m: m.bfloat16(), lambda m: m.half(), lambda m: m.to(dtype=torch.bfloat16),
                   lambda m: m.to("cuda", torch.float16), lambda m: m.cpu().cuda(), lambda m: m.float())
    for conv in conversions:
        m = _pair("kron_hadamard_full", 1408, 256)[0]
        m(x)  # a kept mix must not survive the conversion
        m = conv(m)
        assert m._stash is None
        assert m.h.dtype == m.mix.dtype == torch.float32 and m.h.is_cuda and m.mix.is_cuda
        assert _bits(m(x), want[0]) and _bits(sel.SharedUpPort(m)(x), want[1])
    moved = _pair("kron_hadamard_full", 1408, 256)[0].cpu()
    assert moved.h.device.type == "cpu" and moved.h.dtype == torch.float32 and moved.up.w_global.device.type == "cpu"
    broken = _pair("kron_hadamard_full", 1408, 256)[0]
    broken._buffers["mix"] = broken.mix.bfloat16()
    with pytest.raises(RuntimeError, match="float32"):
        broken(x)


@needs_fp4
def test_exact_shared_mix_runs_both_layers_under_the_callers_autocast():
    """exact=True disables autocast for the FP32 mix only: under BF16 autocast FP32 ``nn.Linear`` inner modules
    return the BF16 bits of ``rotated_qat.CrossInput`` through both slots."""
    K = 1408
    cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    gate, up = torch.nn.Linear(K, 256, device="cuda"), torch.nn.Linear(K, 256, device="cuda")
    shared = sel.SharedGateUpCrossInput(gate, up, cross, exact=True).cuda()
    port = sel.SharedUpPort(shared)
    x = torch.randn(4, 64, K, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        got = shared(x), port(x)
        want = rq.CrossInput(gate, cross)(x), rq.CrossInput(up, cross)(x)
    assert got[0].dtype == got[1].dtype == torch.bfloat16 and _bits(got[0], want[0]) and _bits(got[1], want[1])
    assert shared.shared_up_calls == 1
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.autocast(device_type="cuda", enabled=False):
        assert shared(x).dtype == port(x).dtype == torch.float32  # the layers follow their caller's context


@needs_fp4
@pytest.mark.parametrize("family", ("kron_hadamard_full", "cross_full_butterfly_b16"))
def test_load_state_dict_keeps_the_mix_matrices_and_drops_the_kept_mix(family):
    shared, gate, up, cross = _pair(family, 768, 256)
    other = _pair(family, 768, 256)[0]
    state = shared.state_dict()
    assert not any(k.split(".")[-1] in ("h", "mix", "cos_sin") for k in state)  # derived buffers are not saved
    assert {k.split(".")[0] for k in state} == {"layer", "up"}
    x = torch.randn(129, 768, device="cuda").to(torch.bfloat16)
    want = shared(x), sel.SharedUpPort(shared)(x)
    target = sel.SharedGateUpCrossInput(_layer(cross, family, 256, 7), _layer(cross, family, 256, 8), cross)
    h_before, mix_before = target.h, target.mix
    target._buffers["h"].mul_(3.0)  # a damaged matrix: the load rebuilds it from ``cross``, in place
    target(x)
    target.load_state_dict(state)
    assert target._stash is None and target.h is h_before and target.mix is mix_before
    assert torch.equal(target.h, other.h) and torch.equal(target.mix, other.mix) and target.h.dtype == torch.float32
    assert _bits(target(x), want[0]) and _bits(sel.SharedUpPort(target)(x), want[1])
    half = sel.SharedGateUpCrossInput(_layer(cross, family, 256, 7), _layer(cross, family, 256, 8), cross).bfloat16()
    half.load_state_dict(state)
    assert half.h.dtype == half.mix.dtype == torch.float32 and _bits(half(x), want[0])
    with pytest.raises(RuntimeError, match="Unexpected key"):  # the matrices never come from a state dict
        target.load_state_dict({**state, "h": torch.zeros_like(target.h)})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        target.load_state_dict({**state, "mix": torch.zeros_like(target.mix)})
    assert torch.equal(target.h, other.h)


@needs_fp4
def test_shared_module_argument_checks_and_port_registration():
    cross = rq.make_cross("full", 512)
    gate, up = _layer(cross, "kron_hadamard_full", 1408, 1), _layer(cross, "kron_hadamard_full", 1408, 2)
    with pytest.raises(ValueError, match="inputs"):
        sel.SharedGateUpCrossInput(gate, _layer(rq.make_cross("full", 768), "kron_hadamard_full", 64, 3), cross)
    with pytest.raises(ValueError, match="same cross-block mix"):
        sel.SharedGateUpCrossInput(gate, up, cross, up_cross=rq.make_cross("b64", 512))
    with pytest.raises(ValueError, match="mixing"):
        sel.SharedGateUpCrossInput(gate, up, rq.CrossMix(512, 16))
    with pytest.raises(TypeError):
        sel.SharedUpPort(fs.FastCrossInput(gate, cross))
    shared = sel.SharedGateUpCrossInput(gate, up, cross, up_cross=rq.make_cross("full", 512))
    port = sel.SharedUpPort(shared)
    assert list(port.state_dict()) == [] and list(port.children()) == []  # the gate slot owns the module
    twin = copy.deepcopy(torch.nn.ModuleDict({"gate": shared, "up": port}))
    assert twin["up"].shared is twin["gate"] and twin["gate"] is not shared


@needs_fp4
def test_shared_forward_is_sync_free_and_graph_replays_launch_one_mix():
    shared, gate, up, cross = _pair("cross_full_butterfly_b16", 512, 1408)
    port = sel.SharedUpPort(shared)
    unshared = fs.FastCrossInput(gate, cross), fs.FastCrossInput(up, cross)
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    shared(x), port(x)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        shared(x), port(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    out = {}
    replays = {"shared": e2e.capture(lambda: out.__setitem__("s", (shared(x), port(x)))),
               "unshared": e2e.capture(lambda: out.__setitem__("u", (unshared[0](x), unshared[1](x))))}
    rq.prime_cupti()
    flush = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    kinds = {k: c602._kinds(p) for k, p in c602.kernel_profile(replays, flush, reps=3).items()}
    assert kinds["shared"]["cross_mix"] == 1 and kinds["unshared"]["cross_mix"] == 2
    assert kinds["shared"]["fp4_gemm"] == kinds["unshared"]["fp4_gemm"] == 2
    g = torch.Generator(device="cuda").manual_seed(5)
    for scale in (1.0, 1e-3, 50.0):
        x.copy_(torch.randn(1024, 512, generator=g, device="cuda") * scale)
        replays["shared"](), replays["unshared"]()
        assert _bits(out["s"][0], out["u"][0]) and _bits(out["s"][1], out["u"][1])
        assert _bits(out["s"][0], unshared[0](x)) and _bits(out["s"][1], unshared[1](x))


# ------------------------------------------------------------------ selective placement on a model
def _tiny_model(seed=0):
    config = h.ModelConfig(vocab_size=512, width=64, layers=3, heads=4, hidden=192, sequence_length=64,
                           micro_batch=4, grad_accum=1)
    dep, tokens = b.random_deployment(torch.device("cuda"), config, 2, seed)
    return config, dep, tokens


def _forward(model, tokens):
    with torch.inference_mode():
        return model(tokens)


@needs_fp4
def test_selective_modules_census_and_kernel_counts_follow_the_schedule():
    config, dep, tokens = _tiny_model()
    names = sel.layer_names(config.layers)
    assert len(names) == 15 and names[0] == "blocks.0.qkv" and names[-1] == "blocks.2.down"
    rq.prime_cupti()
    base = b.kernel_counts(dep.base, tokens)
    assert sel.module_census(dep.base) == {**dict.fromkeys(sel.CENSUS_KEYS, 0), "bf16_block_linears": 15}
    reference = _forward(dep.base, tokens)
    schedules = {"uniform": [], "one": ["blocks.1.down"], "gate_only": ["blocks.0.gate", "blocks.2.up"],
                 "mlp": ["blocks.1.gate", "blocks.1.up", "blocks.1.down"], "all": names}
    for method in b.METHODS:
        spec = b.METHODS[method]
        for label, bf16 in schedules.items():
            previous = e2e._swap(dep.base, dep.modules(method, bf16))
            try:
                census, kernels = sel.module_census(dep.base), b.kernel_counts(dep.base, tokens)
                logits = _forward(dep.base, tokens)
                calls = dep.shared_calls()
            finally:
                e2e._swap(dep.base, previous)
            expected = b._expected(b.asdict(config), tokens.numel(), method, bf16)
            b._validate_census(census, b.asdict(config), method, bf16, f"{method}/{label}")
            b._validate_kernels(kernels, base, expected, f"{method}/{label}")
            assert expected["fp4_gemm"] == 15 - len(bf16) == census["nvfp4_modules"] == kernels.get("fp4_gemm", 0)
            assert census["bf16_block_linears"] == len(bf16) == expected["bf16_block_gemm"]
            assert kernels["gemm"] == base["gemm"] - 15 + len(bf16)
            assert calls["unshared_up_calls"] == 0
            if label == "all":
                assert _bits(logits, reference) and kernels == base
            if spec.shared:  # one mix per MLP block whose gate and up are both W4A4
                pairs = sum(f"blocks.{i}.gate" not in bf16 and f"blocks.{i}.up" not in bf16 for i in range(3))
                assert census["shared_gate_up_modules"] == pairs and (calls["shared_up_calls"] > 0) is (pairs > 0)
                other = e2e._swap(dep.base, dep.modules(b.UNSHARED_OF[method], bf16))
                try:
                    assert _bits(_forward(dep.base, tokens), logits), (method, label)
                    more = b.kernel_counts(dep.base, tokens)
                finally:
                    e2e._swap(dep.base, other)
                assert more.get("cross_mix", 0) - kernels.get("cross_mix", 0) == pairs
    with pytest.raises(ValueError, match="unknown BF16"):
        dep.modules("had_b16_gptq", ["blocks.9.qkv"])
    with pytest.raises(ValueError, match="unknown BF16"):
        sel.expected_kernels(b.asdict(config), 128, "hadamard_b16", ["blocks.3.up"], wide=False, shared=False, static=False)


@needs_fp4
def test_expected_kernels_count_delegated_layers_and_shared_pairs():
    c50, c120 = b.asdict(b.PRESETS["50m"]), b.asdict(b.PRESETS["120m"])
    e = sel.expected_kernels(c50, 8192, "hadamard_b16", [], wide=False, shared=False, static=False)
    assert e == {"fp4_gemm": 60, "bf16_block_gemm": 0, "quant": 60, "amax": 60, "cross_mix": 0, "delegated": 0}
    e = sel.expected_kernels(c50, 8192, "hadamard_b16", ["blocks.0.qkv", "blocks.11.down"], wide=False, shared=False,
                             static=True)
    assert (e["fp4_gemm"], e["bf16_block_gemm"], e["amax"], e["quant"]) == (58, 2, 0, 58)
    wide = sel.expected_kernels(c120, 4096, "adaptive_butterfly_b16", [], wide=True, shared=False, static=False)
    shared = sel.expected_kernels(c120, 4096, "adaptive_butterfly_b16", [], wide=True, shared=True, static=False)
    assert wide["cross_mix"] == 60 and shared["cross_mix"] == 48 and wide["delegated"] == shared["delegated"] == 12
    partial = sel.expected_kernels(c120, 4096, "adaptive_butterfly_b16", ["blocks.0.gate", "blocks.1.up", "blocks.2.down"],
                                   wide=True, shared=True, static=False)
    assert partial["cross_mix"] == 57 - 10 and partial["delegated"] == 11 and partial["fp4_gemm"] == 57
    assert b.getattr_out(b.PRESETS["50m"], "qkv") == 1536 and b.getattr_out(b.PRESETS["50m"], "down") == 512


@needs_fp4
def test_clone_shared_shares_parameters_and_keeps_slots_apart():
    config, dep, tokens = _tiny_model()
    clone = b.clone_shared(dep.base)
    assert clone is not dep.base and clone.embedding.weight is dep.base.embedding.weight
    assert clone.blocks[0].qkv is not dep.base.blocks[0].qkv and clone.blocks[0].qkv.weight is dep.base.blocks[0].qkv.weight
    e2e._swap(clone, dep.modules("shared_kron_hadamard_full_gptq", []))
    assert sel.module_census(dep.base)["bf16_block_linears"] == 15 and sel.module_census(clone)["nvfp4_modules"] == 15
    assert len(sel.shared_modules(clone)) == 3 and sel.shared_modules(dep.base) == []


# ------------------------------------------------------------------ schedules and statistics
@needs_fp4
def test_schedules_follow_the_ranking():
    names = sel.layer_names(12)
    ranking = names[::-1]
    s = b.make_schedules(ranking, 12, [0, 2, 4, 6, 12], 6)
    assert list(s) == ["uniform", "top_2_val", "top_4_val", "top_6_val", "top_12_val", "all_down_bf16",
                       "first_last_blocks_bf16", "bottom_6_val"] == b.schedule_names([0, 2, 4, 6, 12], 6)
    assert s["uniform"] == [] and s["top_2_val"] == ["blocks.11.up", "blocks.11.down"]
    assert set(s["top_12_val"]) == set(ranking[:12]) and s["top_12_val"] == sorted(s["top_12_val"], key=names.index)
    assert s["all_down_bf16"] == [f"blocks.{i}.down" for i in range(12)]
    assert s["first_last_blocks_bf16"] == names[:5] + names[-5:] and s["bottom_6_val"] == names[:6]
    assert set(s["top_6_val"]).isdisjoint(s["bottom_6_val"])
    for bad in (ranking[:-1], ranking[:-1] + [ranking[0]]):
        with pytest.raises(ValueError, match="every block linear"):
            b.make_schedules(bad, 12, [0, 2], 2)
    with pytest.raises(ValueError, match="budgets"):
        b.schedule_names([2, 4], 2)
    with pytest.raises(ValueError, match="budgets"):
        b.schedule_names([0, 2, 4], 6)
    cells = b.grid_cells(b.CANONICAL)
    assert len(cells) == 4 * 8 + 2 and len(b.part_c_methods(b.CANONICAL)) == 36
    assert ("kron_hadamard_full_gptq", "uniform") in cells and ("kron_hadamard_full_gptq", "top_2_val") not in cells
    assert b.schedules_sha256({"a": ranking}, {"a": s}) != b.schedules_sha256({"a": names}, {"a": s})


@needs_fp4
def test_proxy_ranking_maps_relative_depth():
    ranking = sel.layer_names(12)[::-1]
    proxy = b.proxy_ranking(ranking, 12, 6)
    assert sorted(proxy) == sorted(sel.layer_names(6)) and proxy[:5] == sel.layer_names(6)[:-6:-1]
    depth = [int(n.split(".")[1]) for n in b.proxy_ranking([f"blocks.{i}.qkv" for i in range(12)] + [
        f"blocks.{i}.{k}" for i in range(12) for k in ("out", "gate", "up", "down")], 12, 6) if n.endswith("qkv")]
    assert depth == [0, 1, 2, 3, 4, 5]
    assert b.proxy_ranking(sel.layer_names(3), 3, 2)[:10] == [f"blocks.{i}.{k}" for i in (0, 1) for k in sel.LINEAR_KINDS]
    assert b.proxy_ranking(sel.layer_names(3), 3, 3) == sel.layer_names(3)


@needs_fp4
def test_concentration_statistics():
    assert b.gini([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0) and b.gini([0.0, 0.0, 0.0, 4.0]) == pytest.approx(0.75)
    assert b.gini([0.0, 0.0]) is None
    assert b.spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert b.spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert b.spearman([1.0, 1.0, 1.0], [3.0, 2.0, 1.0]) is None
    assert b._ranks([5.0, 1.0, 5.0, 3.0]) == [3.5, 1.0, 3.5, 2.0]
    names = sel.layer_names(2)
    assert b.rank_layers([0.0, 2.0, 2.0, -1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0], names)[:3] == [names[4], names[1], names[2]]

    def unit(seed, gains):
        return {"seed": seed, "sensitivity": {"bf16_nll": 1.0, "all_w4a4_nll": 2.0,
                                              "restore_bf16_nll": [2.0 - g for g in gains],
                                              "isolate_w4a4_nll": [1.0 + g for g in gains]}}

    gains = [0.5, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.25, 0.0, -0.1]
    p = b.sensitivity_profile([unit(1, gains), unit(2, gains), unit(3, gains)], 2, [1, 2, 4])
    c = p["concentration"]["restore_bf16"]
    assert p["ranking"][:3] == [names[0], names[4], names[7]] and p["ranking"][-1] == names[9]
    assert c["positive_sum"] == pytest.approx(1.0) and c["negative_layers"] == 1 and c["sum"] == pytest.approx(0.9)
    assert c["top_k_share"] == {"1": pytest.approx(0.5), "2": pytest.approx(0.75), "4": pytest.approx(1.0)}
    assert c["by_kind"]["qkv"]["share"] == pytest.approx(0.5) and c["by_kind"]["down"]["share"] == pytest.approx(0.25)
    assert [x["share"] for x in c["by_block"]] == [pytest.approx(0.75), pytest.approx(0.25)]
    assert p["additivity"]["restore_bf16"] == pytest.approx(0.9) and p["w4a4_delta_nll"]["mean"] == pytest.approx(1.0)
    assert p["agreement"]["seed_spearman"]["restore_bf16"] == [pytest.approx(1.0)] * 3
    assert p["agreement"]["restore_vs_isolate_spearman"] == pytest.approx(1.0)
    assert p["agreement"]["seed_top_k_overlap"]["2"] == [2, 2, 2]


@needs_fp4
def test_contrast_specs_and_scoring_counts():
    specs = b.contrast_specs(b.CANONICAL, 12)
    kinds = [s["kind"] for s in specs]
    assert kinds.count("budget_vs_uniform") == 16 and kinds.count("val_ranked_vs_all_down") == 4
    assert kinds.count("val_ranked_vs_negative_control") == 4 and kinds.count("method_vs_had_b16") == 15
    assert {"kind": "val_ranked_vs_negative_control", "x": "had_b16_gptq@top_6_val", "y": "had_b16_gptq@bottom_6_val",
            "k": [6, 6]} in specs
    assert all(s["x"] != s["y"] for s in specs) and len({(s["x"], s["y"]) for s in specs}) == len(specs)
    want = b.expected_scorings(b.CANONICAL)
    assert want == {"val_at_schedule_freeze": 6 * 124, "val": 6 * 124 + 6 * 35, "test": 6 * 39}
    assert b.verdict({"mean": -1.0, "p_holm": 0.01}) == "helps (significant)"
    assert b.verdict({"mean": 1.0, "p_holm": 0.5}) == "ties (loses direction, not significant)"
    assert b.SIGN_FLIP_MIN_P == 0.25 and b.N_SEEDS == 3


@needs_fp4
def test_ledger_refuses_test_before_the_freeze_and_val_after_it():
    config = h.ModelConfig(vocab_size=64, width=64, layers=1, heads=4, hidden=128, sequence_length=16, micro_batch=4,
                           grad_accum=1)
    torch.manual_seed(0)
    model = Transformer(config).cuda().to(torch.bfloat16).eval()
    rng = torch.Generator().manual_seed(0)
    data = {k: torch.randint(0, 64, (16 * 9 + 1,), generator=rng).numpy().astype("uint16") for k in ("train", "val", "test")}
    splits = c4.SplitLedger(data)
    ledger = b.Ledger(splits, torch.device("cuda"), None)
    with splits.forbid("test"):
        a = ledger.score(model, "val", config)
        assert a["windows"] == 9 and a["tokens"] == 144 and a["span"] == [0, 145] and a["nll"] == ledger.score(model, "val", config)["nll"]
        with pytest.raises(RuntimeError, match="after every schedule is frozen"):
            ledger.score(model, "test", config)
        ledger.freeze()
        with pytest.raises(RuntimeError, match="locked"):  # frozen, but the split is still locked
            ledger.score(model, "test", config)
    assert splits.reads["test"] == 0 and ledger.record()["split_reads_at_freeze"]["test"] == 0
    with pytest.raises(RuntimeError, match="after the freeze"):
        ledger.score(model, "val", config)
    with pytest.raises(RuntimeError, match="after the freeze"):
        ledger.score_reference(model, "val", config)
    t = ledger.score(model, "test", config)
    record = ledger.record()
    assert record["test_scored_only_after_freeze"] is True and record["frozen_after_val_scorings"] == 2
    assert record["test_scorings"] == 1 and record["val_scorings"] == 2  # refused scorings are not counted
    # The scored forward has no autocast: the NLL is the FP32 cross entropy of the model's own logits.
    windows = torch.from_numpy(data["test"].astype("int64")).cuda()[:145].unfold(0, 17, 16)
    with torch.inference_mode():
        total = sum(F.cross_entropy(model(w[None, :-1]).float().flatten(0, 1), w[1:], reduction="sum").double()
                    for w in windows)
    assert len(windows) == 9 and t["nll"] == pytest.approx((total / 144).item(), abs=2e-3)
    ref = q.evaluate_split(model, data["test"], 16, 4, torch.device("cuda"))  # the C6-01 protocol (BF16 autocast)
    assert t["nll"] == pytest.approx(ref["nll"], abs=1e-2) and t["tokens"] == ref["tokens"]
    capped = b.Ledger(c4.SplitLedger(data), torch.device("cuda"), 5)
    assert capped.score(model, "val", config)["windows"] == 5


# ------------------------------------------------------------------ driver guards
@needs_fp4
def test_cli_guards(tmp_path):
    with pytest.raises(SystemExit):
        b.parse_args(["--synthetic-shakedown"])  # needs an output
    with pytest.raises(SystemExit, match="reserved"):
        b.parse_args(["--synthetic-shakedown", "--output", str(tmp_path / "cycle6_c6_03_x.json")])
    with pytest.raises(SystemExit, match="no options"):
        b.parse_args(["--output", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="no options"):
        b.parse_args(["--silent"])
    with pytest.raises(SystemExit):
        b.parse_args(["--validate", "x.json", "--synthetic-shakedown"])
    with pytest.raises(SystemExit):
        b.parse_args(["--synthetic", "--output", str(tmp_path / "y.json")])  # no abbreviations
    args = b.parse_args(["--synthetic-shakedown", "--output", str(tmp_path / "y.json")])
    assert args.synthetic_shakedown and args.output == tmp_path / "y.json"
    assert b.parse_args([]).output == b.CANONICAL_OUTPUT
    assert b.reserved(Path(b.RESULT_REPO_PATH)) and not b.reserved(tmp_path / "y.json")
    assert b.rejected_path(b.CANONICAL_OUTPUT).name == "rejected_c6_03_selective_mixed_precision.json.rejected.json"
    assert not b.reserved(b.rejected_path(b.CANONICAL_OUTPUT))
    assert b.work_dir(tmp_path / "y.json") == tmp_path / "y.json.work"


@needs_fp4
def test_idle_gpu_verdict_and_canonical_host_rules(tmp_path):
    spec = {"samples": 3, "interval_seconds": 0.0, "max_utilization_pct": 10.0}
    idle = [{"utilization_pct": u, "memory_used_mib": 2000.0} for u in (2.0, 3.0, 40.0)]
    assert b._idle_verdict(idle, spec) == {"median_utilization_pct": 3.0, "max_utilization_pct": 10.0, "idle": True}
    busy = [{"utilization_pct": u, "memory_used_mib": 9000.0} for u in (99.0, 30.0, 12.0)]
    assert b._idle_verdict(busy, spec)["idle"] is False
    assert b._idle_verdict([{"utilization_pct": None, "memory_used_mib": None}], spec)["idle"] is False
    assert b._idle_verdict([{"utilization_pct": True, "memory_used_mib": 1.0}], spec)["idle"] is False
    check = b.idle_gpu_check(torch.device("cuda"), {**spec, "samples": 2})
    assert len(check["samples"]) == 2 and check["idle"] is (check["median_utilization_pct"] <= 10.0)
    with pytest.raises(RuntimeError, match="clean"):
        b.require_canonical_host(torch.device("cuda"), {"git_sha": "a" * 40, "git_dirty": True}, tmp_path / "z.json")
    with pytest.raises(RuntimeError, match="clean"):
        b.require_canonical_host(torch.device("cuda"), {"git_sha": None, "git_dirty": False}, tmp_path / "z.json")
    with pytest.raises(RuntimeError, match="sm_120"):
        b.require_canonical_host(torch.device("cpu"), {"git_sha": "a" * 40, "git_dirty": False}, tmp_path / "z.json")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    monkeypatch.setattr(b, "ROOT", root)
    monkeypatch.setattr(c503, "ROOT", root)
    monkeypatch.setattr(b, "CANONICAL_OUTPUT", root / b.RESULT_REPO_PATH)
    return root


def _leftovers(directory):
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


@needs_fp4
def test_atomic_writer_guards(sandbox, tmp_path):
    payload = {"a": [1, 2.5, None]}
    assert b.write_json_atomic(b.CANONICAL_OUTPUT, payload, canonical_dest=True) == payload
    assert json.loads(b.CANONICAL_OUTPUT.read_text()) == payload and _leftovers(sandbox / "results") == []
    with pytest.raises(RuntimeError, match="written once"):
        b.require_canonical_host(torch.device("cuda"), {"git_sha": "a" * 40, "git_dirty": False}, b.CANONICAL_OUTPUT)
    b.CANONICAL_OUTPUT.unlink()
    target = tmp_path / "outside.json"
    b.CANONICAL_OUTPUT.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        b.write_json_atomic(b.CANONICAL_OUTPUT, payload, canonical_dest=True)
    with pytest.raises(RuntimeError, match="written once"):  # a dangling symlink also blocks the run
        b.require_canonical_host(torch.device("cuda"), {"git_sha": "a" * 40, "git_dirty": False}, b.CANONICAL_OUTPUT)
    assert not target.exists()
    b.CANONICAL_OUTPUT.unlink()
    for bad in (sandbox / "results" / ".." / "results" / b.CANONICAL_OUTPUT.name,
                Path("results/../results") / b.CANONICAL_OUTPUT.name):
        with pytest.raises(ValueError, match="parent traversal"):
            b.write_json_atomic(bad, payload, canonical_dest=True)
    with pytest.raises(ValueError, match="canonical result goes to"):
        b.write_json_atomic(sandbox / "results" / "cycle6_c6_03_alias.json", payload, canonical_dest=True)
    with pytest.raises(ValueError, match="canonical result goes to"):
        b.verify_canonical_output_path(tmp_path / "plain.json")
    with pytest.raises(ValueError, match="outside"):
        b.write_json_atomic(tmp_path / "cycle6_c6_03_x.json", payload)  # a reserved name outside ROOT
    b.write_json_atomic(b.CANONICAL_OUTPUT, payload, canonical_dest=True)
    with pytest.raises(FileExistsError):  # no-replace publication
        b.write_json_atomic(b.CANONICAL_OUTPUT, {"trial": 2}, canonical_dest=True)
    assert json.loads(b.CANONICAL_OUTPUT.read_text()) == payload and _leftovers(sandbox / "results") == []
    with pytest.raises(ValueError):
        b.write_json_atomic(sandbox / "results" / "nan.json", {"x": float("nan")})
    plain = sandbox / "results" / "plain.json"
    b.write_json_atomic(plain, {"trial": 1})
    b.write_json_atomic(plain, {"trial": 2})  # ordinary outputs may be replaced
    assert json.loads(plain.read_text()) == {"trial": 2}
    b.CANONICAL_OUTPUT.unlink()
    (sandbox / "results").rename(sandbox / "real")
    (sandbox / "results").symlink_to(sandbox / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        b.write_json_atomic(b.CANONICAL_OUTPUT, payload, canonical_dest=True)
    assert _leftovers(sandbox / "real") == []


@needs_fp4
def test_test_access_log_appends_and_reports_earlier_openings(tmp_path):
    log = tmp_path / "evidence" / "test_access_log.jsonl"
    first = b.record_test_access({"git_sha": "a" * 40}, "1" * 16, "f" * 64, log, "label")
    second = b.record_test_access({"git_sha": "b" * 40}, "2" * 16, "e" * 64, log, "label")
    assert first["prior_openings"] == [] and second["prior_openings"] == [first["this_opening"]]
    assert [json.loads(line) for line in log.read_text().splitlines()] == [first["this_opening"], second["this_opening"]]
    assert set(first["this_opening"]) == {"git_sha", "run_config_hash", "timestamp", "schedules_sha256"}


# ------------------------------------------------------------------ validator on a shakedown run
@pytest.fixture(scope="module")
def shakedown(tmp_path_factory):
    out = tmp_path_factory.mktemp("c6_03") / "shakedown.json"
    args = b.parse_args(["--synthetic-shakedown", "--silent", "--output", str(out)])
    payload = b.run(args)
    b.write_json_atomic(out, payload)
    return payload


@needs_fp4
def test_shakedown_is_valid_and_complete(shakedown):
    s = shakedown
    assert b.validate_results(copy.deepcopy(s)) == s and s["canonical"] is False and s["shakedown"] is True
    assert s["shared_cross_parity"]["bitwise_failures"] == [] and s["shared_cross_parity"]["cases"] >= 300
    ledger = s["scoring_ledger"]
    assert ledger["test_scored_only_after_freeze"] is True and ledger["split_reads_at_freeze"]["test"] == 0
    assert ledger["val_scorings"] == ledger["frozen_after_val_scorings"] == b.expected_scorings(b.SHAKEDOWN)["val"]
    assert s["data"]["test_access"]["this_opening"]["schedules_sha256"] == s["schedules_sha256"]
    assert s["data"]["test_access"]["prior_openings"] == [] and s["data"]["synthetic"] is True
    hw = s["analysis"]["hardware"]
    assert hw["fp4_gemm_kernels"] == hw["nvfp4_modules"] > 0 and hw["decode_checked_matrices"] == hw["decode_exact_matrices"]
    assert hw["emulated_modules"] == hw["other_modules"] == hw["lt_fallback_layers"] == hw["unshared_up_calls"] == 0
    assert hw["unintended_fallbacks"] == 0 and hw["layers_delegated_to_c5_03_by_design"] == 0
    assert hw["nvfp4_modules"] + hw["bf16_block_linears"] == hw["rows"] * 15
    assert s["part_c"]["design"] == b.PART_C_DESIGN and set(s["meta"]["gpu_memory"]["peak_bytes"]) == {
        "shared_cross_parity", "part_a", "part_b_val", "part_b_test", "part_c_shake_a", "part_c_shake_wide"}
    assert s["analysis"]["hardware_vs_emulation"]["passed"] is True
    assert set(s["part_c"]["models"]) == {"shake_a", "shake_wide"} and set(s["pareto"]) == {"shake_a"}
    for name, row in s["part_c"]["models"].items():
        assert all(row["checks"].values()) and row["shared_calls"]["unshared_up_calls"] == 0
        for shared in b.UNSHARED_OF:
            assert row["summary"]["shared_gate_up"][shared]["cross_mix_launches_saved"] == row["config"]["layers"]
    assert s["part_c"]["models"]["shake_wide"]["weights"]["kind"] == "random_rtn"
    for preset in s["protocol"]["presets"]:
        assert sorted(s["rankings"][preset]) == sorted(sel.layer_names(3))
        assert s["schedules"][preset] == b.make_schedules(s["rankings"][preset], 3, [0, 1, 2, 3, 6], 3)
        assert len(s["analysis"]["contrasts"][preset]) == len(b.contrast_specs(b.SHAKEDOWN, 3))
    with pytest.raises(ValueError, match="canonical"):
        b.validate_results(copy.deepcopy(s), canonical=True)


def _unit(p, i=0):
    return p["units"][i]


def _row(p, cell="had_b16_gptq@top_2_val", i=0):
    return next(r for r in _unit(p, i)["grid"] if b.cell_key(r["method"], r["schedule"]) == cell)


def _model(p, name=None):
    return p["part_c"]["models"][name] if name else next(iter(p["part_c"]["models"].values()))


def _swap_ranking(p):
    r = next(iter(p["rankings"].values()))
    r[0], r[1] = r[1], r[0]


def _tamper(payload, fn):
    bad = copy.deepcopy(payload)
    fn(bad)
    return bad


def _rehash(p):
    found = {k: v["sha256"] for k, v in p["data"]["splits"].items()}
    p["run_config_hash"] = b.run_config_hash(p["shakedown"], p["protocol"], p["meta"]["code_sha256"], p["meta"]["git_sha"],
                                             p["meta"]["environment"], found)
    p["data"]["test_access"]["this_opening"]["run_config_hash"] = p["run_config_hash"]


TAMPERS = {
    "extra key": lambda p: p.__setitem__("extra", 1),
    "missing key": lambda p: p.pop("caveats"),
    "schema": lambda p: p.__setitem__("schema_version", "cycle6_c6_03.v0"),
    "task": lambda p: p.__setitem__("task", "x"),
    "protocol": lambda p: p["protocol"]["timing"].__setitem__("iters", 4),
    "protocol budgets": lambda p: p["protocol"]["budgets"].append(7),
    "pinned input": lambda p: p["pinned_inputs"].__setitem__(b.C6_02_RESULT, "0" * 64),
    "code sha": lambda p: p["meta"].__setitem__("code_sha256", "0" * 64),
    "run config hash": lambda p: p.__setitem__("run_config_hash", "0" * 16),
    "command": lambda p: p["meta"]["command"].__setitem__(1, "other.py"),
    "numerics": lambda p: p["meta"]["numerics"].__setitem__("allow_tf32", True),
    "idle verdict": lambda p: p["meta"]["idle_gpu_check"].__setitem__("idle", not p["meta"]["idle_gpu_check"]["idle"]),
    "idle samples": lambda p: p["meta"]["idle_gpu_check"]["samples"].pop(),
    "part seconds": lambda p: p["meta"]["part_seconds"].__setitem__("part_a", -1.0),
    "canonical flag": lambda p: p.__setitem__("canonical", True),
    "parity failure": lambda p: p["shared_cross_parity"]["bitwise_failures"].append(["x"]),
    "parity count": lambda p: p["shared_cross_parity"].__setitem__("cases", p["shared_cross_parity"]["cases"] + 1),
    "data roles": lambda p: p["data"]["roles"].__setitem__("schedule_selection", "test"),
    "data synthetic": lambda p: p["data"].__setitem__("synthetic", False),
    "test access digest": lambda p: p["data"]["test_access"]["this_opening"].__setitem__("schedules_sha256", "0" * 64),
    "test access git": lambda p: p["data"]["test_access"]["this_opening"].__setitem__("git_sha", "0" * 40),
    "test access early": lambda p: p["data"]["test_access"]["this_opening"].__setitem__(
        "timestamp", p["meta"]["timestamp_start"]),
    "test access later prior": lambda p: p["data"]["test_access"]["prior_openings"].append(
        {**p["data"]["test_access"]["this_opening"], "timestamp": p["meta"]["timestamp_end"]}),
    "test access malformed prior": lambda p: p["data"]["test_access"]["prior_openings"].append({"timestamp": None}),
    "ledger test before freeze": lambda p: p["scoring_ledger"].__setitem__("test_scored_only_after_freeze", False),
    "ledger val count": lambda p: p["scoring_ledger"].__setitem__("val_scorings", p["scoring_ledger"]["val_scorings"] + 1),
    "ledger test read": lambda p: p["scoring_ledger"]["split_reads_at_freeze"].__setitem__("test", 1),
    "ledger val after freeze": lambda p: p["scoring_ledger"]["split_reads_end"].__setitem__(
        "val", p["scoring_ledger"]["split_reads_end"]["val"] + 1),
    "ledger schedule freeze": lambda p: p["scoring_ledger"].__setitem__("val_scorings_at_schedule_freeze", 0),
    "ranking": _swap_ranking,
    "schedule layer": lambda p: next(iter(p["schedules"].values()))["top_1_val"].__setitem__(0, "blocks.2.out"),
    "schedules digest": lambda p: p.__setitem__("schedules_sha256", "0" * 64),
    "calibration seed": lambda p: next(iter(p["calibration"].values())).__setitem__("seed", 1),
    "calibration starts": lambda p: next(iter(p["calibration"].values()))["starts"].__setitem__(0, 1),
    "unit order": lambda p: p["units"].reverse(),
    "unit training hash": lambda p: _unit(p)["training"].__setitem__("checkpoint_sha256", "xyz"),
    "unit decode": lambda p: _unit(p)["candidates"]["hadamard_b16"].__setitem__("hw_weights_decode_exact_matrices", 14),
    "unit c6_01 match": lambda p: _unit(p)["candidates"]["hadamard_b16"].__setitem__("matches_c6_01", True),
    "unit sensitivity nll": lambda p: _unit(p)["sensitivity"]["restore_bf16_nll"].__setitem__(
        0, _unit(p)["sensitivity"]["restore_bf16_nll"][0] - 1.0),
    "unit sensitivity length": lambda p: _unit(p)["sensitivity"]["isolate_w4a4_nll"].pop(),
    "unit bf16 windows": lambda p: _unit(p)["bf16"]["val"].__setitem__("windows", 47),
    "unit compiled nll": lambda p: _unit(p)["bf16_compiled"]["test"].__setitem__("nll", 9.0),
    "unit bf16 kernels": lambda p: _unit(p)["bf16_kernels"].__setitem__("fp4_gemm", 1),
    "unit uniform rescore": lambda p: _unit(p)["sensitivity"].__setitem__("all_w4a4_nll", 1.0),
    "row fp4 gemm": lambda p: _row(p)["kernels"].__setitem__("fp4_gemm", _row(p)["kernels"]["fp4_gemm"] - 1),
    "row bf16 gemm": lambda p: _row(p)["kernels"].__setitem__("gemm", _row(p)["kernels"]["gemm"] + 1),
    "row kernel kind": lambda p: _row(p)["kernels"].__setitem__("mystery", 1),
    "row census": lambda p: _row(p)["census"].__setitem__("bf16_block_linears", 3),
    "row emulated": lambda p: _row(p)["census"].update(emulated_modules=1, nvfp4_modules=12),
    "row fallback": lambda p: _row(p).__setitem__("lt_fallback_layers", 1),
    "row unshared up": lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform").__setitem__("val_unshared_up_calls", 1),
    "row shared unused": lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform").__setitem__("test_shared_up_calls", 0),
    "row cross mix": lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform")["kernels"].__setitem__(
        "cross_mix", 15),
    "row nll": lambda p: _row(p).__setitem__("test_nll", _row(p)["test_nll"] - 0.01),
    "row tokens": lambda p: _row(p).__setitem__("val_tokens", 1),
    "row count": lambda p: _row(p).__setitem__("bf16_layer_count", 3),
    "row shared nll": lambda p: _row(p, "kron_hadamard_full_gptq@uniform").update(
        val_nll=_row(p, "kron_hadamard_full_gptq@uniform")["val_nll"] + 1e-6,
        val_delta_nll=_row(p, "kron_hadamard_full_gptq@uniform")["val_delta_nll"] + 1e-6),
    "row missing": lambda p: _unit(p)["grid"].pop(),
    "emulation diff": lambda p: _unit(p)["emulation"]["val"].__setitem__("abs_diff", 0.0),
    "emulation tolerance": lambda p: _unit(p)["emulation"]["test"].update(emulated_nll=9.0, abs_diff=abs(
        _unit(p)["emulation"]["test"]["hw_nll"] - 9.0)),
    "emulation census": lambda p: _unit(p)["emulation"]["census"].__setitem__("nvfp4_modules", 1),
    "part c check": lambda p: _model(p)["checks"].__setitem__("bf16_graph_logits_equal_eager_bitwise", False),
    "part c shared check": lambda p: _model(p)["checks"].pop("shared_kron_hadamard_full_gptq@uniform_logits_equal_unshared_bitwise"),
    "part c raw sample": lambda p: _model(p)["timing"]["bf16_graph"]["gpu"]["event_samples_ms"][0].__setitem__(0, 1e3),
    "part c median": lambda p: _model(p)["timing"]["had_b16_gptq@uniform"]["gpu"].__setitem__("median_ms", 1e-6),
    "part c orders": lambda p: _model(p)["williams_orders"].reverse(),
    "part c fp4": lambda p: _model(p)["kernel_kinds_per_forward"]["had_b16_gptq@top_2_val"].__setitem__("fp4_gemm", 15.0),
    "part c cross mix": lambda p: _model(p)["kernel_kinds_per_forward"]["shared_cross_full_butterfly_b16_gptq@uniform"]
    .__setitem__("cross_mix", 15.0),
    "part c fractional launches": lambda p: _model(p)["kernel_kinds_per_forward"]["bf16_graph"].__setitem__(
        "gemm", _model(p)["kernel_kinds_per_forward"]["bf16_graph"]["gemm"] + 1 / 3),
    "part c census": lambda p: _model(p)["census"]["had_b16_gptq@uniform"].__setitem__("other_modules", 1),
    "part c unshared calls": lambda p: _model(p)["shared_calls"].__setitem__("unshared_up_calls", 2),
    "part c fallback": lambda p: _model(p)["lt_fallback_layers"].__setitem__("had_b16_gptq@uniform", 1),
    "part c weights": lambda p: _model(p, "shake_a")["weights"].__setitem__("checkpoint_sha256", "0" * 64),
    "part c schedules": lambda p: _model(p, "shake_wide")["schedules"]["top_1_val"].__setitem__(0, "blocks.1.out"),
    "part c compiled parity": lambda p: _model(p)["bf16_compiled_parity"].__setitem__("logits_finite", False),
    "part c logits keys": lambda p: _model(p)["logits_rel_diff_vs_bf16"].pop("had_b16_gptq@uniform"),
    "part c summary": lambda p: _model(p)["summary"]["methods"]["bf16_graph"].__setitem__("ms", 1.0),
    "part c models": lambda p: p["part_c"]["models"].pop("shake_wide"),
    "part c design": lambda p: p["part_c"].__setitem__("design", "x"),
    "part c tokens": lambda p: _model(p)["weights"].__setitem__("tokens", "test.bin"),
    "parity kinds": lambda p: p["shared_cross_parity"].update(
        cases=p["shared_cross_parity"]["cases"] - p["shared_cross_parity"]["case_kinds"].pop("fallback")),
    "telemetry": lambda p: p["meta"]["gpu_telemetry"].pop("end"),
    "gpu memory": lambda p: p["meta"]["gpu_memory"]["peak_bytes"].__setitem__("part_a", [0, 0]),
    "gpu memory parts": lambda p: p["meta"]["gpu_memory"]["peak_bytes"].pop("part_b_val"),
    "butterfly fit": lambda p: _unit(p)["candidates"]["cross_full_butterfly_b16"]["butterfly_fits"]["qkv"].__setitem__(
        "steps", 1),
    "butterfly fit missing": lambda p: _unit(p)["candidates"]["cross_full_butterfly_b16"].__setitem__(
        "butterfly_fits", None),
    "analysis contrast": lambda p: next(iter(p["analysis"]["contrasts"].values()))[0]["test"].__setitem__("p_holm", 0.0),
    "analysis gini": lambda p: next(iter(p["analysis"]["sensitivity"].values()))["concentration"]["restore_bf16"]
    .__setitem__("gini", 0.99),
    "analysis hardware": lambda p: p["analysis"]["hardware"].__setitem__("unshared_up_calls", 1),
    "pareto frontier": lambda p: next(iter(p["pareto"].values()))["frontier"].pop(),
    "pareto point": lambda p: next(iter(p["pareto"].values()))["points"][0].__setitem__("test_nll", 0.5),
    "summary": lambda p: p["summary"]["hardware"].__setitem__("rows", 1),
    "caveats": lambda p: p["caveats"].append("x"),
}


def _resummarize(p: dict) -> None:
    """Recompute every derived record after a raw-record change (so only the raw check can fail)."""
    for row in p["part_c"]["models"].values():
        row["summary"] = b.summarize_part_c_model(row, p["protocol"])
    p["analysis"] = b.analyze(p)
    p["pareto"] = b.pareto(p)
    p["summary"] = b.summarize(p)
    p["caveats"] = b.caveats(p)


def _truncate_round_means(p: dict) -> None:
    gpu = _model(p)["timing"]["bf16_compiled"]["gpu"]
    gpu.update(b.e2e._stats(gpu["samples_ms"][:1]))


def _boolean_batch(p: dict) -> None:
    row = _model(p, "shake_wide")
    row["batch"] = True
    row["tokens_per_call"] = row["config"]["sequence_length"]


def _contradictory_compiled_errors(p: dict) -> None:
    cp = _model(p)["bf16_compiled_parity"]
    cp.update(logits_max_abs_diff_vs_bf16_graph=0.0, logits_rel_diff_vs_bf16_graph=0.01)
    _model(p)["logits_rel_diff_vs_bf16"]["bf16_compiled"] = 0.01


def _boolean_protocol_seed(p: dict) -> None:
    p["protocol"]["seeds"][0] = True
    _rehash(p)


# Contradictions that survive a recomputation of every derived record: (mutation, the check that rejects it).
PROBES = {
    "boolean unit seed": (lambda p: _unit(p).__setitem__("seed", True), "config"),
    "boolean protocol seed": (_boolean_protocol_seed, "protocol differs"),
    "boolean kernel count": (lambda p: _unit(p)["bf16_kernels"].__setitem__("other", True), "BF16 kernel profile"),
    "boolean row count": (lambda p: _row(p, "had_b16_gptq@top_1_val").__setitem__("bf16_layer_count", True),
                          "BF16 layer count"),
    "boolean batch": (_boolean_batch, "config"),
    "boolean fallback count": (lambda p: _row(p).__setitem__("lt_fallback_layers", False), "fell back"),
    "truncated round means": (_truncate_round_means, "GPU round count"),
    "negative launch count": (lambda p: _model(p)["kernel_kinds_per_forward"]["bf16_compiled"].__setitem__("other", -1.0),
                              "BF16 kernel profile"),
    "zero max-abs with positive rel-L2": (_contradictory_compiled_errors, "compiled BF16 logits record"),
    "emulation zero diff": (lambda p: _unit(p)["emulation"]["val"].__setitem__("abs_diff", 0.0), "emulation"),
    "shared mix without pairs": (lambda p: _row(p, "had_b16_gptq@uniform").__setitem__("val_shared_up_calls", 4),
                                 "recomputed or not used"),
    "delta nll": (lambda p: _row(p).__setitem__("val_delta_nll", 0.0), "score"),
    "ppl": (lambda p: _row(p).__setitem__("test_ppl", 1.0), "score"),
    "decode not exact": (lambda p: _unit(p)["candidates"]["kron_hadamard_full"].__setitem__(
        "hw_weights_decode_exact_matrices", 0), "decode bit for bit"),
    "test read before freeze": (lambda p: p["scoring_ledger"]["split_reads_at_freeze"].__setitem__("test", 2),
                                "unread at the freeze"),
    "test scoring before freeze": (lambda p: p["scoring_ledger"].__setitem__("test_scored_only_after_freeze", False),
                                   "precedes the freeze"),
    "frozen val count": (lambda p: p["scoring_ledger"].__setitem__("frozen_after_val_scorings", 3), "precedes the freeze"),
    "fewer cross mixes saved": (lambda p: _model(p)["kernel_kinds_per_forward"]
                                ["kron_hadamard_full_gptq@uniform"].__setitem__("cross_mix", 13.0), "cross-mix launches"),
    "bf16 gemm in w4a4 cell": (lambda p: _model(p)["kernel_kinds_per_forward"]["had_b16_gptq@top_3_val"].__setitem__(
        "gemm", _model(p)["kernel_kinds_per_forward"]["had_b16_gptq@top_3_val"]["gemm"] - 1.0), "BF16 GEMM launches"),
    "static cell with amax": (lambda p: _model(p)["kernel_kinds_per_forward"]["had_b16_gptq_static@uniform"].__setitem__(
        "amax", 1.0), "quantizer launches"),
    "idle samples": (lambda p: p["meta"]["idle_gpu_check"]["samples"][0].__setitem__("utilization_pct", 99.0),
                     "idle_gpu_check"),
}


def _probe(payload, name):
    fn, match = PROBES[name]

    def mutate(p):
        fn(p)
        _resummarize(p)

    return _tamper(payload, mutate), match


@needs_fp4
@pytest.mark.parametrize("name", sorted(PROBES))
def test_validator_rejects_contradictions_on_a_shakedown(shakedown, name):
    bad, match = _probe(shakedown, name)
    with pytest.raises(ValueError, match=match):
        b.validate_results(bad)


@needs_fp4
@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_validator_rejects_tampering_of_a_shakedown(shakedown, name):
    with pytest.raises(ValueError):
        b.validate_results(_tamper(shakedown, TAMPERS[name]))


@needs_fp4
def test_validator_recomputes_rankings_and_schedules_from_the_val_records(shakedown):
    """A changed per-layer val NLL changes the ranking: the stored schedules then no longer follow the records."""
    def boost_last(p):  # make the least sensitive layer of the first model the most sensitive, in every seed
        preset = next(iter(p["protocol"]["presets"]))
        index = b.sel.layer_names(3).index(p["rankings"][preset][-1])
        for u in p["units"]:
            if u["preset"] == preset:
                u["sensitivity"]["restore_bf16_nll"][index] -= 1.0

    with pytest.raises(ValueError, match="rankings or schedules differ"):
        b.validate_results(_tamper(shakedown, boost_last))
    assert b.timing_anomalies(shakedown) == shakedown["summary"]["timing_anomalies"]


@needs_fp4
def test_external_evidence_of_a_shakedown(shakedown, tmp_path):
    out = Path(shakedown["meta"]["argv"][shakedown["meta"]["argv"].index("--output") + 1])
    evidence = b.work_dir(out) / "run_evidence"
    checkpoints = {p: b.work_dir(out) / "checkpoints" for p in shakedown["protocol"]["presets"]}
    report = b.verify_external_evidence(shakedown, evidence_dir=evidence, checkpoint_dirs=checkpoints)
    assert report["test_access_log"] == "verified" and set(report["checkpoints"].values()) == {"verified"}
    assert b.verify_external_evidence(shakedown, evidence_dir=tmp_path, checkpoint_dirs={})["test_access_log"] == "absent"
    (tmp_path / b.TEST_ACCESS_LOG_NAME).write_text(json.dumps({"git_sha": None}) + "\n")
    with pytest.raises(ValueError, match="test-access log"):
        b.verify_external_evidence(shakedown, evidence_dir=tmp_path, checkpoint_dirs={})
    name = _unit(shakedown)["training"]["checkpoint_file"]
    (tmp_path / name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        b.verify_external_evidence(shakedown, evidence_dir=evidence,
                                   checkpoint_dirs={_unit(shakedown)["preset"]: tmp_path})


# ------------------------------------------------------------------ the committed canonical result
@pytest.fixture(scope="module")
def canonical():
    if CANONICAL_SHA256 is None:  # the producer commit, before its canonical run
        pytest.skip("the canonical result is pinned in the commit that adds it")
    data = CANONICAL_RESULT.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CANONICAL_SHA256
    return json.loads(data)


@needs_fp4
def test_committed_canonical_result_is_pinned_and_valid(canonical):
    payload = b.validate_results(copy.deepcopy(canonical), canonical=True, output=b.CANONICAL_OUTPUT)
    assert payload["canonical"] is True and payload["meta"]["git_dirty"] is False
    producer = payload["meta"]["git_sha"]
    assert producer == CANONICAL_PRODUCER and payload["schema_version"] == "cycle6_c6_03.v1"
    assert b._matches_current_summary_code(producer)
    assert payload["meta"]["code_modules"] == list(b._code_modules_at_commit(producer))
    assert payload["meta"]["idle_gpu_check"]["idle"] is True and payload["meta"]["argv"] == []
    assert payload["pinned_inputs"] == b.PINNED_INPUTS
    assert [(u["preset"], u["seed"]) for u in payload["units"]] == [(p, s) for p in ("50m", "120m") for s in (1, 2, 3)]
    ledger = payload["scoring_ledger"]
    assert ledger["test_scored_only_after_freeze"] is True and ledger["split_reads_at_freeze"]["test"] == 0
    assert ledger["val_scorings"] == ledger["frozen_after_val_scorings"] == 6 * 124 + 6 * 35 and ledger["test_scorings"] == 6 * 39
    assert payload["data"]["test_access"]["prior_openings"] == []
    assert payload["data"]["splits"]["test"]["sha256"] == q.EXPECTED_SHA256["test"]
    for u in payload["units"]:
        assert u["bf16"]["test"]["tokens"] == 1_999_872 and len(u["grid"]) == 34
        ref = b.c6_01_reference(b.CANONICAL["presets"][u["preset"]]["c6_01_cell"], u["seed"])
        assert u["training"]["checkpoint_sha256"] == ref["training"]["checkpoint_sha256"]
        for r in u["grid"]:
            k = r["bf16_layer_count"]
            assert r["kernels"]["fp4_gemm"] == r["census"]["nvfp4_modules"] == 60 - k
            assert r["census"]["bf16_block_linears"] == k and r["kernels"]["gemm"] == u["bf16_kernels"]["gemm"] - 60 + k
            assert r["lt_fallback_layers"] == r["val_unshared_up_calls"] == r["test_unshared_up_calls"] == 0
    hw = payload["analysis"]["hardware"]
    assert hw["decode_checked_matrices"] == hw["decode_exact_matrices"] == 6 * 3 * 60
    assert hw["emulated_modules"] == hw["other_modules"] == hw["lt_fallback_layers"] == hw["unshared_up_calls"] == 0
    assert hw["unintended_fallbacks"] == 0 and hw["rows"] == 6 * 34
    assert hw["nvfp4_modules"] == hw["fp4_gemm_kernels"] and hw["nvfp4_modules"] + hw["bf16_block_linears"] == 6 * 34 * 60
    assert payload["analysis"]["hardware_vs_emulation"]["max_abs_nll_difference"] <= 1e-3
    assert payload["analysis"]["c6_01_reproduction"]["max_abs_nll_difference"] <= 1e-3
    assert payload["analysis"]["df"] == 2 and payload["analysis"]["sign_flip_min_p"] == 0.25
    assert set(payload["part_c"]["models"]) == {"50m", "120m", "w2048_6l"} and set(payload["pareto"]) == {"50m", "120m"}
    for name, row in payload["part_c"]["models"].items():
        assert list(row["timing"]) == b.part_c_methods(b.CANONICAL) and len(row["williams_orders"]) == 72
        assert all(row["checks"].values()) and row["shared_calls"]["unshared_up_calls"] == 0
        kinds, layers = row["kernel_kinds_per_forward"], row["config"]["layers"]
        for shared, unshared in b.UNSHARED_OF.items():  # 12 fewer cross-mix launches per 12-layer forward
            assert kinds[f"{unshared}@uniform"]["cross_mix"] - kinds[f"{shared}@uniform"]["cross_mix"] == layers
            assert kinds[f"{shared}@uniform"]["cross_mix"] == 4 * layers
        for k in (2, 4, 6, 12):
            assert kinds[f"had_b16_gptq@top_{k}_val"]["fp4_gemm"] == 5 * layers - k
            assert kinds[f"had_b16_gptq@top_{k}_val"]["gemm"] == kinds["bf16_graph"]["gemm"] - 5 * layers + k
    for preset, p in payload["pareto"].items():
        assert {"bf16_compiled", "bf16_graph"} <= {x["method"] for x in p["points"]} and len(p["points"]) == 36
        assert all(x["nll_source"].startswith("live_") for x in p["points"])
    timing = [c for c in payload["caveats"] if "Timing anomalies: " in c]
    assert len(timing) == 1 and b._timing_caveat(payload) in timing[0]
    assert any("df = 2" in c and "0.25" in c for c in payload["caveats"])
    assert b.timing_anomalies(payload) == payload["summary"]["timing_anomalies"]


@needs_fp4
def test_canonical_external_evidence(canonical):
    """The retained run evidence (gitignored ``artifacts/``): the test-access log line and the six checkpoint files."""
    report = b.verify_external_evidence(canonical)
    assert report["test_access_log"] in ("verified", "absent")
    assert set(report["checkpoints"].values()) <= {"verified", "absent"} and len(report["checkpoints"]) == 6
    if (ROOT / b.TEST_ACCESS_LOG_REPO_PATH).is_file():
        assert report["test_access_log"] == "verified"
        hidden = copy.deepcopy(canonical)  # an opening that the record leaves out, or one that the log does not hold
        hidden["data"]["test_access"]["prior_openings"].append(dict(hidden["data"]["test_access"]["this_opening"]))
        with pytest.raises(ValueError, match="test-access log"):
            b.verify_external_evidence(hidden)
    for preset, spec in b.CANONICAL["presets"].items():
        if (ROOT / spec["checkpoint_dir"]).is_dir():
            assert all(v == "verified" for k, v in report["checkpoints"].items() if k.startswith(preset + "/"))


# The shakedown tampers whose targets have other names or sizes in the canonical result (60 block linears per
# model, budgets 2 / 4 / 6 / 12, models 50m / 120m / w2048_6l).
CANONICAL_TAMPER_OVERRIDES = {
    "canonical flag": lambda p: p.__setitem__("canonical", False),
    "data synthetic": lambda p: p["data"].__setitem__("synthetic", True),
    "part c weights": lambda p: _model(p, "50m")["weights"].__setitem__("checkpoint_sha256", "0" * 64),
    "part c schedules": lambda p: _model(p, "w2048_6l")["schedules"]["top_2_val"].__setitem__(0, "blocks.1.out"),
    "part c models": lambda p: p["part_c"]["models"].pop("w2048_6l"),
    "part c tokens": lambda p: _model(p, "w2048_6l")["weights"].__setitem__("tokens", "test.bin"),
    "schedule layer": lambda p: p["schedules"]["50m"]["top_2_val"].__setitem__(0, "blocks.5.out"),
    "unit decode": lambda p: _unit(p)["candidates"]["hadamard_b16"].__setitem__("hw_weights_decode_exact_matrices", 59),
    "unit c6_01 match": lambda p: _unit(p)["candidates"]["hadamard_b16"].__setitem__(
        "matches_c6_01", not _unit(p)["candidates"]["hadamard_b16"]["matches_c6_01"]),
    "unit bf16 windows": lambda p: _unit(p)["bf16"]["val"].__setitem__("windows", 3905),
    "row emulated": lambda p: _row(p)["census"].update(emulated_modules=1, nvfp4_modules=57),
    "row cross mix": lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform")["kernels"].__setitem__("cross_mix", 60),
    "part c fp4": lambda p: _model(p)["kernel_kinds_per_forward"]["had_b16_gptq@top_2_val"].__setitem__("fp4_gemm", 60.0),
    "part c cross mix": lambda p: _model(p)["kernel_kinds_per_forward"][
        "shared_cross_full_butterfly_b16_gptq@uniform"].__setitem__("cross_mix", 60.0),
}


def _canonical_tamper(name):
    return CANONICAL_TAMPER_OVERRIDES.get(name, TAMPERS[name])


@needs_fp4
@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_validator_rejects_tampering_of_the_canonical_result(canonical, name):
    with pytest.raises(ValueError):
        b.validate_results(_tamper(canonical, _canonical_tamper(name)), canonical=True)


CANONICAL_PROBE_OVERRIDES = {
    # five samples: one changed sample keeps the median (and the verdict) consistent, three do not
    "idle samples": (lambda p: [x.__setitem__("utilization_pct", 99.0) for x in p["meta"]["idle_gpu_check"]["samples"][:3]],
                     "idle_gpu_check"),
    "boolean row count": (lambda p: _row(p, "had_b16_gptq@uniform").update(bf16_layer_count=False), "BF16 layer count"),
    "boolean batch": (lambda p: _model(p, "w2048_6l").__setitem__("batch", 4.0), "config"),
    "fewer cross mixes saved": (lambda p: _model(p)["kernel_kinds_per_forward"]["kron_hadamard_full_gptq@uniform"]
                                .__setitem__("cross_mix", 59.0), "cross-mix launches"),
    "bf16 gemm in w4a4 cell": (lambda p: _model(p)["kernel_kinds_per_forward"]["had_b16_gptq@top_6_val"].__setitem__(
        "gemm", _model(p)["kernel_kinds_per_forward"]["had_b16_gptq@top_6_val"]["gemm"] - 1.0), "BF16 GEMM launches"),
}


@needs_fp4
@pytest.mark.parametrize("name", sorted(PROBES))
def test_validator_rejects_contradictions_on_the_canonical_result(canonical, name):
    fn, match = CANONICAL_PROBE_OVERRIDES.get(name, PROBES[name])

    def mutate(p):
        fn(p)
        _resummarize(p)

    with pytest.raises(ValueError, match=match):
        b.validate_results(_tamper(canonical, mutate), canonical=True)


def _busy_gpu(p: dict) -> None:
    idle = p["meta"]["idle_gpu_check"]
    for sample in idle["samples"]:
        sample["utilization_pct"] = 97.0
    idle.update(median_utilization_pct=97.0, idle=False)


CANONICAL_TAMPERS = {
    "checkpoint is not the pinned unit": (lambda p: _unit(p)["training"].__setitem__("checkpoint_file_sha256", "0" * 64),
                                          "pinned C6-01 unit"),
    "another seed's checkpoint": (lambda p: _unit(p).__setitem__("training", copy.deepcopy(_unit(p, 1)["training"])),
                                  "pinned C6-01 unit"),
    "reference nll": (lambda p: _unit(p)["reference"]["test"].__setitem__("c6_01_w4a4_nll", 5.0), "reproduce"),
    "reproduction beyond tolerance": (lambda p: _unit(p)["reference"]["val"].__setitem__(
        "bf16_nll", _unit(p)["reference"]["val"]["bf16_nll"] + 0.01), "reproduce"),
    "calibration draw": (lambda p: p["calibration"]["512"]["starts"].__setitem__(
        0, p["calibration"]["512"]["starts"][0] + 512), "C6-01 draw"),
    "test split hash": (lambda p: p["data"]["splits"]["test"].__setitem__("sha256", "0" * 64) or _rehash(p),
                        "pinned FineWeb-Edu"),
    "busy gpu": (lambda p: _busy_gpu(p), "idle GPU"),
    "timed weights": (lambda p: _model(p, "120m")["weights"]["effective_weights_sha256"].__setitem__(
        "hadamard_b16", "0" * 64), "scored checkpoint"),
    "pareto nll source": (lambda p: p["pareto"]["50m"]["points"][0].__setitem__("nll_source", "c6_01"), "pareto"),
}


@needs_fp4
@pytest.mark.parametrize("name", sorted(CANONICAL_TAMPERS))
def test_validator_rejects_canonical_only_tampering(canonical, name):
    fn, match = CANONICAL_TAMPERS[name]
    with pytest.raises(ValueError, match=match):
        b.validate_results(_tamper(canonical, fn), canonical=True)


@needs_fp4
def test_validator_rejects_the_result_commit_as_producer(canonical):
    """The result commit holds the same summary code as the producer: only its tree (the result file) tells them apart."""
    log = c503._git("log", "-1", "--format=%H", "--", b.RESULT_REPO_PATH)
    result_commit = log.stdout.decode().strip()
    assert c503._is_hex(result_commit, 40) and result_commit != canonical["meta"]["git_sha"]
    assert b._matches_current_summary_code(result_commit)

    def substitute(p):
        p["meta"]["git_sha"] = result_commit
        p["data"]["test_access"]["this_opening"]["git_sha"] = result_commit
        _rehash(p)

    with pytest.raises(ValueError, match="already contains"):
        b.validate_results(_tamper(canonical, substitute), canonical=True)


@needs_fp4
def test_canonical_provenance_tampering_is_rejected(canonical):
    for fn in (lambda p: p["meta"].__setitem__("git_dirty", True),
               lambda p: p["meta"].__setitem__("git_sha", "0" * 40),
               lambda p: p["meta"].__setitem__("argv", ["--synthetic-shakedown"]),
               lambda p: p["meta"]["environment"].__setitem__("capability", [9, 0]),
               lambda p: p["meta"]["code_modules"].pop(),
               lambda p: p["meta"].__setitem__("code_sha256", "0" * 64),
               lambda p: p.__setitem__("shakedown", True)):
        with pytest.raises(ValueError):
            b.validate_results(_tamper(canonical, fn), canonical=True)
    with pytest.raises(ValueError):
        b.validate_results(copy.deepcopy(canonical), canonical=False)
    with pytest.raises(ValueError, match="canonical result goes to"):
        b.validate_results(copy.deepcopy(canonical), canonical=True, output=ROOT / "results" / "other.json")
