"""Checks for Cycle 6 C6-03 (schema v4): selective mixed-precision NVFP4 placement and the shared gate/up mix.

Module tests compare ``SharedGateUpCrossInput`` and ``SharedMLPBlock`` bit for bit with one ``FastCrossInput``
per layer (fused and exact mixes, dtype conversions, state-dict loads, CUDA graphs, kernel launch counts) and
repeat every probe of the GPT 6.2 Astra audit of v1 (``test_high*``, ``test_medium*``, ``AUDIT_PROBES``) and of
its re-check of v2 (``test_v3_*``, ``V3_PROBES``: hooks on the gate inside one call, the SiLU launch order,
damaged mix buffers in the census, and the three validator mutations) and of its re-check of v3 (``test_v4_*``:
``h`` and ``mix`` as padded, transposed, row-strided or negated views with equal logical values, in the census of
the shared pair and of the unshared wrapper, in the forward of the shared pair, and across ``load_state_dict``).
Driver tests cover the schedule and statistics functions, the split ledger, the CLI and writer guards, the
validator (on a shakedown run, with tampering probes) and the committed canonical result, whose SHA-256 and
producer commit are pinned here.
"""

import contextlib
import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()
FP4 = CUDA and hasattr(F, "scaled_mm") and torch.cuda.get_device_capability()[0] >= 10
needs_fp4 = pytest.mark.skipif(not FP4, reason="needs native NVFP4 scaled_mm (sm_100+)")

if CUDA:
    from research.polar_opt import harness_tier2_real as h
    from research.polar_opt.harness_tier2_lm import Block, Transformer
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
CANONICAL_SHA256 = "d40bd8951808d29e7a0f042072e1d04d2b032f5aeac40a324e20fb6264721458"
CANONICAL_PRODUCER = "71b369a72892b4c888862b565094682e6f51ef5a"
# The schedule digest that the v1, v2 and v3 canonical runs froze from val.bin (their test-access log lines).
SUPERSEDED_SCHEDULES_SHA256 = "17be51c04acd2c72489d0fee73f097897c316a4b3ec3ab2dacfe81043f6e6216"
WIDE = ("hadamard_b64", "kron_hadamard_full", "cross_b64_butterfly_b16", "cross_full_butterfly_b16")
STREAM_DELAY_CYCLES = 500_000_000  # the ``torch.cuda._sleep`` of the audit's two-stream probe


def _bits(a, b_):
    return c503._bitwise_equal(a, b_)


def _diff(a, b_):
    """Number of output elements whose bits differ."""
    return c602._mismatches(a, b_)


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


def _audit_pair(exact=False):
    """The fixture of the audit probes: a full mix at width 192, two 64-output adaptive-butterfly layers."""
    shared, gate, up, cross = _pair("cross_full_butterfly_b16", K=192, N=64, exact=exact)
    return shared, gate, (fs.FastCrossInput(gate, cross, exact), fs.FastCrossInput(up, cross, exact))


def _negate_gate_input(module, inputs, output):
    """The forward hook of the v2 re-check: it negates the tensor that the gate layer has just read."""
    inputs[0].neg_()


# Hooks on the inner gate layer during one call (``_gate_hook``). The first four are the post-hooks of the Astra
# re-check of v2; then a forward pre-hook, a global forward hook and a hook that removes itself while it runs.
ASTRA_GATE_HOOKS = ("observe", "negate_gate_output", "negate_outer_input", "negate_mixed_input")
GATE_HOOKS = (*ASTRA_GATE_HOOKS, "pre_negate_mixed_input", "global_negate_mixed_input", "one_shot_negate_mixed_input")


@contextlib.contextmanager
def _gate_hook(kind, gate, outer):
    """``kind`` on ``gate`` for the body of a ``with`` block. ``outer()``: the tensor that the caller gave to the
    pair (the pair input ``x``, or the normalized block activation ``h``)."""
    handle = None

    def post(module, inputs, output):
        if module is not gate:  # a global hook runs for every module
            return
        if kind == "negate_gate_output":
            output.neg_()
        elif kind == "negate_outer_input":
            outer().neg_()
        elif kind != "observe":
            inputs[0].neg_()
        if kind == "one_shot_negate_mixed_input":
            handle.remove()

    def pre(module, inputs):
        inputs[0].neg_()

    assert kind in GATE_HOOKS
    if kind == "pre_negate_mixed_input":
        handle = gate.register_forward_pre_hook(pre)
    elif kind == "global_negate_mixed_input":
        handle = torch.nn.modules.module.register_module_forward_hook(post)
    else:
        handle = gate.register_forward_hook(post)
    try:
        yield
    finally:
        handle.remove()


def _kernel_names(fn):
    """Names of the CUDA kernels of one ``fn()`` in launch order (after one warm-up call)."""
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = sorted((e for e in prof.events() if e.device_type.name == "CUDA"), key=lambda e: e.time_range.start)
    return [e.name[:160] for e in events]


def _role(name):
    return "silu" if "silu" in name.lower() else c602.kernel_kind(name)


def _two_streams(forward):
    """``forward()`` on two CUDA streams: the second stream is delayed, the first runs meanwhile."""
    fast, slow = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (fast, slow):
        with torch.cuda.stream(stream):
            forward()
    torch.cuda.synchronize()
    with torch.cuda.stream(slow):
        torch.cuda._sleep(STREAM_DELAY_CYCLES)
        late = forward()
    with torch.cuda.stream(fast):
        early = forward()
    fast.synchronize()
    still_running = not slow.query()
    torch.cuda.synchronize()
    return early, late, still_running


# ------------------------------------------------------------------ pinned inputs
@needs_fp4
def test_pinned_inputs_are_unchanged():
    """The three kernel / rotation modules, the model module and the three earlier canonical results are untouched."""
    assert b.pinned_inputs() == b.PINNED_INPUTS
    assert set(b.PINNED_INPUTS) == {
        "research/quant_ptq/nvfp4_inference_blackwell.py", "research/quant_ptq/nvfp4_small_shape_blackwell.py",
        "research/quant_ptq/rotated_qat.py", "research/polar_opt/harness_tier2_lm.py", b.C5_03_RESULT, b.C6_01_RESULT,
        b.C6_02_RESULT}
    main = c503._git("show", "origin/main:research/polar_opt/harness_tier2_lm.py")
    if main.returncode == 0:  # ``SharedMLPBlock.forward`` repeats ``Block.forward`` of exactly this file
        assert hashlib.sha256(main.stdout).hexdigest() == b.PINNED_INPUTS["research/polar_opt/harness_tier2_lm.py"]
    assert b.PINNED_INPUTS["research/quant_ptq/nvfp4_inference_blackwell.py"] == c602.PINNED_INPUTS[
        "research/quant_ptq/nvfp4_inference_blackwell.py"]
    assert b.PINNED_INPUTS[b.C6_01_RESULT] == c602.PINNED_INPUTS[c602.C6_01_RESULT]
    assert set(b.SUMMARY_MODULES) <= set(b.code_modules()) and b.DRIVER_MODULE in b.SUMMARY_MODULES
    assert "research.polar_opt.harness_tier2_lm" in b.SUMMARY_MODULES


@needs_fp4
def test_superseded_v1_v2_and_v3_receipts_are_recorded_and_match_git():
    assert b.SCHEMA_VERSION == "cycle6_c6_03.v4" and len(b.SUPERSEDED_RECEIPTS) == 3
    v1, v2, v3 = b.SUPERSEDED_RECEIPTS
    assert v1["schema_version"] == "cycle6_c6_03.v1"
    assert v1["producer_sha"] == "bbbcc0ad287ec85ac522ee24abe0a6b5a5848ccf"
    assert v1["result_commit"] == "a11e0f5b99b8113959808a78f676bc1cf62a5a1f"
    assert v1["result_sha256"] == "32d260157a6dc4b9e3ea58116f65b983af1a3a265dc751919ce6e284109b7caa"
    assert v1["audit_commit"] == "06c28d27dde6b93cfd54b9545f3385c9973d5eff"
    assert "SharedGateUpCrossInput" in v1["reason"] and "audit" in v1["reason"]
    assert v1["test_opening"] == {"git_sha": v1["producer_sha"], "run_config_hash": "e31d91294aff742b",
                                  "timestamp": "2026-11-28T12:54:13-0700", "schedules_sha256": SUPERSEDED_SCHEDULES_SHA256}
    assert v2["schema_version"] == "cycle6_c6_03.v2"
    assert v2["producer_sha"] == "8be081efe658a4c3789a04ff437447e21d19c603"
    assert v2["result_commit"] == "a7419f51b98c1194077b4612f256d133e5957af7"
    assert v2["result_sha256"] == "8c315212bd1daf2a9a23ac1c0dd39c234539610883974d1559ce4fe9c9cfa4a5"
    assert v2["audit_commit"] == "a804ce9cc4436dee9d43bb2150c4fd9e988fdc9b"
    assert v2["test_opening"] == {"git_sha": v2["producer_sha"], "run_config_hash": "c1ce83568ebfe400",
                                  "timestamp": "2026-11-28T16:56:19-0700", "schedules_sha256": SUPERSEDED_SCHEDULES_SHA256}
    for phrase in ("hook", "1e100", "span", "census", "SiLU"):  # the four findings of the re-check and the launch order
        assert phrase in v2["reason"], phrase
    assert v3["schema_version"] == "cycle6_c6_03.v3"
    assert v3["producer_sha"] == "87c607ccbb302e0075ec14caa7f61d49284c342a"
    assert v3["result_commit"] == "055edffedf23dee1fb4ea4deedbb7d311170178c"
    assert v3["result_sha256"] == "780da45bb1c2b6022e171d0f4cc69c9fa804a6f97eb6968e5148da234ec3161b"
    assert v3["audit_commit"] == "1f0b3a20dc2cb18b172f6ebf3a6a3c13ddeddcd7"
    assert v3["test_opening"] == {"git_sha": v3["producer_sha"], "run_config_hash": "111d10c7d5095749",
                                  "timestamp": "2026-11-28T20:45:50-0700",
                                  "schedules_sha256": SUPERSEDED_SCHEDULES_SHA256}
    # the open finding of the re-check of v3: strided views in both census paths, and the strict load kept them
    for phrase in ("strided view", "(8, 2)", "(6, 2)", "both census paths", "32,713 to 32,744 of 32,768",
                   "load_state_dict", "contiguous row-major"):
        assert phrase in v3["reason"], phrase
    assert set(v1) == set(v2) == set(v3)
    assert {r["audit_report"] for r in (v1, v2, v3)} == {"audits/AUDIT_cycle6_c6_03_gpt62_astra.md"}
    assert [r["schema_version"] for r in b.SUPERSEDED_RECEIPTS] == [f"cycle6_c6_03.v{i}" for i in (1, 2, 3)]
    assert len({r[k] for r in (v1, v2, v3) for k in ("producer_sha", "result_commit", "audit_commit")}) == 9
    stamps = [r["test_opening"]["timestamp"] for r in (v1, v2, v3)]
    assert stamps == sorted(stamps) and len(set(stamps)) == 3  # the order of the test-access log
    assert all(b._valid_opening(r["test_opening"], True) for r in (v1, v2, v3))
    report = b.verify_superseded_receipts()
    assert set(report.values()) <= {"verified", "absent"} and len(report) == 3
    earlier = []
    for r in (v1, v2, v3):
        blob = c503._git("show", f"{r['result_commit']}:{b.RESULT_REPO_PATH}")
        if blob.returncode == 0:  # the superseded result commit is in this clone
            assert report[f"{r['result_commit'][:7]}:{b.RESULT_REPO_PATH}"] == "verified"
            old = json.loads(blob.stdout)
            assert old["data"]["test_access"]["this_opening"] == r["test_opening"]  # the exact log line of that run
            assert old["data"]["test_access"]["prior_openings"] == earlier
            assert old["meta"]["git_sha"] == r["producer_sha"] and old["schema_version"] == r["schema_version"]
            assert old["schedules_sha256"] == SUPERSEDED_SCHEDULES_SHA256
        earlier.append(r["test_opening"])


@needs_fp4
def test_canonical_run_needs_the_superseded_opening_in_the_access_log(tmp_path):
    log = tmp_path / b.TEST_ACCESS_LOG_NAME
    with pytest.raises(RuntimeError, match="superseded run"):
        b.require_superseded_openings(log)
    log.write_text(json.dumps({"git_sha": "0" * 40}) + "\n")
    with pytest.raises(RuntimeError, match="superseded run"):
        b.require_superseded_openings(log)
    log.write_text(json.dumps(b.SUPERSEDED_RECEIPTS[0]["test_opening"]) + "\n")
    with pytest.raises(RuntimeError, match="8be081e.*87c607c"):  # the v1 line alone: v2 and v3 are missing
        b.require_superseded_openings(log)
    log.write_text("".join(json.dumps(r["test_opening"]) + "\n" for r in b.SUPERSEDED_RECEIPTS[:2]))
    with pytest.raises(RuntimeError, match="87c607c") as missing:  # the v1 and v2 lines: the v3 opening is missing
        b.require_superseded_openings(log)
    assert "8be081e" not in str(missing.value) and "bbbcc0a" not in str(missing.value)
    log.write_text("".join(json.dumps(r["test_opening"]) + "\n" for r in b.SUPERSEDED_RECEIPTS))
    b.require_superseded_openings(log)


# ------------------------------------------------------------------ shared gate/up cross-mix
@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
@pytest.mark.parametrize("family", WIDE)
@pytest.mark.parametrize("K,N,M", [(64, 192, 128), (512, 1408, 1024), (768, 2048, 512), (1408, 512, 257)])
def test_shared_mix_equals_one_mix_per_layer_bit_for_bit(K, N, M, family, exact):
    shared, gate, up, cross = _pair(family, K, N, exact)
    want = fs.FastCrossInput(gate, cross, exact), fs.FastCrossInput(up, cross, exact)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        x = (torch.randn(2, M, K, device="cuda") * 2).to(dtype)
        g, u = shared(x)
        assert _bits(g, want[0](x)) and _bits(u, want[1](x)), (family, dtype)
        a, c = shared.both(x)  # the same method
        assert _bits(a, g) and _bits(c, u)
        with torch.inference_mode():
            y = (torch.randn(M, K, device="cuda") * 2).to(dtype)
            g, u = shared(y)
            assert _bits(g, want[0](y)) and _bits(u, want[1](y))
    assert _bits(shared.mixed(x), want[0].mixed(x)) and shared.gate is gate and shared.up is up


@needs_fp4
def test_shared_module_keeps_no_state_between_calls():
    """The v1 cross-call stash and its ports and counters are gone: a call leaves no tensor on the module."""
    shared, gate, up, cross = _pair("kron_hadamard_full")
    for name in ("SharedUpPort", "_version"):
        assert not hasattr(sel, name)
    assert sel.SharedGateUpCrossInput.both is sel.SharedGateUpCrossInput.forward
    before = dict(vars(shared))
    x = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    shared(x)
    after = vars(shared)
    assert set(after) == set(before) and all(after[k] is before[k] for k in before)
    for name in ("_stash", "forward_up", "shared_up_calls", "unshared_up_calls"):
        assert not hasattr(shared, name)
    assert not any(isinstance(v, (torch.Tensor, tuple, list)) for v in after.values())
    assert sorted(n for n, _ in shared.named_buffers(recurse=False)) == ["cross_signature", "h", "mix"]


@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
def test_high1_inplace_change_of_an_inference_tensor_between_calls(exact):
    """Astra HIGH 1: ``x.neg_()`` under ``torch.inference_mode()`` (no version counter). v1: 4096 of 4096 stale."""
    shared, gate, want = _audit_pair(exact)
    with torch.inference_mode():
        x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
        assert x.is_inference()
        first = shared(x)
        x.neg_()
        second = shared(x)
        fresh = want[0](x), want[1](x)
    assert second[0].numel() == second[1].numel() == 4096
    assert (_diff(second[0], fresh[0]), _diff(second[1], fresh[1])) == (0, 0)
    assert _diff(second[1], first[1]) == 4096  # a reused mix would have returned these bits


@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
def test_high2_two_cuda_streams_on_one_immutable_input(exact):
    """Astra HIGH 2: a delayed stream and a second stream call the same module with the same tensor."""
    shared, gate, want = _audit_pair(exact)
    with torch.inference_mode():
        x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
        fresh = want[0](x), want[1](x)
        early, late, still_running = _two_streams(lambda: shared(x))
    assert still_running  # the delayed forward had not finished when the other stream had
    assert early[0].numel() == 4096
    assert [_diff(got, ref) for got, ref in zip((*early, *late), (*fresh, *fresh))] == [0, 0, 0, 0]


@needs_fp4
def test_medium3_failing_gate_retains_nothing_and_the_next_call_is_correct():
    """Astra MEDIUM 3: a raising pre-hook on ``gate``. v1 kept 73,728 bytes and reused them after ``x.neg_()``."""
    shared, gate, want = _audit_pair()

    def fail(module, inputs):
        raise RuntimeError("gate failed")

    with torch.inference_mode():
        x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
        shared(x)
        torch.cuda.synchronize()
        gc.collect()
        before = torch.cuda.memory_allocated()
        handle = gate.register_forward_pre_hook(fail)
        try:
            shared(x)
        except RuntimeError as error:
            message = str(error)
        finally:
            handle.remove()
        gc.collect()
        assert message == "gate failed" and torch.cuda.memory_allocated() - before == 0
        assert not any(isinstance(v, (torch.Tensor, tuple, list)) for v in vars(shared).values())
        x.neg_()
        g, u = shared(x)
        assert g.numel() == 4096 and (_diff(g, want[0](x)), _diff(u, want[1](x))) == (0, 0)


@needs_fp4
def test_shared_matrices_stay_fp32_under_dtype_and_device_conversion():
    shared, gate, up, cross = _pair("kron_hadamard_full", 1408, 256)
    x = torch.randn(1024, 1408, device="cuda").to(torch.bfloat16)
    want = shared(x)
    conversions = (lambda m: m.bfloat16(), lambda m: m.half(), lambda m: m.to(dtype=torch.bfloat16),
                   lambda m: m.to("cuda", torch.float16), lambda m: m.cpu().cuda(), lambda m: m.float())
    for conv in conversions:
        m = conv(_pair("kron_hadamard_full", 1408, 256)[0])
        assert m.h.dtype == m.mix.dtype == torch.float32 and m.h.is_cuda and m.mix.is_cuda
        assert m.cross_signature.dtype == torch.uint8 and m.cross_signature.is_cuda
        g, u = m(x)
        assert _bits(g, want[0]) and _bits(u, want[1])
    moved = _pair("kron_hadamard_full", 1408, 256)[0].cpu()
    assert moved.h.device.type == "cpu" and moved.h.dtype == torch.float32 and moved.up.w_global.device.type == "cpu"
    assert moved.cross_signature.device.type == "cpu"
    broken = _pair("kron_hadamard_full", 1408, 256)[0]
    broken._buffers["mix"] = broken.mix.bfloat16()
    with pytest.raises(RuntimeError, match="float32"):
        broken(x)


@needs_fp4
def test_exact_shared_mix_runs_both_layers_under_the_callers_autocast():
    """exact=True disables autocast for the FP32 mix only: under BF16 autocast FP32 ``nn.Linear`` inner modules
    return the BF16 bits of ``rotated_qat.CrossInput`` for both layers."""
    K = 1408
    cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    gate, up = torch.nn.Linear(K, 256, device="cuda"), torch.nn.Linear(K, 256, device="cuda")
    shared = sel.SharedGateUpCrossInput(gate, up, cross, exact=True)
    x = torch.randn(4, 64, K, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        got = shared(x)
        want = rq.CrossInput(gate, cross)(x), rq.CrossInput(up, cross)(x)
    assert got[0].dtype == got[1].dtype == torch.bfloat16 and _bits(got[0], want[0]) and _bits(got[1], want[1])
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.autocast(device_type="cuda", enabled=False):
        g, u = shared(x)
        assert g.dtype == u.dtype == torch.float32  # the layers follow their caller's context
        assert _bits(g, rq.CrossInput(gate, cross)(x)) and _bits(u, rq.CrossInput(up, cross)(x))


# ------------------------------------------------------------------ Astra MEDIUM 4: state, device, census, compile
@needs_fp4
@pytest.mark.parametrize("family", ("kron_hadamard_full", "cross_full_butterfly_b16"))
def test_medium4_load_state_dict_rebuilds_the_matrices_in_place(family):
    shared, gate, up, cross = _pair(family, 768, 256)
    other = _pair(family, 768, 256)[0]
    state = shared.state_dict()
    assert not any(k.split(".")[-1] in ("h", "mix", "cos_sin") for k in state)  # derived buffers are not saved
    assert {k.split(".")[0] for k in state} == {"layer", "up", "cross_signature"}
    assert state["cross_signature"].dtype == torch.uint8 and tuple(state["cross_signature"].shape) == (32,)
    assert torch.equal(state["cross_signature"].cpu(), sel.cross_signature(cross))
    x = torch.randn(129, 768, device="cuda").to(torch.bfloat16)
    want = shared(x)
    target = sel.SharedGateUpCrossInput(_layer(cross, family, 256, 7), _layer(cross, family, 256, 8), cross)
    h_before, mix_before, signature_before = target.h, target.mix, target.cross_signature
    target._buffers["h"].mul_(3.0)  # a damaged matrix: the load rebuilds it from ``cross``, in place
    result = target.load_state_dict(state)
    assert not result.missing_keys and not result.unexpected_keys
    assert target.h is h_before and target.mix is mix_before and target.cross_signature is signature_before
    assert torch.equal(target.h, other.h) and torch.equal(target.mix, other.mix) and target.h.dtype == torch.float32
    g, u = target(x)
    assert _bits(g, want[0]) and _bits(u, want[1])
    half = sel.SharedGateUpCrossInput(_layer(cross, family, 256, 7), _layer(cross, family, 256, 8), cross).bfloat16()
    half.load_state_dict(state)
    assert half.h.dtype == half.mix.dtype == torch.float32 and _bits(half(x)[0], want[0])
    with pytest.raises(RuntimeError, match="Unexpected key"):  # the matrices never come from a state dict
        target.load_state_dict({**state, "h": torch.zeros_like(target.h)})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        target.load_state_dict({**state, "mix": torch.zeros_like(target.mix)})
    assert torch.equal(target.h, other.h)


@needs_fp4
@pytest.mark.parametrize("strict", (True, False))
def test_medium4_another_cross_matrix_is_rejected_by_strict_and_non_strict_load(strict):
    """v1: a strict load into a module with the negated mix matched all keys and changed 4096 of 4096 outputs."""
    family = "cross_full_butterfly_b16"
    shared, gate, up, cross = _pair(family, 192, 64)
    assert cross._mix is not None
    negated = rq.CrossMix(cross.n, cross.block, -cross._mix)
    narrow = rq.make_cross("b64", 192)
    x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
    for other in (negated, narrow):
        assert not torch.equal(sel.cross_signature(other), sel.cross_signature(cross))
        target = sel.SharedGateUpCrossInput(_layer(other, family, 64, 3), _layer(other, family, 64, 4), other)
        before = target(x)
        with pytest.raises(ValueError, match="cross-block mix mismatch"):
            target.load_state_dict(shared.state_dict(), strict=strict)
        after = target(x)  # the rejected load changed nothing in this module
        assert _bits(after[0], before[0]) and _bits(after[1], before[1])
        assert torch.equal(target.cross_signature.cpu(), sel.cross_signature(other))
    same = sel.SharedGateUpCrossInput(_layer(cross, family, 64, 3), _layer(cross, family, 64, 4),
                                      rq.make_cross(rq.FAMILIES[family][0], 192))  # an equal mix, another object
    same.load_state_dict(shared.state_dict(), strict=strict)
    assert _bits(same(x)[0], shared(x)[0]) and _bits(same(x)[1], shared(x)[1])


@needs_fp4
def test_medium4_strict_load_reports_a_missing_signature_and_the_layouts_differ():
    family = "cross_full_butterfly_b16"
    shared, gate, up, cross = _pair(family, 192, 64)
    state = shared.state_dict()
    state.pop("cross_signature")
    target = sel.SharedGateUpCrossInput(_layer(cross, family, 64, 3), _layer(cross, family, 64, 4), cross)
    with pytest.raises(RuntimeError, match="cross_signature"):
        target.load_state_dict(state)  # strict: the signature must be present
    result = target.load_state_dict(state, strict=False)  # non-strict: an unsigned state dict is not checked
    assert result.missing_keys == ["cross_signature"]
    # model level: a shared block and an unshared block name their buffers differently
    config, dep, tokens = _tiny_model()
    method = "shared_cross_full_butterfly_b16_gptq"
    shared_model, unshared_model = b.clone_shared(dep.base), b.clone_shared(dep.base)
    dep.install(shared_model, method, [])
    dep.install(unshared_model, b.UNSHARED_OF[method], [])
    a, c = set(shared_model.state_dict()), set(unshared_model.state_dict())
    assert "blocks.0.gate_up.cross_signature" in a and "blocks.0.gate_up.layer.w_global" in a
    assert "blocks.0.gate_up.up.w_global" in a and not any(k.startswith(("blocks.0.gate.", "blocks.0.up.")) for k in a)
    assert "blocks.0.gate.layer.w_global" in c and "blocks.0.up.layer.w_global" in c
    assert not any("gate_up" in k for k in c)
    with pytest.raises(RuntimeError, match="Missing key"):
        shared_model.load_state_dict(unshared_model.state_dict())
    result = shared_model.load_state_dict(unshared_model.state_dict(), strict=False)
    assert result.missing_keys and result.unexpected_keys
    shared_model.load_state_dict(copy.deepcopy(shared_model.state_dict()))  # the same layout loads strictly


@needs_fp4
@pytest.mark.parametrize("family", ("kron_hadamard_full", "cross_full_butterfly_b16"))
def test_medium4_cuda_graph_replays_the_weights_of_a_same_layout_load(family):
    """Default ``load_state_dict`` copies in place: a graph captured before the load replays the loaded weights."""
    K, N = 192, 64
    cross = rq.make_cross(rq.FAMILIES[family][0], K)
    target = sel.SharedGateUpCrossInput(_layer(cross, family, N, 1), _layer(cross, family, N, 2), cross)
    source = sel.SharedGateUpCrossInput(_layer(cross, family, N, 11), _layer(cross, family, N, 12), cross)
    reference = fs.FastCrossInput(source.gate, cross), fs.FastCrossInput(source.up, cross)
    x = torch.randn(64, K, device="cuda", dtype=torch.bfloat16)
    out = {}
    replay = e2e.capture(lambda: out.__setitem__("y", target(x)))
    replay()
    old = out["y"][0].clone(), out["y"][1].clone()
    storage = target.gate.w_packed_bytes.data_ptr(), target.h.data_ptr(), target.cross_signature.data_ptr()
    target.load_state_dict(source.state_dict())
    assert storage == (target.gate.w_packed_bytes.data_ptr(), target.h.data_ptr(), target.cross_signature.data_ptr())
    replay()
    want = reference[0](x), reference[1](x)
    assert (_diff(out["y"][0], want[0]), _diff(out["y"][1], want[1])) == (0, 0)
    assert _diff(out["y"][0], old[0]) > 0 and _diff(out["y"][1], old[1]) > 0  # the weights did change
    eager = target(x)
    assert _bits(eager[0], want[0]) and _bits(eager[1], want[1])
    # assign=True replaces storage (eager is right; a graph captured before it must be captured again)
    third = sel.SharedGateUpCrossInput(_layer(cross, family, N, 21), _layer(cross, family, N, 22), cross)
    target.load_state_dict(third.state_dict(), assign=True)
    assert target.gate.w_packed_bytes.data_ptr() != storage[0]
    eager = target(x)
    assert _bits(eager[0], fs.FastCrossInput(third.gate, cross)(x)) and _bits(eager[1], fs.FastCrossInput(third.up, cross)(x))
    assert target.h.is_cuda and target.h.dtype == torch.float32


@needs_fp4
def test_medium4_device_follows_parameters_and_buffers_of_both_layers():
    K = 1408
    cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    gate, up = torch.nn.Linear(K, 64, device="cuda"), torch.nn.Linear(K, 64, device="cuda")
    assert not list(gate.buffers())  # parameters only: v1 left ``h`` and ``mix`` on the CPU
    for exact in (False, True):
        shared = sel.SharedGateUpCrossInput(gate, up, cross, exact)
        assert shared.h.is_cuda and shared.mix.is_cuda and shared.cross_signature.is_cuda
        x = torch.randn(8, K, device="cuda")
        g, u = shared(x)
        reference = fs.FastCrossInput(gate, cross, exact).cuda(), fs.FastCrossInput(up, cross, exact).cuda()
        assert _bits(g, reference[0](x)) and _bits(u, reference[1](x))
    state = shared.state_dict()
    del shared._buffers["h"]  # v1 rebuilt a missing ``h`` on the CPU next to CUDA weights
    shared.load_state_dict(state)
    assert shared.h.is_cuda and shared.h.dtype == torch.float32 and "h" not in shared.state_dict()
    delattr(shared, "mix")
    shared.load_state_dict(state)
    assert shared.mix.is_cuda and "mix" not in shared.state_dict()
    assert _bits(shared(x)[0], g)
    assert sel._infer_device(gate, up) == torch.device("cuda", 0)
    assert sel._infer_device(torch.nn.Identity(), torch.nn.Identity()) is None
    assert sel._infer_device(torch.nn.Identity(), torch.nn.Identity(), [None, torch.zeros(1)]) == torch.device("cpu")
    # buffers decide as well as parameters, for both layers
    family = "kron_hadamard_full"
    c2 = rq.make_cross("full", 512)
    native = _layer(c2, family, 64, 1)
    assert not list(native.parameters()) and sel._infer_device(torch.nn.Identity(), native).type == "cuda"
    with pytest.raises(ValueError, match="different devices"):
        sel.SharedGateUpCrossInput(gate, torch.nn.Linear(K, 64), cross)
    with pytest.raises(ValueError, match="different devices"):
        sel.SharedGateUpCrossInput(native, _layer(c2, family, 64, 2).cpu(), c2)
    split = torch.nn.Linear(K, 64, device="cuda")
    split.register_buffer("stray", torch.zeros(1))
    with pytest.raises(ValueError, match="several devices"):
        sel.SharedGateUpCrossInput(split, up, cross)
    moved = sel.SharedGateUpCrossInput(native, _layer(c2, family, 64, 2), c2)
    state = moved.state_dict()
    moved.up.cpu()  # a layer moved behind the owner's back: the next load refuses the placement
    with pytest.raises(ValueError, match="different devices"):
        moved.load_state_dict(state)


@needs_fp4
def test_medium4_census_counts_only_bf16_linears_and_valid_shared_blocks():
    config, dep, tokens = _tiny_model()
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    assert sel.module_census(dep.base) == {**zero, "bf16_block_linears": 15}
    fp32 = Transformer(config).cuda().eval()  # v1 called FP32 linears BF16
    assert sel.module_census(fp32) == {**zero, "other_modules": 15}
    assert sel.module_census(Transformer(config).cuda().half()) == {**zero, "other_modules": 15}
    mixed = b.clone_shared(dep.base)
    mixed.blocks[1].out = torch.nn.Linear(config.width, config.width, bias=False, device="cuda")
    mixed.blocks[2].down = torch.nn.Identity()
    assert sel.module_census(mixed) == {**zero, "bf16_block_linears": 13, "other_modules": 2}
    method = "shared_kron_hadamard_full_gptq"
    model = b.clone_shared(dep.base)
    dep.install(model, method, ["blocks.1.gate"])
    assert sel.module_census(model) == {**zero, "nvfp4_modules": 14, "bf16_block_linears": 1,
                                        "cross_mix_modules": 12, "shared_gate_up_modules": 2}
    assert [type(blk) for blk in model.blocks] == [sel.SharedMLPBlock, Block, sel.SharedMLPBlock]
    pair = model.blocks[0].gate_up
    # a pair whose signature is not that of its mix
    pair.cross_signature.add_(1)
    assert sel.module_census(model) == {**zero, "nvfp4_modules": 12, "bf16_block_linears": 1,
                                        "cross_mix_modules": 11, "shared_gate_up_modules": 1, "other_modules": 2}
    pair.cross_signature.sub_(1)
    # a pair whose layers are on two devices
    pair.up.cpu()
    assert sel.module_census(model)["other_modules"] == 2 and sel.module_census(model)["shared_gate_up_modules"] == 1
    pair.up.cuda()
    assert sel.module_census(model)["other_modules"] == 0
    # an unrelated module in the pair slot (v1 accepted an unrelated up port), and a pair in a single slot
    model.blocks[0].gate_up = fs.FastCrossInput(pair.gate, pair.cross)
    assert sel.module_census(model)["other_modules"] == 2 and sel.module_census(model)["shared_gate_up_modules"] == 1
    model.blocks[0].gate_up = pair
    model.blocks[1].gate = pair
    census = sel.module_census(model)
    assert census["other_modules"] == 1 and census["bf16_block_linears"] == 0 and census["shared_gate_up_modules"] == 2
    with pytest.raises(TypeError):
        sel.SharedMLPBlock(dep.base.blocks[0], fs.FastCrossInput(pair.gate, pair.cross))


@needs_fp4
def test_medium4_torch_compile_scope():
    """Full-graph compilation of the shared module with ``nn.Linear`` layers has no graph break; the native
    NVFP4 path is not qualified for ``fullgraph=True`` and runs under default compilation through graph breaks."""
    K = 1408
    cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    shared = sel.SharedGateUpCrossInput(torch.nn.Linear(K, 64, device="cuda"), torch.nn.Linear(K, 64, device="cuda"),
                                        cross, exact=True)
    unshared = rq.CrossInput(shared.gate, cross), rq.CrossInput(shared.up, cross)
    try:
        compiled = torch.compile(shared, fullgraph=True)  # any graph break raises
        # The unshared reference with SiLU, compiled: Inductor's SiLU differs from the eager kernel by one FP32 ulp.
        activated = torch.compile(lambda t: (F.silu(unshared[0](t)), unshared[1](t)), fullgraph=True)
        for seed in (0, 1):
            x = torch.randn(4, 16, K, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
            got, want = compiled(x), shared(x)
            assert _bits(got[0], want[0]) and _bits(got[1], want[1])
            got, eager, ref = compiled(x, silu_gate=True), shared(x, silu_gate=True), activated(x)
            assert _bits(got[0], ref[0]) and _bits(got[1], ref[1]) and _bits(got[1], eager[1])
            assert torch.allclose(got[0], eager[0], rtol=0.0, atol=2.5e-7)
        for silu_gate in (False, True):  # the hook check of the pair traces without a graph break
            report = torch._dynamo.explain(lambda t: shared(t, silu_gate=silu_gate))(x)
            assert (report.graph_count, report.graph_break_count) == (1, 0), (silu_gate, report.break_reasons)
        with torch.no_grad():  # a hook that is registered after the compilation is honoured as in eager mode
            handle = shared.gate.register_forward_hook(_negate_gate_input)
            try:
                first, second = x.clone(), x.clone()
                got, want = compiled(first), (unshared[0](second), unshared[1](second))
            finally:
                handle.remove()
            assert (_diff(got[0], want[0]), _diff(got[1], want[1])) == (0, 0)
        native, gate, reference = _audit_pair()
        x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
        want = reference[0](x), reference[1](x)
        try:
            got = torch.compile(native, fullgraph=True)(x)
        except Exception as error:  # Dynamo cannot trace the Triton launch and the direct cuBLASLt call
            assert "fullgraph" in sel.COMPILE_QUALIFICATION and type(error).__module__.startswith("torch")
        else:  # a later PyTorch may trace it: then the result must be the eager one
            assert _bits(got[0], want[0]) and _bits(got[1], want[1])
        torch._dynamo.reset()
        got = torch.compile(native)(x)  # default: graph breaks are allowed
        assert (_diff(got[0], want[0]), _diff(got[1], want[1])) == (0, 0)
    finally:
        torch._dynamo.reset()
    assert "not qualified" in sel.COMPILE_QUALIFICATION and "FastNVFP4Linear" in sel.COMPILE_QUALIFICATION


@needs_fp4
def test_shared_module_argument_checks_and_copies():
    cross = rq.make_cross("full", 512)
    gate, up = _layer(cross, "kron_hadamard_full", 1408, 1), _layer(cross, "kron_hadamard_full", 1408, 2)
    with pytest.raises(ValueError, match="inputs"):
        sel.SharedGateUpCrossInput(gate, _layer(rq.make_cross("full", 768), "kron_hadamard_full", 64, 3), cross)
    with pytest.raises(ValueError, match="same cross-block mix"):
        sel.SharedGateUpCrossInput(gate, up, cross, up_cross=rq.make_cross("b64", 512))
    with pytest.raises(ValueError, match="mixing"):
        sel.SharedGateUpCrossInput(gate, up, rq.CrossMix(512, 16))
    shared = sel.SharedGateUpCrossInput(gate, up, cross, up_cross=rq.make_cross("full", 512))
    assert [name for name, _ in shared.named_children()] == ["layer", "up"]
    twin = copy.deepcopy(shared)
    assert twin.gate is not gate and twin.up is not up and len(twin._load_state_dict_post_hooks) == 1
    x = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    twin.load_state_dict(shared.state_dict())
    assert _bits(twin(x)[0], shared(x)[0]) and _bits(twin(x)[1], shared(x)[1])


@needs_fp4
def test_shared_forward_is_sync_free_and_graph_replays_launch_one_mix():
    shared, gate, up, cross = _pair("cross_full_butterfly_b16", 512, 1408)
    unshared = fs.FastCrossInput(gate, cross), fs.FastCrossInput(up, cross)
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    shared(x)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        shared(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    out = {}
    replays = {"shared": e2e.capture(lambda: out.__setitem__("s", shared(x))),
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


# ------------------------------------------------------------------ Astra re-check of v2: hooks, SiLU order, census
@needs_fp4
def test_v3_sharing_contract_is_exported_and_documented():
    assert "SHARING_CONTRACT" in sel.__all__ and "BUFFER_DTYPES" in sel.__all__
    for text in (sel.SHARING_CONTRACT, sel.__doc__, sel.SharedGateUpCrossInput.__doc__):
        flat = " ".join(text.split()).replace("``", "")
        for phrase in ("FastNVFP4Linear", "nn.Linear", "forward hook or forward pre-hook", "submodule of gate",
                       "fresh mix", "bit for bit", "inputs[0].neg_()", "outside"):
            assert phrase in flat, phrase
    block_doc = " ".join(sel.SharedMLPBlock.__doc__.split())
    assert "SHARING_CONTRACT" in block_doc and "gate -> silu -> up -> mul -> down" in block_doc
    assert "silu_gate=True" in block_doc and "gate -> silu -> up -> mul -> down" in " ".join(sel.__doc__.split())
    assert sel.BUFFER_DTYPES == {"h": torch.float32, "mix": torch.float32, "cross_signature": torch.uint8}


@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
@pytest.mark.parametrize("kind", GATE_HOOKS)
def test_v3_medium1_gate_hook_inside_one_call_of_the_pair(kind, exact):
    """Astra v2 MEDIUM: a hook on the inner gate that changes the mixed tensor or the pair input in place.
    v2: 4096 of 4096 up outputs wrong for ``negate_outer_input`` and ``negate_mixed_input`` (fused and exact)."""
    shared, gate, want = _audit_pair(exact)

    def unshared(t, silu_gate=False):  # one ``FastCrossInput`` per layer, in the order of ``Block.forward``
        g = want[0](t)
        return (F.silu(g) if silu_gate else g), want[1](t)

    with torch.inference_mode():
        base = torch.randn(64, 384, device="cuda", dtype=torch.bfloat16)
        plain = base.clone()[:, ::2]  # the audit's input: a stride-two slice of an inference tensor
        unhooked = shared(plain)
        for silu_gate in (True, False):  # the block's call, then the plain pair
            outs = []
            for call in (shared, unshared):  # the same hook, equal input values
                x = base.clone()[:, ::2]
                assert x.is_inference() and not x.is_contiguous() and _bits(x, plain)
                with _gate_hook(kind, gate, lambda: x):
                    assert shared._has_gate_hooks()
                    outs.append(call(x, silu_gate=silu_gate))
            assert not shared._has_gate_hooks()
            got, ref = outs
            assert got[0].numel() == got[1].numel() == 4096
            assert (_diff(got[0], ref[0]), _diff(got[1], ref[1])) == (0, 0), silu_gate
        if kind == "negate_outer_input":  # up reads the changed input, as the unshared up does
            assert _diff(got[0], unhooked[0]) == 0 and _diff(got[1], unhooked[1]) > 4000
        elif kind == "negate_gate_output":
            assert _diff(got[0], unhooked[0]) > 4000 and _diff(got[1], unhooked[1]) == 0
        elif kind in ("negate_mixed_input", "global_negate_mixed_input", "one_shot_negate_mixed_input"):
            # the gate had already read its input: up must not see the negated mix (v2 gave it to up)
            assert (_diff(got[0], unhooked[0]), _diff(got[1], unhooked[1])) == (0, 0)
        elif kind == "pre_negate_mixed_input":  # the gate reads the negated mix, up a fresh one
            assert _diff(got[0], unhooked[0]) > 4000 and _diff(got[1], unhooked[1]) == 0
        after = shared(plain)  # without the hook the pair shares one mix again
        assert _bits(after[0], unhooked[0]) and _bits(after[1], unhooked[1])
        activated = shared(plain, silu_gate=True)  # the block's call: SiLU of the gate output, the same up
        assert _bits(activated[0], F.silu(unhooked[0])) and _bits(activated[1], unhooked[1])


@needs_fp4
@pytest.mark.parametrize("exact", (False, True))
@pytest.mark.parametrize("kind", GATE_HOOKS)
def test_v3_medium1_gate_hook_inside_one_forward_of_the_shared_block(kind, exact):
    """The same hooks on a ``SharedMLPBlock`` (64 tokens, width 64). v2: 1485 of 4096 outputs wrong (fused)."""
    config, dep, tokens = _tiny_model()
    method = "shared_cross_full_butterfly_b16_gptq"
    shared_model, reference = b.clone_shared(dep.base), b.clone_shared(dep.base)
    dep.install(shared_model, method, [], exact=exact)
    dep.install(reference, b.UNSHARED_OF[method], [], exact=exact)
    block, unshared = shared_model.blocks[0], reference.blocks[0]
    gate = block.gate_up.layer
    assert type(block) is sel.SharedMLPBlock and type(unshared) is Block and unshared.gate.layer is gate
    assert block.gate_up.exact is exact and unshared.up.exact is exact
    cos, sin = dep.base.rope_cos[:64], dep.base.rope_sin[:64]
    with torch.inference_mode():
        base = torch.randn(1, 64, 2 * config.width, device="cuda", dtype=torch.bfloat16)
        plain = block(base.clone()[:, :, ::2], cos, sin)
        outs = []
        for blk in (block, unshared):
            x, seen = base.clone()[:, :, ::2], {}
            norm = blk.mlp_norm.register_forward_hook(lambda module, inputs, output: seen.__setitem__("h", output))
            try:
                with _gate_hook(kind, gate, lambda: seen["h"]):  # ``h``: the normalized block activation
                    outs.append(blk(x, cos, sin))
            finally:
                norm.remove()
        assert outs[0].numel() == 4096 and _diff(outs[0], outs[1]) == 0
        if kind in ("negate_gate_output", "negate_outer_input", "pre_negate_mixed_input"):
            assert _diff(outs[0], plain) > 1000  # the hook did change the block output
        elif kind != "observe":
            assert _diff(outs[0], plain) == 0  # a change of the mix after the gate has read it reaches nothing
        assert _diff(block(base.clone()[:, :, ::2], cos, sin), plain) == 0 and not block.gate_up._has_gate_hooks()


@needs_fp4
def test_v3_medium1_hook_detection_and_mix_launches():
    """``_has_gate_hooks``: hooks on the gate, on its submodules and global ones; not hooks on the pair, on
    ``up`` or backward hooks. A hook-free call launches one cross mix, a hooked call two (the unshared count)."""
    def observe(module, inputs, output):
        return None

    shared, gate, want = _audit_pair()
    assert not shared._has_gate_hooks()
    registrations = (
        lambda: gate.register_forward_hook(observe),
        lambda: gate.register_forward_pre_hook(lambda module, inputs: None),
        lambda: gate.register_forward_hook(observe, always_call=True),
        lambda: gate.register_forward_hook(lambda module, args, kwargs, output: None, with_kwargs=True),
        lambda: torch.nn.modules.module.register_module_forward_hook(observe),
        lambda: torch.nn.modules.module.register_module_forward_pre_hook(lambda module, inputs: None))
    for register in registrations:
        handle = register()
        try:
            assert shared._has_gate_hooks()
        finally:
            handle.remove()
        assert not shared._has_gate_hooks()
    for other in (shared.register_forward_hook(observe), shared.up.register_forward_hook(observe),
                  gate.register_full_backward_hook(lambda module, grad_input, grad_output: None)):
        assert not shared._has_gate_hooks()  # these cannot change the mix between gate and up
        other.remove()
    # a hook on a submodule of the gate
    K = 1408
    cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    nested = torch.nn.Sequential(torch.nn.Linear(K, 64, device="cuda"), torch.nn.Tanh())
    nested.in_features = K
    pair = sel.SharedGateUpCrossInput(nested, torch.nn.Linear(K, 64, device="cuda"), cross, exact=True)
    reference = rq.CrossInput(nested, cross), rq.CrossInput(pair.up, cross)
    handle = nested[0].register_forward_hook(_negate_gate_input)
    try:
        assert pair._has_gate_hooks()
        with torch.no_grad():
            first, second = torch.randn(8, K, device="cuda"), None
            second = first.clone()
            got, ref = pair(first), (reference[0](second), reference[1](second))
        assert _bits(got[0], ref[0]) and _bits(got[1], ref[1])
    finally:
        handle.remove()
    assert not pair._has_gate_hooks()
    # kernel launches of one call
    rq.prime_cupti()
    with torch.inference_mode():
        x = torch.randn(64, 192, device="cuda", dtype=torch.bfloat16)
    counts = b.kernel_counts(shared, x)
    handle = gate.register_forward_hook(observe)
    try:
        hooked = b.kernel_counts(shared, x)
    finally:
        handle.remove()
    unshared = b.kernel_counts(lambda t: (want[0](t), want[1](t)), x)
    assert (counts["cross_mix"], hooked["cross_mix"], unshared["cross_mix"]) == (1, 2, 2)
    assert counts["fp4_gemm"] == hooked["fp4_gemm"] == unshared["fp4_gemm"] == 2
    assert {k: v for k, v in hooked.items() if k != "cross_mix"} == {k: v for k, v in counts.items() if k != "cross_mix"}


@needs_fp4
def test_v3_a_gate_that_changes_its_input_without_a_hook_is_outside_the_contract():
    """The boundary of ``SHARING_CONTRACT``: a custom gate whose ``forward`` changes its input in place. Without
    a hook the shared up reads the changed mix; with any hook on the gate the pair mixes again for up."""
    class Doubling(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.in_features = inner, inner.in_features

        def forward(self, x):
            return self.inner(x.mul_(2.0))

    K = 1408
    cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    gate, up = Doubling(torch.nn.Linear(K, 64, device="cuda")), torch.nn.Linear(K, 64, device="cuda")
    shared = sel.SharedGateUpCrossInput(gate, up, cross, exact=True)
    reference = rq.CrossInput(gate, cross), rq.CrossInput(up, cross)
    with torch.no_grad():
        x = torch.randn(8, K, device="cuda")
        want = reference[0](x), reference[1](x)
        got = shared(x)
        assert _bits(got[0], want[0]) and _diff(got[1], want[1]) > 0  # outside the contract
        handle = gate.register_forward_hook(lambda module, inputs, output: None)
        try:
            got = shared(x)
        finally:
            handle.remove()
        assert _bits(got[0], want[0]) and _bits(got[1], want[1])


@needs_fp4
@pytest.mark.parametrize("family", ("kron_hadamard_full", "cross_full_butterfly_b16"))
def test_v3_shared_block_launches_silu_in_the_order_of_block_forward(family):
    """``gate -> silu -> up -> mul -> down``: the kernels of ``Block.forward`` in the same order without the mix
    of ``up``. The v2 block launched SiLU after the quantizer and the FP4 GEMM of ``up``."""
    config, dep, tokens = _tiny_model()
    method = f"shared_{family}_gptq"
    shared_model, reference = b.clone_shared(dep.base), b.clone_shared(dep.base)
    dep.install(shared_model, method, [])
    dep.install(reference, b.UNSHARED_OF[method], [])
    block, unshared = shared_model.blocks[0], reference.blocks[0]
    cos, sin = dep.base.rope_cos[:64], dep.base.rope_sin[:64]
    rq.prime_cupti()
    with torch.inference_mode():
        x = torch.randn(1, 64, config.width, device="cuda", dtype=torch.bfloat16)
        assert _diff(block(x, cos, sin), unshared(x, cos, sin)) == 0
        ours = _kernel_names(lambda: block(x, cos, sin))
        theirs = _kernel_names(lambda: unshared(x, cos, sin))
    roles, want = [_role(n) for n in ours], [_role(n) for n in theirs]
    assert want.count("silu") == roles.count("silu") == 1 and want.count("cross_mix") == 5
    silu = want.index("silu")
    assert want[silu + 1] == "cross_mix"  # ``Block.forward``: the mix of up is the first kernel after SiLU
    assert ours == theirs[:silu + 1] + theirs[silu + 2:]  # the same kernel names in the same order, minus that mix
    assert roles.count("cross_mix") == 4 and len(ours) == len(theirs) - 1
    gemms = [i for i, r in enumerate(roles) if r == "fp4_gemm"]
    assert len(gemms) == 5 and roles.index("silu") == gemms[2] + 1  # right after the gate GEMM (qkv, out, gate)
    after = roles[roles.index("silu") + 1:gemms[3] + 1]
    assert after[-1] == "fp4_gemm" and "cross_mix" not in after and "quant" in after  # then the kernels of up
    # whole models: the same logits eagerly and from a CUDA graph (the timed path of Part C)
    assert _bits(_forward(shared_model, tokens), _forward(reference, tokens))
    out = {}
    replay = e2e.capture(lambda: out.__setitem__("y", _forward(shared_model, tokens)))
    replay()
    assert _bits(out["y"], _forward(reference, tokens))
    names = _kernel_names(replay), _kernel_names(e2e.capture(lambda: out.__setitem__("z", _forward(reference, tokens))))
    replayed = [[_role(n) for n in seq] for seq in names]
    without_up_mix, i = [], 0
    while i < len(replayed[1]):  # drop the mix that follows each SiLU of the unshared replay
        without_up_mix.append(names[1][i])
        i += 2 if replayed[1][i] == "silu" and replayed[1][i + 1] == "cross_mix" else 1
    assert names[0] == without_up_mix and replayed[0].count("cross_mix") == replayed[1].count("cross_mix") - config.layers


def _mixed_width_model():
    """One block of width 192 (= 3 x 64): the gate/up mix has a block-mixing matrix, as in the audit's census probe."""
    config = h.ModelConfig(vocab_size=512, width=192, layers=1, heads=4, hidden=256, sequence_length=64,
                           micro_batch=4, grad_accum=1)
    dep, tokens = b.random_deployment(torch.device("cuda"), config, 2, 0)
    return config, dep, tokens


@needs_fp4
def test_v3_low1_census_rejects_a_shared_pair_with_a_damaged_buffer():
    """Astra v2 LOW: ``block.gate_up.mix = None`` on a full mix left the census at 5 NVFP4 linears, 4 mixes and 1
    shared pair while 24,539 of 24,576 gate outputs changed."""
    config, dep, tokens = _mixed_width_model()
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    healthy = {**zero, "nvfp4_modules": 5, "cross_mix_modules": 4, "shared_gate_up_modules": 1}
    damaged = {**zero, "nvfp4_modules": 3, "cross_mix_modules": 3, "other_modules": 2}
    model = b.clone_shared(dep.base)
    dep.install(model, "shared_cross_full_butterfly_b16_gptq", [])
    pair = model.blocks[0].gate_up
    assert pair.mix is not None and pair.cross._mix is not None and sel.module_census(model) == healthy
    with torch.inference_mode():
        x = torch.randn(128, 192, device="cuda", dtype=torch.bfloat16)
        good = pair(x)
    h_buffer, mix_buffer, signature = pair.h, pair.mix, pair.cross_signature

    def restore():
        pair.__dict__.pop("mix", None)
        pair.__dict__.pop("h", None)
        pair._buffers.update(h=h_buffer, mix=mix_buffer, cross_signature=signature)
        assert sel.module_census(model) == healthy and sel._valid_shared(pair)

    pair.mix = None  # the audit's damage: the kernel then leaves out the second stage of the mix
    assert pair._buffers["mix"] is None and sel.module_census(model) == damaged and not sel._valid_shared(pair)
    with pytest.raises(RuntimeError, match="mix buffer is missing"):  # schema v4: the pair refuses to run
        pair(x)
    with torch.inference_mode():  # what v2 and v3 computed: the pinned kernel path without the block mix
        mixed = fs.FastCrossInput.mixed(pair, x)
        bad = pair.layer(mixed), pair.up(mixed)
    assert _diff(bad[0], good[0]) > 20000 and _diff(bad[1], good[1]) > 20000  # 32,768 outputs each
    restore()
    with torch.inference_mode():
        again = pair(x)
    assert (_diff(again[0], good[0]), _diff(again[1], good[1])) == (0, 0)
    damages = {
        "h values": lambda: pair._buffers.__setitem__("h", h_buffer * 3.0),
        "h sign of one entry": lambda: pair._buffers.__setitem__("h", torch.cat([-h_buffer[:1], h_buffer[1:]])),
        "h dtype": lambda: pair._buffers.__setitem__("h", h_buffer.double()),
        "h shape": lambda: pair._buffers.__setitem__("h", h_buffer[:-1]),
        "h missing": lambda: pair._buffers.__setitem__("h", None),
        "h unregistered": lambda: pair._buffers.pop("h"),
        "h on another device": lambda: pair._buffers.__setitem__("h", h_buffer.cpu()),
        "mix values": lambda: pair._buffers.__setitem__("mix", -mix_buffer),
        "mix one entry": lambda: pair._buffers.__setitem__("mix", mix_buffer + torch.eye(3, device="cuda") * 1e-3),
        "mix dtype": lambda: pair._buffers.__setitem__("mix", mix_buffer.bfloat16()),
        "mix shape": lambda: pair._buffers.__setitem__("mix", mix_buffer[:2, :2].contiguous()),
        "mix unregistered": lambda: pair._buffers.pop("mix"),
        "mix shadowed by an attribute": lambda: pair.__dict__.__setitem__("mix", -mix_buffer),
        "all buffers on another device": lambda: pair._buffers.update(
            h=h_buffer.cpu(), mix=mix_buffer.cpu(), cross_signature=signature.cpu()),
        "signature values": lambda: pair._buffers.__setitem__("cross_signature", signature + 1),
        "signature dtype": lambda: pair._buffers.__setitem__("cross_signature", signature.int()),
        "signature missing": lambda: pair._buffers.__setitem__("cross_signature", None),
    }
    for name, damage in damages.items():
        damage()
        assert not sel._valid_shared(pair) and sel.module_census(model) == damaged, name
        restore()
    # a Hadamard-only mix has no ``mix`` buffer: an extra one is damage as well
    plain = b.clone_shared(dep.base)
    dep.install(plain, "shared_kron_hadamard_full_gptq", ["blocks.0.gate", "blocks.0.up"])
    assert sel.module_census(plain) == {**zero, "nvfp4_modules": 3, "bf16_block_linears": 2, "cross_mix_modules": 3}
    tiny_config, tiny, _ = _tiny_model(layers=1)
    hadamard = b.clone_shared(tiny.base)
    tiny.install(hadamard, "shared_kron_hadamard_full_gptq", [])
    lone = hadamard.blocks[0].gate_up
    assert lone.mix is None and lone.cross._mix is None and sel._valid_shared(lone)
    lone._buffers["mix"] = torch.eye(1, device="cuda")
    assert not sel._valid_shared(lone) and sel.module_census(hadamard)["other_modules"] == 2
    lone._buffers["mix"] = None
    assert sel._valid_shared(lone) and sel.module_census(hadamard)["other_modules"] == 0
    # the validator refuses a cell whose census holds an invalid module
    with pytest.raises(ValueError, match="module census"):
        b._validate_census(damaged, b.asdict(config), "shared_cross_full_butterfly_b16_gptq", [], "x")
    b._validate_census(healthy, b.asdict(config), "shared_cross_full_butterfly_b16_gptq", [], "x")


@needs_fp4
def test_v3_low1_census_rejects_an_unshared_cross_input_with_a_damaged_buffer():
    config, dep, tokens = _mixed_width_model()
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    healthy = {**zero, "nvfp4_modules": 5, "cross_mix_modules": 5}
    damaged = {**zero, "nvfp4_modules": 4, "cross_mix_modules": 4, "other_modules": 1}
    model = b.clone_shared(dep.base)
    dep.install(model, "cross_full_butterfly_b16_gptq", [])
    wrapper = model.blocks[0].gate
    assert type(wrapper) is fs.FastCrossInput and wrapper.mix is not None and sel.module_census(model) == healthy
    h_buffer, mix_buffer = wrapper.h, wrapper.mix

    def restore():
        wrapper.__dict__.pop("mix", None)
        wrapper._buffers.update(h=h_buffer, mix=mix_buffer)
        assert sel.module_census(model) == healthy and sel._valid_cross_input(wrapper)

    wrapper.mix = None  # the damage of the audit on the unshared wrapper
    assert sel.module_census(model) == damaged and not sel._valid_cross_input(wrapper)
    restore()
    damages = {
        "h values": lambda: wrapper._buffers.__setitem__("h", h_buffer * 3.0),
        "h missing": lambda: wrapper._buffers.__setitem__("h", None),
        "h dtype": lambda: wrapper._buffers.__setitem__("h", h_buffer.half()),
        "h shape": lambda: wrapper._buffers.__setitem__("h", h_buffer[:, :-1].contiguous()),
        "h on another device": lambda: wrapper._buffers.__setitem__("h", h_buffer.cpu()),
        "mix values": lambda: wrapper._buffers.__setitem__("mix", -mix_buffer),
        "mix dtype": lambda: wrapper._buffers.__setitem__("mix", mix_buffer.double()),
        "mix unregistered": lambda: wrapper._buffers.pop("mix"),
        "mix shadowed by an attribute": lambda: wrapper.__dict__.__setitem__("mix", -mix_buffer),
        "both on another device": lambda: wrapper._buffers.update(h=h_buffer.cpu(), mix=mix_buffer.cpu()),
    }
    for name, damage in damages.items():
        damage()
        assert not sel._valid_cross_input(wrapper) and sel.module_census(model) == damaged, name
        restore()
    wrapper.layer.cpu()  # the layer moved behind the wrapper's back
    assert sel.module_census(model) == damaged
    wrapper.layer.cuda()
    assert sel.module_census(model) == healthy
    for other in ("qkv", "out", "up", "down"):  # every wrapped slot is checked
        slot = getattr(model.blocks[0], other)
        kept = slot.h
        slot._buffers["h"] = kept.cpu()
        assert sel.module_census(model) == damaged, other
        slot._buffers["h"] = kept
    assert sel.module_census(model) == healthy
    exact = b.clone_shared(dep.base)  # the reference wrapper has no derived buffer; exact wrappers are checked too
    dep.install_reference(exact, "cross_full_butterfly_b16_gptq")
    assert sel.module_census(exact) == healthy
    assert sel.mix_matrices(wrapper.cross)["h"].dtype == sel.mix_matrices(wrapper.cross)["mix"].dtype == torch.float32


# ------------------------------------------------------------------ Astra re-check of v3: the layout of h and mix
def _padded_columns(t):
    """The probe of the Astra re-check of v3: the values of ``t`` in every second column of a zero-filled
    allocation. Device, dtype, shape and logical values are those of ``t``; the stride is (2 * columns, 2)."""
    wide = torch.zeros(t.shape[0], 2 * t.shape[1], dtype=t.dtype, device=t.device)
    wide[:, ::2] = t
    return wide[:, ::2]


def _padded_rows(t):
    """The values of ``t`` in every second row (or element) of a zero-filled allocation: a ``[::2]`` view."""
    tall = torch.zeros(2 * t.shape[0], *t.shape[1:], dtype=t.dtype, device=t.device)
    tall[::2] = t
    return tall[::2]


# view -> (construction, the raw storage differs from the row-major matrix). ``h`` and ``mix`` are symmetric: the
# storage of ``t.T`` is the row-major matrix itself, so the kernel output is right and the layout is still refused.
LAYOUT_VIEWS = {
    "padded_columns": (_padded_columns, True),
    "every_second_row": (_padded_rows, True),
    "transposed": (lambda t: t.T, False),
    "negated_view": (lambda t: torch._neg_view(-t), True),
}
ASTRA_PADDED_STRIDES = {"h": (8, 2), "mix": (6, 2)}  # the two strides of the re-check
LAYOUT_OUTPUTS = 128 * 256  # 32,768 BF16 outputs per projection, as in the re-check
SHARED_BUTTERFLY, UNSHARED_BUTTERFLY = "shared_cross_full_butterfly_b16_gptq", "cross_full_butterfly_b16_gptq"


@pytest.fixture(scope="module")
def layout_models():
    """The width-192 full-mix deployment of the census probes: ``h`` is 4 x 4 and ``mix`` is 3 x 3. Every test
    installs its own wrappers and changes only their derived buffers (the NVFP4 layers are shared)."""
    return _mixed_width_model()


def _installed(dep, method):
    model = b.clone_shared(dep.base)
    dep.install(model, method, [])
    return model


def _layout_input():
    g = torch.Generator(device="cuda").manual_seed(0)
    return torch.randn(128, 192, generator=g, device="cuda").to(torch.bfloat16)


def _strided(original, view):
    """``original`` as ``view``: the same device, dtype, shape and logical values in another storage layout."""
    make, storage_differs = LAYOUT_VIEWS[view]
    bad = make(original)
    assert bad.shape == original.shape and bad.dtype == original.dtype and bad.device == original.device
    assert torch.equal(bad, original) and type(bad) is torch.Tensor
    assert not sel._row_major(bad, original.stride()) and sel._row_major(original, original.stride())
    return bad, storage_differs


@needs_fp4
@pytest.mark.parametrize("view", sorted(LAYOUT_VIEWS))
@pytest.mark.parametrize("name", ("h", "mix"))
def test_v4_shared_pair_refuses_a_strided_matrix_and_a_load_restores_it(layout_models, name, view):
    """Astra v3: ``h`` with stride (8, 2) or ``mix`` with stride (6, 2) kept the census at 5 NVFP4 linears, 1
    shared pair and 0 ``other_modules`` while 32,713 to 32,744 of 32,768 gate and up outputs changed, and a strict
    load of the pair's own state kept the strides. v4: the census refuses the pair, the pair raises before the
    kernel launch, and every load restores the contiguous row-major matrix and 0 of 32,768 mismatches."""
    config, dep, tokens = layout_models
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    healthy = {**zero, "nvfp4_modules": 5, "cross_mix_modules": 4, "shared_gate_up_modules": 1}
    damaged = {**zero, "nvfp4_modules": 3, "cross_mix_modules": 3, "other_modules": 2}
    model = _installed(dep, SHARED_BUTTERFLY)
    reference = _installed(dep, UNSHARED_BUTTERFLY).blocks[0]  # one ``FastCrossInput`` per projection
    pair = model.blocks[0].gate_up
    x = _layout_input()
    with torch.inference_mode():
        want, logits = (reference.gate(x), reference.up(x)), model(tokens)
    assert want[0].numel() == want[1].numel() == LAYOUT_OUTPUTS
    original = pair._buffers[name]
    size = {"h": pair.groups, "mix": pair.blocks}[name]
    assert (pair.groups, pair.blocks) == (4, 3) and original.stride() == (size, 1) and original.is_contiguous()

    def mismatches():
        with torch.inference_mode():
            got = pair(x)
        return _diff(got[0], want[0]), _diff(got[1], want[1])

    assert mismatches() == (0, 0) and sel.module_census(model) == healthy and sel._valid_shared(pair)
    for load in ("pair strict", "pair non-strict", "model strict"):
        bad, storage_differs = _strided(original, view)
        if view == "padded_columns":
            assert bad.stride() == ASTRA_PADDED_STRIDES[name]
        pair._buffers[name] = bad
        kept = {k: v for k, v in pair._buffers.items() if k != name}
        # the census refuses the pair: both of its slots are ``other_modules``
        assert not sel._valid_shared(pair) and sel.module_census(model) == damaged, load
        assert (damaged["other_modules"], damaged["shared_gate_up_modules"]) == (2, 0)
        # the pair refuses to run, alone and inside its block
        with pytest.raises(RuntimeError, match=f"the {name} buffer must be a contiguous row-major float32"):
            pair(x)
        with pytest.raises(RuntimeError, match="contiguous row-major"), torch.inference_mode():
            model(tokens)
        with torch.inference_mode():  # what v3 computed: the pinned kernel path reads the raw storage
            mixed = fs.FastCrossInput.mixed(pair, x)
            v3 = _diff(pair.layer(mixed), want[0]), _diff(pair.up(mixed), want[1])
        assert (min(v3) > 32000) if storage_differs else v3 == (0, 0), (load, v3)
        # the load rebuilds the matrix (v3 copied into the strided storage and kept the mismatches)
        if load == "model strict":
            result = model.load_state_dict(model.state_dict(), strict=True)
        else:
            result = pair.load_state_dict(pair.state_dict(), strict=load == "pair strict")
        assert not result.missing_keys and not result.unexpected_keys
        fixed = pair._buffers[name]
        assert fixed is not bad and type(fixed) is torch.Tensor and fixed.layout == torch.strided
        assert fixed.is_contiguous() and fixed.stride() == (size, 1) and not fixed.is_neg() and not fixed.is_conj()
        assert fixed.dtype == torch.float32 and fixed.is_cuda and tuple(fixed.shape) == (size, size)
        assert torch.equal(fixed, original) and name not in pair.state_dict() and name not in pair.__dict__
        assert all(pair._buffers[k] is v for k, v in kept.items()), load  # healthy buffers are written in place
        assert sel._valid_shared(pair) and sel.module_census(model) == healthy, load
        assert (healthy["other_modules"], healthy["shared_gate_up_modules"]) == (0, 1)
        assert mismatches() == (0, 0), load  # 0 of 32,768 on the gate and on the up projection
    with torch.inference_mode():
        assert _bits(model(tokens), logits)


@needs_fp4
@pytest.mark.parametrize("view", sorted(LAYOUT_VIEWS))
@pytest.mark.parametrize("name", ("h", "mix"))
def test_v4_census_refuses_an_unshared_cross_input_with_a_strided_matrix(layout_models, name, view):
    """Astra v3: the unshared wrapper with the padded ``h`` or ``mix`` changed 32,713 / 32,744 of 32,768 gate
    outputs under a census of 5 mixes and 0 ``other_modules``. The pinned ``FastCrossInput`` has no guard of its
    own (its bytes are pinned): the census is the check, and it refuses the slot."""
    config, dep, tokens = layout_models
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    healthy = {**zero, "nvfp4_modules": 5, "cross_mix_modules": 5}
    damaged = {**zero, "nvfp4_modules": 4, "cross_mix_modules": 4, "other_modules": 1}
    model = _installed(dep, UNSHARED_BUTTERFLY)
    block = model.blocks[0]
    x = _layout_input()
    with torch.inference_mode():
        want = block.gate(x)
    assert want.numel() == LAYOUT_OUTPUTS and sel.module_census(model) == healthy
    checked = 0
    for kind in sel.LINEAR_KINDS:  # every wrapped slot is checked
        wrapper = getattr(block, kind)
        assert type(wrapper) is fs.FastCrossInput
        original = wrapper._buffers[name]
        if original is None:  # a Hadamard-only mix has no ``mix`` buffer
            continue
        bad, storage_differs = _strided(original, view)
        if view == "padded_columns" and kind == "gate":
            assert bad.stride() == ASTRA_PADDED_STRIDES[name]
        wrapper._buffers[name] = bad
        assert not sel._valid_cross_input(wrapper) and sel.module_census(model) == damaged, kind
        if kind == "gate":  # the wrapper runs and reads the raw storage: why the census must refuse it
            with torch.inference_mode():
                wrong = _diff(wrapper(x), want)
            assert (wrong > 32000) if storage_differs else wrong == 0, wrong
        wrapper._buffers[name] = original
        assert sel._valid_cross_input(wrapper) and sel.module_census(model) == healthy, kind
        checked += 1
    assert checked >= 4  # qkv, out, gate and up read the width-192 full mix
    with torch.inference_mode():
        assert _diff(block.gate(x), want) == 0


@needs_fp4
def test_v4_strided_cross_signature_is_refused_and_loads_restore_every_buffer(layout_models):
    """A ``[::2]`` view as ``cross_signature`` (no kernel reads it; the census contract is the plain layout), a
    strict load of the pair's own state, and ``assign=True`` with a strided signature inside the state dict."""
    config, dep, tokens = layout_models
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    healthy = {**zero, "nvfp4_modules": 5, "cross_mix_modules": 4, "shared_gate_up_modules": 1}
    damaged = {**zero, "nvfp4_modules": 3, "cross_mix_modules": 3, "other_modules": 2}
    model = _installed(dep, SHARED_BUTTERFLY)
    reference = _installed(dep, UNSHARED_BUTTERFLY).blocks[0]
    pair = model.blocks[0].gate_up
    x = _layout_input()
    with torch.inference_mode():
        want = reference.gate(x), reference.up(x)
    signature = pair.cross_signature
    assert signature.stride() == (1,) and torch.equal(signature.cpu(), sel.cross_signature(pair.cross))

    def mismatches():
        with torch.inference_mode():
            got = pair(x)
        return _diff(got[0], want[0]), _diff(got[1], want[1])

    def plain(buffer, stride):
        return type(buffer) is torch.Tensor and buffer.is_contiguous() and buffer.stride() == stride \
            and not buffer.is_neg() and buffer.is_cuda

    def restored():
        return plain(pair.h, (4, 1)) and plain(pair.mix, (3, 1)) and plain(pair.cross_signature, (1,)) \
            and torch.equal(pair.cross_signature, signature) and sel._valid_shared(pair) \
            and sel.module_census(model) == healthy and mismatches() == (0, 0)

    bad = _padded_rows(signature)
    assert bad.stride() == (2,) and bad.shape == signature.shape and torch.equal(bad, signature)
    pair._buffers["cross_signature"] = bad
    assert not sel._valid_shared(pair) and sel.module_census(model) == damaged
    assert mismatches() == (0, 0)  # the signature is no kernel input
    state = pair.state_dict()
    assert state["cross_signature"].stride() == (2,) and state["cross_signature"].data_ptr() == bad.data_ptr()
    h_before, mix_before = pair.h, pair.mix
    result = pair.load_state_dict(state, strict=True)  # the default load copies into the strided buffer first
    assert not result.missing_keys and not result.unexpected_keys
    assert pair.cross_signature is not bad and pair.h is h_before and pair.mix is mix_before and restored()
    assert "cross_signature" in pair.state_dict()  # the replaced signature is still persistent
    # assign=True makes the state-dict tensor the buffer: a strided signature in the state dict
    for target, strict in ((pair, True), (pair, False), (model, True)):
        prefix = "" if target is pair else "blocks.0.gate_up."
        state = dict(target.state_dict())
        state[prefix + "cross_signature"] = strided = _padded_rows(pair.cross_signature)
        result = target.load_state_dict(state, strict=strict, assign=True)
        assert not result.missing_keys and not result.unexpected_keys
        assert pair.cross_signature is not strided and restored(), (prefix, strict)
    # all three derived buffers strided at once, repaired by one strict load and by one assign load
    for assign in (False, True):
        for name, view in (("h", "padded_columns"), ("mix", "padded_columns")):
            pair._buffers[name] = _strided(pair._buffers[name], view)[0]
        pair._buffers["cross_signature"] = _padded_rows(pair.cross_signature)
        assert (pair.h.stride(), pair.mix.stride(), pair.cross_signature.stride()) == ((8, 2), (6, 2), (2,))
        assert sel.module_census(model) == damaged
        with pytest.raises(RuntimeError, match="contiguous row-major"):
            pair(x)
        result = model.load_state_dict(model.state_dict(), strict=True, assign=assign)
        assert not result.missing_keys and not result.unexpected_keys and restored(), assign
    # a signature of another mix is still refused before anything changes, also as a strided view
    other = sel.cross_signature(rq.make_cross("b64", 192)).cuda()
    with pytest.raises(ValueError, match="cross-block mix mismatch"):
        pair.load_state_dict({**pair.state_dict(), "cross_signature": _padded_rows(other)}, assign=True)
    assert restored()


@needs_fp4
def test_v4_refresh_keeps_healthy_storage_and_replaces_what_it_cannot_write():
    """``_refresh_matrices``: a healthy buffer keeps its storage (a captured CUDA graph reads the restored
    values); a shadowed buffer, an inference tensor and a tensor subclass are replaced by a plain tensor."""
    family = "cross_full_butterfly_b16"
    shared, gate, up, cross = _pair(family, 192, 256)
    reference = fs.FastCrossInput(gate, cross), fs.FastCrossInput(up, cross)
    x = _layout_input()
    want = reference[0](x), reference[1](x)

    def mismatches():
        got = shared(x)
        return _diff(got[0], want[0]), _diff(got[1], want[1])

    names = ("h", "mix", "cross_signature")
    objects = {k: shared._buffers[k] for k in names}
    storage = {k: v.data_ptr() for k, v in objects.items()}
    shared.h.mul_(3.0)  # wrong values in a healthy layout: rewritten in place
    assert not sel._valid_shared(shared)
    shared.load_state_dict(shared.state_dict())
    shared._refresh_matrices()
    assert all(shared._buffers[k] is objects[k] and shared._buffers[k].data_ptr() == storage[k] for k in names)
    assert sel._valid_shared(shared) and mismatches() == (0, 0)

    def shadow(name):
        shared.__dict__[name] = -shared._buffers[name]  # ``shared.mix`` then reads the attribute, not the buffer

    def inference(name):
        with torch.inference_mode():
            shared._buffers[name] = shared._buffers[name].clone()
        assert shared._buffers[name].is_inference()

    def subclass(name):
        shared._buffers[name] = torch.nn.Parameter(shared._buffers[name].clone(), requires_grad=False)

    # damage -> (the census refuses it, the pair raises). An inference tensor holds the right values in the right
    # layout (the census and the kernel accept it), but v3 could not write it outside inference mode.
    damages = {"shadowed": (shadow, True, False), "inference tensor": (inference, False, False),
               "tensor subclass": (subclass, True, True)}
    for label, (damage, refused, raises) in damages.items():
        for name in ("h", "mix"):
            for strict in (True, False):
                damage(name)
                before = shared._buffers[name]
                assert sel._valid_shared(shared) is not refused, (label, name)
                if raises:
                    with pytest.raises(RuntimeError, match=f"the {name} buffer must be"):
                        shared(x)
                result = shared.load_state_dict(shared.state_dict(), strict=strict)
                assert not result.missing_keys and not result.unexpected_keys
                fixed = shared._buffers[name]
                assert fixed is not before and type(fixed) is torch.Tensor and not fixed.is_inference(), (label, name)
                assert name not in shared.__dict__ and getattr(shared, name) is fixed
                assert fixed.is_contiguous() and fixed.is_cuda and name not in shared.state_dict()
                assert sel._valid_shared(shared) and mismatches() == (0, 0), (label, name)
    shadow("cross_signature")
    assert not sel._valid_shared(shared)
    shared.load_state_dict(shared.state_dict())
    assert "cross_signature" not in shared.__dict__ and sel._valid_shared(shared)
    assert "cross_signature" in shared.state_dict()
    # a Hadamard-only mix: an extra ``mix`` (also a shadowing one) is removed
    lone = _pair("hadamard_b64", 192, 64)[0]
    assert lone.mix is None and lone.cross._mix is None and sel._valid_shared(lone)
    lone.__dict__["mix"] = torch.eye(3, device="cuda")
    assert not sel._valid_shared(lone)
    lone.load_state_dict(lone.state_dict())
    assert "mix" not in lone.__dict__ and lone.mix is None and sel._valid_shared(lone)


@needs_fp4
def test_v4_mixed_guard_raises_before_the_kernel_launch():
    """``SharedGateUpCrossInput.mixed`` refuses every ``h`` / ``mix`` that the fused kernel would misread."""
    family = "cross_full_butterfly_b16"
    shared, gate, up, cross = _pair(family, 192, 256)
    assert "mixed" in vars(sel.SharedGateUpCrossInput) and "mixed" in vars(fs.FastCrossInput)
    x = _layout_input()
    good = shared(x)
    h_buffer, mix_buffer = shared.h, shared.mix
    assert (h_buffer.stride(), mix_buffer.stride()) == ((4, 1), (3, 1))
    refused = {
        "mix missing": ("mix", None, "mix buffer is missing"),
        "h missing": ("h", None, "the h buffer must be"),
        "h double": ("h", h_buffer.double(), "the h buffer must be"),
        "mix bfloat16": ("mix", mix_buffer.bfloat16(), "the mix buffer must be"),
        "h with a row less": ("h", h_buffer[:-1], "the h buffer must be"),
        "mix 2 x 2": ("mix", mix_buffer[:2, :2].contiguous(), "the mix buffer must be"),
        "h expanded": ("h", h_buffer[:1].expand(4, 4), "the h buffer must be"),
        "mix tensor subclass": ("mix", torch.nn.Parameter(mix_buffer.clone(), requires_grad=False),
                                "the mix buffer must be"),
        "h not a tensor": ("h", h_buffer.tolist(), "the h buffer must be"),
        "h sparse": ("h", h_buffer.to_sparse(), "the h buffer must be"),
    }
    for name, buffer in (("h", h_buffer), ("mix", mix_buffer)):
        for view in LAYOUT_VIEWS:
            refused[f"{name} {view}"] = (name, _strided(buffer, view)[0], f"the {name} buffer must be")

    def launches(fn):
        def refusing():
            with pytest.raises(RuntimeError):
                fn()
        return _kernel_names(refusing)

    for label, (name, value, match) in refused.items():
        shared._buffers[name] = value
        for call in (lambda: shared(x), lambda: shared(x, silu_gate=True), lambda: shared.both(x),
                     lambda: shared.mixed(x)):
            with pytest.raises(RuntimeError, match=match):
                call()
        assert launches(lambda: shared(x)) == [], label  # refused before any kernel
        shared._buffers.update(h=h_buffer, mix=mix_buffer)
    shared._buffers.pop("h")  # unregistered
    with pytest.raises(RuntimeError, match="the h buffer must be"):
        shared(x)
    shared._buffers.update(h=h_buffer, mix=mix_buffer)
    again = shared(x)
    assert (_diff(again[0], good[0]), _diff(again[1], good[1])) == (0, 0)
    # a Hadamard-only mix must not hold a block matrix
    lone = _pair("hadamard_b64", 192, 64)[0]
    assert lone.mix is None and lone.h.stride() == (4, 1)
    lone(x)
    lone._buffers["mix"] = torch.eye(3, device="cuda")
    with pytest.raises(RuntimeError, match="mix buffer is extra"):
        lone(x)
    # the exact mix does not read the buffers: no guard there (the census still refuses the pair)
    exact, exact_gate, exact_up, exact_cross = _pair(family, 192, 256, exact=True)
    want = fs.FastCrossInput(exact_gate, exact_cross, True)(x), fs.FastCrossInput(exact_up, exact_cross, True)(x)
    exact._buffers["h"] = _padded_columns(exact.h)
    exact._buffers["mix"] = None
    got = exact(x)
    assert (_diff(got[0], want[0]), _diff(got[1], want[1])) == (0, 0) and not sel._valid_shared(exact)
    assert _bits(exact.mixed(x), fs.FastCrossInput(exact_gate, exact_cross, True).mixed(x))


@needs_fp4
def test_v4_mixed_guard_adds_no_cuda_kernel_allocation_or_synchronization():
    """The guard reads tensor metadata only: the kernels, the CUDA allocations and the bits of the pinned
    ``FastCrossInput.mixed``, and no graph break in the compiled exact pair."""
    family = "cross_full_butterfly_b16"
    shared, gate, up, cross = _pair(family, 512, 1408)
    unshared = fs.FastCrossInput(gate, cross), fs.FastCrossInput(up, cross)
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    guarded, pinned = (lambda: shared.mixed(x)), (lambda: fs.FastCrossInput.mixed(shared, x))
    names = _kernel_names(guarded), _kernel_names(pinned)
    assert names[0] == names[1] and [_role(n) for n in names[0]] == ["cross_mix"]
    pair_names = _kernel_names(lambda: shared(x))
    both_names = _kernel_names(lambda: (unshared[0](x), unshared[1](x)))
    assert [_role(n) for n in pair_names].count("cross_mix") == 1
    assert len(pair_names) == len(both_names) - 1  # the unshared path minus one mix, nothing added

    def allocations(fn):
        fn()
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        peak = torch.cuda.max_memory_allocated() - base
        del out
        return after["allocation.all.allocated"] - before["allocation.all.allocated"], peak

    assert allocations(guarded) == allocations(pinned) == (1, 1024 * 512 * 4)  # the FP32 output only
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        mixed = shared.mixed(x)
        out = shared(x, silu_gate=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert _bits(mixed, fs.FastCrossInput.mixed(shared, x)) and _bits(mixed, unshared[0].mixed(x))
    assert _bits(out[0], F.silu(unshared[0](x))) and _bits(out[1], unshared[1](x))
    # the compiled exact pair (the qualified ``fullgraph=True`` scope) still has one graph and no break
    K = 1408
    exact_cross = rq.make_cross("full", K)
    torch.manual_seed(0)
    exact = sel.SharedGateUpCrossInput(torch.nn.Linear(K, 64, device="cuda"), torch.nn.Linear(K, 64, device="cuda"),
                                       exact_cross, exact=True)
    y = torch.randn(4, 16, K, device="cuda")
    try:
        for fn in (lambda t: exact(t), lambda t: exact(t, silu_gate=True), lambda t: exact.mixed(t)):
            report = torch._dynamo.explain(fn)(y)
            assert (report.graph_count, report.graph_break_count) == (1, 0), report.break_reasons
        got, want = torch.compile(exact, fullgraph=True)(y), exact(y)
        assert _bits(got[0], want[0]) and _bits(got[1], want[1])
    finally:
        torch._dynamo.reset()


@needs_fp4
def test_v4_census_guards_the_cross_mix_and_the_exact_flag_and_documents_the_layout(layout_models):
    config, dep, tokens = layout_models
    zero = dict.fromkeys(sel.CENSUS_KEYS, 0)
    model = _installed(dep, SHARED_BUTTERFLY)
    pair = model.blocks[0].gate_up
    healthy = {**zero, "nvfp4_modules": 5, "cross_mix_modules": 4, "shared_gate_up_modules": 1}
    assert sel.module_census(model) == healthy and sel._mixing_cross(pair)
    cross = pair.cross
    for label, change in {"no cross": ("cross", None), "another object as cross": ("cross", object()),
                          "identity cross": ("cross", rq.CrossMix(192, 16)), "integer exact": ("exact", 0),
                          "string exact": ("exact", "False"), "tensor exact": ("exact", torch.zeros(()))}.items():
        setattr(pair, *change)
        assert not sel._mixing_cross(pair) and not sel._valid_shared(pair), label
        assert not sel._buffers_match(pair, {}, None), label
        census = sel.module_census(model)
        assert (census["other_modules"], census["shared_gate_up_modules"]) == (2, 0), label
        pair.cross, pair.exact = cross, False
    assert sel.module_census(model) == healthy
    unshared = _installed(dep, UNSHARED_BUTTERFLY)
    wrapper = unshared.blocks[0].gate
    for label, change in {"no cross": ("cross", None), "identity cross": ("cross", rq.CrossMix(192, 16)),
                          "integer exact": ("exact", 1)}.items():
        setattr(wrapper, *change)
        assert not sel._valid_cross_input(wrapper) and sel.module_census(unshared)["other_modules"] == 1, label
        wrapper.cross, wrapper.exact = cross, False
    assert sel.module_census(unshared)["other_modules"] == 0
    # ``_row_major``: the layout that the kernel assumes
    t = torch.arange(12.0, device="cuda").reshape(3, 4)
    assert sel._row_major(t, (4, 1)) and sel._row_major(t.cpu(), (4, 1)) and not sel._row_major(t, (3, 1))
    for other in (t.T, t[:, ::2], t[::2], torch._neg_view(t), t.to_sparse(), torch.nn.Parameter(t), t.tolist(), None):
        assert not sel._row_major(other, (4, 1))
    for text in (sel._buffers_match.__doc__, sel.module_census.__doc__, sel.SharedGateUpCrossInput.__doc__,
                 sel.SharedGateUpCrossInput.mixed.__doc__, sel.SharedGateUpCrossInput._refresh_matrices.__doc__,
                 sel.__doc__, b.__doc__):
        assert "contiguous row-major" in " ".join(text.split()), text[:60]
    assert "Buffer layout (schema v4" in sel.__doc__ and "raw pointers" in " ".join(sel.module_census.__doc__.split())


# ------------------------------------------------------------------ selective placement on a model
def _tiny_model(seed=0, layers=3):
    config = h.ModelConfig(vocab_size=512, width=64, layers=layers, heads=4, hidden=192, sequence_length=64,
                           micro_batch=4, grad_accum=1)
    dep, tokens = b.random_deployment(torch.device("cuda"), config, 2, seed)
    return config, dep, tokens


def _forward(model, tokens):
    with torch.inference_mode():
        return model(tokens)


@needs_fp4
def test_shared_mlp_block_registers_its_own_modules_and_equals_the_unshared_block():
    config, dep, tokens = _tiny_model()
    method = "shared_cross_full_butterfly_b16_gptq"
    originals = list(dep.base.blocks)
    linears = {name: m for name, m in q.quantized_linears(dep.base).items()}
    reference = b.clone_shared(dep.base)
    dep.install(reference, b.UNSHARED_OF[method], [])
    previous = dep.install(dep.base, method, [])
    try:
        block = dep.base.blocks[0]
        assert type(block) is sel.SharedMLPBlock and isinstance(block.gate_up, sel.SharedGateUpCrossInput)
        assert [name for name, _ in block.named_children()] == ["attn_norm", "qkv", "out", "mlp_norm", "gate_up", "down"]
        assert not hasattr(block, "gate") and not hasattr(block, "up") and block.heads == originals[0].heads
        assert block.attn_norm is originals[0].attn_norm and block.mlp_norm is originals[0].mlp_norm
        assert previous["blocks"][0] is originals[0] and set(previous["blocks"]) == {0, 1, 2}
        assert originals[0].gate is linears["blocks.0.gate"] and originals[0].up is linears["blocks.0.up"]
        with torch.inference_mode():  # one block, the audit's output size
            x = torch.randn(1, 64, config.width, device="cuda", dtype=torch.bfloat16)
            cos, sin = dep.base.rope_cos[:64], dep.base.rope_sin[:64]
            want = reference.blocks[0](x, cos, sin)
            assert want.numel() == 4096 and _diff(block(x, cos, sin), want) == 0
            early, late, still_running = _two_streams(lambda: block(x, cos, sin))  # Astra HIGH 2 on the block
            assert still_running and (_diff(early, want), _diff(late, want)) == (0, 0)
            x.neg_()  # Astra HIGH 1 on the block
            assert _diff(block(x, cos, sin), reference.blocks[0](x, cos, sin)) == 0
        assert _bits(_forward(dep.base, tokens), _forward(reference, tokens))
        with pytest.raises(ValueError, match="not a plain block"):
            dep.install(dep.base, method, [])
    finally:
        sel.selective_restore(dep.base, previous)
    assert all(a is c for a, c in zip(dep.base.blocks, originals))  # the exact original blocks and linears
    assert all(m is linears[name] for name, m in q.quantized_linears(dep.base).items())
    assert sel.module_census(dep.base) == {**dict.fromkeys(sel.CENSUS_KEYS, 0), "bf16_block_linears": 15}


@needs_fp4
def test_selective_context_manager_restores_after_an_error():
    config, dep, tokens = _tiny_model()
    originals = list(dep.base.blocks)
    reference = _forward(dep.base, tokens)
    spec = b.METHODS["shared_kron_hadamard_full_gptq"]
    layers, crosses = dep.layers("shared_kron_hadamard_full_gptq"), dep.crosses[spec.family]
    with pytest.raises(RuntimeError, match="stop"):
        with sel.selective(dep.base, layers, crosses, ["blocks.2.up"], shared=True) as model:
            assert model is dep.base and len(sel.shared_modules(model)) == 2
            raise RuntimeError("stop")
    assert all(a is c for a, c in zip(dep.base.blocks, originals)) and _bits(_forward(dep.base, tokens), reference)
    with pytest.raises(ValueError, match="unknown BF16"):  # nothing is installed when a module cannot be built
        sel.selective_swap(dep.base, layers, crosses, ["blocks.9.up"], shared=True)
    assert all(a is c for a, c in zip(dep.base.blocks, originals))
    slots, pairs = sel.selective_modules(layers, crosses, ["blocks.0.up"], shared=True)
    assert sorted(pairs) == [1, 2] and "blocks.0.gate" in slots and "blocks.1.gate" not in slots
    assert isinstance(slots["blocks.0.gate"], fs.FastCrossInput) and len(slots) == 15 - 1 - 4


@needs_fp4
@pytest.mark.parametrize("layers,unshared,shared", [(12, 60, 48), (6, 30, 24)])
def test_sharing_saves_one_cross_mix_launch_per_block(layers, unshared, shared):
    """60 -> 48 cross-mix launches on a 12-layer model and 30 -> 24 on a 6-layer one, with the same logits."""
    config, dep, tokens = _tiny_model(layers=layers)
    rq.prime_cupti()
    for method, other in b.UNSHARED_OF.items():
        a, c = b.clone_shared(dep.base), b.clone_shared(dep.base)
        dep.install(a, method, [])
        dep.install(c, other, [])
        counts = b.kernel_counts(a, tokens), b.kernel_counts(c, tokens)
        assert (counts[1]["cross_mix"], counts[0]["cross_mix"]) == (unshared, shared)
        assert counts[0]["fp4_gemm"] == counts[1]["fp4_gemm"] == 5 * layers
        assert sel.module_census(a)["shared_gate_up_modules"] == layers == len(sel.shared_modules(a))
        assert sel.module_census(a)["cross_mix_modules"] == shared and sel.module_census(c)["cross_mix_modules"] == unshared
        assert _bits(_forward(a, tokens), _forward(c, tokens))
        out = {}
        replay = e2e.capture(lambda: out.__setitem__("y", _forward(a, tokens)))
        replay()
        assert _bits(out["y"], _forward(c, tokens))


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
            previous = dep.install(dep.base, method, bf16)
            try:
                census, kernels = sel.module_census(dep.base), b.kernel_counts(dep.base, tokens)
                logits = _forward(dep.base, tokens)
            finally:
                sel.selective_restore(dep.base, previous)
            expected = b._expected(b.asdict(config), tokens.numel(), method, bf16)
            b._validate_census(census, b.asdict(config), method, bf16, f"{method}/{label}")
            b._validate_kernels(kernels, base, expected, f"{method}/{label}", census=census, config_layers=config.layers)
            assert expected["fp4_gemm"] == 15 - len(bf16) == census["nvfp4_modules"] == kernels.get("fp4_gemm", 0)
            assert census["bf16_block_linears"] == len(bf16) == expected["bf16_block_gemm"]
            assert kernels["gemm"] == base["gemm"] - 15 + len(bf16)
            assert sel.module_census(dep.base) == {**dict.fromkeys(sel.CENSUS_KEYS, 0), "bf16_block_linears": 15}
            if label == "all":
                assert _bits(logits, reference) and kernels == base
            # one mix per MLP block whose gate and up are both W4A4
            pairs = sum(f"blocks.{i}.gate" not in bf16 and f"blocks.{i}.up" not in bf16 for i in range(3)) \
                if spec.shared else 0
            assert census["shared_gate_up_modules"] == pairs == expected["shared_pairs"]
            if spec.shared:
                other = dep.install(dep.base, b.UNSHARED_OF[method], bf16)
                try:
                    assert _bits(_forward(dep.base, tokens), logits), (method, label)
                    more = b.kernel_counts(dep.base, tokens)
                finally:
                    sel.selective_restore(dep.base, other)
                assert more.get("cross_mix", 0) - kernels.get("cross_mix", 0) == pairs
                wrong = dict(census, shared_gate_up_modules=pairs + 1)  # a census that claims another pair count
                with pytest.raises(ValueError, match="saved by the shared gate/up modules"):
                    b._validate_kernels(kernels, base, expected, "x", census=wrong, config_layers=config.layers)
    with pytest.raises(ValueError, match="unknown BF16"):
        dep.install(dep.base, "had_b16_gptq", ["blocks.9.qkv"])
    with pytest.raises(ValueError, match="unknown BF16"):
        sel.expected_kernels(b.asdict(config), 128, "hadamard_b16", ["blocks.3.up"], wide=False, shared=False, static=False)


@needs_fp4
def test_expected_kernels_count_delegated_layers_and_shared_pairs():
    c50, c120 = b.asdict(b.PRESETS["50m"]), b.asdict(b.PRESETS["120m"])
    e = sel.expected_kernels(c50, 8192, "hadamard_b16", [], wide=False, shared=False, static=False)
    assert e == {"fp4_gemm": 60, "bf16_block_gemm": 0, "quant": 60, "amax": 60, "cross_mix": 0, "shared_pairs": 0,
                 "delegated": 0}
    e = sel.expected_kernels(c50, 8192, "hadamard_b16", ["blocks.0.qkv", "blocks.11.down"], wide=False, shared=False,
                             static=True)
    assert (e["fp4_gemm"], e["bf16_block_gemm"], e["amax"], e["quant"]) == (58, 2, 0, 58)
    wide = sel.expected_kernels(c120, 4096, "adaptive_butterfly_b16", [], wide=True, shared=False, static=False)
    shared = sel.expected_kernels(c120, 4096, "adaptive_butterfly_b16", [], wide=True, shared=True, static=False)
    assert wide["cross_mix"] == 60 and shared["cross_mix"] == 48 and wide["delegated"] == shared["delegated"] == 12
    assert wide["shared_pairs"] == 0 and shared["shared_pairs"] == 12
    w6 = b.asdict(b.PRESETS["w2048_6l"])
    assert sel.expected_kernels(w6, 2048, "hadamard_b16", [], wide=True, shared=False, static=False)["cross_mix"] == 30
    assert sel.expected_kernels(w6, 2048, "hadamard_b16", [], wide=True, shared=True, static=False)["cross_mix"] == 24
    partial = sel.expected_kernels(c120, 4096, "adaptive_butterfly_b16", ["blocks.0.gate", "blocks.1.up", "blocks.2.down"],
                                   wide=True, shared=True, static=False)
    assert partial["cross_mix"] == 57 - 10 and partial["delegated"] == 11 and partial["fp4_gemm"] == 57
    assert partial["shared_pairs"] == 10
    assert b.getattr_out(b.PRESETS["50m"], "qkv") == 1536 and b.getattr_out(b.PRESETS["50m"], "down") == 512


@needs_fp4
def test_clone_shared_shares_parameters_and_keeps_slots_apart():
    config, dep, tokens = _tiny_model()
    clone = b.clone_shared(dep.base)
    assert clone is not dep.base and clone.embedding.weight is dep.base.embedding.weight
    assert clone.blocks[0].qkv is not dep.base.blocks[0].qkv and clone.blocks[0].qkv.weight is dep.base.blocks[0].qkv.weight
    dep.install(clone, "shared_kron_hadamard_full_gptq", [])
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
    spec = {"samples": 5, "interval_seconds": 0.0, "max_utilization_pct": 10.0}
    total = 16303.0

    def samples(*utilization, memory=2000.0):
        return [{"utilization_pct": u, "memory_used_mib": memory} for u in utilization]

    assert b._idle_verdict(samples(2.0, 3.0, 0.0, 10.0, 0), spec, total) == {
        "samples_valid": True, "max_sample_utilization_pct": 10.0, "max_utilization_pct": 10.0,
        "memory_total_mib": total, "idle": True}
    # Astra LOW 7: one busy sample of five (v1 certified the median, so two of five at 99% passed)
    one = b._idle_verdict(samples(0.0, 0.0, 99.0, 0.0, 0.0), spec, total)
    assert one["idle"] is False and one["max_sample_utilization_pct"] == 99.0 and one["samples_valid"] is True
    assert b._idle_verdict(samples(0.0, 0.0, 0.0, 0.0, 10.5), spec, total)["idle"] is False
    for bad in (samples(0.0, 0.0, 900.0, 0.0, 0.0), samples(0.0, -1.0, 0.0, 0.0, 0.0),
                samples(0.0, 0.0, 0.0, 0.0, 0.0, memory="2185 MiB"), samples(0.0, 0.0, 0.0, 0.0, 0.0, memory=total + 1),
                samples(0.0, 0.0, 0.0, 0.0, 0.0, memory=-1.0), samples(0.0, True, 0.0, 0.0, 0.0),
                samples(0.0, None, 0.0, 0.0, 0.0), samples(0.0, float("nan"), 0.0, 0.0, 0.0),
                samples(0.0, 0.0, 0.0, 0.0, 0.0, memory=float("inf")), samples(0.0, 0.0, 0.0, 0.0, 0.0, memory=True),
                [*samples(0.0, 0.0, 0.0, 0.0), {"utilization_pct": 0.0}], []):
        verdict = b._idle_verdict(bad, spec, total)
        assert verdict["idle"] is False and verdict["samples_valid"] is False
        assert verdict["max_sample_utilization_pct"] is None
    for bad_total in (None, True, float("inf"), "16303"):
        assert b._idle_verdict(samples(0.0, 0.0, 0.0, 0.0, 0.0), spec, bad_total)["idle"] is False
    check = b.idle_gpu_check(torch.device("cuda"), {**spec, "samples": 2})
    assert set(check) == b.IDLE_KEYS and len(check["samples"]) == 2 and check["samples_valid"] is True
    assert check["idle"] is (max(x["utilization_pct"] for x in check["samples"]) <= 10.0)
    assert check["memory_total_mib"] == b.gpu_memory_total_mib(torch.device("cuda")) > 0
    assert all(0.0 <= x["memory_used_mib"] <= check["memory_total_mib"] for x in check["samples"])
    assert b.gpu_memory_total_mib(torch.device("cpu")) is None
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
    parity = s["shared_cross_parity"]
    assert parity["bitwise_failures"] == [] and parity["cases"] == 288 and parity["reference"] == b.PARITY_REFERENCE
    assert parity["case_kinds"] == {"pair_eager": 96, "pair_inference": 96, "inplace_input_change": 32,
                                    "concurrent_streams": 8, "gate_exception": 8, "gate_hook": 48}
    assert parity["contexts"] == {"eager": 96, "inference_mode": 192} and parity["mixes"] == {"fused": 144, "exact": 144}
    assert len(b.PARITY_GATE_HOOKS) == 6 and parity["case_kinds"]["gate_hook"] == 4 * 2 * len(b.PARITY_GATE_HOOKS)
    assert s["schema_version"] == "cycle6_c6_03.v4" and s["meta"]["superseded_receipts"] == list(b.SUPERSEDED_RECEIPTS)
    idle = s["meta"]["idle_gpu_check"]
    assert set(idle) == b.IDLE_KEYS and idle["samples_valid"] is True and "median_utilization_pct" not in idle
    ledger = s["scoring_ledger"]
    assert ledger["test_scored_only_after_freeze"] is True and ledger["split_reads_at_freeze"]["test"] == 0
    assert ledger["val_scorings"] == ledger["frozen_after_val_scorings"] == b.expected_scorings(b.SHAKEDOWN)["val"]
    assert s["data"]["test_access"]["this_opening"]["schedules_sha256"] == s["schedules_sha256"]
    assert s["data"]["test_access"]["prior_openings"] == [] and s["data"]["synthetic"] is True
    hw = s["analysis"]["hardware"]
    assert hw["fp4_gemm_kernels"] == hw["nvfp4_modules"] > 0 and hw["decode_checked_matrices"] == hw["decode_exact_matrices"]
    assert hw["emulated_modules"] == hw["other_modules"] == hw["lt_fallback_layers"] == 0
    assert hw["unintended_fallbacks"] == 0 and hw["layers_delegated_to_c5_03_by_design"] == 0
    assert hw["cross_mix_launches_saved_by_sharing"] == hw["shared_gate_up_modules"] > 0
    assert hw["cross_mix_kernels"] + hw["shared_gate_up_modules"] == hw["cross_mix_kernels_without_sharing"]
    assert not any("shared_up_calls" in key for u in s["units"] for r in u["grid"] for key in r)
    assert hw["nvfp4_modules"] + hw["bf16_block_linears"] == hw["rows"] * 15
    assert s["part_c"]["design"] == b.PART_C_DESIGN and set(s["meta"]["gpu_memory"]["peak_bytes"]) == {
        "shared_cross_parity", "part_a", "part_b_val", "part_b_test", "part_c_shake_a", "part_c_shake_wide"}
    assert s["analysis"]["hardware_vs_emulation"]["passed"] is True
    assert set(s["part_c"]["models"]) == {"shake_a", "shake_wide"} and set(s["pareto"]) == {"shake_a"}
    for name, row in s["part_c"]["models"].items():
        assert all(row["checks"].values()) and "shared_calls" not in row
        assert row["shared_gate_up_modules"] == sum(c["shared_gate_up_modules"] for c in row["census"].values()) > 0
        assert list(row["exact_reference_fidelity"]) == list(b.UNSHARED_OF)
        for shared in b.UNSHARED_OF:
            assert row["summary"]["shared_gate_up"][shared]["cross_mix_launches_saved"] == row["config"]["layers"]
            f = row["exact_reference_fidelity"][shared]  # Astra MEDIUM 5: measured, and the exact mix is exact
            assert set(f) == b.FIDELITY_KEYS and f["exact_shared_unequal_logits"] == 0
            assert f["total_logits"] == row["tokens_per_call"] * row["config"]["vocab_size"]
            assert (f["unequal_logits"] == 0) == (f["exact_reference_rel_l2"] == 0.0)
            summary = row["summary"]["exact_reference_fidelity"][shared]
            assert summary["exact_shared_bit_identical_to_exact_reference"] is True
            assert summary["exact_reference_rel_l2"] == f["exact_reference_rel_l2"]
            assert s["summary"]["part_c"][name]["exact_reference_fidelity"][shared] == summary
    assert s["part_c"]["models"]["shake_wide"]["weights"]["kind"] == "random_rtn"
    assert all("frontier_unresolved_pairs" in p for p in s["pareto"].values())
    text = " ".join(s["caveats"])
    assert sel.COMPILE_QUALIFICATION in text and b.FIDELITY_REFERENCE in text and "No other seed or weight set was timed" in text
    assert sel.SHARING_CONTRACT in text and "hooks on the gate that change the mixed tensor" in text
    assert "latency does not depend on the weight values" not in text and "Study history" not in text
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
    "row shared modules": lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform")["census"].__setitem__(
        "shared_gate_up_modules", 0),
    "row stale v1 field": lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform").__setitem__("val_shared_up_calls", 3),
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
    "part c shared modules": lambda p: _model(p).__setitem__("shared_gate_up_modules", 2),
    "part c stale v1 field": lambda p: _model(p).__setitem__("shared_calls", {"shared_up_calls": 4, "unshared_up_calls": 0}),
    "part c fidelity missing": lambda p: _model(p)["exact_reference_fidelity"].pop("shared_kron_hadamard_full_gptq"),
    "part c fidelity summary": lambda p: _model(p)["summary"]["exact_reference_fidelity"][
        "shared_kron_hadamard_full_gptq"].__setitem__("exact_reference_rel_l2", 0.123),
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
        cases=p["shared_cross_parity"]["cases"] - p["shared_cross_parity"]["case_kinds"].pop("gate_exception")),
    "parity extra key": lambda p: p["shared_cross_parity"].__setitem__("note", "x"),
    "idle median field": lambda p: p["meta"]["idle_gpu_check"].__setitem__("median_utilization_pct", 0.0),
    "superseded receipt removed": lambda p: p["meta"]["superseded_receipts"].clear(),
    "pareto unresolved pairs": lambda p: next(iter(p["pareto"].values()))["frontier_unresolved_pairs"].append({"faster": "x"}),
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
    "analysis hardware": lambda p: p["analysis"]["hardware"].__setitem__("cross_mix_launches_saved_by_sharing", 1),
    "pareto frontier": lambda p: next(iter(p["pareto"].values()))["frontier"].pop(),
    "pareto point": lambda p: next(iter(p["pareto"].values()))["points"][0].__setitem__("test_nll", 0.5),
    "summary": lambda p: p["summary"]["hardware"].__setitem__("rows", 1),
    "caveats": lambda p: p["caveats"].append("x"),
}


def _set_idle(p: dict, *, rebuild: bool = False, index: int = 0, **fields) -> None:
    """Change one idle sample (99.0 becomes 98.0 when the sample already reads 99.0); ``rebuild`` recomputes the
    verdict, so only the sample itself can be wrong."""
    idle = p["meta"]["idle_gpu_check"]
    sample = idle["samples"][index]
    for key, value in fields.items():
        sample[key] = 98.0 if sample[key] == value == 99.0 else value
    if rebuild:
        idle.update(b._idle_verdict(idle["samples"], p["protocol"]["idle_gpu"], idle["memory_total_mib"]))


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
    "boolean unit seed": (lambda p: _unit(p).__setitem__("seed", True), "units differ"),
    "boolean protocol seed": (_boolean_protocol_seed, "protocol differs"),
    "boolean kernel count": (lambda p: _unit(p)["bf16_kernels"].__setitem__("other", True), "whole number of kernel"),
    "boolean row count": (lambda p: _row(p, "had_b16_gptq@top_1_val").__setitem__("bf16_layer_count", True),
                          "BF16 layer count"),
    "boolean batch": (_boolean_batch, "config"),
    "boolean fallback count": (lambda p: _row(p).__setitem__("lt_fallback_layers", False), "fell back"),
    "truncated round means": (_truncate_round_means, "GPU round count"),
    "negative launch count": (lambda p: _model(p)["kernel_kinds_per_forward"]["bf16_compiled"].__setitem__("other", -1.0),
                              "whole number of kernel"),
    "zero max-abs with positive rel-L2": (_contradictory_compiled_errors, "compiled BF16 logits record"),
    "emulation zero diff": (lambda p: _unit(p)["emulation"]["val"].__setitem__("abs_diff", 0.0), "emulation"),
    "shared modules without pairs": (lambda p: _row(p, "had_b16_gptq@uniform")["census"].__setitem__(
        "shared_gate_up_modules", 3), "module census"),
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
    "idle samples": (lambda p: _set_idle(p, utilization_pct=99.0), "idle_gpu_check is inconsistent"),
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


def _fit(p):
    return _unit(p)["candidates"]["cross_full_butterfly_b16"]["butterfly_fits"]["qkv"]


def _fidelity(p, name=None):
    return _model(p, name)["exact_reference_fidelity"]["shared_kron_hadamard_full_gptq"]


def _digest_mismatch(p: dict) -> None:
    """An honestly reported GPTQ digest mismatch of one seed-2 family build."""
    c = _unit(p, 1)["candidates"]["kron_hadamard_full"]
    c.update(effective_weights_sha256="0" * 64, matches_c6_01=False)


def _inflated_memory_total(p: dict) -> None:
    idle = p["meta"]["idle_gpu_check"]
    idle["memory_total_mib"] = 1e9
    _set_idle(p, rebuild=True, memory_used_mib=9e5)


# The mutations of the GPT 6.2 Astra audit of v1 (MEDIUM 5, MEDIUM 6, LOW 7) and their neighbours:
# name -> (mutation, the check that rejects it, "both" or "canonical"). Every derived record is recomputed
# after the mutation (``_resummarize``), so the raw contradiction itself must be refused.
AUDIT_PROBES = {
    # LOW 7: every idle sample is validated, and one busy sample is enough
    "idle one sample at 99 (stale verdict)": (lambda p: _set_idle(p, utilization_pct=99.0),
                                              "idle_gpu_check is inconsistent", "both"),
    "idle one sample at 99 (verdict recomputed)": (lambda p: _set_idle(p, rebuild=True, utilization_pct=99.0),
                                                   "idle GPU", "canonical"),
    "idle sample at 900 percent": (lambda p: _set_idle(p, rebuild=True, utilization_pct=900.0), "physical reading", "both"),
    "idle sample at 900 percent (stale verdict)": (lambda p: _set_idle(p, utilization_pct=900.0),
                                                   "idle_gpu_check is inconsistent", "both"),
    "idle string memory": (lambda p: _set_idle(p, rebuild=True, memory_used_mib="2185 MiB"), "physical reading", "both"),
    "idle string memory (stale verdict)": (lambda p: _set_idle(p, memory_used_mib="2185 MiB"),
                                           "idle_gpu_check is inconsistent", "both"),
    "idle boolean utilization": (lambda p: _set_idle(p, rebuild=True, utilization_pct=False), "physical reading", "both"),
    "idle negative utilization": (lambda p: _set_idle(p, rebuild=True, utilization_pct=-5.0), "physical reading", "both"),
    "idle memory above the total": (lambda p: _set_idle(p, rebuild=True, memory_used_mib=1e7), "physical reading", "both"),
    "idle inflated memory total": (_inflated_memory_total, "memory_total_mib differs", "both"),
    "idle last sample at 99": (lambda p: _set_idle(p, index=-1, utilization_pct=99.0),
                               "idle_gpu_check is inconsistent", "both"),
    # MEDIUM 6.1: finite PPL, NLL, error, ratio and timing numbers
    "infinite test ppl": (lambda p: _row(p).__setitem__("test_ppl", float("inf")), "non-finite", "both"),
    "infinite val ppl": (lambda p: _row(p).__setitem__("val_ppl", float("inf")), "non-finite", "both"),
    "infinite bf16 ppl": (lambda p: _unit(p)["bf16"]["test"].__setitem__("ppl", float("inf")), "non-finite", "both"),
    "infinite compiled ppl": (lambda p: _unit(p)["bf16_compiled"]["test"].__setitem__("ppl", float("-inf")),
                              "non-finite", "both"),
    "boolean ppl": (lambda p: _row(p).__setitem__("test_ppl", True), "score", "both"),
    "nan fidelity error": (lambda p: _fidelity(p).__setitem__("exact_reference_rel_l2", float("nan")),
                           "non-finite", "both"),
    "infinite compile time": (lambda p: _model(p).__setitem__("compile_seconds", float("inf")), "non-finite", "both"),
    "infinite static scale": (lambda p: _unit(p)["static_global_scale_range"].__setitem__(1, float("inf")),
                              "non-finite", "both"),
    "infinite part seconds": (lambda p: p["meta"]["part_seconds"].__setitem__("part_c", float("inf")),
                              "non-finite", "both"),
    # MEDIUM 6.2: whole CUPTI totals in every kernel category
    "fractional other kernels (compiled)": (lambda p: _model(p)["kernel_kinds_per_forward"]["bf16_compiled"].__setitem__(
        "other", 0.125), "whole number of kernel", "both"),
    "fractional other kernels (w4a4 cell)": (lambda p: _model(p)["kernel_kinds_per_forward"][
        "had_b16_gptq@uniform"].__setitem__("other", 0.125), "whole number of kernel", "both"),
    "fractional other kernels (grid row)": (lambda p: _row(p)["kernels"].__setitem__("other", 290.5),
                                            "whole number of kernel", "both"),
    # MEDIUM 6.3: all 18 GPTQ digests match C6-01 in a canonical result
    "reported gptq digest mismatch": (_digest_mismatch, "differ from the pinned C6-01 digest", "canonical"),
    # MEDIUM 6.4: the butterfly reduction follows from the two errors
    "false butterfly reduction": (lambda p: _fit(p).__setitem__("relative_error_reduction", -1000.0),
                                  "butterfly fit errors", "both"),
    "butterfly fitted above start": (lambda p: _fit(p).update(
        weight_sq_error_fitted=2 * _fit(p)["weight_sq_error_hadamard_start"], relative_error_reduction=-1.0),
        "butterfly fit errors", "both"),
    "butterfly zero start": (lambda p: _fit(p).update(weight_sq_error_hadamard_start=0.0, weight_sq_error_fitted=0.0,
                                                      relative_error_reduction=0.0), "butterfly fit errors", "both"),
    # MEDIUM 6.5: the run time holds its parts, and read counts do not decrease
    "total seconds below the parts": (lambda p: p["meta"].__setitem__("total_seconds", 0.001), "total_seconds", "both"),
    "total seconds beyond the timestamps": (lambda p: p["meta"].__setitem__(
        "total_seconds", p["meta"]["total_seconds"] + 3600.0), "total_seconds", "both"),
    "train read count to zero": (lambda p: p["scoring_ledger"]["split_reads_end"].__setitem__("train", 0),
                                 "cannot decrease", "both"),
    "train unread at the freeze": (lambda p: p["scoring_ledger"]["split_reads_at_freeze"].__setitem__("train", 0),
                                   "unread at the freeze", "both"),
    "test unread at the end": (lambda p: p["scoring_ledger"]["split_reads_end"].__setitem__("test", 0),
                               "unread at the freeze", "both"),
    # MEDIUM 6.6: the parity record names its reference and its exact case matrix
    "parity reference removed": (lambda p: p["shared_cross_parity"].__setitem__("reference", ""), "parity", "both"),
    "parity contexts altered": (lambda p: p["shared_cross_parity"]["contexts"].update(eager=1, inference_mode=239),
                                "parity", "both"),
    "parity mixes altered": (lambda p: p["shared_cross_parity"]["mixes"].update(fused=239, exact=1), "parity", "both"),
    "parity kinds altered": (lambda p: p["shared_cross_parity"]["case_kinds"].update(pair_eager=1, pair_inference=191),
                             "parity", "both"),
    # MEDIUM 6.7: shared gate/up modules and the cross-mix launches that they save
    "negative shared modules": (lambda p: _row(p, "had_b16_gptq@uniform")["census"].__setitem__(
        "shared_gate_up_modules", -1), "module census", "both"),
    "shared row without shared modules": (lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform")["census"].update(
        shared_gate_up_modules=0), "module census", "both"),
    "part c one shared module": (lambda p: _model(p).__setitem__("shared_gate_up_modules", 1),
                                 "shared gate/up modules of the timed cells", "both"),
    "part c negative shared modules": (lambda p: _model(p)["census"]["kron_hadamard_full_gptq@uniform"].__setitem__(
        "shared_gate_up_modules", -1), "module census", "both"),
    "shared cell with every mix": (lambda p: _row(p, "shared_kron_hadamard_full_gptq@uniform")["kernels"].__setitem__(
        "cross_mix", _row(p, "kron_hadamard_full_gptq@uniform")["kernels"]["cross_mix"]), "cross-mix launches", "both"),
    # MEDIUM 5: the fidelity of the fused shared wide paths is a checked record
    "exact shared mix differs": (lambda p: _fidelity(p).__setitem__("exact_shared_unequal_logits", 1),
                                 "exact shared mix differs", "both"),
    "fidelity logit count": (lambda p: _fidelity(p).__setitem__("total_logits", _fidelity(p)["total_logits"] + 1),
                             "exact-reference fidelity record", "both"),
    "fidelity error without unequal logits": (lambda p: _fidelity(p).__setitem__(
        "exact_reference_rel_l2", 0.0 if _fidelity(p)["unequal_logits"] else 0.5),
        "exact-reference fidelity record", "both"),
    "fidelity more unequal than logits": (lambda p: _fidelity(p).__setitem__(
        "unequal_logits", _fidelity(p)["total_logits"] + 1), "exact-reference fidelity record", "both"),
    # provenance of the superseded v1 result
    "superseded receipt digest": (lambda p: p["meta"]["superseded_receipts"][0].__setitem__("result_sha256", "0" * 64),
                                  "superseded", "both"),
    "superseded opening left out": (lambda p: p["data"]["test_access"]["prior_openings"].clear(),
                                    "superseded run", "canonical"),
}


def _audit_probe(payload, name):
    fn, match, _ = AUDIT_PROBES[name]

    def mutate(p):
        fn(p)
        _resummarize(p)

    return _tamper(payload, mutate), match


@needs_fp4
@pytest.mark.parametrize("name", sorted(n for n, x in AUDIT_PROBES.items() if x[2] == "both"))
def test_validator_rejects_the_audit_mutations_on_a_shakedown(shakedown, name):
    bad, match = _audit_probe(shakedown, name)
    with pytest.raises(ValueError, match=match):
        b.validate_results(bad)


@needs_fp4
def test_validator_reads_overflowing_json_numbers_as_non_finite(shakedown):
    """Astra MEDIUM 6: ``json.loads`` reads ``1e400`` as infinity; v1 then accepted ``inf <= inf``."""
    text = json.dumps(shakedown)
    needle = f'"test_ppl": {json.dumps(_row(shakedown)["test_ppl"])}'
    assert needle in text
    bad = json.loads(text.replace(needle, '"test_ppl": 1e400', 1))
    assert math.isinf(_row(bad)["test_ppl"])
    with pytest.raises(ValueError, match="non-finite"):
        b.validate_results(bad)
    assert not b._ppl_of(float("inf"), 5.0) and not b._ppl_of(float("inf"), 1e300) and not b._ppl_of(True, 0.0)
    assert not b._ppl_of(float("nan"), 5.0) and b._ppl_of(math.exp(5.0), 5.0) and not b._ppl_of(1e300, 1e300)
    with pytest.raises(ValueError, match="non-finite"):
        b._require_finite({"a": [1.0, {"b": float("nan")}]}, "x")
    with pytest.raises(ValueError, match="score"):  # the score check alone, without the global scan
        b._validate_score({**_unit(shakedown)["bf16"]["val"], "ppl": float("inf")},
                          shakedown["data"]["splits"]["val"]["tokens"], 64, 48, "x")


@needs_fp4
def test_frontier_unresolved_pairs_flag_sub_iqr_latency_and_seed_level_nll():
    """Astra LOW 8: adjacent frontier points inside the timing spread, or inside the seed spread of the NLL."""
    def unit(a, c, d):
        return {"bf16": {"test": {"nll": 9.0}}, "bf16_compiled": {"test": {"nll": d}},
                "grid": [{"method": "m", "schedule": "a", "test_nll": a}, {"method": "m", "schedule": "c", "test_nll": c}]}

    units = [unit(5.0, 4.5, 4.4999), unit(5.1, 4.6, 4.6002), unit(5.2, 4.7, 4.7000)]
    by_name = {"m@a": {"latency_ms": 8.0, "latency_iqr_ms": 0.05}, "m@c": {"latency_ms": 8.001, "latency_iqr_ms": 0.03},
               "bf16_compiled": {"latency_ms": 9.0, "latency_iqr_ms": 0.04}}
    pairs = b.frontier_unresolved_pairs(["m@a", "m@c", "bf16_compiled"], by_name, units)
    assert [(x["faster"], x["slower"]) for x in pairs] == [("m@a", "m@c"), ("m@c", "bf16_compiled")]
    first, second = pairs
    assert first["latency_sub_iqr"] is True and first["nll_gain_within_se"] is False
    assert first["latency_gap_ms"] == pytest.approx(0.001) and first["max_iqr_ms"] == 0.05
    assert first["test_nll_gain"] == pytest.approx(0.5)
    assert second["latency_sub_iqr"] is False and second["nll_gain_within_se"] is True
    assert abs(second["test_nll_gain"]) <= second["test_nll_gain_se"]
    by_name["m@c"]["latency_ms"] = 8.5
    assert [x["slower"] for x in b.frontier_unresolved_pairs(["m@a", "m@c"], by_name, units)] == []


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
    assert producer == CANONICAL_PRODUCER and payload["schema_version"] == "cycle6_c6_03.v4"
    assert b._matches_current_summary_code(producer)
    assert payload["meta"]["code_modules"] == list(b._code_modules_at_commit(producer))
    idle = payload["meta"]["idle_gpu_check"]
    assert idle["idle"] is True and payload["meta"]["argv"] == [] and len(idle["samples"]) == 5
    assert all(0.0 <= x["utilization_pct"] <= 10.0 for x in idle["samples"])  # every sample, not their median
    assert idle["max_sample_utilization_pct"] == max(x["utilization_pct"] for x in idle["samples"])
    receipts = list(b.SUPERSEDED_RECEIPTS)
    assert payload["meta"]["superseded_receipts"] == receipts and len(receipts) == 3
    assert payload["meta"]["total_seconds"] >= sum(payload["meta"]["part_seconds"].values())
    assert payload["pinned_inputs"] == b.PINNED_INPUTS
    assert [(u["preset"], u["seed"]) for u in payload["units"]] == [(p, s) for p in ("50m", "120m") for s in (1, 2, 3)]
    ledger = payload["scoring_ledger"]
    assert ledger["test_scored_only_after_freeze"] is True and ledger["split_reads_at_freeze"]["test"] == 0
    assert ledger["val_scorings"] == ledger["frozen_after_val_scorings"] == 6 * 124 + 6 * 35 and ledger["test_scorings"] == 6 * 39
    # the superseded v1, v2 and v3 runs, in the order of the log, and nothing else
    assert payload["data"]["test_access"]["prior_openings"] == [r["test_opening"] for r in receipts]
    assert payload["schedules_sha256"] == SUPERSEDED_SCHEDULES_SHA256
    assert payload["data"]["splits"]["test"]["sha256"] == q.EXPECTED_SHA256["test"]
    assert ledger["split_reads_end"]["train"] >= ledger["split_reads_at_freeze"]["train"] >= 1
    parity = payload["shared_cross_parity"]
    assert {k: parity[k] for k in ("cases", "case_kinds", "contexts", "mixes", "reference")} == b.expected_parity()
    assert parity["cases"] == 288 and parity["bitwise_failures"] == [] and parity["case_kinds"]["gate_hook"] == 48
    assert any(sel.SHARING_CONTRACT in c for c in payload["caveats"])
    for u in payload["units"]:
        assert u["bf16"]["test"]["tokens"] == 1_999_872 and len(u["grid"]) == 34
        ref = b.c6_01_reference(b.CANONICAL["presets"][u["preset"]]["c6_01_cell"], u["seed"])
        assert u["training"]["checkpoint_sha256"] == ref["training"]["checkpoint_sha256"]
        for r in u["grid"]:
            k = r["bf16_layer_count"]
            assert r["kernels"]["fp4_gemm"] == r["census"]["nvfp4_modules"] == 60 - k
            assert r["census"]["bf16_block_linears"] == k and r["kernels"]["gemm"] == u["bf16_kernels"]["gemm"] - 60 + k
            assert r["lt_fallback_layers"] == 0 and math.isfinite(r["val_ppl"]) and math.isfinite(r["test_ppl"])
            assert not any("shared_up_calls" in key for key in r)
        assert all(c["matches_c6_01"] is True for c in u["candidates"].values())  # 18 digests in all
    assert sum(len(u["candidates"]) for u in payload["units"]) == 18
    assert payload["analysis"]["c6_01_reproduction"]["effective_weights_matching_c6_01"] == [18, 18]
    hw = payload["analysis"]["hardware"]
    assert hw["decode_checked_matrices"] == hw["decode_exact_matrices"] == 6 * 3 * 60
    assert hw["emulated_modules"] == hw["other_modules"] == hw["lt_fallback_layers"] == 0
    assert hw["unintended_fallbacks"] == 0 and hw["rows"] == 6 * 34
    assert hw["cross_mix_launches_saved_by_sharing"] == hw["shared_gate_up_modules"] > 0
    assert hw["nvfp4_modules"] == hw["fp4_gemm_kernels"] and hw["nvfp4_modules"] + hw["bf16_block_linears"] == 6 * 34 * 60
    assert payload["analysis"]["hardware_vs_emulation"]["max_abs_nll_difference"] <= 1e-3
    assert payload["analysis"]["c6_01_reproduction"]["max_abs_nll_difference"] <= 1e-3
    assert payload["analysis"]["df"] == 2 and payload["analysis"]["sign_flip_min_p"] == 0.25
    assert set(payload["part_c"]["models"]) == {"50m", "120m", "w2048_6l"} and set(payload["pareto"]) == {"50m", "120m"}
    for name, row in payload["part_c"]["models"].items():
        assert list(row["timing"]) == b.part_c_methods(b.CANONICAL) and len(row["williams_orders"]) == 72
        assert all(row["checks"].values()) and "shared_calls" not in row
        kinds, layers = row["kernel_kinds_per_forward"], row["config"]["layers"]
        assert all(abs(v * 3 - round(v * 3)) <= 1e-9 for k in kinds.values() for v in k.values())
        for shared, unshared in b.UNSHARED_OF.items():  # 60 -> 48 launches per 12-layer forward, 30 -> 24 for 6 layers
            assert kinds[f"{unshared}@uniform"]["cross_mix"] - kinds[f"{shared}@uniform"]["cross_mix"] == layers
            assert kinds[f"{unshared}@uniform"]["cross_mix"] == 5 * layers
            assert kinds[f"{shared}@uniform"]["cross_mix"] == 4 * layers
            assert row["census"][f"{shared}@uniform"]["shared_gate_up_modules"] == layers
            assert row["checks"][f"{shared}@uniform_logits_equal_unshared_bitwise"] is True
            f = row["exact_reference_fidelity"][shared]
            assert f["exact_shared_unequal_logits"] == 0
            assert f["total_logits"] == row["tokens_per_call"] * row["config"]["vocab_size"]
        for k in (2, 4, 6, 12):
            assert kinds[f"had_b16_gptq@top_{k}_val"]["fp4_gemm"] == 5 * layers - k
            assert kinds[f"had_b16_gptq@top_{k}_val"]["gemm"] == kinds["bf16_graph"]["gemm"] - 5 * layers + k
    for preset, p in payload["pareto"].items():
        assert {"bf16_compiled", "bf16_graph"} <= {x["method"] for x in p["points"]} and len(p["points"]) == 36
        assert all(x["nll_source"].startswith("live_") for x in p["points"])
    timing = [c for c in payload["caveats"] if "Timing anomalies: " in c]
    assert len(timing) == 1 and b._timing_caveat(payload) in timing[0]
    assert "No other seed or weight set was timed" in timing[0] and "seed-1 trained checkpoint" in timing[0]
    assert "latency does not depend on the weight values" not in " ".join(payload["caveats"])
    assert any("df = 2" in c and "0.25" in c for c in payload["caveats"])
    assert b.timing_anomalies(payload) == payload["summary"]["timing_anomalies"]


@needs_fp4
def test_canonical_w2048_6l_fidelity_is_quantified_next_to_its_timing(canonical):
    """Astra MEDIUM 5: the fused shared full-width paths of w2048_6l against the exact reference mix."""
    row = canonical["part_c"]["models"]["w2048_6l"]
    assert row["weights"]["kind"] == "random_rtn" and row["tokens_per_call"] == 4 * 512
    kron = row["exact_reference_fidelity"]["shared_kron_hadamard_full_gptq"]
    butterfly = row["exact_reference_fidelity"]["shared_cross_full_butterfly_b16_gptq"]
    for f, rel in ((kron, 0.2090779240), (butterfly, 0.2533058938)):  # the audit's measurements
        assert f["total_logits"] == 103_022_592 and 0 < f["unequal_logits"] <= f["total_logits"]
        assert f["exact_reference_rel_l2"] == pytest.approx(rel, abs=2e-3)
        assert f["exact_shared_unequal_logits"] == 0  # the exact shared mix equals the reference bit for bit
        assert f["exact_reference_max_abs_diff"] > 0
    for shared in b.UNSHARED_OF:
        assert row["checks"][f"{shared}@uniform_logits_equal_unshared_bitwise"] is True  # fused shared = fused unshared
        summary = canonical["summary"]["part_c"]["w2048_6l"]["exact_reference_fidelity"][shared]
        assert summary["bit_identical_to_exact_reference"] is False
        assert summary["exact_shared_bit_identical_to_exact_reference"] is True
    latency_only = [c for c in canonical["caveats"] if c.startswith("Latency only, w2048_6l")]
    fused = [c for c in canonical["caveats"] if c.startswith("The fused cross-mix kernel")]
    assert len(latency_only) == len(fused) == 1
    for f in (kron, butterfly):  # the measured errors are stated in both caveats, with every digit
        text = f"{f['unequal_logits']} of {f['total_logits']} logits differ, relative L2 {f['exact_reference_rel_l2']:.10f}"
        assert text in latency_only[0] and text in fused[0]
    assert "w2048_6l" not in canonical["pareto"]  # no NLL axis for the random-weight model
    for name in ("50m", "120m"):
        for shared in b.UNSHARED_OF:
            assert canonical["part_c"]["models"][name]["exact_reference_fidelity"][shared]["exact_shared_unequal_logits"] == 0


@needs_fp4
def test_canonical_caveats_disclose_startup_reads_history_and_unresolved_frontier_pairs(canonical):
    """Astra LOW 8: the startup scan of test.bin, the superseded run, and frontier pairs inside the spread."""
    caveats = canonical["caveats"]
    startup = [c for c in caveats if c.startswith("test.bin: at startup Shards(verify=True)")]
    assert len(startup) == 1
    for phrase in ("hashes each file", "token range", "leading EOT token", "document boundaries", "mapped read-only",
                   "splits.forbid('test')", "No model scoring and no schedule selection reads test.bin before the freeze",
                   "the access log holds 3 earlier opening(s) of test.bin"):
        assert phrase in startup[0], phrase
    history = [c for c in caveats if c.startswith("Study history")]
    assert len(history) == 3 and "bbbcc0a" in history[0] and "a11e0f5" in history[0] and "06c28d2" in history[0]
    assert "cycle6_c6_03.v1" in history[0] and "cycle6_c6_03.v2" in history[1] and "cycle6_c6_03.v3" in history[2]
    assert "8be081e" in history[1] and "a7419f5" in history[1] and "a804ce9" in history[1]
    assert "87c607c" in history[2] and "055edff" in history[2] and "1f0b3a2" in history[2]
    for text, receipt in zip(history, b.SUPERSEDED_RECEIPTS, strict=True):
        assert receipt["test_opening"]["timestamp"] in text
        same = canonical["schedules_sha256"] == receipt["test_opening"]["schedules_sha256"]
        assert ("their digest equals" if same else "their digest differs from") in text
    for preset, p in canonical["pareto"].items():
        by_name = {x["method"]: x for x in p["points"]}
        pairs = p["frontier_unresolved_pairs"]
        assert pairs == canonical["summary"]["pareto_conclusions"][preset]["frontier_unresolved_pairs"]
        listed = {(x["faster"], x["slower"]) for x in pairs}
        for fast, slow in zip(p["frontier"], p["frontier"][1:]):  # every sub-IQR adjacent pair is annotated
            gap = by_name[slow]["latency_ms"] - by_name[fast]["latency_ms"]
            sub_iqr = gap < max(by_name[fast]["latency_iqr_ms"], by_name[slow]["latency_iqr_ms"])
            assert not sub_iqr or (fast, slow) in listed
            if (fast, slow) in listed:
                x = next(y for y in pairs if (y["faster"], y["slower"]) == (fast, slow))
                assert x["latency_sub_iqr"] is sub_iqr and (x["latency_sub_iqr"] or x["nll_gain_within_se"])
        text = [c for c in caveats if c.startswith(f"Pareto {preset}, adjacent frontier points")]
        assert len(text) == 1 and all(f"{x['faster']} / {x['slower']}" in text[0] for x in pairs)
        assert pairs or text[0].endswith("none.")


@needs_fp4
@pytest.mark.parametrize("index", (0, 1, 2))
def test_canonical_result_reproduces_the_superseded_v1_v2_and_v3_measurements(canonical, index):
    """The schedule digest, the Part A rankings and the Part A / Part B NLLs of the v1, v2 and v3 results (same
    checkpoints, calibration and selection rule; neither the SiLU launch order nor the layout guard changes a
    value)."""
    receipt = b.SUPERSEDED_RECEIPTS[index]
    blob = c503._git("show", f"{receipt['result_commit']}:{b.RESULT_REPO_PATH}")
    assert blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == receipt["result_sha256"]
    old = json.loads(blob.stdout)
    assert old["schema_version"] == receipt["schema_version"] == f"cycle6_c6_03.v{index + 1}"
    assert canonical["rankings"] == old["rankings"] and canonical["schedules"] == old["schedules"]
    assert canonical["schedules_sha256"] == old["schedules_sha256"] == receipt["test_opening"]["schedules_sha256"]
    assert canonical["schedules_sha256"] == SUPERSEDED_SCHEDULES_SHA256
    assert b.schedules_sha256(canonical["rankings"], canonical["schedules"]) == SUPERSEDED_SCHEDULES_SHA256
    worst = 0.0
    for new, was in zip(canonical["units"], old["units"], strict=True):
        assert (new["preset"], new["seed"], new["training"]) == (was["preset"], was["seed"], was["training"])
        for key in ("all_w4a4_nll", "bf16_nll", "restore_bf16_nll", "isolate_w4a4_nll"):
            a, c = new["sensitivity"][key], was["sensitivity"][key]
            worst = max(worst, *(abs(x - y) for x, y in zip(a if isinstance(a, list) else [a], c if isinstance(c, list) else [c],
                                                           strict=True)))
        for split in ("val", "test"):
            worst = max(worst, abs(new["bf16"][split]["nll"] - was["bf16"][split]["nll"]))
            for r, w in zip(new["grid"], was["grid"], strict=True):
                assert (r["method"], r["schedule"]) == (w["method"], w["schedule"])
                worst = max(worst, abs(r[f"{split}_nll"] - w[f"{split}_nll"]))
        worst = max(worst, abs(new["bf16_compiled"]["test"]["nll"] - was["bf16_compiled"]["test"]["nll"]))
        for family, c in new["candidates"].items():
            assert c["effective_weights_sha256"] == was["candidates"][family]["effective_weights_sha256"]
    assert worst <= 1e-9, worst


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
    idle.update(b._idle_verdict(idle["samples"], p["protocol"]["idle_gpu"], idle["memory_total_mib"]))


@needs_fp4
@pytest.mark.parametrize("name", sorted(AUDIT_PROBES))
def test_validator_rejects_the_audit_mutations_on_the_canonical_result(canonical, name):
    """Every mutation of the Astra audit (and its neighbours) against ``validate_results(..., canonical=True)``."""
    bad, match = _audit_probe(canonical, name)
    with pytest.raises(ValueError, match=match):
        b.validate_results(bad, canonical=True)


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


# ------------------------------------------------------------------ Astra re-check of v2: validator mutations
def _shift(text: str, **delta) -> str:
    """A result timestamp moved by ``timedelta(**delta)``."""
    from datetime import datetime, timedelta
    return (datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z") + timedelta(**delta)).strftime("%Y-%m-%dT%H:%M:%S%z")


def _prior(p: dict, **changes) -> dict:
    """Append an earlier test.bin opening to the record: a well-formed log line at the start of this run (after
    every recorded earlier opening, before this run's opening), with ``changes``. ``drop=key`` removes a key."""
    entry = {"git_sha": p["meta"]["git_sha"], "run_config_hash": "0" * 16, "timestamp": p["meta"]["timestamp_start"],
             "schedules_sha256": "1" * 64, **changes}
    entry.pop(entry.pop("drop", None), None)
    p["data"]["test_access"]["prior_openings"].append(entry)
    return entry


def _two_priors(p: dict, first: dict, second: dict) -> None:
    _prior(p, **first)
    _prior(p, **second)


def _nonzero_fidelity(p: dict, **changes) -> dict:
    """The fidelity record of one shared path as a consistent non-zero measurement (one unequal logit, relative
    L2 0.5, maximum 1.5 when the stored record is bit-identical), with ``changes``: only they can be wrong."""
    f = _model(p)["exact_reference_fidelity"]["shared_cross_full_butterfly_b16_gptq"]
    if f["unequal_logits"] == 0:
        f.update(unequal_logits=1, exact_reference_rel_l2=0.5, exact_reference_max_abs_diff=1.5)
    f.update(changes)
    return f


def _capability_with_a_boolean(p: dict) -> None:
    p["meta"]["environment"]["capability"][1] = False
    _rehash(p)


def _float_protocol_seed(p: dict) -> None:
    p["protocol"]["seeds"][0] = 1.0
    _rehash(p)


FP32_MAX = float(np.finfo(np.float32).max)
FIDELITY = "exact-reference fidelity record"
NOT_A_LINE = "is not a line of the test-access log"
NOT_EARLIER = "is not an earlier line of the test-access log"
# The three mutations that the v2 validator accepted, and their neighbours:
# name -> (mutation, the check that rejects it, "both" or "canonical", recompute the derived records).
V3_PROBES = {
    # MEDIUM 2a: a maximum absolute logit difference is an FP32 value
    "fidelity maximum 1e100": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=1e100), FIDELITY, "both", True),
    "fidelity maximum 1e39": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=1e39), FIDELITY, "both", True),
    "fidelity maximum twice the fp32 range": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=2 * FP32_MAX),
                                              FIDELITY, "both", True),
    "fidelity maximum 0.1 is no fp32 value": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=0.1),
                                              FIDELITY, "both", True),
    "fidelity maximum boolean": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=True), FIDELITY, "both", True),
    "fidelity maximum integer": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=1), FIDELITY, "both", True),
    "fidelity maximum negative": (lambda p: _nonzero_fidelity(p, exact_reference_max_abs_diff=-1.5), FIDELITY, "both", True),
    "fidelity relative l2 boolean": (lambda p: _nonzero_fidelity(p, exact_reference_rel_l2=True), FIDELITY, "both", True),
    "fidelity relative l2 integer": (lambda p: _nonzero_fidelity(p, exact_reference_rel_l2=1), FIDELITY, "both", True),
    "compiled maximum 1e100": (lambda p: _model(p)["bf16_compiled_parity"].__setitem__(
        "logits_max_abs_diff_vs_bf16_graph", 1e100), "compiled BF16 logits record", "both", True),
    "compiled maximum boolean": (lambda p: _model(p)["bf16_compiled_parity"].__setitem__(
        "logits_max_abs_diff_vs_bf16_graph", True), "compiled BF16 logits record", "both", True),
    "logits relative error true": (lambda p: _model(p)["logits_rel_diff_vs_bf16"].__setitem__("had_b16_gptq@uniform", True),
                                   "logits errors", "both", True),
    "logits relative error false": (lambda p: _model(p)["logits_rel_diff_vs_bf16"].__setitem__(
        "had_b16_gptq_static@uniform", False), "logits errors", "both", True),
    "logits relative error integer": (lambda p: _model(p)["logits_rel_diff_vs_bf16"].__setitem__("had_b16_gptq@uniform", 1),
                                      "logits errors", "both", True),
    # MEDIUM 2b: every earlier test.bin opening has the schema of a log line
    "prior opening of the re-check (null, false, 3)": (lambda p: _prior(p, git_sha=None, run_config_hash=False,
                                                                        schedules_sha256=3), NOT_A_LINE, "both", True),
    "prior opening null git sha": (lambda p: _prior(p, git_sha=None), NOT_A_LINE, "both", True),
    "prior opening boolean git sha": (lambda p: _prior(p, git_sha=True), NOT_A_LINE, "both", True),
    "prior opening integer git sha": (lambda p: _prior(p, git_sha=0), NOT_A_LINE, "both", True),
    "prior opening empty git sha": (lambda p: _prior(p, git_sha=""), NOT_A_LINE, "both", True),
    "prior opening abbreviated git sha": (lambda p: _prior(p, git_sha=p["meta"]["git_sha"][:7]), NOT_A_LINE,
                                          "canonical", True),
    "prior opening uppercase git sha": (lambda p: _prior(p, git_sha=p["meta"]["git_sha"].upper()), NOT_A_LINE,
                                        "canonical", True),
    "prior opening of an unknown commit": (lambda p: _prior(p, git_sha="0" * 40), "is not a commit object",
                                           "canonical", True),
    "prior opening boolean run config hash": (lambda p: _prior(p, run_config_hash=False), NOT_A_LINE, "both", True),
    "prior opening short run config hash": (lambda p: _prior(p, run_config_hash="0" * 15), NOT_A_LINE, "both", True),
    "prior opening long run config hash": (lambda p: _prior(p, run_config_hash="0" * 64), NOT_A_LINE, "both", True),
    "prior opening integer schedule digest": (lambda p: _prior(p, schedules_sha256=3), NOT_A_LINE, "both", True),
    "prior opening uppercase schedule digest": (lambda p: _prior(p, schedules_sha256="A" * 64), NOT_A_LINE, "both", True),
    "prior opening non-hex schedule digest": (lambda p: _prior(p, schedules_sha256="g" * 64), NOT_A_LINE, "both", True),
    "prior opening extra key": (lambda p: _prior(p, note="x"), NOT_A_LINE, "both", True),
    "prior opening missing key": (lambda p: _prior(p, drop="run_config_hash"), NOT_A_LINE, "both", True),
    "prior opening as a list": (lambda p: p["data"]["test_access"]["prior_openings"].append(
        list(p["data"]["test_access"]["this_opening"].values())), NOT_A_LINE, "both", True),
    "prior opening integer timestamp": (lambda p: _prior(p, timestamp=0), NOT_A_LINE, "both", True),
    "prior opening null timestamp": (lambda p: _prior(p, timestamp=None), NOT_A_LINE, "both", True),
    "prior opening invalid timestamp": (lambda p: _prior(p, timestamp="yesterday"), "invalid ISO timestamp", "both", True),
    "prior opening after this opening": (lambda p: _prior(p, timestamp=_shift(p["meta"]["timestamp_end"], hours=1)),
                                         NOT_EARLIER, "both", True),
    "prior openings duplicated": (lambda p: _two_priors(p, {}, {}), NOT_EARLIER, "both", True),
    "prior openings out of order": (lambda p: _two_priors(p, {}, {"timestamp": _shift(p["meta"]["timestamp_start"],
                                                                                    seconds=-1)}), NOT_EARLIER, "both", True),
    "prior opening equal to this opening": (lambda p: p["data"]["test_access"]["prior_openings"].append(
        dict(p["data"]["test_access"]["this_opening"])), NOT_EARLIER, "both", True),
    "this opening integer timestamp": (lambda p: p["data"]["test_access"]["this_opening"].__setitem__("timestamp", 0),
                                       "this_opening must name this run", "both", True),
    # LOW 2: ``[False, n] == [0, n]`` in Python
    "span starts at false": (lambda p: _unit(p)["bf16"]["test"]["span"].__setitem__(0, False), "score record", "both", True),
    "val span starts at false": (lambda p: _unit(p, 1)["bf16"]["val"]["span"].__setitem__(0, False), "score record",
                                 "both", True),
    "compiled span starts at false": (lambda p: _unit(p)["bf16_compiled"]["test"]["span"].__setitem__(0, False),
                                      "score record", "both", True),
    "span ends at a float": (lambda p: _unit(p)["bf16"]["test"]["span"].__setitem__(
        1, float(_unit(p)["bf16"]["test"]["span"][1])), "score record", "both", True),
    "span with three entries": (lambda p: _unit(p)["bf16"]["test"]["span"].append(0), "score record", "both", True),
    "span as a mapping": (lambda p: _unit(p)["bf16"]["test"].__setitem__("span", {"0": 0}), "score record", "both", True),
    "score record extra key": (lambda p: _unit(p)["bf16"]["val"].__setitem__("note", 1), "score record", "both", True),
    # LOW 2, the same class elsewhere: a Boolean or another number type where the record holds an exact value
    "numerics integer for false": (lambda p: p["meta"]["numerics"].__setitem__("allow_tf32", 0), "numerics differ",
                                   "both", True),
    "idle limit integer for float": (lambda p: p["meta"]["idle_gpu_check"].__setitem__("max_utilization_pct", 10),
                                     "idle_gpu_check is inconsistent", "both", True),
    "part seconds integer": (lambda p: p["meta"]["part_seconds"].__setitem__(
        "shared_cross_parity", int(p["meta"]["part_seconds"]["shared_cross_parity"]) + 1), "meta timestamps", "both", True),
    "capability with a boolean": (_capability_with_a_boolean, "sm_120", "canonical", True),
    "protocol seed as float": (_float_protocol_seed, "protocol differs", "both", True),
    "unit config layers as float": (lambda p: _unit(p)["config"].__setitem__("layers", float(_unit(p)["config"]["layers"])),
                                    "config", "both", False),
    "reference windows as float": (lambda p: _unit(p)["reference"]["val"].__setitem__(
        "windows", float(_unit(p)["reference"]["val"]["windows"])), "reference", "both", True),
    "reference split tokens as float": (lambda p: _unit(p)["reference"]["test"].__setitem__(
        "split_tokens", float(_unit(p)["reference"]["test"]["split_tokens"])), "reference", "both", True),
    "butterfly steps as float": (lambda p: _fit(p).__setitem__("steps", float(_fit(p)["steps"])), "butterfly fit record",
                                 "both", True),
    "calibration seed as float": (lambda p: next(iter(p["calibration"].values())).__setitem__(
        "seed", float(next(iter(p["calibration"].values()))["seed"])), "calibration", "both", True),
    "boolean test read count": (lambda p: p["scoring_ledger"]["split_reads_at_freeze"].__setitem__("test", False),
                                "unread at the freeze", "both", True),
    "timed weights boolean seed": (lambda p: _model(p)["weights"].__setitem__("seed", True),
                                   "timed weights are not the scored checkpoint", "both", True),
    "checks integer for true": (lambda p: _model(p)["checks"].__setitem__("bf16_graph_logits_equal_eager_bitwise", 1),
                                "bitwise logits check", "both", True),
    "timing record extra key": (lambda p: _model(p)["timing"]["bf16_graph"]["wall"].__setitem__("note", 1.0),
                                "timing record keys or types", "both", True),
    "timing rounds boolean": (lambda p: _model(p)["timing"]["bf16_graph"]["gpu"].__setitem__("rounds", True),
                              "GPU round count", "both", True),
    "williams order entry not a string": (lambda p: _model(p)["williams_orders"][0].__setitem__(0, 0),
                                          "Williams orders are invalid", "both", True),
    "parity failures false for empty": (lambda p: p["shared_cross_parity"].__setitem__("bitwise_failures", False),
                                        "parity failed", "both", True),
    "pareto flag integer for true": (lambda p: next(iter(p["pareto"].values()))["points"][0].__setitem__(
        "on_frontier", int(next(iter(p["pareto"].values()))["points"][0]["on_frontier"])), "pareto", "both", False),
    "pareto layer count boolean": (lambda p: next(x for x in next(iter(p["pareto"].values()))["points"]
                                                  if x["bf16_layers"] == 0).__setitem__("bf16_layers", False),
                                   "pareto", "both", False),
    "analysis zero count as false": (lambda p: p["analysis"]["hardware"].__setitem__("emulated_modules", False),
                                     "analysis", "both", False),
}


def _v3_probe(payload, name):
    fn, match, _, recompute = V3_PROBES[name]

    def mutate(p):
        fn(p)
        if recompute:
            _resummarize(p)

    return _tamper(payload, mutate), match


@needs_fp4
@pytest.mark.parametrize("name", sorted(n for n, x in V3_PROBES.items() if x[2] == "both"))
def test_v3_validator_rejects_the_recheck_mutations_on_a_shakedown(shakedown, name):
    bad, match = _v3_probe(shakedown, name)
    with pytest.raises(ValueError, match=match):
        b.validate_results(bad)


@needs_fp4
@pytest.mark.parametrize("name", sorted(V3_PROBES))
def test_v3_validator_rejects_the_recheck_mutations_on_the_canonical_result(canonical, name):
    bad, match = _v3_probe(canonical, name)
    with pytest.raises(ValueError, match=match):
        b.validate_results(bad, canonical=True)


def _v3_controls(payload, **kwargs):
    """The well-formed neighbours of the rejected mutations pass (so each probe fails for its own reason)."""
    def consistent(fn):
        def mutate(p):
            fn(p)
            _resummarize(p)
        return _tamper(payload, mutate)

    for value in (1.5, FP32_MAX, float(np.float32(0.1)), 1.3951416015625):  # FP32 values
        good = consistent(lambda p, value=value: _nonzero_fidelity(p, exact_reference_max_abs_diff=value))
        assert b.validate_results(good, **kwargs) is good
    # A well-formed earlier opening passes the offline check (only the retained log can refute it) and is counted.
    one = consistent(lambda p: _prior(p))
    assert b.validate_results(one, **kwargs) is one
    n = len(payload["data"]["test_access"]["prior_openings"])
    assert any(f"the access log holds {n + 1} earlier opening(s)" in c for c in one["caveats"])
    two = consistent(lambda p: _two_priors(p, {}, {"run_config_hash": "f" * 16}))  # the same second, distinct lines
    assert b.validate_results(two, **kwargs) is two


@needs_fp4
def test_v3_validator_accepts_the_well_formed_neighbours_on_a_shakedown(shakedown):
    _v3_controls(shakedown)
    assert shakedown["data"]["test_access"]["prior_openings"] == []


@needs_fp4
def test_v3_fp32_and_opening_helpers():
    for value in (0.0, 1.5, 1.3951416015625, 1.4140625, FP32_MAX, float(np.float32(0.1)), float(np.float32(1e-45))):
        assert b._fp32_nonneg(value), value
    for value in (1e100, 1e39, 2 * FP32_MAX, 0.1, 1e-50, -0.5, True, False, 1, 0, None, "1.5", float("inf"),
                  float("nan"), float("-inf")):
        assert not b._fp32_nonneg(value), value
    assert b._nonneg_float(0.1) and b._nonneg_float(0.0) and not b._nonneg_float(True) and not b._nonneg_float(1)
    assert not b._nonneg_float(float("nan")) and not b._nonneg_float(float("inf")) and not b._nonneg_float(-1.0)
    line = {"git_sha": "a" * 40, "run_config_hash": "0" * 16, "timestamp": "2026-11-28T12:54:13-0700",
            "schedules_sha256": "1" * 64}
    assert b._valid_opening(line, True) and b._valid_opening(line, False) and tuple(line) == b.OPENING_KEYS
    assert b._valid_opening({**line, "git_sha": "local"}, False) and not b._valid_opening({**line, "git_sha": "local"}, True)
    for bad in ({**line, "git_sha": None}, {**line, "git_sha": True}, {**line, "git_sha": 0}, {**line, "git_sha": " "},
                {**line, "run_config_hash": False}, {**line, "run_config_hash": "0" * 17},
                {**line, "schedules_sha256": 3}, {**line, "schedules_sha256": "1" * 63}, {**line, "timestamp": None},
                {**line, "extra": ""}, {k: v for k, v in line.items() if k != "timestamp"}, list(line.values()), None):
        assert not b._valid_opening(bad, False) and not b._valid_opening(bad, True), bad
    with pytest.raises(ValueError, match="score record"):  # the span check alone
        b._validate_score({"nll": 1.0, "ppl": math.e, "tokens": 64, "windows": 1, "span": [False, 65],
                           "split_tokens": 100}, 100, 64, None, "x")
    b._validate_score({"nll": 1.0, "ppl": math.e, "tokens": 64, "windows": 1, "span": [0, 65], "split_tokens": 100},
                      100, 64, None, "x")
    assert [False, 65] == [0, 65] and not b._strict_equal([False, 65], [0, 65])  # why the types are checked


@needs_fp4
def test_v3_canonical_rejects_the_three_accepted_mutations_of_the_v2_recheck(canonical):
    """The exact mutations that ``validate_results(..., canonical=True)`` of v2 accepted."""
    butterfly = canonical["part_c"]["models"]["w2048_6l"]["exact_reference_fidelity"]["shared_cross_full_butterfly_b16_gptq"]
    assert butterfly["unequal_logits"] > 0 and b._fp32_nonneg(butterfly["exact_reference_max_abs_diff"])
    for row in canonical["part_c"]["models"].values():  # every stored maximum is an FP32 value
        assert b._fp32_nonneg(row["bf16_compiled_parity"]["logits_max_abs_diff_vs_bf16_graph"])
        assert all(b._fp32_nonneg(f["exact_reference_max_abs_diff"]) for f in row["exact_reference_fidelity"].values())

    def wide_butterfly_maximum(p):  # MEDIUM: only this number replaced
        p["part_c"]["models"]["w2048_6l"]["exact_reference_fidelity"]["shared_cross_full_butterfly_b16_gptq"][
            "exact_reference_max_abs_diff"] = 1e100

    with pytest.raises(ValueError, match=FIDELITY):
        b.validate_results(_tamper(canonical, wide_butterfly_maximum), canonical=True)

    def fictitious_opening(p):  # MEDIUM: the v1 timestamp, null, false and 3; the caveats count it
        p["data"]["test_access"]["prior_openings"].append(
            {"git_sha": None, "run_config_hash": False, "timestamp": b.SUPERSEDED_RECEIPTS[0]["test_opening"]["timestamp"],
             "schedules_sha256": 3})
        p["caveats"] = b.caveats(p)

    with pytest.raises(ValueError, match=NOT_A_LINE):
        b.validate_results(_tamper(canonical, fictitious_opening), canonical=True)

    def boolean_span(p):  # LOW: JSON false for the integer 0 of the first BF16 test score
        assert p["units"][0]["bf16"]["test"]["span"][0] == 0
        p["units"][0]["bf16"]["test"]["span"][0] = False

    with pytest.raises(ValueError, match="score record"):
        b.validate_results(_tamper(canonical, boolean_span), canonical=True)
    _v3_controls(canonical, canonical=True)
    if (ROOT / b.TEST_ACCESS_LOG_REPO_PATH).is_file():  # the retained log refutes a well-formed fabrication
        with pytest.raises(ValueError, match="test-access log"):
            b.verify_external_evidence(_tamper(canonical, lambda p: _prior(p)))
