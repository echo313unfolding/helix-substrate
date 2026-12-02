"""CPU tests for tools/bench_helix_dispatch_nsweep.py (WO-HXQ-PHASE-04).

Validates harness logic only — no GPU timing is produced or asserted here:
- representation facts are read from real HelixLinear modules (scalar + VQ2D)
- fp32 reference (decode_weight + channel scales + bias) matches the CPU forward
- expected inner-kernel mapping follows the kernel modules' own constants
- profiler kernel-name verification accepts/rejects correctly
- hybrid rule (fused iff N==1) and PolicyApplier restore library state
- correction policy is frozen and restored
- odd N / over-capture N handled as BLOCKED, never silently reduced
- no CUDA → BLOCKED receipt, exit code 2
"""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helix_substrate.helix_linear import HelixLinear
from tools import bench_helix_dispatch_nsweep as B


def _make_module(vector_dim=1, k=256, out_f=24, in_f=32, sidecar=True, svd=True,
                 bias=True, scales=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    if vector_dim == 1:
        codebook = torch.randn(k, generator=g)
        idx_dtype = torch.uint8 if k <= 256 else torch.int16
        indices = torch.randint(0, k, (out_f, in_f), generator=g).to(idx_dtype)
    else:
        codebook = torch.randn(k, vector_dim, generator=g)
        indices = torch.randint(0, k, (out_f, in_f // vector_dim), generator=g).to(torch.int16)
    kw = {}
    if sidecar:
        pos = torch.tensor([0, 5, in_f + 3, out_f * in_f - 1], dtype=torch.int64)
        kw["sidecar_positions"] = pos
        kw["sidecar_values"] = torch.randn(pos.numel(), generator=g)
    if svd:
        r = 2
        kw["svd_U"] = torch.randn(out_f, r, generator=g) * 0.01
        kw["svd_s"] = torch.rand(r, generator=g)
        kw["svd_Vt"] = torch.randn(r, in_f, generator=g) * 0.01
    if bias:
        kw["bias"] = torch.randn(out_f, generator=g)
    if scales:
        kw["channel_scales"] = torch.rand(in_f, generator=g) + 0.5
    return HelixLinear(in_f, out_f, codebook, indices, vector_dim=vector_dim,
                       tensor_name="t", **kw)


@pytest.mark.parametrize("vd,k", [(1, 256), (2, 4096)])
def test_describe_representation_reads_module(vd, k):
    m = _make_module(vector_dim=vd, k=k)
    r = B.describe_representation(m)
    assert r["vector_dim"] == vd
    assert r["codebook_k"] == k
    assert r["index_dtype"] == ("uint8" if (vd == 1 and k <= 256) else "int16")
    assert r["index_shape"] == [24, 32 // vd]
    assert r["has_svd"] and r["svd_rank"] == 2
    assert r["has_channel_scales"] and r["has_bias"]
    assert r["sidecar_nnz"] == 4
    assert r["fused_available"] is False  # CPU


@pytest.mark.parametrize("vd,k", [(1, 256), (2, 4096)])
@pytest.mark.parametrize("n", [1, 3, 7])
def test_reference_matches_cpu_forward(vd, k, n):
    m = _make_module(vector_dim=vd, k=k).eval()
    x = torch.randn(n, m.in_features)
    with torch.no_grad():
        y = m(x)
    assert m._last_dispatch_path in ("naive", "wave")
    ref = B.reference_output(m, x)
    e = B.error_metrics(y, ref)
    assert e["finite"]
    assert e["rel_fro"] < 1e-5, e
    assert e["cosine"] > 0.999999


def test_reference_with_original_weight_ignores_channel_scales():
    m = _make_module()
    W = torch.randn(m.out_features, m.in_features)
    x = torch.randn(3, m.in_features)
    ref = B.reference_output(m, x, W)
    assert torch.allclose(ref, x @ W.t() + m.bias, atol=1e-5)


def test_expected_fused_dispatch_uses_code_constants():
    from helix_substrate import triton_vq_matmul as tvq
    from helix_substrate import triton_vq2d_matmul as tvq2
    r1 = {"vector_dim": 1}
    assert B.expected_fused_dispatch(r1, 1) == {
        "dispatch_selected": "v5_decode_dotprod", "kernel_substr": "_vq_decode_dotprod_kernel"}
    for n in (2, 8, 2048):
        assert B.expected_fused_dispatch(r1, n)["dispatch_selected"] == tvq.KERNEL_VERSION
    for n in (1, 16):  # VQ2D has no decode specialization today
        assert B.expected_fused_dispatch({"vector_dim": 2}, n)["dispatch_selected"] == tvq2.KERNEL_VERSION
    assert B.expected_fused_dispatch({"vector_dim": 4}, 1) is None


def test_kernel_name_check():
    exp = {"dispatch_selected": "v5_decode_dotprod", "kernel_substr": "_vq_decode_dotprod_kernel"}
    ok = B.check_kernel_names("fused", ["_vq_decode_dotprod_kernel", "elementwise"], exp)
    assert ok["verified"]
    wrong = B.check_kernel_names("fused", ["_vq_gather_matmul_tiled_kernel"], exp)
    assert not wrong["verified"]
    assert not B.check_kernel_names("fused", ["x"], None)["verified"]
    buf_ok = B.check_kernel_names("buffered", ["_gather_12bit_vq2d_kernel", "turing_fp16_gemm"], None)
    assert buf_ok["verified"]
    leak = B.check_kernel_names("buffered", ["_vq_decode_dotprod_kernel", "gemm"], None)
    assert not leak["verified"] and leak["fused_kernels_leaked"]
    assert not B.check_kernel_names("buffered", [], None)["verified"]


def test_hybrid_rule():
    assert B.hybrid_mode_for(1) == "fused"
    for n in (2, 3, 8, 128):
        assert B.hybrid_mode_for(n) == "buffered"


def test_summarize_times():
    s = B.summarize_times([4.0, 1.0, 3.0, 2.0, 5.0])
    assert s["n"] == 5 and s["median"] == 3.0 and s["min"] == 1.0 and s["max"] == 5.0
    assert s["iqr"] == pytest.approx(2.0)
    assert B.summarize_times([]) == {"n": 0}


def test_error_metrics_identity_and_difference():
    a = torch.randn(4, 5)
    e = B.error_metrics(a, a)
    assert e["max_abs"] == 0 and e["rel_fro"] == 0 and e["cosine"] == pytest.approx(1.0)
    e2 = B.error_metrics(a + 1, a)
    assert e2["max_abs"] == pytest.approx(1.0)


def test_freeze_and_restore_policy():
    m = _make_module()
    m._kurtosis_gate = object()
    m._cell_skip_svd = True
    m.set_sidecar_policy("always_off")
    m._sidecar_phase = "scatter"
    m._forward_mode = "fused"
    prior = B.freeze_policy(m)
    assert m._kurtosis_gate is None and m._cell_skip_svd is False
    assert m._sidecar_mode == "default" and m._sidecar_phase is None
    assert m._cuda_graph_mode is False
    B.restore_policy(m, prior)
    assert m._kurtosis_gate is prior["kurtosis_gate"] and m._cell_skip_svd is True
    assert m._sidecar_mode == "always_off" and m._sidecar_phase == "scatter"
    assert m._forward_mode == "fused"


def test_verify_module_dispatch():
    rep = {"vector_dim": 1}
    m = _make_module()
    m._last_dispatch_path = "fused"
    m._last_dispatch = {"dispatch_selected": "v5_decode_dotprod"}
    assert B.verify_module_dispatch(m, "fused", 1, rep)["inner_log_ok"]
    assert not B.verify_module_dispatch(m, "fused", 4, rep)["inner_log_ok"]
    m._last_dispatch_path = "buffered"  # silent fallback must be caught
    assert not B.verify_module_dispatch(m, "fused", 1, rep)["outer_ok"]


def test_policy_applier_hybrid_sets_and_restores():
    mods = {"a": _make_module(seed=1), "b": _make_module(seed=2)}
    for m in mods.values():
        m._forward_mode = "buffered"
    with B.PolicyApplier(mods, "hybrid"):
        m = mods["a"]
        with torch.no_grad():
            m(torch.randn(1, m.in_features))
        assert m._forward_mode == "fused"
        with torch.no_grad():
            m(torch.randn(5, m.in_features))
        assert m._forward_mode == "buffered"
        with torch.no_grad():  # batch dims flattened like real [B, T, H] inputs
            m(torch.randn(1, 1, m.in_features))
        assert m._forward_mode == "fused"
    assert all(len(m._forward_pre_hooks) == 0 for m in mods.values())
    assert all(m._forward_mode == "buffered" for m in mods.values())


def test_policy_applier_static():
    mods = {"a": _make_module()}
    with B.PolicyApplier(mods, "static_fused"):
        assert mods["a"]._forward_mode == "fused"
    assert mods["a"]._forward_mode == "buffered"


def test_run_micro_blocks_overlong_n_without_reducing():
    m = _make_module()
    acts = {"t": torch.randn(4, m.in_features).half()}
    res = B.run_micro({"t": m}, acts, {}, [8, 2048], warmup=0, reps=1, profile=False)
    pts = res[0]["sweep"]
    assert [p["status"] for p in pts] == ["BLOCKED", "BLOCKED"]
    assert [p["n"] for p in pts] == [8, 2048]
    assert m._forward_mode == "buffered"  # restored


def test_default_sweep_includes_1_to_8():
    assert set(range(1, 9)) <= set(B.DEFAULT_N_VALUES)
    assert B.module_path(17, "down") == "model.layers.17.mlp.down_proj"


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-CUDA path")
def test_main_without_cuda_writes_blocked_receipt(tmp_path):
    rc = B.main(["--out", str(tmp_path)])
    assert rc == 2
    files = list(tmp_path.glob("nsweep_blocked_*.json"))
    assert len(files) == 1
    body = json.loads(files[0].read_text())
    assert body["status"] == "BLOCKED" and body["wo"] == "WO-HXQ-PHASE-04"
    assert "micro" not in body and "e2e" not in body
