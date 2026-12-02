#!/usr/bin/env python3
"""HelixLinear execution-path N-sweep: buffered vs fused, per real tensor.

WO-HXQ-PHASE-04 (Phase A). Measurement harness only — library execution
defaults are NOT changed. Every policy is applied by this harness, per run,
through existing HelixLinear attributes (`_forward_mode`) or a forward
pre-hook (hybrid policy), and is restored afterwards.

Two measurement levels, reported separately:

  micro  — module-level: one HelixLinear forward (kernel + sidecar + SVD +
           bias + dtype cast), identical weights and identical captured real
           activations for every arm. Inner kernel dispatch is verified with
           the dispatch log AND (default) the CUDA profiler kernel names.
  e2e    — model-level: prefill + greedy decode with three policies applied
           to all HelixLinear modules:
             static_buffered | static_fused | hybrid (fused at N==1, buffered N>1)
           `hybrid` reproduces the method recorded in the (unrecovered)
           April 2026 receipt hxq_hybrid_fused_bench.json, now with matched
           static baselines in the same process and interleaved run order.

Representation-aware: codec facts (vector_dim, codebook size, index dtype,
12-bit packing, sidecar nnz, SVD rank, channel scales) are read from each
loaded module, never assumed from model name. Expected inner kernels are
derived from those facts and the kernel modules' own version constants.

Honesty rules enforced here:
  - No CUDA → BLOCKED receipt, exit 2. No CPU numbers are emitted as GPU results.
  - fp16 activations are required (SM75 has no native BF16; buffered path
    would silently compute in bf16 for fp32 inputs — helix_linear.py:575).
  - OOM is recorded as status "OOM" for that config; workloads are never
    silently reduced.
  - Unsupported configurations (fused unavailable, vector_dim>2, missing
    calibration tokens, missing dense reference) are recorded as BLOCKED.
  - Synthetic activations are allowed only with --allow-synthetic-activations
    and mark the whole receipt `activations: synthetic` (not model evidence).

Usage (on the GPU host):
    python tools/bench_helix_dispatch_nsweep.py \\
        --model EchoLabs33/qwen2.5-coder-3b-hxq \\
        --calib-text path/to/calib.txt \\
        --dense-ref path/to/Qwen2.5-Coder-3B-Instruct \\
        --mode both

Receipts: receipts/hxq_dispatch_nsweep/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WO_ID = "WO-HXQ-PHASE-04"
SCHEMA_VERSION = 1

DEFAULT_N_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 512, 2048]
DEFAULT_LAYERS = [0, 17, 35]
PROJ_PATHS = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}
ARMS = ("buffered", "fused")
E2E_POLICIES = ("static_buffered", "static_fused", "hybrid")


# ===========================================================================
# Pure helpers (CPU-testable)
# ===========================================================================

def module_path(layer: int, proj: str) -> str:
    return f"model.layers.{layer}.{PROJ_PATHS[proj]}"


def describe_representation(m) -> dict:
    """Codec facts read from a loaded HelixLinear (no assumptions)."""
    cb = m.codebook
    idx = m.indices
    sidecar_nnz = int(m._sidecar_rows.numel()) if getattr(m, "_sidecar_rows", None) is not None else 0
    has_svd = bool(getattr(m, "has_svd", False))
    return {
        "in_features": int(m.in_features),
        "out_features": int(m.out_features),
        "vector_dim": int(getattr(m, "vector_dim", 1)),
        "codebook_k": int(cb.shape[0]),
        "codebook_shape": list(cb.shape),
        "index_dtype": str(idx.dtype).replace("torch.", ""),
        "index_shape": list(idx.shape),
        "index_packing": getattr(m, "index_packing", None),
        "sidecar_nnz": sidecar_nnz,
        "has_svd": has_svd,
        "svd_rank": int(m.svd_s.numel()) if has_svd else 0,
        "has_channel_scales": bool(getattr(m, "has_channel_scales", False)),
        "has_bias": m.bias is not None,
        "fused_available": bool(getattr(m, "_fused_available", False)),
        "compressed_bytes": int(
            sum(t.numel() * t.element_size() for t in m.buffers() if t is not None)
        ),
    }


def expected_fused_dispatch(rep: dict, n_rows: int) -> Optional[dict]:
    """Expected inner kernel for the fused arm, from code-owned constants.

    Mirrors fused_vq_matmul (triton_vq_matmul.py:608) and fused_vq2d_matmul.
    Returns None when the representation has no fused path (→ BLOCKED).
    """
    d = rep["vector_dim"]
    if d == 1:
        from helix_substrate import triton_vq_matmul as tvq
        if n_rows == 1:
            return {"dispatch_selected": "v5_decode_dotprod",
                    "kernel_substr": "_vq_decode_dotprod_kernel"}
        return {"dispatch_selected": tvq.KERNEL_VERSION,
                "kernel_substr": "_vq_gather_matmul_tiled_kernel"}
    if d == 2:
        from helix_substrate import triton_vq2d_matmul as tvq2
        return {"dispatch_selected": tvq2.KERNEL_VERSION,
                "kernel_substr": "_vq2d_gather_matmul_tiled_kernel"}
    return None


# Triton kernels that must NOT appear when the buffered arm runs.
FUSED_KERNEL_SUBSTRS = (
    "_vq_decode_dotprod_kernel",
    "_vq_gather_matmul_tiled_kernel",
    "_vq_gather_matmul_kernel",
    "_vq_gather_matmul_blocked_kernel",
    "_vq_autotuned_kernel",
    "_vq2d_gather_matmul_tiled_kernel",
)


def check_kernel_names(arm: str, names: Sequence[str], expected: Optional[dict]) -> dict:
    """Verify profiler kernel names against the arm's expected inner dispatch."""
    names = list(names)
    if arm == "fused":
        sub = expected["kernel_substr"] if expected else None
        ok = sub is not None and any(sub in n for n in names)
        return {"verified": ok, "expected_substr": sub,
                "kernels": sorted(set(names))}
    leaked = sorted({n for n in names for s in FUSED_KERNEL_SUBSTRS if s in n})
    return {"verified": len(leaked) == 0 and len(names) > 0,
            "fused_kernels_leaked": leaked, "kernels": sorted(set(names))}


def hybrid_mode_for(n_rows: int) -> str:
    """April 2026 hybrid method: fused v5 at N==1, buffered for N>1."""
    return "fused" if n_rows == 1 else "buffered"


def summarize_times(xs: Sequence[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)

    def q(p: float) -> float:
        k = (len(s) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"n": len(s), "median": q(0.5), "p10": q(0.1), "p90": q(0.9),
            "iqr": q(0.75) - q(0.25), "min": s[0], "max": s[-1]}


def error_metrics(out, ref) -> dict:
    """fp64 error stats of out vs ref (any shape)."""
    a = out.detach().double().reshape(-1).cpu()
    b = ref.detach().double().reshape(-1).cpu()
    diff = a - b
    bn = float(b.norm())
    an = float(a.norm())
    return {
        "max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
        "mean_abs": float(diff.abs().mean()) if diff.numel() else 0.0,
        "rel_fro": float(diff.norm()) / bn if bn > 0 else float("nan"),
        "cosine": float((a @ b) / (an * bn)) if an > 0 and bn > 0 else float("nan"),
        "finite": bool(a.isfinite().all()),
    }


def reference_output(m, x, weight=None):
    """fp32 reference y = (x / channel_scales) @ W^T + bias.

    weight=None → reconstructed dense W from decode_weight() (VQ + sidecar +
    SVD, same correction policy as forward). Isolates kernel error.
    weight=W_orig → original dense weight; channel scales are NOT applied
    (AWQ scaling is internal to the compressed representation).
    """
    xf = x.float().reshape(-1, m.in_features)
    if weight is None:
        if getattr(m, "has_channel_scales", False):
            xf = xf / m.channel_scales.float().unsqueeze(0)
        W = m.decode_weight().float()
    else:
        W = weight.float().to(xf.device)
    y = xf @ W.t()
    if m.bias is not None:
        y = y + m.bias.float().unsqueeze(0)
    return y


def freeze_policy(m) -> dict:
    """Hold correction policy fixed across arms. Returns prior state.

    Kurtosis gate detached (it changes SVD per call), SVD skip off,
    sidecar policy 'default' (always apply — matches fused path, which
    applies sidecars unconditionally), sidecar phase auto, CUDA graphs off.
    """
    prior = {
        "kurtosis_gate": getattr(m, "_kurtosis_gate", None),
        "cell_skip_svd": getattr(m, "_cell_skip_svd", False),
        "sidecar_mode": getattr(m, "_sidecar_mode", "default"),
        "sidecar_threshold": getattr(m, "_sidecar_threshold", 0.0),
        "sidecar_phase": getattr(m, "_sidecar_phase", None),
        "cuda_graph_mode": getattr(m, "_cuda_graph_mode", False),
        "forward_mode": getattr(m, "_forward_mode", "buffered"),
    }
    m._kurtosis_gate = None
    m._cell_skip_svd = False
    if hasattr(m, "set_sidecar_policy"):
        m.set_sidecar_policy("default")
    m._sidecar_phase = None
    m._cuda_graph_mode = False
    return prior


def restore_policy(m, prior: dict) -> None:
    m._kurtosis_gate = prior["kurtosis_gate"]
    m._cell_skip_svd = prior["cell_skip_svd"]
    if hasattr(m, "set_sidecar_policy"):
        m.set_sidecar_policy(prior["sidecar_mode"], prior["sidecar_threshold"])
    m._sidecar_phase = prior["sidecar_phase"]
    m._cuda_graph_mode = prior["cuda_graph_mode"]
    m._forward_mode = prior["forward_mode"]


def verify_module_dispatch(m, arm: str, n_rows: int, rep: dict) -> dict:
    """Outer path + dispatch-log check after one forward."""
    outer = getattr(m, "_last_dispatch_path", "unknown")
    res = {"outer_path": outer, "outer_ok": outer == arm}
    if arm == "fused":
        exp = expected_fused_dispatch(rep, n_rows)
        got = (getattr(m, "_last_dispatch", None) or {}).get("dispatch_selected")
        res.update({"dispatch_selected": got,
                    "expected": exp["dispatch_selected"] if exp else None,
                    "inner_log_ok": exp is not None and got == exp["dispatch_selected"]})
    else:
        res["inner_log_ok"] = True  # buffered has no dispatch log; profiler checks it
    return res


def gpu_state() -> dict:
    """Clock/thermal snapshot via nvidia-smi (laptop T2000 throttles)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False}
    fields = ("clocks.sm,clocks.mem,temperature.gpu,power.draw,"
              "clocks_throttle_reasons.active,pstate")
    try:
        out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001 — record, never fail the run on telemetry
        return {"available": False, "error": repr(e)}
    return {"available": True, "fields": fields, "value": out}


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).resolve().parent.parent,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def env_meta() -> dict:
    import torch
    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": git_commit(),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
    }
    try:
        import triton
        meta["triton"] = triton.__version__
    except ImportError:
        meta["triton"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        meta.update({"gpu": p.name, "compute_capability": f"{p.major}.{p.minor}",
                     "gpu_total_mem_mb": p.total_memory / 2**20,
                     "cuda": torch.version.cuda})
    return meta


def write_receipt(out_dir: Path, tag: str, body: dict, t_start: float, cpu_start: float) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = out_dir / f"{tag}_{stamp}.json"
    body.update({
        "wo": WO_ID,
        "schema_version": SCHEMA_VERSION,
        "wall_time_s": round(time.time() - t_start, 3),
        "cpu_time_s": round(time.process_time() - cpu_start, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "timestamp_end": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    path.write_text(json.dumps(body, indent=2, default=str))
    return path


# ===========================================================================
# GPU: loading and activation capture
# ===========================================================================

def load_model(model: str, loader: str):
    import torch
    from transformers import AutoTokenizer
    if loader == "hf":
        from transformers import AutoModelForCausalLM
        import helix_substrate  # noqa: F401 — registers the HXQ quantizer
        mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16)
        mdl = mdl.cuda().eval()
        tok = AutoTokenizer.from_pretrained(model)
        return mdl, tok
    if loader == "cdnav3":
        from helix_substrate.basin_runtime import load_helix_model
        mdl, tok, _ = load_helix_model(model, device="cuda:0")
        mdl = mdl.half().eval()
        return mdl, tok
    raise ValueError(f"unknown loader {loader!r}")


def helix_modules(model) -> Dict[str, object]:
    from helix_substrate.helix_linear import HelixLinear
    return {n: m for n, m in model.named_modules() if isinstance(m, HelixLinear)}


def capture_activations(model, tok, text: str, names: Sequence[str], n_max: int) -> dict:
    """Run one buffered prefill of n_max real tokens; capture each target's input."""
    import torch
    ids = tok(text, return_tensors="pt").input_ids
    if ids.shape[1] < n_max:
        raise RuntimeError(
            f"BLOCKED: calibration text has {ids.shape[1]} tokens < required {n_max}. "
            f"Provide longer text; the workload is not reduced silently.")
    ids = ids[:, :n_max].cuda()
    mods = dict(model.named_modules())
    store: Dict[str, torch.Tensor] = {}
    hooks = []
    for n in names:
        def hook(mod, args, _n=n):
            store[_n] = args[0][0].detach().to("cpu", torch.float16).clone()
        hooks.append(mods[n].register_forward_pre_hook(hook))
    allm = helix_modules(model)
    prior = {n: getattr(m, "_forward_mode", "buffered") for n, m in allm.items()}
    try:
        for m in allm.values():
            m._forward_mode = "buffered"
        with torch.no_grad():
            model(ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        for n, m in allm.items():
            m._forward_mode = prior[n]
    return store


def load_dense_weights(dense_dir: Path, names: Sequence[str]) -> Dict[str, object]:
    """Original dense weights for the target modules (CPU), from local safetensors."""
    from safetensors import safe_open
    dense_dir = Path(dense_dir)
    idx_path = dense_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text())["weight_map"]
    else:
        wmap = None
    out = {}
    for n in names:
        key = f"{n}.weight"
        shard = dense_dir / (wmap[key] if wmap else "model.safetensors")
        with safe_open(str(shard), framework="pt") as f:
            out[n] = f.get_tensor(key)
    return out


# ===========================================================================
# GPU: micro (module-level) benchmark
# ===========================================================================

def _profile_kernel_names(fn: Callable[[], object]) -> Optional[List[str]]:
    import torch
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        # Device-side kernel launches only (Triton kernels appear by jit function name).
        return [e.name for e in prof.events() if e.device_type == DeviceType.CUDA]
    except Exception:  # noqa: BLE001 — absence is recorded, never treated as a pass
        return None


def _shared_buffer_bytes() -> int:
    from helix_substrate.helix_linear import HelixLinear
    b = HelixLinear._shared_buffer
    return 0 if b is None else b.numel() * b.element_size()


def bench_one(m, x, arm: str, rep: dict, warmup: int, reps: int, profile: bool) -> dict:
    import torch
    n_rows = x.shape[0]
    m._forward_mode = arm
    rec: dict = {"arm": arm, "n": n_rows, "status": "OK"}
    try:
        # ---- cold: first call of this (arm, N) in this process ----
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        with torch.no_grad():
            y = m(x)
        e1.record()
        torch.cuda.synchronize()
        rec["cold"] = {"cuda_ms": e0.elapsed_time(e1),
                       "wall_ms": (time.perf_counter() - t0) * 1e3}
        rec["transient_peak_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
        rec["dispatch"] = verify_module_dispatch(m, arm, n_rows, rep)
        if y.dtype != torch.float16:
            rec["output_dtype_warning"] = str(y.dtype)
        rec["_y"] = y

        # ---- warm ----
        with torch.no_grad():
            for _ in range(warmup):
                m(x)
            torch.cuda.synchronize()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
            for i in range(reps):
                starts[i].record()
                m(x)
                ends[i].record()
            torch.cuda.synchronize()
            cuda_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
            wall_ms = []
            for _ in range(reps):
                torch.cuda.synchronize()
                t = time.perf_counter()
                m(x)
                torch.cuda.synchronize()
                wall_ms.append((time.perf_counter() - t) * 1e3)
        rec["warm_cuda_ms"] = summarize_times(cuda_ms)
        rec["warm_wall_ms"] = summarize_times(wall_ms)
        rec["dispatch_after_warm"] = verify_module_dispatch(m, arm, n_rows, rep)

        # ---- inner-kernel verification (outside timing) ----
        if profile:
            with torch.no_grad():
                names = _profile_kernel_names(lambda: m(x))
            if names is None:
                rec["kernel_check"] = {"verified": False, "reason": "profiler_unavailable"}
            else:
                rec["kernel_check"] = check_kernel_names(
                    arm, names, expected_fused_dispatch(rep, n_rows))
        else:
            rec["kernel_check"] = {"verified": False, "reason": "profiling_disabled"}
    except torch.cuda.OutOfMemoryError as e:
        rec = {"arm": arm, "n": n_rows, "status": "OOM", "error": str(e)[:500]}
        torch.cuda.empty_cache()
    rec["shared_buffer_mb"] = _shared_buffer_bytes() / 2**20
    rec["reserved_mb"] = torch.cuda.memory_reserved() / 2**20
    return rec


def run_micro(mods: Dict[str, object], acts: Dict[str, object], dense: Dict[str, object],
              n_values: Sequence[int], warmup: int, reps: int, profile: bool) -> List[dict]:
    import torch
    results = []
    for name, m in mods.items():
        rep = describe_representation(m)
        entry = {"module": name, "representation": rep, "sweep": []}
        prior = freeze_policy(m)
        entry["policy_fixed"] = {"sidecar_mode": "default", "sidecar_phase": None,
                                 "kurtosis_gate": None, "cell_skip_svd": False,
                                 "cuda_graph_mode": False,
                                 "kurtosis_gate_was_attached": prior["kurtosis_gate"] is not None}
        try:
            x_full = acts[name]
            W_orig = dense.get(name)
            for n in n_values:
                if n > x_full.shape[0]:
                    entry["sweep"].append({"n": n, "status": "BLOCKED",
                                           "reason": f"only {x_full.shape[0]} captured rows"})
                    continue
                x = x_full[:n].cuda()
                assert x.dtype == torch.float16, f"activations must be fp16, got {x.dtype}"
                point = {"n": n, "arms": {}}
                try:
                    ref_recon = reference_output(m, x)
                    ref_orig = reference_output(m, x, W_orig.cuda()) if W_orig is not None else None
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    point.update({"status": "OOM", "where": "reference", "error": str(e)[:300]})
                    entry["sweep"].append(point)
                    continue
                for arm in ARMS:
                    if arm == "fused" and (not rep["fused_available"]
                                           or expected_fused_dispatch(rep, n) is None):
                        point["arms"][arm] = {"status": "BLOCKED",
                                              "reason": "no fused path for this representation/device"}
                        continue
                    r = bench_one(m, x, arm, rep, warmup, reps, profile)
                    y = r.pop("_y", None)
                    if y is not None:
                        r["err_vs_reconstructed"] = error_metrics(y, ref_recon)
                        r["err_vs_original_dense"] = (error_metrics(y, ref_orig)
                                                      if ref_orig is not None
                                                      else {"status": "BLOCKED",
                                                            "reason": "no --dense-ref"})
                    point["arms"][arm] = r
                b, f = point["arms"].get("buffered", {}), point["arms"].get("fused", {})
                if b.get("status") == "OK" and f.get("status") == "OK":
                    point["fused_over_buffered_warm_cuda"] = (
                        f["warm_cuda_ms"]["median"] / b["warm_cuda_ms"]["median"])
                entry["sweep"].append(point)
                del x, ref_recon
        finally:
            restore_policy(m, prior)
        results.append(entry)
    return results


# ===========================================================================
# GPU: e2e (model-level) benchmark
# ===========================================================================

class PolicyApplier:
    """Applies an execution policy to all HelixLinear modules; restores on exit."""

    def __init__(self, mods: Dict[str, object], policy: str):
        self.mods, self.policy = mods, policy
        self.hooks, self.prior = [], {}

    def __enter__(self):
        for n, m in self.mods.items():
            self.prior[n] = freeze_policy(m)
            if self.policy == "static_buffered":
                m._forward_mode = "buffered"
            elif self.policy == "static_fused":
                m._forward_mode = "fused"
            elif self.policy == "hybrid":
                def pre(mod, args):
                    x = args[0]
                    mod._forward_mode = hybrid_mode_for(x.numel() // mod.in_features)
                self.hooks.append(m.register_forward_pre_hook(pre))
            else:
                raise ValueError(self.policy)
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        for n, m in self.mods.items():
            restore_policy(m, self.prior[n])
        return False


def _dispatch_census(mods: Dict[str, object]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for m in mods.values():
        p = getattr(m, "_last_dispatch_path", "unknown")
        sel = (getattr(m, "_last_dispatch", None) or {}).get("dispatch_selected") if p == "fused" else None
        k = f"{p}:{sel}" if sel else p
        c[k] = c.get(k, 0) + 1
    return c


def _expected_paths(policy: str, n_rows: int) -> str:
    if policy == "static_buffered":
        return "buffered"
    if policy == "static_fused":
        return "fused"
    return hybrid_mode_for(n_rows)


def run_e2e_once(model, mods, ids, gen_tokens: int, policy: str) -> dict:
    import torch
    rec: dict = {"policy": policy, "status": "OK"}
    try:
        with PolicyApplier(mods, policy), torch.no_grad():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t = time.perf_counter()
            e0.record()
            out = model(ids, use_cache=True)
            e1.record()
            torch.cuda.synchronize()
            rec["prefill"] = {"tokens": int(ids.shape[1]), "cuda_ms": e0.elapsed_time(e1),
                              "wall_ms": (time.perf_counter() - t) * 1e3}
            census_prefill = _dispatch_census(mods)
            want = _expected_paths(policy, int(ids.shape[1]))
            rec["prefill_dispatch"] = census_prefill
            rec["prefill_dispatch_ok"] = all(k.split(":")[0] == want for k in census_prefill)

            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            tokens = [int(nxt)]
            step_cuda, step_wall, decode_ok = [], [], True
            for _ in range(gen_tokens - 1):
                s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                t = time.perf_counter()
                s0.record()
                out = model(nxt, past_key_values=past, use_cache=True)
                s1.record()
                torch.cuda.synchronize()
                step_wall.append((time.perf_counter() - t) * 1e3)
                step_cuda.append(s0.elapsed_time(s1))
                census = _dispatch_census(mods)  # outside timed region
                want = _expected_paths(policy, 1)
                decode_ok &= all(k.split(":")[0] == want for k in census)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(-1)
                tokens.append(int(nxt))
            rec["decode_step_cuda_ms"] = summarize_times(step_cuda)
            rec["decode_step_wall_ms"] = summarize_times(step_wall)
            med = rec["decode_step_wall_ms"].get("median")
            rec["decode_tok_per_s_wall"] = 1e3 / med if med else None
            rec["decode_dispatch_last"] = census if gen_tokens > 1 else None
            rec["decode_dispatch_ok"] = decode_ok
            rec["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
            rec["reserved_mb"] = torch.cuda.memory_reserved() / 2**20
            rec["tokens"] = tokens
    except torch.cuda.OutOfMemoryError as e:
        rec = {"policy": policy, "status": "OOM", "error": str(e)[:500]}
        torch.cuda.empty_cache()
    return rec


def run_e2e(model, tok, mods, text: str, prompt_len: int, gen_tokens: int,
            repeats: int) -> dict:
    ids = tok(text, return_tensors="pt").input_ids
    if ids.shape[1] < prompt_len:
        return {"status": "BLOCKED",
                "reason": f"calibration text has {ids.shape[1]} tokens < prompt_len {prompt_len}"}
    ids = ids[:, :prompt_len].cuda()
    if not all(getattr(m, "_fused_available", False) for m in mods.values()):
        blocked = ["static_fused", "hybrid"]
    else:
        blocked = []
    runs = []
    pol = [p for p in E2E_POLICIES if p not in blocked]
    for r in range(repeats):
        order = pol[r % len(pol):] + pol[:r % len(pol)]  # rotate to spread drift/thermal
        for p in order:
            rec = run_e2e_once(model, mods, ids, gen_tokens, p)
            rec["repeat"], rec["gpu_state_after"] = r, gpu_state()
            runs.append(rec)
    # token agreement vs first static_buffered run
    ref = next((x for x in runs if x["policy"] == "static_buffered" and x["status"] == "OK"), None)
    for x in runs:
        if ref and x.get("tokens"):
            a, b = ref["tokens"], x["tokens"]
            first_div = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
            x["token_agreement_vs_buffered"] = {
                "matching": sum(u == v for u, v in zip(a, b)), "total": len(a),
                "first_divergence": first_div}
    return {"status": "OK", "prompt_len": prompt_len, "gen_tokens": gen_tokens,
            "repeats": repeats, "blocked_policies": blocked, "runs": runs,
            "hybrid_rule": "fused if N==1 else buffered (April 2026 method)"}


# ===========================================================================
# CLI
# ===========================================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="EchoLabs33/qwen2.5-coder-3b-hxq",
                   help="HF id/path (--loader hf) or model dir containing cdnav3/ (--loader cdnav3)")
    p.add_argument("--loader", choices=("hf", "cdnav3"), default="hf")
    p.add_argument("--mode", choices=("micro", "e2e", "both"), default="micro")
    p.add_argument("--calib-text", type=Path, help="Real text for activations/prompt")
    p.add_argument("--allow-synthetic-activations", action="store_true",
                   help="Micro only: random fp16 inputs. Receipt marked synthetic; not model evidence.")
    p.add_argument("--dense-ref", type=Path, help="Local dir of the ORIGINAL dense checkpoint")
    p.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)))
    p.add_argument("--projs", default=",".join(PROJ_PATHS))
    p.add_argument("--n-values", default=",".join(map(str, DEFAULT_N_VALUES)))
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--no-profile", action="store_true",
                   help="Skip profiler kernel-name verification (receipt marks inner dispatch unverified)")
    p.add_argument("--e2e-prompt-len", type=int, default=128)
    p.add_argument("--e2e-gen", type=int, default=64)
    p.add_argument("--e2e-repeats", type=int, default=3)
    p.add_argument("--fresh-triton-cache", action="store_true",
                   help="Use an empty TRITON_CACHE_DIR so 'cold' includes JIT compile")
    p.add_argument("--out", type=Path, default=Path("receipts/hxq_dispatch_nsweep"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.fresh_triton_cache:
        os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="triton_fresh_")
    import torch

    t_start, cpu_start = time.time(), time.process_time()
    body: dict = {"timestamp_start": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "args": {k: str(v) for k, v in vars(args).items()},
                  "env": env_meta()}

    if not torch.cuda.is_available():
        body.update({"status": "BLOCKED", "reason": "CUDA unavailable — no GPU measurements emitted"})
        path = write_receipt(args.out, "nsweep_blocked", body, t_start, cpu_start)
        print(f"BLOCKED: CUDA unavailable. Receipt: {path}")
        return 2

    layers = [int(s) for s in args.layers.split(",") if s]
    projs = [s for s in args.projs.split(",") if s]
    n_values = sorted({int(s) for s in args.n_values.split(",") if s})
    names = [module_path(l, p) for l in layers for p in projs]

    text = args.calib_text.read_text() if args.calib_text else None
    if text is None and (args.mode in ("e2e", "both") or not args.allow_synthetic_activations):
        body.update({"status": "BLOCKED",
                     "reason": "--calib-text required (real activations); "
                               "use --allow-synthetic-activations for micro-only unit runs"})
        path = write_receipt(args.out, "nsweep_blocked", body, t_start, cpu_start)
        print(f"BLOCKED: {body['reason']}. Receipt: {path}")
        return 2

    body["gpu_state_start"] = gpu_state()
    model, tok = load_model(args.model, args.loader)
    allm = helix_modules(model)
    body["helix_modules_total"] = len(allm)
    body["representation_census"] = {}
    for m in allm.values():
        r = describe_representation(m)
        k = f"vd{r['vector_dim']}_k{r['codebook_k']}_{r['index_dtype']}_{r['index_packing']}"
        body["representation_census"][k] = body["representation_census"].get(k, 0) + 1

    missing = [n for n in names if n not in allm]
    if missing:
        body.update({"status": "BLOCKED", "reason": "target modules not HelixLinear",
                     "missing": missing})
        path = write_receipt(args.out, "nsweep_blocked", body, t_start, cpu_start)
        print(f"BLOCKED: {len(missing)} targets missing. Receipt: {path}")
        return 2

    if args.mode in ("micro", "both"):
        n_max = max(n_values)
        if text is not None:
            acts = capture_activations(model, tok, text, names, n_max)
            body["activations"] = {"source": "real", "calib_text": str(args.calib_text),
                                   "rows_captured": n_max}
        else:
            g = torch.Generator().manual_seed(0)
            acts = {n: torch.randn(n_max, allm[n].in_features, generator=g).half() for n in names}
            body["activations"] = {"source": "synthetic",
                                   "note": "NOT model evidence — unit/plumbing use only"}
        dense = {}
        if args.dense_ref:
            dense = load_dense_weights(args.dense_ref, names)
            body["dense_ref"] = str(args.dense_ref)
        else:
            body["dense_ref"] = {"status": "BLOCKED", "reason": "no --dense-ref"}

        body["micro_context"] = {
            "model_resident": True,
            "allocated_mb_before": torch.cuda.memory_allocated() / 2**20,
            "note": "full model stays resident; transient peaks are per-call deltas",
        }
        body["micro"] = run_micro({n: allm[n] for n in names}, acts, dense,
                                  n_values, args.warmup, args.reps, not args.no_profile)
        body["gpu_state_after_micro"] = gpu_state()

    if args.mode in ("e2e", "both"):
        body["e2e"] = run_e2e(model, tok, allm, text, args.e2e_prompt_len,
                              args.e2e_gen, args.e2e_repeats)
        body["gpu_state_after_e2e"] = gpu_state()

    body["status"] = "OK"
    path = write_receipt(args.out, "nsweep", body, t_start, cpu_start)
    print(f"Receipt: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
