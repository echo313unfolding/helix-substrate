"""
Strict fused execution mode for HelixLinear.

Scenarios tested:
    1. Default is off: existing dispatch and metadata are unchanged
    2. set_strict_fused() selects "fused" and restores the previous mode
    3. Strict + fused kernel available + CUDA input -> dispatches fused only
    4. Strict + kernel unavailable -> StrictFusedDispatchError, no buffered fallback
    5. Strict + CPU input -> StrictFusedDispatchError, no naive/wave fallback
    6. Strict + forward_mode changed away from "fused" -> StrictFusedDispatchError
    7. Refusal is logged and reported by dispatch_metadata()
    8. Refusal allocates no shared dense W buffer
    9. Model-wide set_strict_fused() helper
   10. Real CUDA: strict fused output matches the naive path (skipped without CUDA)

CUDA-free scenarios use a stub input that reports is_cuda=True and patch the
kernel entry point, so dispatch logic is exercised on CPU-only machines.
"""

import logging
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from helix_substrate.helix_linear import (
    HelixLinear,
    StrictFusedDispatchError,
    set_strict_fused,
)


def _make_helix(name="test_strict_fused"):
    torch.manual_seed(0)
    codebook = torch.randn(256)
    indices = torch.randint(0, 256, (32, 16), dtype=torch.uint8)
    return HelixLinear(16, 32, codebook, indices, tensor_name=name)


class _CudaStub:
    """Minimal stand-in for a CUDA tensor: only what forward() dispatch reads."""

    is_cuda = True
    dtype = torch.float32
    device = "cuda:0"


class _Forbidden:
    """Patches every non-fused forward path so any call fails the test."""

    PATHS = ("_forward_buffered", "_forward_naive", "_forward_wave")

    def __enter__(self):
        self._patches = [
            patch.object(
                HelixLinear, name,
                side_effect=AssertionError(f"{name} called under strict fused mode"),
            )
            for name in self.PATHS
        ]
        self.mocks = [p.start() for p in self._patches]
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()

    def assert_none_called(self):
        for name, m in zip(self.PATHS, self.mocks):
            assert not m.called, f"{name} was called"


# ---------------------------------------------------------------------------
# 1. Default behavior preserved
# ---------------------------------------------------------------------------

def test_default_off_and_dispatch_unchanged():
    helix = _make_helix()
    assert helix._strict_fused is False
    assert helix._forward_mode == "buffered"

    out = helix(torch.randn(2, 16))
    assert out.shape == (2, 32)
    assert helix._last_dispatch_path == "naive"

    dm = helix.dispatch_metadata()
    assert dm["dispatch_path"] == "naive"
    assert dm["strict_fused"] is False
    assert dm["strict_failure"] is None
    assert dm["forward_mode"] == "buffered"


def test_default_cuda_fused_request_still_falls_back_to_buffered():
    """Non-strict: mode 'fused' with the kernel unavailable still goes buffered."""
    helix = _make_helix()
    helix._forward_mode = "fused"
    helix._fused_available = False
    with patch.object(HelixLinear, "_forward_buffered", return_value=torch.zeros(1, 32)) as buf:
        helix(_CudaStub())
    assert buf.called
    assert helix._last_dispatch_path == "buffered"


# ---------------------------------------------------------------------------
# 2. Toggle semantics
# ---------------------------------------------------------------------------

def test_enable_selects_fused_and_disable_restores():
    helix = _make_helix()
    helix._forward_mode = "naive"

    helix.set_strict_fused(True)
    assert helix._strict_fused is True
    assert helix._forward_mode == "fused"

    helix.set_strict_fused(True)  # idempotent: must not overwrite the saved mode
    helix.set_strict_fused(False)
    assert helix._strict_fused is False
    assert helix._forward_mode == "naive"

    out = helix(torch.randn(1, 16))
    assert out.shape == (1, 32)
    assert helix._last_dispatch_path == "naive"


# ---------------------------------------------------------------------------
# 3. Successful fused dispatch
# ---------------------------------------------------------------------------

def test_strict_dispatches_fused_when_available():
    helix = _make_helix()
    helix.set_strict_fused(True)
    helix._fused_available = True
    sentinel = torch.zeros(1, 32)

    with _Forbidden() as forbidden, patch.object(
        HelixLinear, "_forward_fused", return_value=sentinel
    ) as fused:
        out = helix(_CudaStub())

    assert fused.call_count == 1
    forbidden.assert_none_called()
    assert out is sentinel
    assert helix._last_dispatch_path == "fused"
    dm = helix.dispatch_metadata()
    assert dm["dispatch_path"] == "fused"
    assert dm["strict_fused"] is True
    assert dm["strict_failure"] is None


# ---------------------------------------------------------------------------
# 4-6. Failure behavior
# ---------------------------------------------------------------------------

def test_strict_raises_when_kernel_unavailable():
    helix = _make_helix()
    helix.set_strict_fused(True)
    helix._fused_available = False

    with _Forbidden() as forbidden, patch.object(HelixLinear, "_forward_fused") as fused:
        with pytest.raises(StrictFusedDispatchError, match="kernel unavailable"):
            helix(_CudaStub())

    assert not fused.called
    forbidden.assert_none_called()
    assert helix._last_dispatch_path == "refused"


def test_strict_raises_on_cpu_input():
    helix = _make_helix()
    helix.set_strict_fused(True)
    helix._fused_available = True

    with _Forbidden() as forbidden:
        with pytest.raises(StrictFusedDispatchError, match="requires CUDA"):
            helix(torch.randn(1, 16))

    forbidden.assert_none_called()
    assert helix._last_dispatch_path == "refused"


@pytest.mark.parametrize("mode", ["buffered", "naive", "bogus"])
def test_strict_raises_when_mode_changed_after_enable(mode):
    helix = _make_helix()
    helix.set_strict_fused(True)
    helix._fused_available = True
    helix._forward_mode = mode

    with _Forbidden() as forbidden, patch.object(HelixLinear, "_forward_fused") as fused:
        with pytest.raises(StrictFusedDispatchError, match=f"forward_mode is '{mode}'"):
            helix(_CudaStub())

    assert not fused.called
    forbidden.assert_none_called()


def test_strict_error_is_runtime_error():
    assert issubclass(StrictFusedDispatchError, RuntimeError)


# ---------------------------------------------------------------------------
# 7. Logging and dispatch reporting
# ---------------------------------------------------------------------------

def test_refusal_is_logged_and_reported(caplog):
    helix = _make_helix(name="blk.3.ffn_down")
    helix.set_strict_fused(True)
    helix._fused_available = False

    with caplog.at_level(logging.ERROR, logger="helix_substrate.helix_linear"):
        with pytest.raises(StrictFusedDispatchError) as exc:
            helix(_CudaStub())

    assert "blk.3.ffn_down" in str(exc.value)
    assert "No fallback" in str(exc.value)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "blk.3.ffn_down" in errors[0].getMessage()

    dm = helix.dispatch_metadata()
    assert dm["dispatch_path"] == "refused"
    assert dm["strict_fused"] is True
    assert "kernel unavailable" in dm["strict_failure"]


def test_failure_report_clears_after_success_and_on_disable():
    helix = _make_helix()
    helix.set_strict_fused(True)
    helix._fused_available = False
    with pytest.raises(StrictFusedDispatchError):
        helix(_CudaStub())
    assert helix.dispatch_metadata()["strict_failure"] is not None

    helix._fused_available = True
    with patch.object(HelixLinear, "_forward_fused", return_value=torch.zeros(1, 32)):
        helix(_CudaStub())
    assert helix.dispatch_metadata()["strict_failure"] is None

    helix._fused_available = False
    with pytest.raises(StrictFusedDispatchError):
        helix(_CudaStub())
    helix.set_strict_fused(False)
    assert helix.dispatch_metadata()["strict_failure"] is None


# ---------------------------------------------------------------------------
# 8. No dense buffer on refusal
# ---------------------------------------------------------------------------

def test_refusal_allocates_no_shared_buffer():
    helix = _make_helix()
    helix.set_strict_fused(True)
    helix._fused_available = False
    with patch.object(HelixLinear, "_shared_buffer", None), \
            patch.object(HelixLinear, "_shared_buffer_size", 0):
        with pytest.raises(StrictFusedDispatchError):
            helix(_CudaStub())
        assert HelixLinear._shared_buffer is None
        assert HelixLinear._shared_buffer_size == 0
    assert helix._weight_buffer is None


# ---------------------------------------------------------------------------
# 9. Model-wide helper
# ---------------------------------------------------------------------------

def test_model_wide_helper():
    model = nn.Sequential(_make_helix("a"), nn.ReLU(), _make_helix("b"))
    model[2].in_features = 16  # shapes are irrelevant here; only flags are checked

    assert set_strict_fused(model, True) == 2
    assert all(m._strict_fused and m._forward_mode == "fused"
               for m in model.modules() if isinstance(m, HelixLinear))

    assert set_strict_fused(model, False) == 2
    assert all(not m._strict_fused and m._forward_mode == "buffered"
               for m in model.modules() if isinstance(m, HelixLinear))


# ---------------------------------------------------------------------------
# 10. Real kernel (CUDA only)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_strict_fused_real_kernel_matches_naive():
    helix = _make_helix()
    x = torch.randn(4, 16)
    expected = helix(x)

    helix = helix.cuda()
    if not helix._fused_available:
        pytest.skip("fused Triton kernel unavailable on this machine")
    helix.set_strict_fused(True)
    with _Forbidden() as forbidden:
        out = helix(x.cuda())
    forbidden.assert_none_called()
    assert helix._last_dispatch_path == "fused"
    assert torch.allclose(out.cpu(), expected, atol=1e-3, rtol=1e-3)
