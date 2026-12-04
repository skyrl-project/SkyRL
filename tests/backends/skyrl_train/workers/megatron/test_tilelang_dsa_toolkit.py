"""``warn_blackwell_tilelang_dsa_toolkit``: the CUDA toolkit megatron-core's TileLang SparseMLA kernel compiles with.

On B200 that kernel returns wrong values for some shapes when CUDA 13.0's nvcc compiles it, so the Megatron worker
warns when it builds a model that would use the kernel with a toolkit older than CUDA 13.3.
"""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.megatron

megatron_worker = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
pytest.importorskip("tilelang", reason="requires the megatron extra")


@pytest.mark.parametrize(
    "backend, blackwell, nvcc, warns",
    [
        ("tilelang", True, (13, 0), True),
        ("tilelang", True, (13, 3), False),
        ("tilelang", True, (13, 5), False),
        ("tilelang", True, None, False),  # no nvcc in the toolkit TileLang resolved: its compile reports that
        ("tilelang", False, (13, 0), False),  # Hopper computes correct values with CUDA 13.0
        ("cudnn", True, (13, 0), False),  # SparseMLA runs on cuDNN/FlashMLA
    ],
)
def test_blackwell_tilelang_sparse_mla_warns_below_cuda_13_3(monkeypatch, backend, blackwell, nvcc, warns):
    monkeypatch.setattr(megatron_worker, "is_blackwell_or_newer", lambda: blackwell)
    monkeypatch.setattr(megatron_worker, "nvcc_release", lambda cuda_home: nvcc)
    messages = []
    sink = megatron_worker.logger.add(messages.append, level="WARNING")
    try:
        megatron_worker.warn_blackwell_tilelang_dsa_toolkit(SimpleNamespace(dsa_kernel_backend=backend))
    finally:
        megatron_worker.logger.remove(sink)

    assert len(messages) == (1 if warns else 0)
    if warns:
        assert "nvcc 13.0" in messages[0] and "CUDA 13.3 or newer" in messages[0]
