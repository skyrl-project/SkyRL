"""CPU test that the CUDA compiler wheels in ``uv.lock`` match the CUDA runtime headers.

See https://github.com/skyrl-project/SkyRL/issues/2805.

Remove together with the ``nvidia-cuda-nvcc``, ``nvidia-cuda-crt`` and ``nvidia-nvvm`` entries of
``constraint-dependencies`` in ``pyproject.toml``: once torch's ``cuda-toolkit`` pin covers the compiler wheels, or
TileLang no longer falls back to them.
"""

import os
import subprocess
import sys

import pytest

pytest.importorskip("tilelang", reason="requires the megatron extra")

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron


def test_wheel_nvcc_accepts_the_cuda_runtime_headers(tmp_path):
    """Preprocess a cccl header with the nvcc TileLang falls back to.

    cccl's check is an ``#error``, so preprocessing evaluates it. A full compile would also parse the host's C library
    headers, which CUDA 13.0's own headers conflict with on newer distributions.
    """
    env = {name: value for name, value in os.environ.items() if name not in ("CUDA_HOME", "CUDA_PATH")}
    # TileLang prefers a CUDA toolkit on PATH over the wheels.
    path_dirs = env.get("PATH", "").split(os.pathsep)
    env["PATH"] = os.pathsep.join(d for d in path_dirs if not os.path.exists(os.path.join(d, "nvcc")))
    # TileLang resolves its CUDA toolkit at import, from the environment.
    resolved = subprocess.run(
        [sys.executable, "-c", "from tilelang import env; print(env.CUDA_HOME)"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert resolved.returncode == 0, resolved.stderr[-2000:]
    cuda_home = resolved.stdout.strip().splitlines()[-1]
    assert os.path.join("nvidia", "cu13") in cuda_home, f"TileLang did not fall back to the CUDA wheels: {cuda_home}"

    # TileLang's kernel templates include this header.
    source = tmp_path / "check.cu"
    source.write_text("#include <cuda/std/limits>\n")
    nvcc = os.path.join(cuda_home, "bin", "nvcc")
    result = subprocess.run([nvcc, "-E", str(source)], env=env, capture_output=True, text=True)

    errors = [line for line in result.stderr.splitlines() if "error" in line.lower()]
    assert result.returncode == 0, "\n".join(errors[:10]) or result.stderr[-2000:]
