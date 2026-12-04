"""Choose the CUDA toolkit that the JIT compilers in a SkyRL process use.

TileLang (fla's GatedDeltaNet backward, megatron-core's DSA kernels, vLLM's mHC kernels), flashinfer's JIT and
torch's extension builder compile CUDA code at run time with ``nvcc``. Each looks for a toolkit in its own order
(``CUDA_HOME`` or ``CUDA_PATH``, an ``nvcc`` on ``PATH``, the ``nvidia-cuda-nvcc`` wheel, ``/usr/local/cuda``), so
without ``CUDA_HOME`` the toolkit they find depends on the ``PATH`` the process was started with, which differs
between a platform-started process and an SSH session in the same container.

``pin_cuda_home`` sets ``CUDA_HOME`` once per process to the newest toolkit under
``/usr/local/cuda-<major>.<minor>`` whose major is that of the installed CUDA runtime wheels; the SkyRL images
have their toolkit there. A ``CUDA_HOME`` or ``CUDA_PATH`` that is already set is the user's choice and
stays. With no such toolkit nothing is set and each tool falls back to its own order: TileLang to the
``nvidia-cuda-nvcc`` wheel, which ``pyproject.toml`` holds at the runtime wheels' CUDA release.

Every SkyRL process pins for itself. The driver forwards only a toolkit the user set (``user_toolkit_env``).
"""

import importlib.metadata
import os
import re
import subprocess

SYSTEM_TOOLKIT_ROOT = "/usr/local"
_TOOLKIT_DIR = re.compile(r"^cuda-(\d+)\.(\d+)$")
_NVCC_RELEASE = re.compile(r"release (\d+)\.(\d+)")

# megatron-core's TileLang SparseMLA kernel returns wrong values for some shapes on B200 when CUDA 13.0's nvcc
# compiles it (https://github.com/skyrl-project/SkyRL/pull/2840); CUDA 13.3's compiles it correctly.
BLACKWELL_MIN_NVCC_RELEASE = (13, 3)

# The CUDA_HOME pin_cuda_home set in this process, which user_toolkit_env leaves out.
_pinned_cuda_home: str | None = None


def _runtime_cuda_major() -> int | None:
    """CUDA major of the installed ``nvidia-cuda-runtime`` wheel, the one torch runs on."""
    try:
        return int(importlib.metadata.version("nvidia-cuda-runtime").split(".")[0])
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None


def system_toolkits(root: str = SYSTEM_TOOLKIT_ROOT) -> dict[tuple[int, int], str]:
    """Toolkits under ``root`` as ``{(major, minor): path}``: ``cuda-<major>.<minor>`` directories with an nvcc."""
    toolkits = {}
    try:
        names = os.listdir(root)
    except OSError:
        return toolkits
    for name in names:
        match = _TOOLKIT_DIR.match(name)
        path = os.path.join(root, name)
        if match and os.access(os.path.join(path, "bin", "nvcc"), os.X_OK):
            toolkits[(int(match.group(1)), int(match.group(2)))] = path
    return toolkits


def pin_cuda_home(root: str = SYSTEM_TOOLKIT_ROOT) -> str | None:
    """Set ``CUDA_HOME`` to the newest system toolkit of the runtime wheels' CUDA major. Returns the path set."""
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return None
    major = _runtime_cuda_major()
    if major is None:
        return None
    toolkits = {release: path for release, path in system_toolkits(root).items() if release[0] == major}
    if not toolkits:
        return None
    global _pinned_cuda_home
    cuda_home = toolkits[max(toolkits)]
    os.environ["CUDA_HOME"] = _pinned_cuda_home = cuda_home
    return cuda_home


def user_toolkit_env() -> dict[str, str]:
    """``CUDA_HOME`` and ``CUDA_PATH`` as the user set them, without a ``CUDA_HOME`` that ``pin_cuda_home`` chose.

    These are forwarded to the Ray actors. A toolkit SkyRL chose is not: every process chooses its own, so nodes
    with different toolkits each use one they have.
    """
    env = {name: os.environ[name] for name in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(name)}
    if _pinned_cuda_home is not None and env.get("CUDA_HOME") == _pinned_cuda_home:
        del env["CUDA_HOME"]
    return env


def nvcc_release(cuda_home: str) -> tuple[int, int] | None:
    """The CUDA release ``<cuda_home>/bin/nvcc`` reports as ``(major, minor)``, or None without a working nvcc."""
    try:
        result = subprocess.run([os.path.join(cuda_home, "bin", "nvcc"), "--version"], capture_output=True, text=True)
    except OSError:
        return None
    match = _NVCC_RELEASE.search(result.stdout)
    return (int(match.group(1)), int(match.group(2))) if match else None
