"""CPU tests for choosing the CUDA toolkit the JIT compilers use.

TileLang, flashinfer's JIT and torch's extension builder each look for a toolkit in their own order, starting with
``CUDA_HOME``. ``pin_cuda_home`` sets it to the newest ``/usr/local/cuda-<major>.<minor>`` of the runtime wheels'
CUDA major, unless the user chose one. Fake toolkit directories stand in for ``/usr/local``.
"""

import importlib.metadata

import pytest

from skyrl.backends.skyrl_train.patches.cuda import toolkit


def _fake_toolkit(root, name, release=None):
    """A ``root/name`` toolkit whose nvcc prints ``release`` the way nvcc does; no nvcc when ``release`` is None."""
    bin_dir = root / name / "bin"
    bin_dir.mkdir(parents=True)
    if release is not None:
        nvcc = bin_dir / "nvcc"
        nvcc.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {release}, V{release}.88'\n")
        nvcc.chmod(0o755)
    return str(root / name)


@pytest.fixture
def env(monkeypatch):
    """No toolkit chosen by the user, CUDA 13 runtime wheels installed."""
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        monkeypatch.setenv(variable, "")  # registers the variable, so one pin_cuda_home sets is removed again
        monkeypatch.delenv(variable)
    monkeypatch.setattr(toolkit, "_runtime_cuda_major", lambda: 13)
    monkeypatch.setattr(toolkit, "_pinned_cuda_home", None)
    return monkeypatch


def test_pins_the_newest_toolkit_of_the_runtime_major(env, tmp_path):
    _fake_toolkit(tmp_path, "cuda-13.0", "13.0")
    newest = _fake_toolkit(tmp_path, "cuda-13.5", "13.5")
    _fake_toolkit(tmp_path, "cuda-14.1", "14.1")  # another CUDA major than the runtime wheels
    _fake_toolkit(tmp_path, "cuda-13.9")  # runtime libraries only, no nvcc
    _fake_toolkit(tmp_path, "cuda", "13.9")  # the unversioned alias

    assert toolkit.pin_cuda_home(str(tmp_path)) == newest
    assert toolkit.os.environ["CUDA_HOME"] == newest


@pytest.mark.parametrize("variable", ["CUDA_HOME", "CUDA_PATH"])
def test_keeps_the_toolkit_the_user_chose(env, tmp_path, variable):
    _fake_toolkit(tmp_path, "cuda-13.5", "13.5")
    env.setenv(variable, "/opt/my-cuda")

    assert toolkit.pin_cuda_home(str(tmp_path)) is None
    assert toolkit.os.environ.get("CUDA_HOME", "/opt/my-cuda") == "/opt/my-cuda"


@pytest.mark.parametrize("runtime_major, toolkits", [(None, ["cuda-13.5"]), (13, []), (13, ["cuda-12.9"])])
def test_sets_nothing_without_a_matching_toolkit(env, tmp_path, runtime_major, toolkits):
    """No CUDA runtime wheels (a CPU install), no system toolkit, or only one of another CUDA major."""
    env.setattr(toolkit, "_runtime_cuda_major", lambda: runtime_major)
    for name in toolkits:
        _fake_toolkit(tmp_path, name, name.removeprefix("cuda-"))

    assert toolkit.pin_cuda_home(str(tmp_path)) is None
    assert "CUDA_HOME" not in toolkit.os.environ


def test_runtime_major_comes_from_the_cuda_runtime_wheel(monkeypatch):
    versions = {"nvidia-cuda-runtime": "13.0.96"}

    def fake_version(name):
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(toolkit.importlib.metadata, "version", fake_version)
    assert toolkit._runtime_cuda_major() == 13
    versions.clear()
    assert toolkit._runtime_cuda_major() is None


@pytest.mark.parametrize("release, expected", [("13.5", (13, 5)), ("13.0", (13, 0)), (None, None)])
def test_nvcc_release(tmp_path, release, expected):
    assert toolkit.nvcc_release(_fake_toolkit(tmp_path, "cuda-x", release)) == expected


def test_only_a_user_set_toolkit_is_forwarded_to_actors(env, tmp_path):
    pinned = _fake_toolkit(tmp_path, "cuda-13.0", "13.0")
    assert toolkit.pin_cuda_home(str(tmp_path)) == pinned
    assert toolkit.user_toolkit_env() == {}  # SkyRL's own choice: each actor makes its own

    env.setenv("CUDA_PATH", "/opt/cuda")
    assert toolkit.user_toolkit_env() == {"CUDA_PATH": "/opt/cuda"}
    env.setenv("CUDA_HOME", "/opt/other-cuda")
    assert toolkit.user_toolkit_env() == {"CUDA_HOME": "/opt/other-cuda", "CUDA_PATH": "/opt/cuda"}
