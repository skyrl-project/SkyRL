import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux evaluation tools")

# Load the command without initializing the agent's OpenHands and model dependencies.
PATCH_UTILS = Path(__file__).resolve().parents[2] / "skyrl-agent/skyrl_agent/tasks/swebench/patch_utils.py"
patch_application_command = run_path(str(PATCH_UTILS))["patch_application_command"]


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True).stdout


@pytest.fixture
def testbed(tmp_path):
    repo = tmp_path / "testbed"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "SkyRL Test")
    git(repo, "config", "user.email", "test@example.invalid")
    (repo / "app.py").write_text("value = 1\n")
    (repo / "tox.ini").write_text("[testenv]\ncommands = pytest\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    return repo


def apply_patch(repo, patch_path, patch):
    patch_path.write_bytes(patch)
    result = subprocess.run(
        ["bash", "-c", patch_application_command(str(patch_path))],
        cwd=repo,
        capture_output=True,
        check=True,
        text=True,
    )
    return result.stdout


@pytest.mark.parametrize("committed_setup", [False, True])
def test_preserves_already_applied_setup(testbed, tmp_path, committed_setup):
    base = git(testbed, "rev-parse", "HEAD").decode().strip()
    setup = testbed / "tox.ini"
    app = testbed / "app.py"
    setup.write_text("[testenv]\ncommands = pytest -rA\n")
    if committed_setup:
        git(testbed, "commit", "-qam", "image setup")
    app.write_text("value = 2\n")
    patch = git(testbed, "diff", "--full-index", base)
    git(testbed, "checkout", "--", "app.py")

    assert "APPLY_PATCH_PASS" in apply_patch(testbed, tmp_path / "agent patch.diff", patch)
    assert setup.read_text() == "[testenv]\ncommands = pytest -rA\n"
    assert app.read_text() == "value = 2\n"
    assert git(testbed, "diff", "--cached") == b""


def test_rejects_conflict_without_leaving_partial_patch(testbed, tmp_path):
    setup = testbed / "tox.ini"
    app = testbed / "app.py"
    setup.write_text("[testenv]\ncommands = pytest -rA\n")
    app.write_text("value = 2\n")
    patch = git(testbed, "diff", "--full-index")
    git(testbed, "checkout", "--", "app.py", "tox.ini")
    setup.write_text("[testenv]\ncommands = pytest -q\n")

    assert "APPLY_PATCH_FAIL" in apply_patch(testbed, tmp_path / "agent patch.diff", patch)
    assert setup.read_text() == "[testenv]\ncommands = pytest -q\n"
    assert app.read_text() == "value = 1\n"
    assert git(testbed, "diff", "--cached") == b""


def test_applies_patch_with_matching_context(testbed, tmp_path):
    app = testbed / "app.py"
    app.write_text("value = 2\n")
    patch = git(testbed, "diff")
    git(testbed, "checkout", "--", "app.py")

    assert "APPLY_PATCH_PASS" in apply_patch(testbed, tmp_path / "agent patch.diff", patch)
    assert app.read_text() == "value = 2\n"


def test_retains_forward_fuzzy_fallback(testbed, tmp_path):
    app = testbed / "app.py"
    app.write_text("# base context\nvalue = 1\n")
    git(testbed, "commit", "-qam", "context")
    app.write_text("# base context\nvalue = 2\n")
    # A plain unified patch has no object ID for Git's three-way merge.
    patch = b"".join(line for line in git(testbed, "diff").splitlines(keepends=True) if not line.startswith(b"index "))
    app.write_text("# image context\nvalue = 1\n")

    assert "APPLY_PATCH_PASS" in apply_patch(testbed, tmp_path / "agent patch.diff", patch)
    assert app.read_text() == "# image context\nvalue = 2\n"
