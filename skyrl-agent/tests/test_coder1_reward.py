import json
import os
import subprocess
import sys

import pytest

_VERIFIERS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "skyrl_agent", "tasks", "verifiers")
)
sys.path.insert(0, _VERIFIERS_DIR)
import coder1  # noqa: E402

_FUNCTIONAL_TESTS = json.dumps({"functional": "assert add(2, 3) == 5"})


def _code_exec_in_subprocess(code, stdin=None, timeout=30, pytest=None, solution=None):
    """Same contract as coder1.unsafe_local_exec.code_exec_local: exit status 0 is success.

    The real executor wraps the command in bash plus coreutils `timeout`, which is not
    available on every development machine, so this test drives the verifier with the
    same subprocess contract directly.
    """
    assert stdin is None and pytest is None and solution is None
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
    return proc.returncode == 0, proc.stdout


@pytest.fixture(autouse=True)
def _local_executor(monkeypatch):
    monkeypatch.setattr(coder1, "code_exec", _code_exec_in_subprocess)


def _score(code):
    return coder1.compute_score(f"```python\n{code}\n```", _FUNCTIONAL_TESTS, {})["score"]


def test_correct_solution_scores_one():
    assert _score("def add(a, b):\n    return a + b") == 1.0


def test_wrong_solution_scores_zero():
    assert _score("def add(a, b):\n    return 0") == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        "import sys\nsys.exit(0)",
        "import os\nos._exit(0)",
    ],
)
def test_exit_before_asserts_scores_zero(reply):
    assert _score(reply) == 0.0
