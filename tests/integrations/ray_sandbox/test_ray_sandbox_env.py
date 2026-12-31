"""RaySandboxEnvironment without a sandbox: replayed Dockerfiles, the CPUs a sandbox sees, and stop."""

import asyncio
import os
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")
pytest.importorskip("dockerfile_parse")
pytest.importorskip("ray.experimental.sandbox", reason="needs Ray >= 2.61")

import ray  # noqa: E402
from harbor.models.task.config import EnvironmentConfig  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402

from skyrl.integration.ray_sandbox import actor, harbor_env  # noqa: E402

TMAX = """FROM --platform=linux/amd64 hamishi740/swerl-tmax-v3:618e344e0172
USER root
RUN mkdir -p /workspace /output && \\
    ([ -d /app ] || ln -sf /workspace /app)
WORKDIR /app
"""


def make_env(tmp_path, dockerfile, **config):
    (tmp_path / "Dockerfile").write_text(dockerfile)
    return harbor_env.RaySandboxEnvironment(
        environment_dir=tmp_path,
        environment_name="t",
        session_id="t__0",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(**config),
    )


class FakeSandbox:
    """Records exec calls the way the actor handle takes them."""

    def __init__(self, exit_code=0):
        self.calls = []

        async def remote(command, **kwargs):
            self.calls.append((command[-1], kwargs["cwd"], kwargs["user"]))
            return SimpleNamespace(exit_code=exit_code, stdout="", stderr="boom")

        self.exec = SimpleNamespace(remote=remote)


def test_dockerfile_steps_run_in_order_before_the_workdir_exists(tmp_path):
    env = make_env(tmp_path, TMAX, workdir="/app")
    assert env._image == "hamishi740/swerl-tmax-v3:618e344e0172"
    assert env._workdir() is None  # else runsc creates /app before the RUN that links it
    env._sb = FakeSandbox()
    asyncio.run(env._run_dockerfile_steps())
    (run, run_cwd, run_user), workdir = env._sb.calls
    assert "ln -sf /workspace /app" in run and (run_cwd, run_user) == (None, "root")
    assert workdir == ("mkdir -p /app", "/", "root")


def test_a_failed_step_fails_the_start(tmp_path):
    env = make_env(tmp_path, TMAX)
    env._sb = FakeSandbox(exit_code=1)
    with pytest.raises(RuntimeError, match="RUN mkdir.*exit code 1: boom"):
        asyncio.run(env._run_dockerfile_steps())


@pytest.mark.parametrize(
    "line", ["COPY a /a", "ENV A=1", "FROM other", 'RUN ["a"]', "RUN --mount=type=cache,target=/c a"]
)
def test_a_dockerfile_that_needs_a_build_is_rejected(tmp_path, line):
    with pytest.raises(FileNotFoundError, match="prebuilt image"):
        make_env(tmp_path, f"FROM base\n{line}\n")


def test_docker_image_wins_over_the_dockerfile(tmp_path):
    env = make_env(tmp_path, TMAX, docker_image="prebuilt:1")
    assert env._image == "prebuilt:1" and env._dockerfile_steps == []
    assert env._workdir() == "/app"


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="needs 4 CPUs")
@pytest.mark.parametrize("cpus, seen", [(1, 2), (2.5, 3), (0, None)])
def test_cpu_affinity_is_set_for_the_block_only(cpus, seen):
    before = os.sched_getaffinity(0)
    with actor._cpu_affinity(cpus):
        assert len(os.sched_getaffinity(0)) == (seen or len(before))
    assert os.sched_getaffinity(0) == before


@pytest.fixture
def warnings_seen(monkeypatch):
    seen = []
    monkeypatch.setattr(harbor_env.logger, "warning", seen.append)
    harbor_env._warn_once.cache_clear()
    yield seen
    harbor_env._warn_once.cache_clear()


def test_run_steps_warn_once_per_run(tmp_path, warnings_seen):
    make_env(tmp_path, "FROM base\nWORKDIR /app\n")
    assert warnings_seen == []
    for _ in range(3):
        make_env(tmp_path, TMAX)
    assert len(warnings_seen) == 1 and "prebuilt image" in warnings_seen[0]


@pytest.mark.parametrize("enforced, asked, warned", [(False, None, 1), (True, None, 0), (False, False, 0)])
def test_missing_limits_warn_once_unless_asked_for(tmp_path, monkeypatch, warnings_seen, enforced, asked, warned):
    async def ready():
        return enforced

    async def nothing(*args, **kwargs):
        pass

    sandbox = SimpleNamespace(ready=SimpleNamespace(remote=ready))
    actor_class = SimpleNamespace(options=lambda **_: SimpleNamespace(remote=lambda **_: sandbox))
    monkeypatch.setattr(harbor_env, "HarborSandbox", actor_class)
    for _ in range(2):
        env = make_env(tmp_path, "FROM base\n")
        env._enforce_limits = asked
        monkeypatch.setattr(env, "ensure_dirs", nothing)
        monkeypatch.setattr(env, "_upload_environment_dir_after_start", nothing)
        monkeypatch.setattr(env, "_mount_targets", lambda **_: [])
        asyncio.run(env.start(force_build=False))
    assert len(warnings_seen) == warned


@pytest.fixture(scope="module")
def local_ray():
    ray.init(address="local", num_cpus=2, include_dashboard=False, object_store_memory=100 * 1024**2)
    yield
    ray.shutdown()


@pytest.mark.parametrize("options, init_seconds", [({"resources": {"no_such_node": 1}}, 0), ({}, 60)])
def test_stop_returns_when_the_sandbox_never_started(tmp_path, monkeypatch, local_ray, options, init_seconds):
    """Harbor stops an environment whose start timed out; its actor may be unplaced or still in __init__."""

    @ray.remote
    class Stuck:
        def __init__(self):
            time.sleep(init_seconds)

        def delete(self):
            pass

    monkeypatch.setattr(harbor_env, "_DELETE_TIMEOUT_SEC", 1)
    env = make_env(tmp_path, "FROM base\n")
    env._sb = sandbox = Stuck.options(**options).remote()
    asyncio.run(asyncio.wait_for(env.stop(delete=True), 20))
    assert env._sb is None
    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(sandbox.delete.remote(), timeout=20)
