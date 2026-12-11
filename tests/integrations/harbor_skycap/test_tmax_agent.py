"""TmaxTrainingAgent against a local bash run the way Harbor's Daytona environment runs an exec: `timeout <n> bash -c
<script>`, reading stdout and stderr until both pipes close. That reader is what stalls on a backgrounded process
that still holds the pipe. Needs Vanillux2Agent and rl_data (the Tmax repo) importable; no network. The LLM-call
tests send real `litellm.acompletion` requests to a fake server on localhost.

On macOS, which has no `setsid`, a two-line shim stands in for it. The memory-limit test runs on Linux only.
"""

import asyncio
import json
import os
import shutil
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
import Vanillux2Agent.agent as vanillux2
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from rl_data.generator.sample_solutions import SUBMIT_MARKER

from examples.train_integrations.harbor_skycap.tmax import tmax_agent
from examples.train_integrations.harbor_skycap.tmax.tmax_agent import TmaxTrainingAgent

pytestmark = pytest.mark.asyncio


class DaytonaLikeEnvironment:
    """`exec` as Harbor's Daytona environment does it, on the local machine."""

    def __init__(self, path_env: str):
        self.path_env = path_env

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None) -> ExecResult:
        argv = ["bash", "-c", command]
        if timeout_sec:
            argv = ["timeout", str(timeout_sec), *argv]
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "PATH": self.path_env},
        )
        stdout, stderr = await proc.communicate()
        return ExecResult(stdout=stdout.decode(), stderr=stderr.decode(), return_code=proc.returncode)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    monkeypatch.setattr(vanillux2, "_STATE_DIR", str(state_dir))
    path_env = os.environ["PATH"]
    if shutil.which("setsid") is None:
        shim = tmp_path / "bin" / "setsid"
        shim.parent.mkdir()
        shim.write_text(f"#!{sys.executable}\nimport os, sys\nos.setsid()\nos.execvp(sys.argv[1], sys.argv[1:])\n")
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
        path_env = f"{shim.parent}:{path_env}"
    return DaytonaLikeEnvironment(path_env)


async def make_agent(tmp_path, environment, command_timeout=2, **kwargs):
    agent = TmaxTrainingAgent(
        logs_dir=tmp_path / "logs", model_name="fake/model", command_timeout=command_timeout, **kwargs
    )
    await agent.setup(environment)
    return agent


def alive(pid: int) -> bool:
    """False once the process is gone or a zombie: a container whose PID 1 doesn't reap orphans keeps them as Z."""
    stat_file = Path(f"/proc/{pid}/stat")
    if stat_file.parent.parent.is_dir():  # Linux: the state is the field after the parenthesised command name
        try:
            return stat_file.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_a_command_that_backgrounds_a_process_returns_at_once(tmp_path, environment):
    agent = await make_agent(tmp_path, environment)
    start = time.monotonic()
    result = await agent._execute_bash(f"sleep 30 & echo $! > {tmp_path}/bg.pid; echo started", environment)
    assert time.monotonic() - start < 1.5
    assert (result.stdout, result.return_code, result.timed_out) == ("started\n", 0, False)
    pid = int((tmp_path / "bg.pid").read_text())
    assert alive(pid)  # a server the agent started keeps running
    os.kill(pid, 9)


async def test_a_command_over_its_deadline_is_killed_and_keeps_its_partial_output(tmp_path, environment):
    agent = await make_agent(tmp_path, environment, end_on_command_timeout=False)
    command = f"echo partial; echo err >&2; sleep 60 & echo $! > {tmp_path}/child.pid; sleep 60"
    start = time.monotonic()
    result = await agent._execute_bash(command, environment)
    assert time.monotonic() - start < 6  # deadline 2 s + 1 s TERM->KILL grace, not Harbor's +30 s
    assert result.timed_out and result.return_code == 124
    assert result.stdout == "partial\n"
    assert result.stderr == "Command timed out after 2s.\nerr\n"
    await asyncio.sleep(0.2)
    assert not alive(int((tmp_path / "child.pid").read_text()))  # the whole process group is gone
    assert not any(p.name.startswith((".out.", ".err.")) for p in Path(vanillux2._STATE_DIR).iterdir())


@pytest.mark.parametrize("command, code", [("exit 3", 3), ("exit 124", 124), ("(exit 124)", 124), ("true", 0)])
async def test_exit_codes_pass_through_and_an_own_124_is_not_a_timeout(tmp_path, environment, command, code):
    agent = await make_agent(tmp_path, environment)
    result = await agent._execute_bash(command, environment)
    assert (result.return_code, result.timed_out) == (code, False)


async def test_cwd_and_exports_persist_and_stdin_is_empty(tmp_path, environment):
    agent = await make_agent(tmp_path, environment)
    (tmp_path / "work").mkdir()
    await agent._execute_bash(f"cd {tmp_path}/work && export TMAX_TEST_VAR=kept", environment)
    result = await agent._execute_bash("pwd; echo $TMAX_TEST_VAR; cat; echo eof", environment)
    assert result.stdout.split("\n")[:3] == [str((tmp_path / "work").resolve()), "kept", "eof"]


@pytest.mark.parametrize(
    "files, preset, kwargs, expected",
    [
        ({"cpu.max": "200000 100000\n"}, {}, {}, "2 2 2"),  # cgroup v2: a quota of 2 CPUs
        ({"cpu.max": "150000 100000\n"}, {}, {}, "2 2 2"),  # rounded up
        ({"cpu/cpu.cfs_quota_us": "300000\n", "cpu/cpu.cfs_period_us": "100000\n"}, {}, {}, "3 3 3"),  # cgroup v1
        ({"cpu.max": "max 100000\n"}, {}, {}, "- - -"),  # no quota: the libraries see the real CPU count
        ({"cpu.max": "200000 100000\n"}, {"OPENBLAS_NUM_THREADS": "1"}, {}, "1 2 2"),  # the command's own value wins
        ({"cpu.max": "200000 100000\n"}, {}, {"limit_command_threads": False}, "- - -"),
    ],
)
async def test_threaded_libraries_get_the_sandboxs_cpu_quota(
    tmp_path, environment, monkeypatch, files, preset, kwargs, expected
):
    """A sandbox reports the host's CPUs; OpenBLAS sized to them can't import under the 2 GiB limit."""
    cgroup = tmp_path / "cgroup"
    for name, content in files.items():
        (cgroup / name).parent.mkdir(parents=True, exist_ok=True)
        (cgroup / name).write_text(content)
    monkeypatch.setattr(tmax_agent, "_CGROUP_ROOT", str(cgroup))
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    for var, value in preset.items():
        monkeypatch.setenv(var, value)
    agent = await make_agent(tmp_path, environment, **kwargs)
    result = await agent._execute_bash(
        'echo "${OPENBLAS_NUM_THREADS:--} ${OMP_NUM_THREADS:--} ${MKL_NUM_THREADS:--}"', environment
    )
    assert result.stdout == f"{expected}\n"


async def test_a_finished_command_has_no_watchdog_noise_on_stderr(tmp_path, environment):
    agent = await make_agent(tmp_path, environment)
    result = await agent._execute_bash("echo out; echo err >&2", environment)
    assert (result.stdout, result.stderr) == ("out\n", "err\n")


@pytest.mark.skipif(sys.platform != "linux", reason="ulimit -v is not enforced on macOS")
async def test_a_command_cannot_allocate_past_the_memory_limit(tmp_path, environment):
    # A deadline well past the allocation, so a busy machine can't turn this into a command timeout.
    agent = await make_agent(tmp_path, environment, command_timeout=20)
    allocate = "python3 -c 'bytearray(3 << 30); print(\"allocated\")'"
    limited = await agent._execute_bash(allocate, environment)
    assert limited.return_code != 0 and "MemoryError" in limited.stderr
    unlimited = await (
        await make_agent(tmp_path, environment, command_timeout=20, command_memory_limit_kb=None)
    )._execute_bash(allocate, environment)
    assert (unlimited.return_code, unlimited.stdout) == (0, "allocated\n")


def model_calls(*commands):
    """A stand-in for Vanillux2's LLM call: one bash tool call per command, in order."""
    responses = iter(commands)

    async def query(model, messages):
        call = {
            "id": "call",
            "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": next(responses)})},
        }
        message = SimpleNamespace(model_dump=lambda: {"role": "assistant", "content": "", "tool_calls": [call]})
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    return query


@pytest.mark.parametrize(
    "commands, kwargs, submitted, steps_logged",
    [
        pytest.param(["echo hi", f"echo {SUBMIT_MARKER}"], {}, True, 2, id="submit-command"),
        pytest.param(
            ["echo hi", f"printf '%s' {SUBMIT_MARKER[:8]}; printf '%s\\n' {SUBMIT_MARKER[8:]}"],
            {},
            True,
            2,
            id="marker-in-output",
        ),
        pytest.param(["sleep 60", f"echo {SUBMIT_MARKER}"], {}, False, 0, id="command-timeout-ends-run"),
        pytest.param(
            ["sleep 60", f"echo {SUBMIT_MARKER}"], {"end_on_command_timeout": False}, True, 2, id="timeout-continues"
        ),
        pytest.param(["echo hi"] * 3, {"max_steps": 3}, False, 3, id="out-of-steps"),
    ],
)
async def test_run_reports_whether_it_submitted(tmp_path, environment, commands, kwargs, submitted, steps_logged):
    agent = await make_agent(tmp_path, environment, **kwargs)
    agent._query_with_retry = model_calls(*commands)
    context = AgentContext()
    await agent.run("task", environment, context)
    assert context.metadata == {"submitted": submitted}
    timing = json.loads((tmp_path / "logs" / "timing.json").read_text())
    assert len(timing) == steps_logged  # a command timeout ends the run before its step is logged


_CHAT_RESPONSE = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "fake",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest_asyncio.fixture
async def chat_server():
    """An OpenAI-compatible server that answers each chat completion after 0.5 s, the first `fail_first` with a 500.
    Records the request bodies and the peak number of requests in flight."""
    from aiohttp import web

    state = SimpleNamespace(bodies=[], inflight=0, peak=0, fail_first=0, replies=[])

    async def chat(request):
        state.bodies.append(await request.json())
        if state.fail_first:
            state.fail_first -= 1
            return web.json_response({"error": {"message": "overloaded"}}, status=500)
        state.inflight += 1
        state.peak = max(state.peak, state.inflight)
        try:
            await asyncio.sleep(0.5)
        finally:
            state.inflight -= 1
        return web.json_response(state.replies.pop(0) if state.replies else _CHAT_RESPONSE)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    state.api_base = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"
    yield state
    await runner.cleanup()


async def test_llm_calls_are_not_limited_by_the_default_executor(tmp_path, environment, chat_server):
    """16 trials' LLM calls are in flight at once with a 2-thread default executor: the requests are sent from the
    event loop, not from executor threads as in Vanillux2's `asyncio.to_thread(litellm.completion)`."""
    agent = await make_agent(tmp_path, environment, api_base=chat_server.api_base)
    pool = ThreadPoolExecutor(max_workers=2)
    asyncio.get_running_loop().set_default_executor(pool)
    try:
        async with asyncio.timeout(30):
            responses = await asyncio.gather(
                *[agent._query_with_retry("hosted_vllm/fake", [{"role": "user", "content": "hi"}]) for _ in range(16)]
            )
    finally:
        pool.shutdown()
    assert chat_server.peak == 16
    assert {r.choices[0].message.tool_calls[0].function.name for r in responses} == {"bash"}


async def test_llm_call_sends_vanillux2s_request_and_retries(tmp_path, environment, chat_server, monkeypatch):
    monkeypatch.setattr(vanillux2, "RETRY_BASE_DELAY", 0.0)
    chat_server.fail_first = 1
    agent = await make_agent(tmp_path, environment, api_base=chat_server.api_base, top_k=20, max_tokens=64)
    response = await agent._query_with_retry("hosted_vllm/fake", [{"role": "user", "content": "hi"}])
    assert response.choices[0].message.tool_calls[0].function.name == "bash"
    assert len(chat_server.bodies) == 2  # the 500, then the retry
    body = chat_server.bodies[-1]
    assert (body["model"], body["max_tokens"], body["temperature"], body["top_p"], body["top_k"]) == (
        "fake",
        64,
        0.7,
        0.95,
        20,
    )
    assert [t["function"]["name"] for t in body["tools"]] == [t["function"]["name"] for t in vanillux2.TOOL_SCHEMAS]


def _reply(*commands):
    """A chat completion whose reply calls the bash tool once per command."""
    calls = [
        {"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": c})}}
        for i, c in enumerate(commands)
    ]
    reply = json.loads(json.dumps(_CHAT_RESPONSE))
    reply["choices"][0]["message"]["tool_calls"] = calls
    return reply


async def test_a_reply_with_two_tool_calls_keeps_both_in_the_history_and_runs_the_first(
    tmp_path, environment, chat_server
):
    """The next request shows the reply as generated, both calls, then one tool result: only the first call ran.
    Vanillux2 alone would send just the first call, which splits the trial into two training samples."""
    chat_server.replies = [_reply("echo first", "echo second"), _reply(f"echo {SUBMIT_MARKER}")]
    agent = TmaxTrainingAgent(
        logs_dir=tmp_path / "logs", model_name="hosted_vllm/fake", command_timeout=2, api_base=chat_server.api_base
    )
    await agent.setup(environment)
    context = AgentContext()
    await agent.run("task", environment, context)
    assert context.metadata == {"submitted": True}
    history = chat_server.bodies[1]["messages"]
    replies = [m for m in history if m["role"] == "assistant"]
    assert [json.loads(c["function"]["arguments"])["command"] for c in replies[0]["tool_calls"]] == [
        "echo first",
        "echo second",
    ]
    results = [m for m in history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["call_0"]
    assert "first" in results[0]["content"] and "second" not in results[0]["content"]
