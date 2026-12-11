"""Vanillux2 with Tmax's training-time command limits, for harbor_skycap.

Tmax's training environment (`open_instruct/environments/swerl_vanillux_sandbox.py:65-114`) runs each bash command
detached in its own session with stdin from /dev/null, its output in hidden files and a 2 GiB address-space limit,
and ends the rollout at reward 0 when a command hits its deadline. Vanillux2 as published sends the command through
Harbor's exec directly, so on Daytona a command that backgrounds a process (`python server.py &`) holds the exec
open until the agent timeout, and a command timeout only ends that one action.

`TmaxTrainingAgent` ports that wrapper and adds the two reports core harbor_skycap reads:

- Each command runs under `_command_script`: `setsid`, stdin /dev/null, output to files under Vanillux2's state dir,
  `ulimit -v` (`command_memory_limit_kb`, 2 GiB), OpenBLAS/OpenMP/MKL threads capped at the sandbox's CPU quota
  (`limit_command_threads`; see `_thread_limit_lines`), and a watchdog in the script itself that kills the command's
  process group at `command_timeout` (TERM, then KILL after 1 s) and returns what the command printed so far, after
  Tmax's `Command timed out after <n>s.` line on stderr. The deadline is enforced here rather than by the backend
  because Daytona's `timeout <n> bash -c ...` signals only the outer shell; Harbor's exec timeout is kept as a
  safety net `_BACKEND_GRACE_SEC` later.
- With `end_on_command_timeout` (default), a command timeout ends the run, unsubmitted, as in Tmax's training.
- `run` reports `context.metadata["submitted"]`: true when the run stopped on the submit marker, in the command
  (Vanillux2's `done` action) or its output. Use with `generator.require_submission=true`.
- LLM calls go through `litellm.acompletion` instead of Vanillux2's `asyncio.to_thread(litellm.completion)`. Harbor
  runs every trial on the trainer's event loop, whose default executor has 32 threads: with the published call, at
  most 32 LLM calls are in flight across all trials, and each weight sync stalls until the vllm-router's 1800 s
  timeout when it pauses the engines with all 32 threads inside a call. A cancelled trial also closes its request,
  so vLLM stops generating it.
- A reply that calls more than one tool keeps all its calls in the history; only the first runs, as in both
  Vanillux2 and Tmax's training. Vanillux2 also deletes the other calls from the history, which changes the
  reply's tokens on the next request and splits the trial into two training samples (`_restore_generated_tool_calls`).

Kwargs (Harbor's `agent.kwargs`): Vanillux2's, plus `end_on_command_timeout: bool = True`,
`command_memory_limit_kb: int | None = 2097152` (None or 0 disables the limit) and `limit_command_threads: bool = True`.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import uuid
from copy import deepcopy
from typing import Any

import litellm
import Vanillux2Agent.agent as vanillux2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from rl_data.generator.sample_solutions import SUBMIT_MARKER
from Vanillux2Agent.agent import Vanillux2Agent, _CommandResult

_BACKEND_GRACE_SEC = 30
_TIMEOUT_EXIT_CODE = 124
_DEFAULT_MEMORY_LIMIT_KB = 2 * 1024 * 1024
_CGROUP_ROOT = "/sys/fs/cgroup"


class _CommandTimedOut(Exception):
    pass


def _thread_limit_lines(cgroup_root: str) -> str:
    """Shell lines that cap OpenBLAS, OpenMP and MKL threads at the sandbox's CPU quota (cgroup v2 `cpu.max`, else
    v1 `cfs_quota_us / cfs_period_us`, rounded up), unless the command's environment already sets them.

    A Daytona sandbox gets 2 CPUs but reports the host's 48-96, and threaded libraries size their pools from that:
    OpenBLAS reserves ~40 MiB of address space per thread, so under the 2 GiB `ulimit -v` an `import numpy` or
    `import pandas` fails (`pthread_create failed for thread 45 of 48`) or hangs until the command deadline, which
    ends the run at reward 0. That was 49% of the zero rewards of the GLM-5.3-Flash runs (2026-12-10)."""
    q = shlex.quote
    return f"""_vx_cpus=""
if read -r _vx_q _vx_p 2>/dev/null < {q(cgroup_root + "/cpu.max")} && [ "$_vx_q" != max ]; then
    _vx_cpus=$(( (_vx_q + _vx_p - 1) / _vx_p ))
elif read -r _vx_q 2>/dev/null < {q(cgroup_root + "/cpu/cpu.cfs_quota_us")} && [ "$_vx_q" -gt 0 ] \\
        && read -r _vx_p 2>/dev/null < {q(cgroup_root + "/cpu/cpu.cfs_period_us")}; then
    _vx_cpus=$(( (_vx_q + _vx_p - 1) / _vx_p ))
fi
if [ -n "$_vx_cpus" ]; then
    export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-$_vx_cpus}}" OMP_NUM_THREADS="${{OMP_NUM_THREADS:-$_vx_cpus}}" \\
        MKL_NUM_THREADS="${{MKL_NUM_THREADS:-$_vx_cpus}}"
fi
"""


def _command_script(
    inner: str,
    *,
    deadline_sec: int,
    memory_limit_kb: int | None,
    state_dir: str,
    marker: str,
    limit_threads: bool = True,
    cgroup_root: str = _CGROUP_ROOT,
) -> str:
    """The bash script one command runs as. Exit code: the command's, or 124 without `marker` when the watchdog or
    a signal to this script ended it. `marker` is written only when the command itself exited 124."""
    q = shlex.quote
    ulimit = f"ulimit -v {int(memory_limit_kb)} 2>/dev/null || true\n" if memory_limit_kb else ""
    threads = _thread_limit_lines(cgroup_root) if limit_threads else ""
    return f"""mkdir -p {q(state_dir)} 2>/dev/null
_vx_out="$(mktemp {q(state_dir)}/.out.XXXXXX)" && _vx_err="$(mktemp {q(state_dir)}/.err.XXXXXX)" || exit 125
_vx_pid=""
_vx_dog=""
_vx_kill_group() {{
    kill -"$1" -- "-$2" 2>/dev/null || kill -"$1" "$2" 2>/dev/null || true
}}
_vx_collect() {{
    cat "$_vx_out"
    cat "$_vx_err" >&2
    rm -f "$_vx_out" "$_vx_err"
}}
_vx_cancel() {{
    trap '' HUP INT TERM USR1
    [ -n "$_vx_dog" ] && {{ _vx_kill_group KILL "$_vx_dog"; wait "$_vx_dog"; }} 2>/dev/null
    if [ -n "$_vx_pid" ]; then
        # The command runs in its own session; this reaches the children it started, servers included.
        _vx_kill_group TERM "$_vx_pid"
        sleep 1
        _vx_kill_group KILL "$_vx_pid"
        wait "$_vx_pid" 2>/dev/null
    fi
    [ "$1" = {_TIMEOUT_EXIT_CODE} ] && printf 'Command timed out after %ss.\\n' {int(deadline_sec)} >&2
    _vx_collect
    exit "$1"
}}
trap '_vx_cancel {_TIMEOUT_EXIT_CODE}' USR1
trap '_vx_cancel 129' HUP
trap '_vx_cancel 130' INT
trap '_vx_cancel 143' TERM
# Output to files, so a backgrounded child holds a file, not the exec's pipe, and the exec returns.
(
trap - HUP INT QUIT TERM USR1
{threads}{ulimit}if command -v setsid >/dev/null 2>&1; then exec setsid bash -c {q(inner)}; fi
exec bash -c {q(inner)}
) >"$_vx_out" 2>"$_vx_err" </dev/null &
_vx_pid=$!
_vx_self=$$
(
trap - HUP INT QUIT TERM USR1
if command -v setsid >/dev/null 2>&1; then
    exec setsid bash -c "sleep {int(deadline_sec)}; kill -USR1 $_vx_self"
fi
exec bash -c "sleep {int(deadline_sec)}; kill -USR1 $_vx_self"
) >/dev/null 2>&1 </dev/null &
_vx_dog=$!
wait "$_vx_pid"
_vx_ec=$?
trap '' USR1
# Reap the killed watchdog quietly: bash otherwise appends "<pid> Killed ( ... sleep <n>; kill -USR1 ... )" to the
# stderr of every command the model sees.
{{ _vx_kill_group KILL "$_vx_dog"; wait "$_vx_dog"; }} 2>/dev/null
trap - HUP INT TERM
[ "$_vx_ec" -eq {_TIMEOUT_EXIT_CODE} ] && printf '{_TIMEOUT_EXIT_CODE}\\n' > {q(marker)}
_vx_collect
exit "$_vx_ec"
"""


class TmaxTrainingAgent(Vanillux2Agent):
    """Vanillux2 with Tmax's training-time command limits; reports `context.metadata["submitted"]`."""

    @staticmethod
    def name() -> str:
        return "tmax-training-agent"

    def version(self) -> str:
        return f"{super().version()}+tmax-training"

    def __init__(
        self,
        *args: Any,
        end_on_command_timeout: bool = True,
        command_memory_limit_kb: int | None = _DEFAULT_MEMORY_LIMIT_KB,
        limit_command_threads: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.end_on_command_timeout = end_on_command_timeout
        self.command_memory_limit_kb = command_memory_limit_kb
        self.limit_command_threads = limit_command_threads
        self._submitted = False
        # Tool calls of replies that called more than one tool, by the first call's id (see
        # `_restore_generated_tool_calls`).
        self._generated_tool_calls: dict[str, list[dict[str, Any]]] = {}

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self._submitted = False
        self._generated_tool_calls = {}
        try:
            await super().run(instruction, environment, context)
        except _CommandTimedOut:
            pass
        finally:
            context.metadata = {**(context.metadata or {}), "submitted": self._submitted}

    async def _query_with_retry(self, model: str, messages: list[dict[str, Any]]) -> Any:
        """Vanillux2's `_query_with_retry`, with `litellm.acompletion` in place of
        `asyncio.to_thread(litellm.completion)` (see the module docstring). Request, retries and timeouts are
        Vanillux2's, with its constants read from its module. The history keeps every tool call a reply made
        (`_restore_generated_tool_calls`)."""
        self._restore_generated_tool_calls(messages)
        api_base = self.api_base or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
        tool_schemas = deepcopy(vanillux2.TOOL_SCHEMAS)
        if self.persistent_bash:
            tool_schemas[0]["function"]["description"] = (
                "Execute a bash command in a persistent shell. "
                "Working directory and environment variables are preserved between calls."
            )
        for attempt in range(1, vanillux2.MAX_RETRIES + 1):
            try:
                llm_timeout = vanillux2.LLM_TIMEOUT_SECONDS
                completion_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "tools": tool_schemas,
                    "max_tokens": self.max_tokens,
                    "api_base": api_base,
                    "timeout": llm_timeout,
                    "request_timeout": llm_timeout,
                    "num_retries": 0,
                }
                if self.temperature is not None:
                    completion_kwargs["temperature"] = self.temperature
                if self.top_p is not None and not (model.startswith("anthropic/") and self.temperature is not None):
                    completion_kwargs["top_p"] = self.top_p
                if self.top_k is not None:
                    completion_kwargs.setdefault("extra_body", {})["top_k"] = self.top_k
                response = await asyncio.wait_for(
                    litellm.acompletion(**completion_kwargs),
                    timeout=llm_timeout + vanillux2.LLM_OUTER_TIMEOUT_BUFFER_SECONDS,
                )
                self._remember_generated_tool_calls(response)
                return response
            except vanillux2.ABORT_EXCEPTIONS:
                raise
            except Exception as exc:
                if attempt == vanillux2.MAX_RETRIES:
                    vanillux2.logger.error("Max retries reached: %s: %s", type(exc).__name__, exc)
                    raise
                delay = vanillux2.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                vanillux2.logger.warning(
                    "Retry %s/%s after %s: %s (waiting %.0fs)",
                    attempt,
                    vanillux2.MAX_RETRIES,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

    def _remember_generated_tool_calls(self, response: Any) -> None:
        """Keep the tool calls of a reply that called more than one tool, before Vanillux2 drops all but the first."""
        try:
            calls = response.choices[0].message.model_dump().get("tool_calls") or []
        except (AttributeError, IndexError, TypeError):
            return
        if len(calls) > 1 and calls[0].get("id"):
            self._generated_tool_calls[calls[0]["id"]] = calls

    def _restore_generated_tool_calls(self, messages: list[dict[str, Any]]) -> None:
        """Put back the tool calls Vanillux2 dropped from replies in `messages`, in place.

        Vanillux2 runs only a reply's first tool call and also deletes the others from the history
        (`msg["tool_calls"][:1]`). Tmax's training keeps the generated tokens as they are and runs only the first
        call (`open_instruct/vllm_utils.py`, `tool_calls[:1]` for swerl_vanillux_sandbox), so the model sees its
        own reply. Deleting the calls also changes the reply's tokens when the history is rendered again, so
        skycap cannot extend the earlier sample and starts a second one: GLM-5.3-Flash often calls two tools in its
        first reply, and 86% of its trials became two training samples. Restoring the calls keeps the reply as
        generated, followed by the one tool result Vanillux2 produced."""
        if not self._generated_tool_calls:
            return
        for message in messages:
            if message.get("role") != "assistant":
                continue
            calls = message.get("tool_calls") or []
            if len(calls) == 1 and calls[0].get("id") in self._generated_tool_calls:
                message["tool_calls"] = self._generated_tool_calls[calls[0]["id"]]

    async def _execute_bash(self, command: str, environment: BaseEnvironment) -> _CommandResult:
        state_dir = vanillux2._STATE_DIR
        marker = f"{state_dir}/.exit124.{uuid.uuid4().hex}"
        script = _command_script(
            self._wrap_command(command),
            deadline_sec=self.command_timeout,
            memory_limit_kb=self.command_memory_limit_kb,
            state_dir=state_dir,
            marker=marker,
            limit_threads=self.limit_command_threads,
            cgroup_root=_CGROUP_ROOT,
        )
        result = await environment.exec(command=script, timeout_sec=self.command_timeout + _BACKEND_GRACE_SEC)
        timed_out = False
        if result.return_code == _TIMEOUT_EXIT_CODE:
            probe = await environment.exec(
                command=f"if [ -f {shlex.quote(marker)} ]; then cat {shlex.quote(marker)}; rm -f {shlex.quote(marker)}; fi",
                timeout_sec=10,
            )
            if probe.return_code != 0:
                raise RuntimeError(
                    f"Could not inspect command completion status (probe exit_code={probe.return_code})."
                )
            timed_out = (probe.stdout or "").strip() != str(_TIMEOUT_EXIT_CODE)
        output = _CommandResult(result.stdout, result.stderr, result.return_code, timed_out)
        if timed_out and self.end_on_command_timeout:
            raise _CommandTimedOut  # before the submit check, as Tmax's environment orders them
        if SUBMIT_MARKER in command or SUBMIT_MARKER in (output.stdout or "") + (output.stderr or ""):
            self._submitted = True
        return output
