"""
Tests for RLM lm_query / llm_query_batched / rlm_query / rlm_query_batched.

All tests use mock callbacks — no real LLM or inference engine required.
"""

import skyrl_gym
from skyrl_gym.envs.registration import register, registry
from skyrl_gym.envs.rlm.env import BaseRLMEnv
from skyrl_gym.envs.rlm.repl import PersistentREPL

# ---------------------------------------------------------------------------
# Test subclass — BaseRLMEnv is abstract (not registered); these tests only
# need the inherited REPL / lm_callback / step-loop plumbing, so subclass with
# trivial defaults and register under a test-only id.
# ---------------------------------------------------------------------------


class _TestRLMEnv(BaseRLMEnv):
    pass


_TEST_ENV_ID = "_test_rlm"
if _TEST_ENV_ID not in registry:
    register(id=_TEST_ENV_ID, entry_point=_TestRLMEnv)


# ---------------------------------------------------------------------------
# Shared mock callbacks
# ---------------------------------------------------------------------------


def _mock_lm_callback(prompts):
    """Echo each prompt back with a prefix so tests can verify routing."""
    return [f"response:{p}" for p in prompts]


def _mock_subcall_fn(prompt, context=None):
    """Simulate a child RLM: returns a fixed string based on the prompt."""
    return f"child_result:{prompt}"


# ---------------------------------------------------------------------------
# 1. PersistentREPL — llm_query / llm_query_batched
# ---------------------------------------------------------------------------


class TestLLMQuery:
    def test_llm_query_registered_when_callback_provided(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        assert "llm_query" in repl.globals
        assert "llm_query_batched" in repl.globals
        assert "rlm_query" in repl.globals
        assert "rlm_query_batched" in repl.globals

    def test_llm_query_not_registered_without_callback(self):
        repl = PersistentREPL()
        assert "llm_query" not in repl.globals
        assert "llm_query_batched" not in repl.globals
        assert "rlm_query" not in repl.globals
        assert "rlm_query_batched" not in repl.globals

    def test_llm_query_returns_response(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        result = repl.execute("result = llm_query('hello')\nprint(result)")
        assert "response:hello" in result.stdout

    def test_llm_query_batched_returns_list(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        result = repl.execute("results = llm_query_batched(['a', 'b', 'c'])\nprint(results)")
        assert "response:a" in result.stdout
        assert "response:b" in result.stdout
        assert "response:c" in result.stdout

    def test_llm_query_batched_preserves_order(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        result = repl.execute("results = llm_query_batched(['x', 'y'])\n" "print(results[0])\n" "print(results[1])")
        lines = result.stdout.strip().splitlines()
        assert lines[0] == "response:x"
        assert lines[1] == "response:y"

    def test_llm_query_error_handling(self):
        def bad_callback(prompts):
            raise RuntimeError("inference error")

        repl = PersistentREPL(lm_callback=bad_callback)
        result = repl.execute("r = llm_query('test')\nprint(r)")
        assert "Error: LM query failed" in result.stdout

    def test_llm_query_batched_error_handling(self):
        def bad_callback(prompts):
            raise RuntimeError("batch error")

        repl = PersistentREPL(lm_callback=bad_callback)
        result = repl.execute("r = llm_query_batched(['a', 'b'])\nprint(r)")
        assert "Error: LM query failed" in result.stdout

    def test_scaffold_restored_after_overwrite_attempt(self):
        """Model code cannot permanently overwrite llm_query."""
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        repl.execute("llm_query = lambda p, m=None: 'hijacked'")
        # After execution scaffold is restored
        assert repl.globals["llm_query"] == repl._llm_query


# ---------------------------------------------------------------------------
# 2. PersistentREPL — rlm_query / rlm_query_batched
# ---------------------------------------------------------------------------


class TestRLMQuery:
    def test_rlm_query_uses_subcall_fn_when_provided(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=_mock_subcall_fn)
        result = repl.execute("r = rlm_query('do subtask')\nprint(r)")
        assert "child_result:do subtask" in result.stdout

    def test_rlm_query_falls_back_to_llm_query_without_subcall_fn(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        result = repl.execute("r = rlm_query('fallback prompt')\nprint(r)")
        assert "response:fallback prompt" in result.stdout

    def test_rlm_query_batched_uses_subcall_fn(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=_mock_subcall_fn)
        result = repl.execute("results = rlm_query_batched(['p1', 'p2'])\n" "print(results[0])\n" "print(results[1])")
        assert "child_result:p1" in result.stdout
        assert "child_result:p2" in result.stdout

    def test_rlm_query_batched_falls_back_to_llm_query_batched(self):
        repl = PersistentREPL(lm_callback=_mock_lm_callback)
        result = repl.execute("results = rlm_query_batched(['p1', 'p2'])\n" "print(results[0])\n" "print(results[1])")
        assert "response:p1" in result.stdout
        assert "response:p2" in result.stdout

    def test_rlm_query_batched_preserves_order(self):
        """Results must come back in the same order as input prompts."""
        import time

        call_order = []

        def ordered_subcall(prompt, context=None):
            call_order.append(prompt)
            # Introduce artificial delay for first prompt to expose ordering bugs
            if prompt == "first":
                time.sleep(0.05)
            return f"result:{prompt}"

        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=ordered_subcall)
        result = repl.execute(
            "results = rlm_query_batched(['first', 'second', 'third'])\n" "for r in results:\n" "    print(r)"
        )
        lines = result.stdout.strip().splitlines()
        assert lines == ["result:first", "result:second", "result:third"]

    def test_rlm_query_single_prompt_no_threadpool(self):
        """Single-element list takes the sequential path (len <= 1)."""
        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=_mock_subcall_fn)
        result = repl.execute("r = rlm_query_batched(['solo'])\nprint(r[0])")
        assert "child_result:solo" in result.stdout

    def test_rlm_query_batched_partial_failure(self):
        """A failing subcall for one prompt should not crash the others."""
        call_count = {"n": 0}

        def flaky_subcall(prompt, context=None):
            call_count["n"] += 1
            if prompt == "bad":
                raise ValueError("intentional failure")
            return f"ok:{prompt}"

        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=flaky_subcall)
        result = repl.execute(
            "results = rlm_query_batched(['good', 'bad', 'also_good'])\n" "print(results[0])\n" "print(results[2])"
        )
        assert "ok:good" in result.stdout
        assert "ok:also_good" in result.stdout

    def test_rlm_query_error_handling(self):
        def bad_subcall(prompt, context=None):
            raise RuntimeError("subcall exploded")

        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=bad_subcall)
        result = repl.execute("r = rlm_query('oops')\nprint(r)")
        assert "Error: RLM query failed" in result.stdout


# ---------------------------------------------------------------------------
# 3. RLMEnv integration
# ---------------------------------------------------------------------------


class TestRLMEnvWithLMCallback:
    def _make_env(self, lm_callback=None, subcall_fn=None):
        extras = {
            "reward_spec": {"ground_truth": "Paris"},
            "max_turns": 5,
            "extra_info": {"context_text": "The capital of France is Paris."},
        }
        if lm_callback is not None:
            extras["lm_callback"] = lm_callback
        if subcall_fn is not None:
            extras["subcall_fn"] = subcall_fn
        return skyrl_gym.make(_TEST_ENV_ID, extras=extras)

    def test_env_init_without_callback(self):
        env = self._make_env()
        prompt = [{"role": "user", "content": "What is the capital of France?"}]
        messages, _ = env.init(prompt)
        assert any(m["role"] == "system" for m in messages)
        # llm_query should NOT appear in the system prompt
        system_content = next(m["content"] for m in messages if m["role"] == "system")
        assert "llm_query" not in system_content

    def test_env_init_with_callback_updates_system_prompt(self):
        env = self._make_env(lm_callback=_mock_lm_callback)
        prompt = [{"role": "user", "content": "What is the capital of France?"}]
        messages, _ = env.init(prompt)
        system_content = next(m["content"] for m in messages if m["role"] == "system")
        assert "llm_query" in system_content
        assert "llm_query_batched" in system_content
        assert "rlm_query" in system_content
        assert "rlm_query_batched" in system_content

    def test_step_with_llm_query_in_repl(self):
        env = self._make_env(lm_callback=_mock_lm_callback)
        prompt = [{"role": "user", "content": "What is the capital?"}]
        env.init(prompt)

        action = (
            "Let me ask the LM.\n\n"
            "```repl\n"
            "answer = llm_query('What is the capital of France?')\n"
            "print(answer)\n"
            "```"
        )
        step_out = env.step(action)
        # The REPL output should contain the mock callback's response
        obs_text = " ".join(o["content"] for o in step_out["observations"])
        assert "response:What is the capital of France?" in obs_text
        assert step_out["done"] is False

    def test_step_with_llm_query_batched_in_repl(self):
        env = self._make_env(lm_callback=_mock_lm_callback)
        prompt = [{"role": "user", "content": "Multi question"}]
        env.init(prompt)

        action = "```repl\n" "results = llm_query_batched(['q1', 'q2'])\n" "print(results)\n" "```"
        step_out = env.step(action)
        obs_text = " ".join(o["content"] for o in step_out["observations"])
        assert "response:q1" in obs_text
        assert "response:q2" in obs_text

    def test_step_with_rlm_query_uses_subcall_fn(self):
        env = self._make_env(lm_callback=_mock_lm_callback, subcall_fn=_mock_subcall_fn)
        prompt = [{"role": "user", "content": "Deep question"}]
        env.init(prompt)

        action = "```repl\n" "r = rlm_query('solve this subtask')\n" "print(r)\n" "```"
        step_out = env.step(action)
        obs_text = " ".join(o["content"] for o in step_out["observations"])
        assert "child_result:solve this subtask" in obs_text

    def test_step_with_rlm_query_falls_back_without_subcall_fn(self):
        env = self._make_env(lm_callback=_mock_lm_callback)
        prompt = [{"role": "user", "content": "question"}]
        env.init(prompt)

        action = "```repl\n" "r = rlm_query('fallback')\n" "print(r)\n" "```"
        step_out = env.step(action)
        obs_text = " ".join(o["content"] for o in step_out["observations"])
        assert "response:fallback" in obs_text

    def test_llm_query_not_available_without_callback(self):
        """Without lm_callback, calling llm_query in the REPL raises a NameError."""
        env = self._make_env()
        prompt = [{"role": "user", "content": "question"}]
        env.init(prompt)

        action = "```repl\n" "r = llm_query('test')\n" "```"
        step_out = env.step(action)
        obs_text = " ".join(o["content"] for o in step_out["observations"])
        assert "NameError" in obs_text or "name 'llm_query' is not defined" in obs_text


# ---------------------------------------------------------------------------
# 4. PersistentREPL — thread-local stdio isolation and sub-second timeouts
# ---------------------------------------------------------------------------


class TestPersistentREPLThreadSafetyAndTimeout:
    def test_concurrent_non_lifo_threads_do_not_cross_talk_or_hijack_stdio(self):
        import io
        import sys
        import threading
        from contextlib import redirect_stderr, redirect_stdout

        a_started = threading.Event()
        b_started = threading.Event()
        a_done = threading.Event()

        def _sync_a():
            a_started.set()
            assert b_started.wait(timeout=5)

        def _sync_b():
            b_started.set()
            assert a_done.wait(timeout=5)

        def _write_err(msg):
            sys.stderr.write(msg)

        repl_a = PersistentREPL(custom_tools={"sync_a": _sync_a, "write_err": _write_err})
        repl_b = PersistentREPL(custom_tools={"sync_b": _sync_b, "write_err": _write_err})
        results = {}

        def _run_a():
            results["a"] = repl_a.execute(
                "print('A1')\n" "write_err('ERR_A1\\n')\n" "sync_a()\n" "print('A2')\n" "FINAL_VAR('missing_a')\n"
            )
            a_done.set()

        def _run_b():
            assert a_started.wait(timeout=5)
            results["b"] = repl_b.execute(
                "print('B1')\n" "write_err('ERR_B1\\n')\n" "sync_b()\n" "print('B2')\n" "write_err('ERR_B2\\n')\n"
            )

        outer_out = io.StringIO()
        outer_err = io.StringIO()
        with redirect_stdout(outer_out), redirect_stderr(outer_err):
            t_a = threading.Thread(target=_run_a)
            t_b = threading.Thread(target=_run_b)
            t_a.start()
            t_b.start()
            t_a.join(timeout=10)
            t_b.join(timeout=10)
            assert not t_a.is_alive() and not t_b.is_alive()

            # After non-LIFO exit, writes outside REPL must still reach outer streams.
            print("OUTER_OK")
            sys.stderr.write("OUTER_ERR_OK\n")

        assert "A1\nA2\n" in results["a"].stdout
        assert "Variable 'missing_a' not found" in results["a"].stdout
        assert "B1" not in results["a"].stdout
        assert "B2" not in results["a"].stdout
        assert results["a"].stderr == "ERR_A1\n"

        assert results["b"].stdout == "B1\nB2\n"
        assert results["b"].stderr == "ERR_B1\nERR_B2\n"
        assert "A1" not in results["b"].stdout
        assert "A2" not in results["b"].stdout

        assert outer_out.getvalue() == "OUTER_OK\n"
        assert outer_err.getvalue() == "OUTER_ERR_OK\n"

    def test_concurrent_stress_no_stdio_leakage(self):
        from concurrent.futures import ThreadPoolExecutor

        def _worker(worker_id: int):
            repl = PersistentREPL()
            for step in range(15):
                token = f"w{worker_id}-s{step}"
                res = repl.execute(f"print('{token}')")
                assert res.stdout == f"{token}\n", f"Expected {token!r}, got {res.stdout!r}"
                assert res.stderr == ""

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(_worker, i) for i in range(8)]
            for f in futures:
                f.result(timeout=15)

    def test_timed_out_daemon_thread_does_not_leak_into_other_repls(self):
        import io
        import threading
        from contextlib import redirect_stdout

        release_late = threading.Event()
        late_done = threading.Event()

        def _slow_then_print():
            release_late.wait(timeout=5)
            print("LATE_DAEMON_OUTPUT")
            late_done.set()

        repl_slow = PersistentREPL(timeout=0.05, custom_tools={"slow_then_print": _slow_then_print})
        repl_fast = PersistentREPL(timeout=2.0)

        slow_result = {}

        def _run_slow_in_non_main_thread():
            slow_result["res"] = repl_slow.execute("slow_then_print()")

        outer = io.StringIO()
        with redirect_stdout(outer):
            t = threading.Thread(target=_run_slow_in_non_main_thread)
            t.start()
            t.join(timeout=5)
            assert not t.is_alive()
            assert "Timeout after" in slow_result["res"].stderr

            release_late.set()
            assert late_done.wait(timeout=5)
            fast_res = repl_fast.execute("print('FAST_OK')")
            print("OUTER_CLEAN")

        assert fast_res.stdout == "FAST_OK\n"
        assert "LATE_DAEMON_OUTPUT" not in fast_res.stdout
        assert outer.getvalue() == "OUTER_CLEAN\n"

    def test_subsecond_timeout_on_main_thread_triggers_sigalrm(self):
        import time

        repl = PersistentREPL(timeout=0.1)
        start = time.monotonic()
        res = repl.execute("while True:\n    pass")
        elapsed = time.monotonic() - start
        assert "Timeout after" in res.stderr
        assert elapsed < 1.0

    def test_outer_itimer_preserved_after_sigalrm_execute(self):
        import signal
        import time

        if not (hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")):
            return

        fired = []
        old_handler = signal.signal(signal.SIGALRM, lambda *_: fired.append(time.monotonic()))
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.3)
            repl = PersistentREPL(timeout=2.0)
            res = repl.execute("print('fast')")
            assert res.stdout == "fast\n"

            deadline = time.monotonic() + 1.0
            while not fired and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(fired) == 1
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_capsys_and_nested_rlm_query_child_repl(self, capsys):
        def _child_subcall(prompt, context=None):
            child = PersistentREPL()
            child_res = child.execute(f"print('child:{prompt}')")
            return child_res.stdout.strip()

        print("before")
        repl = PersistentREPL(lm_callback=_mock_lm_callback, subcall_fn=_child_subcall)
        res = repl.execute(
            "print('parent_start')\n" "out = rlm_query_batched(['x', 'y'])\n" "print('parent_end', out)\n"
        )
        print("after")

        captured = capsys.readouterr()
        assert captured.out == "before\nafter\n"
        assert "parent_start\n" in res.stdout
        assert "parent_end ['child:x', 'child:y']\n" in res.stdout
        assert "child:x\n" not in res.stdout
