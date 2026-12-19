"""Offline tests for the Keenable search tool (no key or network needed).

The modules are loaded straight from their files so the test doesn't need the
full skyrl_agent install; `litellm` is stubbed only if it isn't installed.

    cd skyrl-agent && pytest tests/test_keenable_search_engine.py
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

PKG = Path(__file__).resolve().parents[1] / "skyrl_agent"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PKG / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mods():
    saved = dict(sys.modules)
    try:
        import litellm  # noqa: F401
    except ImportError:
        lit = types.ModuleType("litellm")
        lit.ChatCompletionToolParam = dict
        lit.ChatCompletionToolParamFunctionChunk = dict
        sys.modules["litellm"] = lit
    for pkg in ("skyrl_agent", "skyrl_agent.tools", "skyrl_agent.tasks"):
        m = types.ModuleType(pkg)
        m.__path__ = []
        sys.modules[pkg] = m
    base = _load("skyrl_agent.tools.base", "tools/base.py")
    out = types.SimpleNamespace(
        base=base,
        keenable=_load("skyrl_agent.tools.keenable_search_engine", "tools/keenable_search_engine.py"),
        serper=_load("skyrl_agent.tools.search_engine", "tools/search_engine.py"),
        task=(
            _load("skyrl_agent.tasks.base", "tasks/base.py"),
            _load("skyrl_agent.tasks.web_research_task", "tasks/web_research_task.py"),
        )[1],
    )
    yield out
    sys.modules.clear()
    sys.modules.update(saved)


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


def test_registered(mods):
    assert mods.base.TOOL_REGISTRY["keenable_search_engine"] is mods.keenable.KeenableSearchEngine
    assert mods.base.TOOL_REGISTRY["search_engine"] is mods.serper.SearchEngine


def test_keys_checked_at_construction(mods, monkeypatch):
    # Importing the tools (done by the fixture) needs no key; each tool asks for its own.
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_SEARCH_KEY", raising=False)
    with pytest.raises(ValueError, match="KEENABLE_API_KEY"):
        mods.keenable.KeenableSearchEngine()
    with pytest.raises(ValueError, match="GOOGLE_SEARCH_KEY"):
        mods.serper.SearchEngine()
    monkeypatch.setenv("GOOGLE_SEARCH_KEY", "g")
    assert mods.serper.SearchEngine().google_search_key == "g"


def test_request_and_formatting(mods, monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "k-test")
    tool = mods.keenable.KeenableSearchEngine()
    body = {
        "results": [
            {"title": "Python", "url": "https://python.org", "snippet": "The language"},
            {"title": "Leak", "url": "https://huggingface.co/x", "snippet": "dataset"},
            {"title": "GPQA answers", "url": "https://example.com/a", "snippet": "gpqa"},
        ]
    }
    with mock.patch.object(mods.keenable.requests, "post", return_value=_Resp(200, body)) as post:
        out = tool.call({"query": ["python"]})
    args, kwargs = post.call_args
    assert args[0] == "https://api.keenable.ai/v1/search"
    assert kwargs["headers"]["X-API-Key"] == "k-test"
    payload = json.loads(kwargs["data"])
    assert payload["query"] == "python"
    assert payload["max_results"] == 10
    assert "huggingface.co" in payload["exclude_domains"]
    res = out["results"]
    assert "1. [Python](https://python.org)" in res
    assert "found 1 results" in res
    assert "huggingface" not in res and "GPQA" not in res


def test_batch(mods, monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "k")
    tool = mods.keenable.KeenableSearchEngine()
    with mock.patch.object(mods.keenable.requests, "post", return_value=_Resp(200, {"results": []})) as post:
        out = tool.call('{"query": ["a", "b"]}')
    assert post.call_count == 2
    assert out["results"].count("found 0 results") == 2


def test_http_error_and_missing_query(mods, monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "k")
    tool = mods.keenable.KeenableSearchEngine()
    with mock.patch.object(mods.keenable.requests, "post", return_value=_Resp(402, {"error": "balance"})):
        assert tool.call({"query": ["x"]})["results"].startswith("Search API error: 402")
    assert "error" in tool.call({})


def test_web_research_prompt_names_selected_tool(mods, monkeypatch):
    task = mods.task.WebResearchTask
    monkeypatch.delenv("SKYAGENT_SEARCH_TOOL", raising=False)
    default = task.get_instruction({"prompt": "q"})[0]["content"]
    assert "Use search_engine to find relevant sources." in default
    assert "keenable" not in default
    monkeypatch.setenv("SKYAGENT_SEARCH_TOOL", "keenable_search_engine")
    picked = task.get_instruction({"prompt": "q"})[0]["content"]
    assert picked == default.replace("search_engine", "keenable_search_engine")
