"""Integration tests for tools, CAPTCHA cleanup, caching, retries, agents, and pipeline."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from backend import agents, pipeline, tools
from backend.config import load_settings
from backend.resilience import TransientRequestError


def _test_settings(**overrides):
    base = load_settings(reload_env=False)
    defaults = {
        "tavily_api_key": "test-tavily-key",
        "http_backoff_base_seconds": 0.001,
        "http_backoff_max_seconds": 0.01,
        "http_jitter_max_seconds": 0.001,
        "http_min_host_interval_seconds": 0.0,
        "http_max_retries": 2,
        "tavily_max_retries": 2,
        "llm_max_retries": 2,
    }
    defaults.update(overrides)
    return replace(base, **defaults)


class FakeResponse:
    def __init__(self, status_code=200, text="", headers=None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}


class FakeSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.closed = False

    def get(self, url, timeout=None, allow_redirects=True):
        self.calls.append({"url": url, "timeout": timeout})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


class FakeTavily:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---------------------------------------------------------------------------
# Scraper & CAPTCHA Cleanup Tests
# ---------------------------------------------------------------------------
def test_scrape_url_cleans_html_and_caches_result():
    html = """
    <html>
      <head><style>body{}</style><script>alert(1)</script></head>
      <body>
        <nav>Menu</nav>
        <header>Header</header>
        <p>AI research in 2026 shows strong gains.</p>
        <p>Efficiency improved by 40 percent.</p>
        <footer>Copyright</footer>
      </body>
    </html>
    """
    session = FakeSession([FakeResponse(200, html)])
    tools.reset_tool_state(settings=_test_settings(), http_session=session)

    first = tools.fetch_and_extract_url("https://example.com/article#section")
    second = tools.fetch_and_extract_url("https://example.com/article")

    assert first["status"] == "ok"
    assert first["blocked"] is False
    assert first["cached"] is False
    assert "AI research in 2026 shows strong gains." in first["content"]
    assert "Menu" not in first["content"]
    assert "alert(1)" not in first["content"]

    # Second call is served from cache (no extra HTTP hit)
    assert second["cached"] is True
    assert second["content"] == first["content"]
    assert len(session.calls) == 1


def test_scrape_url_detects_captcha_without_retrying_and_negative_caches():
    captcha_html = """
    <html>
      <title>Just a moment...</title>
      <body>
        <div class="cf-turnstile"></div>
        <p>Verify you are human before accessing this page.</p>
      </body>
    </html>
    """
    session = FakeSession([FakeResponse(403, captcha_html, {"cf-mitigated": "challenge"})])
    tools.reset_tool_state(settings=_test_settings(), http_session=session)

    first = tools.fetch_and_extract_url("https://protected.example.com/post")
    second = tools.fetch_and_extract_url("https://protected.example.com/post")

    assert first["blocked"] is True
    assert first["status"] == "blocked_captcha"
    assert first["content"] == ""  # Never leak CAPTCHA text into LLM research context
    assert len(session.calls) == 1  # Zero retries and negative-cached on second call
    assert second["cached"] is True
    assert second["blocked"] is True


def test_scrape_url_retries_transient_429_and_503_then_succeeds():
    session = FakeSession([
        FakeResponse(429, "Rate limited", {"Retry-After": "0", "Content-Type": "text/plain"}),
        FakeResponse(503, "Temporary outage", {"Content-Type": "text/plain"}),
        FakeResponse(200, "<html><body><p>Recovered article text.</p></body></html>"),
    ])
    tools.reset_tool_state(settings=_test_settings(), http_session=session)

    res = tools.fetch_and_extract_url("https://flaky.example.com/news")
    assert res["status"] == "ok"
    assert res["content"] == "Recovered article text."
    assert len(session.calls) == 3


def test_scrape_url_rejects_invalid_scheme_and_binary_content():
    session = FakeSession([
        FakeResponse(200, "%PDF-1.7", {"Content-Type": "application/pdf"}),
    ])
    tools.reset_tool_state(settings=_test_settings(), http_session=session)

    bad_url = tools.fetch_and_extract_url("file:///etc/passwd")
    assert bad_url["status"] == "invalid_url"
    assert len(session.calls) == 0

    pdf_res = tools.fetch_and_extract_url("https://example.com/report.pdf")
    assert pdf_res["status"] == "unsupported_content_type"
    assert pdf_res["content"] == ""


def test_default_pooled_session_uses_configured_user_agent():
    tools.reset_tool_state(settings=_test_settings(http_user_agent="SynthIQ-Test/2.0"))
    session = tools.get_http_session()
    assert session.headers["User-Agent"] == "SynthIQ-Test/2.0"
    assert "Accept-Language" in session.headers


# ---------------------------------------------------------------------------
# Tavily Search Resilience Tests
# ---------------------------------------------------------------------------
def test_web_search_retries_transient_429_and_caches_results():
    tavily = FakeTavily([
        TransientRequestError("429 Too Many Requests", status_code=429),
        {
            "results": [
                {
                    "title": "Latest AI Advances 2026",
                    "url": "https://example.org/ai-2026",
                    "content": "A" * 600,
                }
            ]
        },
    ])
    tools.reset_tool_state(settings=_test_settings(tavily_snippet_chars=500), tavily_client=tavily)

    first = tools.web_search.invoke({"query": "AI advances 2026"})
    second = tools.web_search.invoke({"query": "  ai advances 2026  "})

    assert len(first) == 1
    assert first[0]["url"] == "https://example.org/ai-2026"
    assert len(first[0]["snippet"]) == 500
    assert second == first
    assert len(tavily.calls) == 2  # 1 failed 429 + 1 succeeded; third lookup came from cache


def test_web_search_raises_cleanly_when_api_key_missing():
    tools.reset_tool_state(settings=_test_settings(tavily_api_key=None))
    with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
        tools.search_web_raw("quantum computing")


# ---------------------------------------------------------------------------
# Agents & Pipeline Integration Tests
# ---------------------------------------------------------------------------
def test_language_and_fresh_query_helpers():
    assert agents.detect_language("Explain AI in Hindi") == "Hindi"
    assert agents.detect_language("Explain AI trends") == "English"
    assert "latest" in agents.make_fresh_query("Agentic AI benchmarks").lower()
    assert agents.make_fresh_query("History of neural networks") == "History of neural networks"


def test_writer_and_critic_chains_recover_from_transient_llm_429(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    attempts = {"count": 0}

    def flaky_model_fn(_prompt_value):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TransientRequestError("Mistral 429 rate limit", status_code=429)
        if attempts["count"] == 2:
            return "Mock report after 429 retry"
        return "Score: 9/10"

    agents.reset_agent_state(settings=_test_settings(), llm=RunnableLambda(flaky_model_fn))

    report = agents.writer_chain.invoke({"topic": "AI", "research": "data", "language": "english"})
    feedback = agents.critic_chain.invoke({"report": report, "language": "english"})
    assert report == "Mock report after 429 retry"
    assert feedback == "Score: 9/10"
    assert attempts["count"] == 3


def test_agent_builders_wire_tools_and_captcha_safe_prompts(monkeypatch):
    captured = []

    def fake_create_agent(*, model, tools, system_prompt):
        captured.append({"model": model, "tools": tools, "system_prompt": system_prompt})
        return SimpleNamespace(model=model, tools=tools, system_prompt=system_prompt)

    monkeypatch.setattr(agents, "_get_create_agent", lambda: fake_create_agent)
    dummy_model = object()

    search_ag = agents.build_search_agent(model=dummy_model)
    reader_ag = agents.build_reader_agent(model=dummy_model)

    assert search_ag.tools == [tools.web_search]
    assert reader_ag.tools == [tools.scrape_url]
    assert "captcha" in reader_ag.system_prompt.lower()
    assert len(captured) == 2


def test_run_research_pipeline_end_to_end_and_reader_fallback(monkeypatch):
    fake_llm = FakeListChatModel(
        responses=[
            "- Introduction\n- Key Findings\n- Conclusion\n- Sources",
            "Score: 8/10\nStrengths:\n- Clear\nAreas to improve:\n- More metrics\nOne line verdict:\n- Solid.",
        ]
    )
    agents.reset_agent_state(settings=_test_settings(), llm=fake_llm)

    class StubSearchAgent:
        def invoke(self, payload):
            return {"messages": [SimpleNamespace(content="1. https://example.com/a\nSummary: AI 2026 news")]}

    class FailingReaderAgent:
        def invoke(self, payload):
            raise RuntimeError("All target URLs blocked by CAPTCHA")

    monkeypatch.setattr(pipeline, "build_search_agent", lambda: StubSearchAgent())
    monkeypatch.setattr(pipeline, "build_reader_agent", lambda: FailingReaderAgent())

    state = pipeline.run_research_pipeline("AI agents in 2026")
    assert "AI 2026 news" in state["search_results"]
    assert state["scraped_content"] == ""  # Clean fallback without crashing
    assert "Introduction" in state["report"]
    assert "Score: 8/10" in state["feedback"]
