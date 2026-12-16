"""LangChain agent definitions and resilient LLM invocation helpers for SynthIQ."""

from __future__ import annotations

from datetime import datetime
import logging
import threading
from typing import Any, Callable, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings, get_settings
from .resilience import (
    ConcurrencyLimiter,
    RetryConfig,
    TokenBucketRateLimiter,
    retry_with_backoff,
)
from .tools import scrape_url, web_search

logger = logging.getLogger(__name__)


class _AgentRuntime:
    """Lazy-initialized runtime for LLM client, rate limiter, and concurrency guard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.settings: Optional[Settings] = None
        self.llm: Optional[Any] = None
        self.llm_limiter: Optional[TokenBucketRateLimiter] = None
        self.llm_concurrency: Optional[ConcurrencyLimiter] = None

    def ensure_initialized(self, settings: Optional[Settings] = None) -> None:
        if self.settings is not None and settings is None:
            return
        with self._lock:
            if self.settings is not None and settings is None:
                return
            cfg = settings or get_settings()
            self.settings = cfg
            self.llm_limiter = TokenBucketRateLimiter(rate_per_minute=cfg.llm_rpm)
            self.llm_concurrency = ConcurrencyLimiter(max_concurrency=cfg.llm_max_concurrency)

    def get_llm(self) -> Any:
        self.ensure_initialized()
        with self._lock:
            if self.llm is None:
                assert self.settings is not None
                from langchain_mistralai import ChatMistralAI

                self.llm = ChatMistralAI(
                    model=self.settings.mistral_model,
                    temperature=self.settings.mistral_temperature,
                )
            return self.llm

    def reset(self, settings: Optional[Settings] = None, llm: Optional[Any] = None) -> None:
        with self._lock:
            self.settings = None
            self.llm = llm
        self.ensure_initialized(settings=settings)


_agent_runtime = _AgentRuntime()


def reset_agent_state(
    settings: Optional[Settings] = None,
    llm: Optional[Any] = None,
) -> None:
    """Reset cached LLM client and rate limiters (primarily for tests)."""
    _agent_runtime.reset(settings=settings, llm=llm)


def get_llm() -> Any:
    """Return the lazily instantiated ChatMistralAI client."""
    return _agent_runtime.get_llm()


def invoke_with_resilience(fn: Callable[[], Any]) -> Any:
    """Execute an LLM or agent call under rate limiting, concurrency bounds, and backoff."""
    _agent_runtime.ensure_initialized()
    assert _agent_runtime.settings is not None
    assert _agent_runtime.llm_limiter is not None
    assert _agent_runtime.llm_concurrency is not None

    cfg = _agent_runtime.settings
    retry_cfg = RetryConfig(
        max_retries=cfg.llm_max_retries,
        base_delay=cfg.http_backoff_base_seconds,
        max_delay=cfg.http_backoff_max_seconds,
        jitter_max=cfg.http_jitter_max_seconds,
    )

    def _run() -> Any:
        _agent_runtime.llm_limiter.acquire(blocking=True)
        with _agent_runtime.llm_concurrency.limit(blocking=True):
            return fn()

    return retry_with_backoff(_run, config=retry_cfg)


def detect_language(query: str) -> str:
    """Detect whether the user requested Hindi or English output."""
    q = (query or "").lower()
    if "hindi" in q or "हिंदी" in q:
        return "Hindi"
    return "English"


def make_fresh_query(query: str) -> str:
    """Append freshness year hint unless the user explicitly asks for historical data."""
    current_year = datetime.now().year
    lowered = (query or "").lower()

    if any(
        word in lowered
        for word in ["history", "evolution", "past", "timeline", "201", "2020", "2021", "2022", "2023"]
    ):
        return query

    return f"{query} latest {current_year}"


def _get_create_agent() -> Callable[..., Any]:
    from langchain.agents import create_agent

    return create_agent


def build_search_agent(model: Optional[Any] = None) -> Any:
    """Build the search agent backed by the rate-limited `web_search` tool."""
    create_agent = _get_create_agent()
    return create_agent(
        model=model or get_llm(),
        tools=[web_search],
        system_prompt=(
            "Search ONLY for latest information (2025-2026).\n"
            "Avoid outdated sources.\n"
            "Return best relevant URLs and summarize the key search snippets clearly."
        ),
    )


def build_reader_agent(model: Optional[Any] = None) -> Any:
    """Build the reader agent backed by the CAPTCHA-aware `scrape_url` tool."""
    create_agent = _get_create_agent()
    return create_agent(
        model=model or get_llm(),
        tools=[scrape_url],
        system_prompt=(
            "You are a strict content extractor.\n\n"
            "RULES:\n"
            "- Extract ONLY 2025-2026 data\n"
            "- Ignore anything older than 2025\n"
            "- If a URL returns blocked/CAPTCHA status, skip it immediately and rely on other accessible URLs or search snippets\n"
            "- If mixed content -> extract only latest part\n"
            "- Keep it factual and concise\n"
        ),
    )


writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an extremely strict research writer.

CRITICAL RULES:

1. Use ONLY provided research data
2. Use ONLY 2025–2026 information
3. Ignore older data completely
4. If latest data not available → say:
   "No recent data available in provided sources."
5. Do NOT hallucinate
6. Write in {language}
""",
    ),
    (
        "human",
        """
Topic:
{topic}

Research Data:
{research}

FORMAT:
- Introduction
- Key Findings (min 3)
- Conclusion
- Sources
""",
    ),
])


critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a strict evaluator.

RULES:
- Evaluate ONLY based on given report
- Do NOT use external knowledge
- Respond in {language}
""",
    ),
    (
        "human",
        """
Review:

{report}

Return:

Score: X/10

Strengths:
- ...
- ...

Areas to improve:
- ...
- ...

One line verdict:
- ...
""",
    ),
])


class _LazyResilientChain:
    """Lazy LCEL chain wrapper applying rate limits and retries on `.invoke()`."""

    def __init__(self, prompt: ChatPromptTemplate) -> None:
        self.prompt = prompt

    def invoke(self, inputs: dict[str, Any], **kwargs: Any) -> str:
        chain = self.prompt | get_llm() | StrOutputParser()
        return invoke_with_resilience(lambda: chain.invoke(inputs, **kwargs))


writer_chain = _LazyResilientChain(writer_prompt)
critic_chain = _LazyResilientChain(critic_prompt)


def run_research(query: str) -> dict[str, str]:
    """Run the simplified sequential research workflow with resilience safeguards."""
    language = detect_language(query)
    fresh_query = make_fresh_query(query)

    search_agent = build_search_agent()
    reader_agent = build_reader_agent()

    urls = invoke_with_resilience(
        lambda: search_agent.invoke({"messages": [{"role": "user", "content": fresh_query}]})
    )

    url_list = []
    if isinstance(urls, dict):
        text = str(urls)
        for token in text.split():
            if token.startswith("http"):
                url_list.append(token.rstrip(".,);]}>\"'"))

    url_list = url_list[:5]

    research_data = ""
    for url in url_list:
        try:
            content = invoke_with_resilience(
                lambda u=url: reader_agent.invoke({"messages": [{"role": "user", "content": u}]})
            )
            research_data += f"\nSource: {url}\n{content}\n"
        except Exception as exc:
            logger.warning("Reader agent skipped URL %s: %s", url, exc)
            continue

    if not research_data.strip():
        research_data = "No recent data available in provided sources."

    report = writer_chain.invoke(
        {"topic": query, "research": research_data, "language": language}
    )
    feedback = critic_chain.invoke({"report": report, "language": language})

    return {
        "report": report,
        "feedback": feedback,
    }
