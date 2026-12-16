"""Search and webpage extraction tools with rate limiting, pooling, caching, and CAPTCHA/block detection."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional
from urllib.parse import urldefrag, urlparse

from bs4 import BeautifulSoup
from langchain_core.tools import tool
import requests
from tavily import TavilyClient

from .config import Settings, get_settings
from .resilience import (
    BlockedContentError,
    ConcurrencyLimiter,
    HostThrottle,
    RetryConfig,
    TTLCache,
    TokenBucketRateLimiter,
    TransientRequestError,
    build_http_session,
    detect_captcha_or_block,
    parse_retry_after,
    retry_with_backoff,
)

logger = logging.getLogger(__name__)

_ALLOWED_SCHEMES = {"http", "https"}
_SUPPORTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "application/xml")


class _ToolRuntime:
    """Lazy-initialized runtime holding pooled clients, caches, and rate limiters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.settings: Optional[Settings] = None
        self.tavily_client: Optional[Any] = None
        self.http_session: Optional[requests.Session] = None
        self.search_cache: Optional[TTLCache] = None
        self.scrape_cache: Optional[TTLCache] = None
        self.block_cache: Optional[TTLCache] = None
        self.tavily_limiter: Optional[TokenBucketRateLimiter] = None
        self.host_throttle: Optional[HostThrottle] = None
        self.scrape_concurrency: Optional[ConcurrencyLimiter] = None

    def ensure_initialized(self, settings: Optional[Settings] = None) -> None:
        if self.settings is not None and settings is None:
            return
        with self._lock:
            if self.settings is not None and settings is None:
                return
            cfg = settings or get_settings()
            self.settings = cfg
            self.search_cache = TTLCache(ttl_seconds=cfg.tavily_cache_ttl_seconds, max_size=256)
            self.scrape_cache = TTLCache(ttl_seconds=cfg.http_cache_ttl_seconds, max_size=512)
            self.block_cache = TTLCache(ttl_seconds=cfg.http_block_cache_ttl_seconds, max_size=512)
            self.tavily_limiter = TokenBucketRateLimiter(rate_per_minute=cfg.tavily_rpm)
            self.host_throttle = HostThrottle(min_interval_seconds=cfg.http_min_host_interval_seconds)
            self.scrape_concurrency = ConcurrencyLimiter(max_concurrency=cfg.http_max_concurrency)
            if self.http_session is None:
                self.http_session = build_http_session(
                    pool_connections=cfg.http_pool_connections,
                    pool_maxsize=cfg.http_pool_maxsize,
                    user_agent=cfg.http_user_agent,
                )

    def get_tavily(self) -> Any:
        self.ensure_initialized()
        with self._lock:
            if self.tavily_client is None:
                assert self.settings is not None
                api_key = self.settings.tavily_api_key
                if not api_key:
                    raise RuntimeError("TAVILY_API_KEY is not configured")
                self.tavily_client = TavilyClient(api_key=api_key)
            return self.tavily_client

    def reset(
        self,
        settings: Optional[Settings] = None,
        tavily_client: Optional[Any] = None,
        http_session: Optional[requests.Session] = None,
    ) -> None:
        with self._lock:
            if self.http_session is not None and http_session is not self.http_session:
                try:
                    self.http_session.close()
                except Exception:
                    pass
            self.settings = None
            self.tavily_client = tavily_client
            self.http_session = http_session
        self.ensure_initialized(settings=settings)


_runtime = _ToolRuntime()


def reset_tool_state(
    settings: Optional[Settings] = None,
    tavily_client: Optional[Any] = None,
    http_session: Optional[requests.Session] = None,
) -> None:
    """Reset tool runtime state, caches, and clients (useful for testing/reconfig)."""
    _runtime.reset(settings=settings, tavily_client=tavily_client, http_session=http_session)


def get_http_session() -> requests.Session:
    """Return the shared pooled requests.Session."""
    _runtime.ensure_initialized()
    assert _runtime.http_session is not None
    return _runtime.http_session


def get_tavily_client() -> Any:
    """Return the lazily initialized TavilyClient."""
    return _runtime.get_tavily()


def _normalize_url(url: str) -> Optional[str]:
    cleaned = (url or "").strip()
    if not cleaned:
        return None
    defragged, _ = urldefrag(cleaned)
    parsed = urlparse(defragged)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        return None
    return defragged


def search_web_raw(query: str) -> List[Dict[str, Any]]:
    """Search the web via Tavily with caching, rate limiting, and backoff retries."""
    normalized_query = (query or "").strip()
    if not normalized_query:
        return []

    _runtime.ensure_initialized()
    assert _runtime.settings is not None
    assert _runtime.search_cache is not None
    assert _runtime.tavily_limiter is not None

    cfg = _runtime.settings
    cache_key = f"{normalized_query.lower()}|{cfg.tavily_max_results}|{cfg.tavily_include_raw_content}"
    cached = _runtime.search_cache.get(cache_key)
    if cached is not None:
        return cached

    client = _runtime.get_tavily()
    retry_cfg = RetryConfig(
        max_retries=cfg.tavily_max_retries,
        base_delay=cfg.http_backoff_base_seconds,
        max_delay=cfg.http_backoff_max_seconds,
        jitter_max=cfg.http_jitter_max_seconds,
    )

    def _call_tavily() -> Dict[str, Any]:
        _runtime.tavily_limiter.acquire(blocking=True)
        kwargs: Dict[str, Any] = {
            "query": normalized_query,
            "max_results": cfg.tavily_max_results,
        }
        if cfg.tavily_include_raw_content:
            kwargs["include_raw_content"] = True
        return client.search(**kwargs)

    response = retry_with_backoff(_call_tavily, config=retry_cfg)
    results: List[Dict[str, Any]] = []
    for item in response.get("results", []):
        entry: Dict[str, Any] = {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": (item.get("content") or "")[: cfg.tavily_snippet_chars],
        }
        if cfg.tavily_include_raw_content and item.get("raw_content"):
            entry["raw_content"] = item["raw_content"][: cfg.http_max_content_chars]
        results.append(entry)

    _runtime.search_cache.set(cache_key, results)
    return results


def fetch_and_extract_url(url: str) -> Dict[str, Any]:
    """Fetch a webpage safely with pooling, throttling, caching, and CAPTCHA/block detection."""
    norm_url = _normalize_url(url)
    if norm_url is None:
        return {
            "url": url,
            "status": "invalid_url",
            "blocked": False,
            "content": "Error: Invalid or unsupported URL scheme",
        }

    _runtime.ensure_initialized()
    assert _runtime.settings is not None
    assert _runtime.scrape_cache is not None
    assert _runtime.block_cache is not None
    assert _runtime.host_throttle is not None
    assert _runtime.scrape_concurrency is not None

    cfg = _runtime.settings

    cached_block = _runtime.block_cache.get(norm_url)
    if cached_block is not None:
        return {**cached_block, "cached": True}

    cached_ok = _runtime.scrape_cache.get(norm_url)
    if cached_ok is not None:
        return {**cached_ok, "cached": True}

    retry_cfg = RetryConfig(
        max_retries=cfg.http_max_retries,
        base_delay=cfg.http_backoff_base_seconds,
        max_delay=cfg.http_backoff_max_seconds,
        jitter_max=cfg.http_jitter_max_seconds,
    )
    session = get_http_session()

    def _fetch_once() -> requests.Response:
        _runtime.host_throttle.wait_for_host(norm_url)
        resp = session.get(
            norm_url,
            timeout=cfg.http_timeout_seconds,
            allow_redirects=True,
        )
        detection = detect_captcha_or_block(
            status_code=resp.status_code,
            html_text=resp.text,
            headers=resp.headers,
        )
        if detection.blocked:
            raise BlockedContentError(
                detection.reason,
                category=detection.category,
                status_code=resp.status_code,
            )
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            raise TransientRequestError(
                f"Upstream HTTP {resp.status_code}",
                status_code=resp.status_code,
                retry_after=retry_after,
            )
        if resp.status_code >= 400:
            raise BlockedContentError(
                f"HTTP {resp.status_code}",
                category="http_error",
                status_code=resp.status_code,
            )
        return resp

    try:
        with _runtime.scrape_concurrency.limit(blocking=True):
            response = retry_with_backoff(_fetch_once, config=retry_cfg)
    except BlockedContentError as exc:
        logger.info("Skipping blocked URL %s (%s): %s", norm_url, exc.category, exc)
        blocked_result = {
            "url": norm_url,
            "status": "blocked_captcha" if exc.category == "captcha" else "blocked",
            "blocked": True,
            "reason": str(exc),
            "content": "",
        }
        _runtime.block_cache.set(norm_url, blocked_result)
        return blocked_result
    except Exception as exc:
        logger.warning("Failed to fetch URL %s: %s", norm_url, exc)
        return {
            "url": norm_url,
            "status": "error",
            "blocked": False,
            "content": f"Error: {exc}",
        }

    content_type = (response.headers.get("Content-Type") or "text/html").lower()
    if not any(ct in content_type for ct in _SUPPORTED_CONTENT_TYPES):
        return {
            "url": norm_url,
            "status": "unsupported_content_type",
            "blocked": False,
            "content": "",
        }

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
    content = " ".join(p for p in paragraphs if p)[: cfg.http_max_content_chars]

    result = {
        "url": norm_url,
        "status": "ok",
        "blocked": False,
        "cached": False,
        "content": content,
    }
    _runtime.scrape_cache.set(norm_url, result)
    return result


@tool
def web_search(query: str) -> list:
    """Search the web and return structured results (title, url, snippet)."""
    return search_web_raw(query)


@tool
def scrape_url(url: str) -> dict:
    """Scrape a webpage and return cleaned main content."""
    return fetch_and_extract_url(url)
