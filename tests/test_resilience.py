"""Unit tests for configuration, CAPTCHA/block detection, rate limiters, caching, and retries."""

from __future__ import annotations

import pytest
import requests

from backend.config import load_settings, reset_settings_cache
from backend.resilience import (
    BlockedContentError,
    ConcurrencyLimiter,
    HostThrottle,
    KeyedSlidingWindowRateLimiter,
    RetryConfig,
    TTLCache,
    TokenBucketRateLimiter,
    TransientRequestError,
    compute_backoff_delay,
    detect_captcha_or_block,
    parse_retry_after,
    retry_with_backoff,
)


class FakeClock:
    """Deterministic monotonic clock + virtual sleep for fast, exact tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# CAPTCHA & Block Detection Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("status_code", "html", "headers", "expected_category"),
    [
        (403, "<html><title>Just a moment...</title><div>cf-turnstile</div></html>", {}, "captcha"),
        (200, "<html><body>Checking your browser before accessing example.com</body></html>", {}, "captcha"),
        (200, "<html><body><div class='g-recaptcha' data-sitekey='abc'></div></body></html>", {}, "captcha"),
        (200, "<html><script src='https://hcaptcha.com/1/api.js'></script></html>", {}, "captcha"),
        (429, "<html><body>Please verify you are human to continue</body></html>", {}, "captcha"),
        (503, "<html><body>Enable JavaScript and cookies to continue</body></html>", {"cf-mitigated": "challenge"}, "captcha"),
        (403, "<html><body>Access denied</body></html>", {}, "forbidden"),
        (451, "<html><body>Unavailable for legal reasons</body></html>", {}, "legal_block"),
    ],
)
def test_detect_captcha_or_block_flags_challenges(status_code, html, headers, expected_category):
    result = detect_captcha_or_block(status_code=status_code, html_text=html, headers=headers)
    assert result.blocked is True
    assert result.category == expected_category
    assert result.reason


def test_detect_captcha_does_not_false_positive_on_article_about_captcha():
    article_html = (
        "<html><head><title>How Modern Web Security Works</title></head>"
        "<body><p>Many websites use CAPTCHA systems to prevent automated abuse.</p>"
        "<p>Researchers study usability and accessibility trade-offs.</p></body></html>"
    )
    result = detect_captcha_or_block(status_code=200, html_text=article_html, headers={})
    assert result.blocked is False
    assert result.category == "ok"


# ---------------------------------------------------------------------------
# Rate Limiter & Throttle Tests
# ---------------------------------------------------------------------------
def test_sliding_window_rate_limiter_enforces_and_recovers():
    clock = FakeClock()
    limiter = KeyedSlidingWindowRateLimiter(max_requests=3, window_seconds=10.0, time_fn=clock.time)

    d1 = limiter.allow("user-a")
    d2 = limiter.allow("user-a")
    d3 = limiter.allow("user-a")
    d4 = limiter.allow("user-a")
    other = limiter.allow("user-b")

    assert (d1.allowed, d1.remaining) == (True, 2)
    assert (d2.allowed, d2.remaining) == (True, 1)
    assert (d3.allowed, d3.remaining) == (True, 0)
    assert d4.allowed is False
    assert d4.retry_after == pytest.approx(10.0)
    assert other.allowed is True

    clock.advance(10.1)
    d5 = limiter.allow("user-a")
    assert d5.allowed is True
    assert d5.remaining == 2


def test_token_bucket_rate_limiter_throttles_bursts():
    clock = FakeClock()
    bucket = TokenBucketRateLimiter(
        rate_per_minute=60.0,  # 1 token/sec
        capacity=2,
        time_fn=clock.time,
        sleep_fn=clock.sleep,
    )

    assert bucket.acquire() == 0.0
    assert bucket.acquire() == 0.0
    waited = bucket.acquire()
    assert waited == pytest.approx(1.0)
    assert clock.sleeps == [pytest.approx(1.0)]

    with pytest.raises(TransientRequestError) as exc_info:
        bucket.acquire(blocking=False)
    assert exc_info.value.status_code == 429


def test_host_throttle_spaces_same_host_not_different_hosts():
    clock = FakeClock()
    throttle = HostThrottle(min_interval_seconds=2.0, time_fn=clock.time, sleep_fn=clock.sleep)

    assert throttle.wait_for_host("https://example.com/page1") == 0.0
    assert throttle.wait_for_host("https://other.org/page1") == 0.0
    slept = throttle.wait_for_host("https://example.com/page2")
    assert slept == pytest.approx(2.0)
    assert clock.sleeps == [pytest.approx(2.0)]


# ---------------------------------------------------------------------------
# Cache, Concurrency & Backoff Retry Tests
# ---------------------------------------------------------------------------
def test_ttl_cache_expires_and_evicts_lru():
    clock = FakeClock()
    cache = TTLCache(ttl_seconds=5.0, max_size=2, time_fn=clock.time)

    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # promotes "a"
    cache.set("c", 3)  # evicts "b"

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    clock.advance(5.1)
    assert cache.get("a") is None
    assert cache.get("c") is None


def test_concurrency_limiter_rejects_when_saturated():
    limiter = ConcurrencyLimiter(max_concurrency=1)
    with limiter.limit(blocking=False):
        with pytest.raises(TransientRequestError) as exc_info:
            with limiter.limit(blocking=False):
                pass
        assert exc_info.value.status_code == 503


def test_retry_with_backoff_retries_transient_with_jitter_and_stops_on_block():
    clock = FakeClock()
    cfg = RetryConfig(max_retries=3, base_delay=0.5, max_delay=4.0, jitter_max=0.25)

    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TransientRequestError("HTTP 429", status_code=429, retry_after=None)
        return "ok"

    result = retry_with_backoff(flaky, cfg, sleep_fn=clock.sleep, rng=lambda lo, hi: hi)
    assert result == "ok"
    assert attempts["count"] == 3
    # Attempt 0 -> 0.5 + 0.25 = 0.75, Attempt 1 -> 1.0 + 0.25 = 1.25
    assert clock.sleeps == [pytest.approx(0.75), pytest.approx(1.25)]

    # BlockedContentError must NEVER be retried
    block_attempts = {"count": 0}

    def blocked():
        block_attempts["count"] += 1
        raise BlockedContentError("CAPTCHA", category="captcha", status_code=403)

    with pytest.raises(BlockedContentError):
        retry_with_backoff(blocked, cfg, sleep_fn=clock.sleep)
    assert block_attempts["count"] == 1


def test_retry_respects_retry_after_and_timeout_exception():
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("invalid") is None
    delay = compute_backoff_delay(
        attempt=0,
        config=RetryConfig(max_retries=2, base_delay=0.5, max_delay=4.0, jitter_max=0.0),
        retry_after=6.0,
    )
    assert delay == 6.0

    clock = FakeClock()
    calls = {"n": 0}

    def timeout_then_ok():
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.Timeout("timed out")
        return "recovered"

    assert (
        retry_with_backoff(
            timeout_then_ok,
            RetryConfig(max_retries=2, base_delay=0.5, max_delay=4.0, jitter_max=0.0),
            sleep_fn=clock.sleep,
        )
        == "recovered"
    )
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# Config Loading Tests
# ---------------------------------------------------------------------------
def test_config_loads_env_overrides_and_handles_invalid_values(monkeypatch):
    reset_settings_cache()
    monkeypatch.setenv("API_RESEARCH_RATE_LIMIT_REQUESTS", "25")
    monkeypatch.setenv("HTTP_MIN_HOST_INTERVAL_SECONDS", "2.5")
    monkeypatch.setenv("API_RATE_LIMIT_ENABLED", "false")
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "http://localhost:3000, https://app.example.com")
    monkeypatch.setenv("HTTP_MAX_RETRIES", "not-an-int")

    cfg = load_settings(reload_env=False)
    assert cfg.api_research_rate_limit_requests == 25
    assert cfg.http_min_host_interval_seconds == 2.5
    assert cfg.api_rate_limit_enabled is False
    assert cfg.cors_allow_origins == ("http://localhost:3000", "https://app.example.com")
    assert cfg.http_max_retries == 3  # safe default fallback
    reset_settings_cache()
