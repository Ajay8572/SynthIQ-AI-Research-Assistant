"""Resilience primitives for rate limiting, backoff retries, caching, pooling, and CAPTCHA/block detection."""

from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import random
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, Mapping, Optional, TypeVar
from urllib.parse import urlparse

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:  # pragma: no cover - optional in minimal test environments
    requests = None  # type: ignore[assignment]
    HTTPAdapter = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)
T = TypeVar("T")


# Known CAPTCHA / human-verification interstitial markers (case-insensitive).
# These target specific challenge widgets and interstitial phrases rather than
# standalone occurrences of the word "captcha" in technical articles.
_CAPTCHA_HTML_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("cf-turnstile", "Cloudflare Turnstile challenge"),
    ("challenges.cloudflare.com", "Cloudflare challenge script"),
    ("cf-challenge", "Cloudflare browser challenge"),
    ("attention required! | cloudflare", "Cloudflare security block"),
    ("checking your browser before accessing", "Browser verification interstitial"),
    ("just a moment...", "Cloudflare waiting interstitial"),
    ("enable javascript and cookies to continue", "JS/cookie verification gate"),
    ("class=\"g-recaptcha\"", "Google reCAPTCHA widget"),
    ("class='g-recaptcha'", "Google reCAPTCHA widget"),
    ("www.google.com/recaptcha/api.js", "Google reCAPTCHA script"),
    ("www.recaptcha.net/recaptcha", "reCAPTCHA script"),
    ("class=\"h-captcha\"", "hCaptcha widget"),
    ("class='h-captcha'", "hCaptcha widget"),
    ("hcaptcha.com/1/api.js", "hCaptcha script"),
    ("captcha-delivery.com", "DataDome CAPTCHA interstitial"),
    ("px-captcha", "PerimeterX CAPTCHA challenge"),
    ("verify you are human", "Human verification prompt"),
    ("verify that you are not a robot", "Robot verification prompt"),
    ("complete the security check", "Security verification gate"),
    ("unusual traffic from your computer network", "Automated traffic block"),
)

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


class TransientRequestError(Exception):
    """Error indicating a transient upstream failure safe to retry with backoff."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class BlockedContentError(Exception):
    """Error indicating a CAPTCHA, WAF, or access block that must not be retried."""

    def __init__(
        self,
        message: str,
        category: str = "blocked",
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code


@dataclass(frozen=True)
class BlockDetection:
    """Result of inspecting an HTTP response for CAPTCHA or access blocks."""

    blocked: bool
    category: str = "ok"
    reason: str = ""


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a rate-limiter admission check."""

    allowed: bool
    limit: int
    remaining: int
    retry_after: float


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for exponential backoff with jitter."""

    max_retries: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter_max: float = 0.5


def parse_retry_after(value: Any) -> Optional[float]:
    """Parse an HTTP Retry-After header (numeric seconds) into a non-negative float."""
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
        return max(0.0, seconds)
    except (TypeError, ValueError):
        return None


def compute_backoff_delay(
    attempt: int,
    config: RetryConfig,
    retry_after: Optional[float] = None,
    rng: Callable[[float, float], float] = random.uniform,
) -> float:
    """Calculate exponential backoff with jitter, honoring Retry-After when larger."""
    exp_delay = min(config.max_delay, config.base_delay * (2 ** max(0, attempt)))
    jitter = rng(0.0, config.jitter_max) if config.jitter_max > 0 else 0.0
    delay = min(config.max_delay, exp_delay + max(0.0, jitter))
    if retry_after is not None and retry_after > 0:
        return min(max(config.max_delay, retry_after), max(delay, retry_after))
    return delay


def detect_captcha_or_block(
    status_code: int,
    html_text: str,
    headers: Optional[Mapping[str, str]] = None,
) -> BlockDetection:
    """Detect CAPTCHA challenges, anti-bot gates, or permanent HTTP access blocks."""
    lowered_headers = {str(k).lower(): str(v).lower() for k, v in (headers or {}).items()}
    if lowered_headers.get("cf-mitigated") == "challenge":
        return BlockDetection(True, "captcha", "Cloudflare cf-mitigated challenge header")
    if any(k.startswith("x-datadome") for k in lowered_headers) and status_code in (403, 429):
        return BlockDetection(True, "captcha", f"DataDome challenge (HTTP {status_code})")

    lowered_body = (html_text or "").lower()
    title_match = _TITLE_RE.search(lowered_body)
    title_text = title_match.group(1).strip() if title_match else ""

    for marker, description in _CAPTCHA_HTML_SIGNATURES:
        if marker == "just a moment..." and "just a moment" not in title_text:
            continue
        if marker in lowered_body:
            return BlockDetection(True, "captcha", f"{description} detected")

    if status_code == 403:
        return BlockDetection(True, "forbidden", "HTTP 403 Forbidden")
    if status_code == 451:
        return BlockDetection(True, "legal_block", "HTTP 451 Unavailable For Legal Reasons")

    return BlockDetection(False, "ok", "")


class KeyedSlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter for API routes and users."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(0.001, float(window_seconds))
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._events: Dict[str, Deque[float]] = {}

    def allow(self, key: str) -> RateLimitDecision:
        """Record an attempt for `key` if under quota and return admission decision."""
        now = self._time_fn()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._events.get(key)
            if bucket is None:
                bucket = deque()
                self._events[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(0.0, (bucket[0] + self.window_seconds) - now)
                return RateLimitDecision(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=0,
                    retry_after=retry_after,
                )

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            return RateLimitDecision(
                allowed=True,
                limit=self.max_requests,
                remaining=remaining,
                retry_after=0.0,
            )

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets."""
        with self._lock:
            self._events.clear()


class TokenBucketRateLimiter:
    """Thread-safe token bucket limiter for smoothing outgoing API calls (RPM)."""

    def __init__(
        self,
        rate_per_minute: float,
        capacity: Optional[int] = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rate_per_second = max(0.01, float(rate_per_minute) / 60.0)
        self.capacity = float(max(1, capacity if capacity is not None else min(5, max(1, int(rate_per_minute // 6) or 1))))
        self._tokens = self.capacity
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._last_refill = self._time_fn()
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_second)
            self._last_refill = now

    def acquire(self, blocking: bool = True) -> float:
        """Acquire one token, sleeping if needed when `blocking=True`. Returns wait time."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._time_fn()
                self._refill(now)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return waited
                deficit = 1.0 - self._tokens
                wait_seconds = deficit / self.rate_per_second

            if not blocking:
                raise TransientRequestError(
                    "Client-side rate limit reached",
                    status_code=429,
                    retry_after=wait_seconds,
                )
            self._sleep_fn(wait_seconds)
            waited += wait_seconds


class HostThrottle:
    """Enforces a minimum interval between consecutive requests to the same host."""

    def __init__(
        self,
        min_interval_seconds: float,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = max(0.0, float(min_interval_seconds))
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._last_seen: Dict[str, float] = {}

    def wait_for_host(self, url_or_host: str) -> float:
        """Wait if the host was contacted more recently than `min_interval`."""
        if self.min_interval <= 0:
            return 0.0

        parsed = urlparse(url_or_host)
        host = (parsed.netloc or url_or_host).lower()
        if not host:
            return 0.0

        sleep_for = 0.0
        with self._lock:
            now = self._time_fn()
            last = self._last_seen.get(host)
            if last is not None:
                elapsed = now - last
                if elapsed < self.min_interval:
                    sleep_for = self.min_interval - elapsed
            # Reserve the slot immediately so concurrent callers stagger cleanly.
            self._last_seen[host] = now + sleep_for

        if sleep_for > 0:
            self._sleep_fn(sleep_for)
        return sleep_for

    def reset(self) -> None:
        """Clear host timestamps."""
        with self._lock:
            self._last_seen.clear()


class TTLCache:
    """Thread-safe bounded in-memory LRU cache with per-entry TTL."""

    def __init__(
        self,
        ttl_seconds: float,
        max_size: int = 512,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_size = max(1, int(max_size))
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any:
        """Return cached value if present and unexpired, else None."""
        if self.ttl_seconds <= 0:
            return None
        now = self._time_fn()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_override: Optional[float] = None) -> None:
        """Store `value` under `key` with TTL expiration."""
        ttl = self.ttl_seconds if ttl_override is None else max(0.0, float(ttl_override))
        if ttl <= 0:
            return
        expires_at = self._time_fn() + ttl
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (expires_at, value)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class ConcurrencyLimiter:
    """Bounded semaphore guard to cap concurrent upstream or heavy operations."""

    def __init__(self, max_concurrency: int) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self._semaphore = threading.BoundedSemaphore(self.max_concurrency)

    @contextmanager
    def limit(self, blocking: bool = True, timeout: Optional[float] = None) -> Iterator[None]:
        """Acquire a concurrency slot or raise TransientRequestError if saturated."""
        if timeout is not None and blocking:
            acquired = self._semaphore.acquire(blocking=True, timeout=timeout)
        else:
            acquired = self._semaphore.acquire(blocking=blocking)
        if not acquired:
            raise TransientRequestError(
                "Server concurrency limit reached; please retry shortly",
                status_code=503,
                retry_after=2.0,
            )
        try:
            yield
        finally:
            self._semaphore.release()


def default_is_retryable(exc: Exception) -> bool:
    """Determine whether an exception represents a transient failure safe to retry."""
    if isinstance(exc, BlockedContentError):
        return False
    if isinstance(exc, TransientRequestError):
        return True

    if requests is not None and isinstance(
        exc, (requests.Timeout, requests.ConnectionError)
    ):
        return True

    # Handle HTTP-like or SDK rate-limit / server errors cleanly without hard imports.
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code == 429 or 500 <= status_code < 600

    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "too many requests", "rate limit", "timeout", "timed out", "502", "503", "504")
    )


def retry_with_backoff(
    fn: Callable[[], T],
    config: RetryConfig,
    is_retryable: Callable[[Exception], bool] = default_is_retryable,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: Callable[[float, float], float] = random.uniform,
) -> T:
    """Execute `fn` with exponential backoff and jitter on retryable exceptions."""
    attempts = max(0, int(config.max_retries))
    for attempt in range(attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            retry_after = getattr(exc, "retry_after", None)
            delay = compute_backoff_delay(
                attempt=attempt,
                config=config,
                retry_after=retry_after,
                rng=rng,
            )
            logger.warning(
                "Transient error on attempt %d/%d (%s); retrying in %.2fs",
                attempt + 1,
                attempts + 1,
                exc,
                delay,
            )
            if delay > 0:
                sleep_fn(delay)

    raise RuntimeError("Unreachable retry loop termination")  # pragma: no cover


def build_http_session(
    pool_connections: int,
    pool_maxsize: int,
    user_agent: str,
) -> Any:
    """Build a pooled `requests.Session` with clean, non-spoofing research headers."""
    if requests is None or HTTPAdapter is None:
        return None
    session = requests.Session()
    adapter = HTTPAdapter(
        pool_connections=max(1, int(pool_connections)),
        pool_maxsize=max(1, int(pool_maxsize)),
        max_retries=0,  # Retries are handled explicitly with jitter & block detection.
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session
