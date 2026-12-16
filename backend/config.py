"""Centralized configuration for SynthIQ backend, rate limits, and resilience."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from typing import Tuple

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal test environments
    def load_dotenv(*args, **kwargs):
        return False


logger = logging.getLogger(__name__)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _env_optional_str(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %s", name, raw, default)
        return default
    return max(minimum, parsed)


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %s", name, raw, default)
        return default
    return max(minimum, parsed)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    logger.warning("Invalid boolean for %s=%r; using default %s", name, raw, default)
    return default


def _env_csv(name: str, default: str) -> Tuple[str, ...]:
    raw = _env_str(name, default)
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or ("*",)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    # Database & Auth
    mongo_uri: str
    mongo_db_name: str
    jwt_secret: str
    jwt_algorithm: str
    cors_allow_origins: Tuple[str, ...]

    # LLM & Tavily Search
    mistral_model: str
    mistral_temperature: float
    tavily_api_key: str | None
    tavily_max_results: int
    tavily_snippet_chars: int
    tavily_include_raw_content: bool
    tavily_rpm: float
    tavily_max_retries: int
    tavily_cache_ttl_seconds: float
    llm_rpm: float
    llm_max_retries: int
    llm_max_concurrency: int

    # Outgoing HTTP / Scraping Resilience
    http_timeout_seconds: float
    http_max_retries: int
    http_backoff_base_seconds: float
    http_backoff_max_seconds: float
    http_jitter_max_seconds: float
    http_min_host_interval_seconds: float
    http_max_concurrency: int
    http_pool_connections: int
    http_pool_maxsize: int
    http_user_agent: str
    http_cache_ttl_seconds: float
    http_block_cache_ttl_seconds: float
    http_max_content_chars: int

    # Incoming API Rate Limiting & Concurrency
    api_rate_limit_enabled: bool
    api_rate_limit_requests: int
    api_rate_limit_window_seconds: float
    api_research_rate_limit_requests: int
    api_research_rate_limit_window_seconds: float
    api_auth_rate_limit_requests: int
    api_auth_rate_limit_window_seconds: float
    api_max_concurrent_research: int
    api_trust_proxy_headers: bool


def load_settings(reload_env: bool = True) -> Settings:
    """Load settings from `.env` and process environment variables."""
    if reload_env:
        load_dotenv()

    jwt_secret = _env_str("JWT_SECRET", "secret123")
    if jwt_secret == "secret123":
        logger.warning(
            "Using default JWT_SECRET; set JWT_SECRET in production environments."
        )

    return Settings(
        mongo_uri=_env_str("MONGO_URI", "mongodb://localhost:27017/"),
        mongo_db_name=_env_str("MONGO_DB_NAME", "AIhistory"),
        jwt_secret=jwt_secret,
        jwt_algorithm=_env_str("JWT_ALGORITHM", "HS256"),
        cors_allow_origins=_env_csv("CORS_ALLOW_ORIGINS", "*"),
        mistral_model=_env_str("MISTRAL_MODEL", "mistral-small"),
        mistral_temperature=_env_float("MISTRAL_TEMPERATURE", 0.0, minimum=0.0),
        tavily_api_key=_env_optional_str("TAVILY_API_KEY"),
        tavily_max_results=_env_int("TAVILY_MAX_RESULTS", 5, minimum=1),
        tavily_snippet_chars=_env_int("TAVILY_SNIPPET_CHARS", 800, minimum=100),
        tavily_include_raw_content=_env_bool("TAVILY_INCLUDE_RAW_CONTENT", False),
        tavily_rpm=_env_float("TAVILY_RPM", 20.0, minimum=1.0),
        tavily_max_retries=_env_int("TAVILY_MAX_RETRIES", 3, minimum=0),
        tavily_cache_ttl_seconds=_env_float("TAVILY_CACHE_TTL_SECONDS", 300.0, minimum=0.0),
        llm_rpm=_env_float("LLM_RPM", 30.0, minimum=1.0),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 3, minimum=0),
        llm_max_concurrency=_env_int("LLM_MAX_CONCURRENCY", 3, minimum=1),
        http_timeout_seconds=_env_float("HTTP_TIMEOUT_SECONDS", 8.0, minimum=1.0),
        http_max_retries=_env_int("HTTP_MAX_RETRIES", 3, minimum=0),
        http_backoff_base_seconds=_env_float("HTTP_BACKOFF_BASE_SECONDS", 0.5, minimum=0.0),
        http_backoff_max_seconds=_env_float("HTTP_BACKOFF_MAX_SECONDS", 8.0, minimum=0.0),
        http_jitter_max_seconds=_env_float("HTTP_JITTER_MAX_SECONDS", 0.5, minimum=0.0),
        http_min_host_interval_seconds=_env_float(
            "HTTP_MIN_HOST_INTERVAL_SECONDS", 1.0, minimum=0.0
        ),
        http_max_concurrency=_env_int("HTTP_MAX_CONCURRENCY", 4, minimum=1),
        http_pool_connections=_env_int("HTTP_POOL_CONNECTIONS", 10, minimum=1),
        http_pool_maxsize=_env_int("HTTP_POOL_MAXSIZE", 20, minimum=1),
        http_user_agent=_env_str(
            "HTTP_USER_AGENT",
            "SynthIQ-Research-Assistant/1.0 (+https://github.com/Ishika0612/SynthIQ-AI-Research-Assistant)",
        ),
        http_cache_ttl_seconds=_env_float("HTTP_CACHE_TTL_SECONDS", 600.0, minimum=0.0),
        http_block_cache_ttl_seconds=_env_float(
            "HTTP_BLOCK_CACHE_TTL_SECONDS", 900.0, minimum=0.0
        ),
        http_max_content_chars=_env_int("HTTP_MAX_CONTENT_CHARS", 2000, minimum=100),
        api_rate_limit_enabled=_env_bool("API_RATE_LIMIT_ENABLED", True),
        api_rate_limit_requests=_env_int("API_RATE_LIMIT_REQUESTS", 60, minimum=1),
        api_rate_limit_window_seconds=_env_float(
            "API_RATE_LIMIT_WINDOW_SECONDS", 60.0, minimum=1.0
        ),
        api_research_rate_limit_requests=_env_int(
            "API_RESEARCH_RATE_LIMIT_REQUESTS", 10, minimum=1
        ),
        api_research_rate_limit_window_seconds=_env_float(
            "API_RESEARCH_RATE_LIMIT_WINDOW_SECONDS", 60.0, minimum=1.0
        ),
        api_auth_rate_limit_requests=_env_int(
            "API_AUTH_RATE_LIMIT_REQUESTS", 15, minimum=1
        ),
        api_auth_rate_limit_window_seconds=_env_float(
            "API_AUTH_RATE_LIMIT_WINDOW_SECONDS", 60.0, minimum=1.0
        ),
        api_max_concurrent_research=_env_int(
            "API_MAX_CONCURRENT_RESEARCH", 3, minimum=1
        ),
        api_trust_proxy_headers=_env_bool("API_TRUST_PROXY_HEADERS", False),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return load_settings()


def reset_settings_cache() -> None:
    """Clear cached settings (primarily for tests)."""
    get_settings.cache_clear()
