"""FastAPI backend for SynthIQ AI Research Assistant with rate limiting and resilience controls."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from jose import jwt
from passlib.context import CryptContext
from pydantic import BaseModel
from pymongo import MongoClient
from starlette.concurrency import run_in_threadpool

try:
    from backend.config import Settings, get_settings, reset_settings_cache
    from backend.pipeline import run_research_pipeline
    from backend.resilience import (
        ConcurrencyLimiter,
        KeyedSlidingWindowRateLimiter,
        TransientRequestError,
    )
except ImportError:  # pragma: no cover - supports running under `SynthIQ.*` namespace
    from SynthIQ.backend.config import Settings, get_settings, reset_settings_cache
    from SynthIQ.backend.pipeline import run_research_pipeline
    from SynthIQ.backend.resilience import (
        ConcurrencyLimiter,
        KeyedSlidingWindowRateLimiter,
        TransientRequestError,
    )


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()

# =========================
# APP & CORS
# =========================
app = FastAPI(title="SynthIQ AI Research Assistant", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_allow_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# MONGO
# =========================
client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=5000)
db = client[settings.mongo_db_name]

users = db["users"]
history = db["history"]

# =========================
# AUTH
# =========================
SECRET = settings.jwt_secret
ALGORITHM = settings.jwt_algorithm
pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_pass(password: str) -> str:
    return pwd.hash(password)


def verify_pass(password: str, hashed: str) -> bool:
    return pwd.verify(password, hashed)


def create_token(data: Dict[str, Any]) -> str:
    return jwt.encode(data, SECRET, algorithm=ALGORITHM)


def get_user(request: Request) -> str:
    auth = request.headers.get("Authorization")

    if not auth or "Bearer" not in auth:
        raise HTTPException(401, "Login required")

    try:
        token = auth.split(" ")[1]
        payload = jwt.decode(token, SECRET, algorithms=[ALGORITHM])
        return payload["email"]
    except Exception:
        raise HTTPException(401, "Invalid token")


# =========================
# RATE LIMITING & CONCURRENCY
# =========================
class _ApiLimiters:
    """Container for incoming API rate limiters and concurrency controls."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.global_limiter = KeyedSlidingWindowRateLimiter(
            max_requests=cfg.api_rate_limit_requests,
            window_seconds=cfg.api_rate_limit_window_seconds,
        )
        self.auth_limiter = KeyedSlidingWindowRateLimiter(
            max_requests=cfg.api_auth_rate_limit_requests,
            window_seconds=cfg.api_auth_rate_limit_window_seconds,
        )
        self.research_limiter = KeyedSlidingWindowRateLimiter(
            max_requests=cfg.api_research_rate_limit_requests,
            window_seconds=cfg.api_research_rate_limit_window_seconds,
        )
        self.research_concurrency = ConcurrencyLimiter(
            max_concurrency=cfg.api_max_concurrent_research
        )


_limiters = _ApiLimiters(settings)


def reconfigure_api(
    new_settings: Optional[Settings] = None,
    users_collection: Optional[Any] = None,
    history_collection: Optional[Any] = None,
) -> None:
    """Reconfigure API limiters and database collections (useful for tests)."""
    global settings, SECRET, ALGORITHM, users, history, _limiters
    if new_settings is None:
        reset_settings_cache()
        new_settings = get_settings()
    settings = new_settings
    SECRET = settings.jwt_secret
    ALGORITHM = settings.jwt_algorithm
    _limiters = _ApiLimiters(settings)
    if users_collection is not None:
        users = users_collection
    if history_collection is not None:
        history = history_collection


def _get_client_ip(request: Request) -> str:
    if _limiters.cfg.api_trust_proxy_headers:
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _rate_limit_response(detail: str, retry_after: float, limit: int) -> JSONResponse:
    retry_seconds = max(1, math.ceil(retry_after))
    return JSONResponse(
        status_code=429,
        content={"detail": detail, "retry_after": retry_seconds},
        headers={
            "Retry-After": str(retry_seconds),
            "X-RateLimit-Limit": str(limit),
            "X-RateLimit-Remaining": "0",
        },
    )


def _enforce_limiter(limiter: KeyedSlidingWindowRateLimiter, key: str, detail: str) -> None:
    if not _limiters.cfg.api_rate_limit_enabled:
        return
    decision = limiter.allow(key)
    if not decision.allowed:
        retry_seconds = max(1, math.ceil(decision.retry_after))
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={
                "Retry-After": str(retry_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )


@app.middleware("http")
async def global_rate_limit_middleware(request: Request, call_next):
    if not _limiters.cfg.api_rate_limit_enabled or request.url.path == "/health":
        return await call_next(request)

    client_ip = _get_client_ip(request)
    decision = _limiters.global_limiter.allow(f"global:{client_ip}")
    if not decision.allowed:
        return _rate_limit_response(
            detail="Rate limit exceeded. Please slow down and retry shortly.",
            retry_after=decision.retry_after,
            limit=decision.limit,
        )

    response = await call_next(request)
    response.headers.setdefault("X-RateLimit-Limit", str(decision.limit))
    response.headers.setdefault("X-RateLimit-Remaining", str(decision.remaining))
    return response


# =========================
# MODELS
# =========================
class Auth(BaseModel):
    email: str
    password: str


class Query(BaseModel):
    query: str


# =========================
# HEALTH
# =========================
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "rate_limiting_enabled": _limiters.cfg.api_rate_limit_enabled,
        "limits": {
            "global_per_window": _limiters.cfg.api_rate_limit_requests,
            "research_per_window": _limiters.cfg.api_research_rate_limit_requests,
            "auth_per_window": _limiters.cfg.api_auth_rate_limit_requests,
            "max_concurrent_research": _limiters.cfg.api_max_concurrent_research,
        },
    }


# =========================
# SIGNUP
# =========================
@app.post("/signup")
async def signup(data: Auth, request: Request):
    _enforce_limiter(
        _limiters.auth_limiter,
        key=f"auth:{_get_client_ip(request)}",
        detail="Too many authentication attempts. Please retry later.",
    )

    if users.find_one({"email": data.email}):
        raise HTTPException(400, "User already exists")

    users.insert_one({
        "email": data.email,
        "password": hash_pass(data.password),
    })

    return {"msg": "Signup successful"}


# =========================
# LOGIN
# =========================
@app.post("/login")
async def login(data: Auth, request: Request):
    _enforce_limiter(
        _limiters.auth_limiter,
        key=f"auth:{_get_client_ip(request)}",
        detail="Too many authentication attempts. Please retry later.",
    )

    user = users.find_one({"email": data.email})

    if not user or not verify_pass(data.password, user["password"]):
        raise HTTPException(401, "Invalid credentials")

    token = create_token({"email": data.email})

    return {"token": token}


# =========================
# RESEARCH
# =========================
@app.post("/research")
async def research(data: Query, request: Request):
    email = get_user(request)
    client_ip = _get_client_ip(request)

    _enforce_limiter(
        _limiters.research_limiter,
        key=f"research:{email}:{client_ip}",
        detail="Research rate limit exceeded. Please wait before submitting more queries.",
    )

    query = data.query.strip()
    if not query:
        return {"success": False, "message": "Query empty"}

    logger.info("QUERY: %s", query)

    try:
        with _limiters.research_concurrency.limit(blocking=False):
            result = await run_in_threadpool(run_research_pipeline, query)
    except TransientRequestError as exc:
        retry_seconds = max(1, math.ceil(exc.retry_after or 2.0))
        raise HTTPException(
            status_code=exc.status_code or 503,
            detail=str(exc),
            headers={"Retry-After": str(retry_seconds)},
        )

    report = (result.get("report") or "").strip()
    feedback = (result.get("feedback") or "").strip()

    history.delete_one({"email": email, "query": query})
    history.insert_one({
        "email": email,
        "query": query,
        "report": report,
        "feedback": feedback,
    })

    return {
        "success": True,
        "query": query,
        "report": report,
        "feedback": feedback,
        "search_results": result.get("search_results", []),
    }


# =========================
# HISTORY
# =========================
@app.get("/history")
async def get_history(request: Request):
    email = get_user(request)
    data = list(history.find({"email": email}, {"_id": 0}))
    return data


@app.delete("/delete-history")
async def delete_history(data: dict, request: Request):
    email = get_user(request)
    query = (data.get("query") or "").strip()
    if not query:
        raise HTTPException(400, "Query is required")

    result = history.delete_one({
        "email": email,
        "query": query,
    })

    if result.deleted_count == 0:
        return {"message": "Not found"}

    return {"message": "Deleted successfully"}
