"""End-to-end FastAPI integration tests for auth, research, history, and rate limiting."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

import api
from backend.config import load_settings
from backend.resilience import TransientRequestError


class InMemoryCollection:
    """Minimal thread-safe MongoDB collection double for FastAPI integration tests."""

    def __init__(self) -> None:
        self._docs: list[dict] = []

    def find_one(self, query: dict):
        for doc in self._docs:
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None

    def insert_one(self, doc: dict):
        self._docs.append(dict(doc))
        return SimpleNamespace(acknowledged=True)

    def delete_one(self, query: dict):
        for idx, doc in enumerate(self._docs):
            if all(doc.get(k) == v for k, v in query.items()):
                del self._docs[idx]
                return SimpleNamespace(deleted_count=1)
        return SimpleNamespace(deleted_count=0)

    def find(self, query: dict, projection: dict | None = None):
        results = []
        for doc in self._docs:
            if all(doc.get(k) == v for k, v in query.items()):
                item = dict(doc)
                if projection and projection.get("_id") == 0:
                    item.pop("_id", None)
                results.append(item)
        return results


def _api_settings(**overrides):
    base = load_settings(reload_env=False)
    defaults = {
        "jwt_secret": "test-jwt-secret-key",
        "api_rate_limit_enabled": True,
        "api_rate_limit_requests": 50,
        "api_rate_limit_window_seconds": 60.0,
        "api_research_rate_limit_requests": 5,
        "api_research_rate_limit_window_seconds": 60.0,
        "api_auth_rate_limit_requests": 10,
        "api_auth_rate_limit_window_seconds": 60.0,
        "api_max_concurrent_research": 2,
    }
    defaults.update(overrides)
    return replace(base, **defaults)


@pytest.fixture()
def client():
    users_col = InMemoryCollection()
    history_col = InMemoryCollection()
    api.reconfigure_api(
        new_settings=_api_settings(),
        users_collection=users_col,
        history_collection=history_col,
    )
    with TestClient(api.app) as test_client:
        yield test_client


def _signup_and_login(client: TestClient, email: str = "researcher@example.com", password: str = "Pass123!") -> str:
    r1 = client.post("/signup", json={"email": email, "password": password})
    assert r1.status_code == 200
    r2 = client.post("/login", json={"email": email, "password": password})
    assert r2.status_code == 200
    return r2.json()["token"]


def test_health_endpoint_reports_limits(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["rate_limiting_enabled"] is True
    assert body["limits"]["research_per_window"] == 5


def test_auth_and_research_history_lifecycle(client: TestClient, monkeypatch):
    # Unauthenticated request rejected
    unauth = client.post("/research", json={"query": "AI trends"})
    assert unauth.status_code == 401

    token = _signup_and_login(client)
    headers = {"Authorization": f"Bearer {token}"}

    # Duplicate signup blocked
    dup = client.post("/signup", json={"email": "researcher@example.com", "password": "Pass123!"})
    assert dup.status_code == 400

    # Empty query handled cleanly
    empty_res = client.post("/research", json={"query": "   "}, headers=headers)
    assert empty_res.status_code == 200
    assert empty_res.json() == {"success": False, "message": "Query empty"}

    # Mock pipeline execution
    monkeypatch.setattr(
        api,
        "run_research_pipeline",
        lambda q: {
            "report": f"Report for {q}",
            "feedback": "Score: 9/10",
            "search_results": "https://example.com/1",
        },
    )

    res = client.post("/research", json={"query": "AI Safety 2026"}, headers=headers)
    assert res.status_code == 200
    assert res.headers.get("X-RateLimit-Limit") == "50"
    payload = res.json()
    assert payload["success"] is True
    assert payload["report"] == "Report for AI Safety 2026"

    # Re-running same query deduplicates history
    client.post("/research", json={"query": "AI Safety 2026"}, headers=headers)
    hist = client.get("/history", headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()) == 1

    # Delete history
    bad_del = client.request("DELETE", "/delete-history", json={}, headers=headers)
    assert bad_del.status_code == 400

    del_res = client.request("DELETE", "/delete-history", json={"query": "AI Safety 2026"}, headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["message"] == "Deleted successfully"
    assert client.get("/history", headers=headers).json() == []


def test_research_rate_limit_blocks_excess_requests_with_429(client: TestClient, monkeypatch):
    api.reconfigure_api(
        new_settings=_api_settings(api_research_rate_limit_requests=2, api_research_rate_limit_window_seconds=60.0),
        users_collection=InMemoryCollection(),
        history_collection=InMemoryCollection(),
    )
    token = _signup_and_login(client)
    headers = {"Authorization": f"Bearer {token}"}
    monkeypatch.setattr(api, "run_research_pipeline", lambda q: {"report": "ok", "feedback": "ok"})

    assert client.post("/research", json={"query": "q1"}, headers=headers).status_code == 200
    assert client.post("/research", json={"query": "q2"}, headers=headers).status_code == 200

    limited = client.post("/research", json={"query": "q3"}, headers=headers)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["X-RateLimit-Remaining"] == "0"


def test_auth_and_global_rate_limits_return_429(client: TestClient):
    # Auth limiter test
    api.reconfigure_api(
        new_settings=_api_settings(api_auth_rate_limit_requests=2, api_rate_limit_requests=50),
        users_collection=InMemoryCollection(),
        history_collection=InMemoryCollection(),
    )
    client.post("/login", json={"email": "a@b.com", "password": "wrong"})
    client.post("/login", json={"email": "a@b.com", "password": "wrong"})
    auth_limited = client.post("/login", json={"email": "a@b.com", "password": "wrong"})
    assert auth_limited.status_code == 429
    assert "Retry-After" in auth_limited.headers

    # Global limiter test (while /health remains exempt)
    api.reconfigure_api(
        new_settings=_api_settings(api_rate_limit_requests=2, api_auth_rate_limit_requests=10),
        users_collection=InMemoryCollection(),
        history_collection=InMemoryCollection(),
    )
    client.post("/signup", json={"email": "u1@b.com", "password": "pw"})
    client.post("/signup", json={"email": "u2@b.com", "password": "pw"})
    global_limited = client.post("/signup", json={"email": "u3@b.com", "password": "pw"})
    assert global_limited.status_code == 429
    assert client.get("/health").status_code == 200


def test_research_handles_concurrency_saturation_and_upstream_transient_errors(client: TestClient, monkeypatch):
    token = _signup_and_login(client)
    headers = {"Authorization": f"Bearer {token}"}

    # Simulate upstream 429 / 503 bubbling out after retries exhausted
    def fail_upstream(_query):
        raise TransientRequestError("Upstream service overloaded", status_code=503, retry_after=4.0)

    monkeypatch.setattr(api, "run_research_pipeline", fail_upstream)
    res = client.post("/research", json={"query": "test"}, headers=headers)
    assert res.status_code == 503
    assert res.headers["Retry-After"] == "4"

    # Simulate concurrency semaphore saturation
    with api._limiters.research_concurrency.limit(blocking=False):
        with api._limiters.research_concurrency.limit(blocking=False):
            saturated = client.post("/research", json={"query": "test2"}, headers=headers)
            assert saturated.status_code == 503
            assert "Retry-After" in saturated.headers
