"""
tests/test_ai_lambda.py
Hermetic contract tests for Phase 3 cloud/ai_lambda.py:
- Cognito auth enforcement (401 without valid JWT claims)
- Persistent bounded chat history across calls via HealthRepository
- Persistent daily coach insight caching & refresh flag via HealthRepository
- Explicit 400 validation on empty query / empty sentinel reply
"""

from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

import cloud.ai_lambda as ai_module
from repository import DynamoDBHealthRepository
from tests.test_repository_contract import FakeDynamoDBTable


def _make_auth_client(sub: str | None = "sub-milan-1") -> TestClient:
    if sub is None:
        return TestClient(ai_module.app)

    aws_event = {"requestContext": {"authorizer": {"jwt": {"claims": {"sub": sub}}}}}

    async def asgi_wrapper(scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope = dict(scope)
            scope["aws.event"] = aws_event
        await ai_module.app(scope, receive, send)

    return TestClient(asgi_wrapper)


class _StubAgent:
    def __init__(self):
        self.prompts = []

    def run(self, prompt: str) -> Dict[str, Any]:
        self.prompts.append(prompt)
        return {"final_response": {"answer": f"Reply #{len(self.prompts)}", "is_refusal": False}}


class _StubCoach:
    def __init__(self):
        self.calls = 0

    def run(self, prompt: str, user_goals: Any = None) -> Dict[str, Any]:
        self.calls += 1
        return {
            "readiness": {"score": 84.0},
            "synthesized_briefing": f"Briefing #{self.calls}",
            "structured_prescription": {"model_name": "test-model"},
            "total_latency_ms": 120,
            "chrono_schedule": [],
        }


class _StubSentinel:
    def evaluate_daily_status(self) -> Dict[str, Any]:
        return {"status": "ok"}

    def get_latest_telemetry(self) -> Dict[str, Any]:
        return {"date": "2026-12-22"}

    def process_user_response(self, user_reply: str, trigger_reason: str, date: str) -> Dict[str, Any]:
        return {"guidance": f"Logged for {date}", "memory_id": 1}


def test_ai_lambda_auth_and_validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")
    unauth = _make_auth_client(sub=None)
    assert unauth.get("/health").status_code == 200
    assert unauth.get("/api/v1/dashboard").status_code == 401
    assert unauth.post("/api/v1/query", json={"query": "hi"}).status_code == 401
    assert unauth.post("/api/v1/coach", json={}).status_code == 401
    assert unauth.get("/api/v1/sentinel/checkin").status_code == 401

    client = _make_auth_client("sub-milan-1")
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    monkeypatch.setattr(ai_module, "get_health_repository", lambda user_id=None: ddb_repo)
    assert client.post("/api/v1/query", json={"query": "   "}).status_code == 400
    assert client.post("/api/v1/sentinel/reply", json={"user_reply": "  "}).status_code == 400


def test_ai_lambda_persistent_chat_and_dashboard_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    ddb_repo.upsert_daily_items("DAILY#", "date", [{
        "date": "2026-12-22", "energy_score": 80.0, "sleep_score": 82.0,
        "total_sleep_min": 430.0, "deep_sleep_min": 80.0, "rem_sleep_min": 95.0,
        "step_count": 7200.0, "active_calories": 420.0, "spo2_avg": 97.0,
        "skin_temp_delta_c": 0.1,
    }])

    stub_agent, stub_coach, stub_sentinel = _StubAgent(), _StubCoach(), _StubSentinel()
    monkeypatch.setattr(ai_module, "get_health_repository", lambda user_id=None: ddb_repo)
    monkeypatch.setattr(ai_module, "_get_ai_services", lambda uid: (stub_agent, stub_coach, stub_sentinel))
    client = _make_auth_client("sub-milan-1")

    # Dashboard caches coach result across calls; refresh=true recomputes
    d1 = client.get("/api/v1/dashboard")
    d2 = client.get("/api/v1/dashboard")
    d3 = client.get("/api/v1/dashboard?refresh=true")
    assert d1.status_code == 200 and d2.status_code == 200 and d3.status_code == 200
    assert stub_coach.calls == 2
    assert d1.json()["ai_insight"]["briefing"] == "Briefing #1"
    assert d2.json()["ai_insight"]["briefing"] == "Briefing #1"
    assert d3.json()["ai_insight"]["briefing"] == "Briefing #2"

    # Chat persists bounded context across turns
    q1 = client.post("/api/v1/query", json={"query": "How did I sleep?", "session_id": "s1"})
    q2 = client.post("/api/v1/query", json={"query": "And my energy?", "session_id": "s1"})
    assert q1.status_code == 200 and q1.json()["history_turns"] == 1
    assert q2.status_code == 200 and q2.json()["history_turns"] == 2
    assert "How did I sleep?" in stub_agent.prompts[1]
    assert "Reply #1" in stub_agent.prompts[1]


def test_lite_bm25_retriever_uses_persisted_chunks_without_torch():
    from rag.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(mode="lite_bm25")
    assert len(retriever.chunks) > 0
    assert retriever.embedder is None
    assert retriever.cross_encoder is None
    assert retriever.faiss_index is None

    results = retriever.retrieve("caffeine cutoff before bed", top_k=3)
    assert len(results) == 3
    assert results[0].bm25_rank == 1
    assert results[0].faiss_rank is None
    assert results[0].citation.startswith("[Source: ")

