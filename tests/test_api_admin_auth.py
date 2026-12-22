"""
tests/test_api_admin_auth.py
Hermetic tests for Cognito JWT authentication enforcement across FastAPI/Mangum routes,
local SQLite mode preservation, and /api/v1/admin/imports/* endpoints.
"""

from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

import cloud.api_lambda as api_module
from repository import DynamoDBHealthRepository
from tests.test_repository_contract import FakeDynamoDBTable, _seed_sqlite
from tests.test_zip_import import FakeS3Client


def _make_client_with_event(aws_event: Dict[str, Any] | None = None) -> TestClient:
    """Create a TestClient that optionally injects scope['aws.event'] like Mangum."""
    if aws_event is None:
        return TestClient(api_module.app)

    async def asgi_with_aws_event(scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope = dict(scope)
            scope["aws.event"] = aws_event
        await api_module.app(scope, receive, send)

    return TestClient(asgi_with_aws_event)


def test_cognito_auth_rejects_unauthenticated_and_wrong_user(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "allowed-sub-123")

    client_no_jwt = _make_client_with_event()
    assert client_no_jwt.get("/health").status_code == 200
    assert client_no_jwt.get("/api/v1/history").status_code == 401
    assert client_no_jwt.get("/api/v1/telemetry/sleep").status_code == 401
    assert client_no_jwt.post("/api/v1/admin/imports/request-upload", json={"filename": "export.zip"}).status_code == 401

    wrong_event = {
        "requestContext": {"authorizer": {"jwt": {"claims": {"sub": "intruder-sub-999"}}}}
    }
    client_wrong_user = _make_client_with_event(wrong_event)
    assert client_wrong_user.get("/api/v1/history").status_code == 403


def test_admin_import_endpoints_with_valid_cognito_claims(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "allowed-sub-123")
    monkeypatch.setenv("IMPORT_BUCKET", "staging-bucket")

    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="allowed-sub-123", table=fake_table, sleep_fn=lambda _: None
    )
    fake_s3 = FakeS3Client()

    monkeypatch.setattr(api_module, "get_health_repository", lambda user_id=None: ddb_repo)

    def _fake_presigned(user_id: str, filename: str, repo: DynamoDBHealthRepository) -> Dict[str, Any]:
        from cloud.zip_import_handler import create_presigned_zip_upload

        return create_presigned_zip_upload(
            user_id=user_id,
            filename=filename,
            repo=repo,
            bucket_name="staging-bucket",
            s3_client=fake_s3,
        )

    monkeypatch.setattr(api_module, "create_presigned_zip_upload", _fake_presigned)

    valid_event = {
        "requestContext": {"authorizer": {"jwt": {"claims": {"sub": "allowed-sub-123"}}}}
    }
    client = _make_client_with_event(valid_event)

    req_res = client.post("/api/v1/admin/imports/request-upload", json={"filename": "samsung.zip"})
    assert req_res.status_code == 200
    payload = req_res.json()
    assert payload["object_key"].startswith("imports/allowed-sub-123/")
    assert "presigned_url" in payload

    status_res = client.get(f"/api/v1/admin/imports/{payload['import_id']}")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "PENDING_UPLOAD"

    missing_res = client.get("/api/v1/admin/imports/does-not-exist")
    assert missing_res.status_code == 404


def test_local_sqlite_mode_still_works(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_file = tmp_path / "ci_telemetry.db"
    _seed_sqlite(db_file)
    monkeypatch.setenv("AUTH_MODE", "local")
    monkeypatch.setenv("HEALTH_REPOSITORY", "sqlite")
    monkeypatch.setenv("DATABASE_PATH", str(db_file))

    client = _make_client_with_event()
    res = client.get("/api/v1/history?days=5")
    assert res.status_code == 200
    assert len(res.json()["labels"]) == 5
