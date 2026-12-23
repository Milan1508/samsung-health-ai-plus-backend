"""
tests/test_sync_batches.py
Tests for Phase 2 backend incremental sync endpoints:
POST /api/v1/sync/batches and GET /api/v1/sync/status.
"""

from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

import cloud.api_lambda as api_module
from repository import DynamoDBHealthRepository
from tests.test_repository_contract import FakeDynamoDBTable


def _make_auth_client(sub: str | None = "sub-milan-1") -> TestClient:
    if sub is None:
        return TestClient(api_module.app)

    aws_event = {"requestContext": {"authorizer": {"jwt": {"claims": {"sub": sub}}}}}

    async def asgi_wrapper(scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope = dict(scope)
            scope["aws.event"] = aws_event
        await api_module.app(scope, receive, send)

    return TestClient(asgi_wrapper)


def test_sync_batches_upsert_idempotency_delete_and_status(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")

    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    monkeypatch.setattr(api_module, "get_health_repository", lambda user_id=None: ddb_repo)

    unauth = _make_auth_client(sub=None)
    assert unauth.post("/api/v1/sync/batches", json={}).status_code == 401
    assert unauth.get("/api/v1/sync/status").status_code == 401

    client = _make_auth_client("sub-milan-1")
    batch = {
        "sync_run_id": "run-1",
        "batch_id": "batch-1",
        "data_type": "EXERCISE",
        "window_start_utc": "2026-12-22T00:00:00Z",
        "window_end_utc": "2026-12-22T08:00:00Z",
        "items": [
            {
                "operation": "UPSERT",
                "source_data_type": "EXERCISE",
                "source_record_id": "sdk-ex-1",
                "change_time_utc": "2026-12-22T02:30:00Z",
                "event_time_utc": "2026-12-22T01:45:00Z",
                "date_ist": "2026-12-22",
                "payload": {
                    "date_ist": "2026-12-22", "start_time_ist": "2026-12-22 07:15:00",
                    "exercise_name": "Running", "duration_min": 35.0, "calories": 320.0,
                    "distance_m": 5200.0, "mean_hr": 148.0, "max_hr": 168.0,
                    "vo2_max": 0.0, "recovery_hr_drop_1min": 25.0,
                },
            }
        ],
    }

    r1 = client.post("/api/v1/sync/batches", json=batch)
    assert r1.status_code == 200 and r1.json()["accepted_count"] == 1 and r1.json()["committed"] is True
    # Duplicate replay -> still 1 workout
    r2 = client.post("/api/v1/sync/batches", json=batch)
    assert r2.status_code == 200
    assert ddb_repo.get_workout_history(14).total_workouts == 1

    # DELETE removes payload and excludes workout from reads
    del_batch = dict(batch, batch_id="batch-2", items=[{
        "operation": "DELETE",
        "source_data_type": "EXERCISE",
        "source_record_id": "sdk-ex-1",
        "change_time_utc": "2026-12-22T07:00:00Z",
    }])
    r3 = client.post("/api/v1/sync/batches", json=del_batch)
    assert r3.status_code == 200 and r3.json()["deleted_count"] == 1
    assert ddb_repo.get_workout_history(14).total_workouts == 0

    status_resp = client.get("/api/v1/sync/status")
    assert status_resp.status_code == 200
    statuses = status_resp.json()["statuses"]
    assert len(statuses) == 1 and statuses[0]["data_type"] == "EXERCISE" and statuses[0]["last_deleted_count"] == 1


def test_sync_batches_rejects_disallowed_type_extra_keys_and_oversized(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    monkeypatch.setattr(api_module, "get_health_repository", lambda user_id=None: ddb_repo)
    client = _make_auth_client("sub-milan-1")

    base = {
        "sync_run_id": "run-x", "batch_id": "b-x",
        "window_start_utc": "2026-12-22T00:00:00Z", "window_end_utc": "2026-12-22T01:00:00Z",
    }
    # Disallowed data_type
    assert client.post("/api/v1/sync/batches", json={**base, "data_type": "ARBITRARY", "items": []}).status_code == 400
    # Client-supplied PK forbidden by Pydantic extra="forbid"
    assert client.post("/api/v1/sync/batches", json={**base, "data_type": "HEART_RATE", "PK": "USER#evil", "items": []}).status_code == 422
    # Oversized batch
    too_many = [
        {"operation": "DELETE", "source_data_type": "HEART_RATE", "source_record_id": f"id-{i}", "change_time_utc": "2026-12-22T00:10:00Z"}
        for i in range(251)
    ]
    assert client.post("/api/v1/sync/batches", json={**base, "data_type": "HEART_RATE", "items": too_many}).status_code == 400


def test_sync_exercise_merge_preserves_existing_nonzero_fields(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    monkeypatch.setattr(api_module, "get_health_repository", lambda user_id=None: ddb_repo)
    client = _make_auth_client("sub-milan-1")

    # Seed richer ZIP-style workout
    base = {
        "sync_run_id": "run-m1", "batch_id": "b-m1", "data_type": "EXERCISE",
        "window_start_utc": "2026-12-22T00:00:00Z", "window_end_utc": "2026-12-22T08:00:00Z",
    }
    assert client.post("/api/v1/sync/batches", json={
        **base,
        "items": [{
            "operation": "UPSERT", "source_data_type": "EXERCISE", "source_record_id": "uid-1",
            "change_time_utc": "2026-12-22T02:00:00Z", "event_time_utc": "2026-12-22T01:00:00Z",
            "date_ist": "2026-12-22",
            "payload": {
                "date_ist": "2026-12-22", "start_time_ist": "2026-12-22 06:30:00",
                "exercise_name": "Running", "duration_min": 40.0, "calories": 420.5,
                "distance_m": 6500.0, "mean_hr": 152.0, "max_hr": 176.0, "min_hr": 110.0,
                "vo2_max": 46.8, "recovery_hr_drop_1min": 29.0,
            },
        }],
    }).status_code == 200

    # Incoming SDK update with real calories/hr, zero distance_m, omitted vo2_max/recovery
    assert client.post("/api/v1/sync/batches", json={
        **base,
        "batch_id": "b-m2",
        "items": [{
            "operation": "UPSERT", "source_data_type": "EXERCISE", "source_record_id": "uid-1",
            "change_time_utc": "2026-12-22T03:00:00Z", "event_time_utc": "2026-12-22T01:00:00Z",
            "date_ist": "2026-12-22",
            "payload": {
                "date_ist": "2026-12-22", "start_time_ist": "2026-12-22 06:30:00",
                "exercise_name": "Running", "duration_min": 41.0, "calories": 430.0,
                "distance_m": 0.0, "mean_hr": 153.0, "max_hr": 176.0,
            },
        }],
    }).status_code == 200

    saved = ddb_repo.get_source_record_payload("EXERCISE", "uid-1")
    assert saved is not None
    assert saved["duration_min"] == 41.0
    assert saved["calories"] == 430.0
    assert saved["distance_m"] == 6500.0
    assert saved["mean_hr"] == 153.0
    assert saved["min_hr"] == 110.0
    assert saved["vo2_max"] == 46.8
    assert saved["recovery_hr_drop_1min"] == 29.0


def test_sync_sleep_energy_steps_roll_up_to_daily(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    monkeypatch.setattr(api_module, "get_health_repository", lambda user_id=None: ddb_repo)
    client = _make_auth_client("sub-milan-1")

    def post(dtype: str, rid: str, date_ist: str, payload: Dict[str, Any]):
        return client.post("/api/v1/sync/batches", json={
            "sync_run_id": "run-r1", "batch_id": f"b-{dtype}", "data_type": dtype,
            "window_start_utc": "2026-12-22T18:00:00Z", "window_end_utc": "2026-12-23T04:00:00Z",
            "items": [{
                "operation": "UPSERT", "source_data_type": dtype, "source_record_id": rid,
                "change_time_utc": "2026-12-23T03:55:00Z", "event_time_utc": "2026-12-22T20:00:00Z",
                "date_ist": date_ist, "payload": payload,
            }],
        })

    assert post("SLEEP", "sl-1", "2026-12-22", {
        "duration_min": 465.0, "sleep_score": 84.0, "deep_sleep_min": 92.0,
        "rem_sleep_min": 105.0, "bedtime_ist": "2026-12-22 23:45:00", "waketime_ist": "2026-12-23 07:30:00",
    }).status_code == 200
    assert post("ENERGY_SCORE", "en-1", "2026-12-23", {"energy_score": 89.0}).status_code == 200
    assert post("STEPS", "STEPS#2026-12-23", "2026-12-23", {"step_count": 3240}).status_code == 200
    assert post("ACTIVITY_SUMMARY", "ACTIVITY_SUMMARY#2026-12-23", "2026-12-23", {"active_calories": 185.5}).status_code == 200
    assert post("BLOOD_OXYGEN", "bo-1", "2026-12-23", {"spo2_avg": 96.0}).status_code == 200

    sleep_resp = ddb_repo.get_sleep_summary(days=3)
    assert sleep_resp.records[-1].date == "2026-12-23"
    assert sleep_resp.records[-1].total_sleep_hours == 7.75
    assert sleep_resp.records[-1].deep_sleep_min == 92.0
    assert sleep_resp.records[-1].sleep_score == 84.0

    ready_resp = ddb_repo.get_daily_readiness_snapshot(days=3)
    assert ready_resp.records[-1].date == "2026-12-23"
    assert ready_resp.records[-1].energy_score == 89.0
    assert ready_resp.records[-1].step_count == 3240.0
    assert ready_resp.records[-1].active_calories == 185.5
    assert ready_resp.records[-1].spo2_avg == 96.0


def test_sync_hrv_and_rhr_rollup_with_heart_rate_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("ALLOWED_COGNITO_SUB", "sub-milan-1")
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="sub-milan-1", table=fake_table, sleep_fn=lambda _: None
    )
    monkeypatch.setattr(api_module, "get_health_repository", lambda user_id=None: ddb_repo)
    client = _make_auth_client("sub-milan-1")

    def post(dtype: str, items: list):
        return client.post("/api/v1/sync/batches", json={
            "sync_run_id": "run-h1", "batch_id": f"b-{dtype}", "data_type": dtype,
            "window_start_utc": "2026-12-23T00:00:00Z", "window_end_utc": "2026-12-23T06:00:00Z",
            "items": items,
        })

    # 1. HEART_RATE fallback derives resting_hr_bpm when official RHR is missing
    assert post("HEART_RATE", [
        {"operation": "UPSERT", "source_data_type": "HEART_RATE", "source_record_id": f"hr-{i}",
         "change_time_utc": "2026-12-23T04:00:00Z", "event_time_utc": "2026-12-23T02:00:00Z",
         "date_ist": "2026-12-23", "payload": {"heart_rate_bpm": bpm}}
        for i, bpm in enumerate([48.0, 50.0, 55.0, 62.0, 74.0])
    ]).status_code == 200
    assert ddb_repo.get_hrv_trend(days=1).records[-1].resting_hr_bpm == 48.0

    # 2. Health Connect HRV & RESTING_HEART_RATE override cleanly
    assert post("HRV", [
        {"operation": "UPSERT", "source_data_type": "HRV", "source_record_id": "hrv-1",
         "change_time_utc": "2026-12-23T04:00:00Z", "event_time_utc": "2026-12-23T02:00:00Z",
         "date_ist": "2026-12-23", "payload": {"hrv_rmssd_ms": 112.4}},
    ]).status_code == 200
    assert post("RESTING_HEART_RATE", [
        {"operation": "UPSERT", "source_data_type": "RESTING_HEART_RATE", "source_record_id": "rhr-1",
         "change_time_utc": "2026-12-23T04:00:00Z", "event_time_utc": "2026-12-23T02:00:00Z",
         "date_ist": "2026-12-23", "payload": {"resting_hr_bpm": 51.0}},
    ]).status_code == 200
    latest = ddb_repo.get_hrv_trend(days=1).records[-1]
    assert latest.hrv_rmssd_ms == 112.4
    assert latest.resting_hr_bpm == 51.0
