"""
cloud/api_lambda.py
Lightweight Phase 1 FastAPI + Mangum Lambda entrypoint.
Exposes Cognito-protected health telemetry and admin ZIP import endpoints
backed by HealthRepository without importing heavy local ML dependencies.
"""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cloud.auth import require_authenticated_user
from cloud.zip_import_handler import create_presigned_zip_upload
from repository import DynamoDBHealthRepository, get_health_repository
from repository.base import NormalizedHealthRecord, SourceDeleteTombstone

ALLOWED_SYNC_DATA_TYPES = {
    "ENERGY_SCORE",
    "SLEEP",
    "BLOOD_OXYGEN",
    "SKIN_TEMPERATURE",
    "EXERCISE",
    "HEART_RATE",
    "HRV",
    "RESTING_HEART_RATE",
    "STEPS",
    "ACTIVITY_SUMMARY",
    "SLEEP_GOAL",
    "STEPS_GOAL",
}
MAX_SYNC_BATCH_ITEMS = 250


class ImportUploadRequest(BaseModel):
    filename: str = Field(default="samsung_health_export.zip")


class SyncBatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["UPSERT", "DELETE"]
    source_system: Literal["SAMSUNG_HEALTH_DATA_SDK"] = "SAMSUNG_HEALTH_DATA_SDK"
    source_data_type: str
    source_record_id: str = Field(min_length=1, max_length=256)
    change_time_utc: str = Field(min_length=1)
    event_time_utc: Optional[str] = None
    date_ist: Optional[str] = None
    source_device_id: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class SyncBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_run_id: str = Field(min_length=1)
    batch_id: str = Field(min_length=1)
    data_type: str
    window_start_utc: str
    window_end_utc: str
    items: List[SyncBatchItem]


app = FastAPI(
    title="Samsung-Health-AI-Plus Cloud API (Phase 1)",
    version="2.2.0",
)

cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:8000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/api/v1/history")
def get_history_trends(
    days: int = 14,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_history_series(days=days)


@app.get("/api/v1/anomalies")
def get_anomalies(
    z_threshold: float = 1.5,
    lookback_days: int = 30,
    user_id: str = Depends(require_authenticated_user),
):
    return (
        get_health_repository(user_id=user_id)
        .detect_biometric_anomalies(z_threshold=z_threshold, lookback_days=lookback_days)
        .model_dump()
    )


@app.get("/api/v1/sentinel/memory")
def get_memory_history(
    limit: int = 10,
    user_id: str = Depends(require_authenticated_user),
):
    return [
        e.model_dump()
        for e in get_health_repository(user_id=user_id).get_recent_user_context(limit=limit).entries
    ]


@app.get("/api/v1/telemetry/sleep")
def get_telemetry_sleep(
    days: int = 7,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_sleep_summary(days=days).model_dump()


@app.get("/api/v1/telemetry/hrv")
def get_telemetry_hrv(
    days: int = 14,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_hrv_trend(days=days).model_dump()


@app.get("/api/v1/telemetry/readiness")
def get_telemetry_readiness(
    days: int = 7,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_daily_readiness_snapshot(days=days).model_dump()


@app.get("/api/v1/telemetry/workouts")
def get_telemetry_workouts(
    days: int = 14,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_workout_history(days=days).model_dump()


@app.get("/api/v1/telemetry/stress")
def get_telemetry_stress(
    days: int = 14,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_stress_and_cardio_trends(days=days).model_dump()


@app.get("/api/v1/telemetry/sleep-goals")
def get_telemetry_sleep_goals(
    days: int = 7,
    user_id: str = Depends(require_authenticated_user),
):
    return get_health_repository(user_id=user_id).get_granular_sleep_and_goals(days=days).model_dump()


@app.post("/api/v1/admin/imports/request-upload")
def request_zip_import_upload(
    req: ImportUploadRequest,
    user_id: str = Depends(require_authenticated_user),
):
    repo = get_health_repository(user_id=user_id)
    if not isinstance(repo, DynamoDBHealthRepository):
        raise HTTPException(
            status_code=400,
            detail="Cloud ZIP upload requires HEALTH_REPOSITORY=dynamodb.",
        )
    try:
        return create_presigned_zip_upload(
            user_id=user_id,
            filename=req.filename,
            repo=repo,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/admin/imports/{import_id}")
def get_zip_import_status(
    import_id: str,
    user_id: str = Depends(require_authenticated_user),
):
    repo = get_health_repository(user_id=user_id)
    try:
        job = repo.get_import_job(import_id)
    except NotImplementedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail=f"Import job '{import_id}' not found.")
    return job.model_dump()


PRESERVED_EXERCISE_FIELDS = (
    "calories",
    "distance_m",
    "mean_hr",
    "max_hr",
    "min_hr",
    "vo2_max",
    "recovery_hr_drop_1min",
)


def _merge_exercise_payload(
    existing: Optional[Dict[str, Any]], incoming: Dict[str, Any]
) -> Dict[str, Any]:
    """Preserve non-zero existing workout metrics when an SDK update omits or zeroes them."""
    if not existing:
        return incoming
    merged = dict(incoming)
    for field in PRESERVED_EXERCISE_FIELDS:
        inc_val = merged.get(field)
        ext_val = existing.get(field)
        inc_missing_or_zero = inc_val is None or (isinstance(inc_val, (int, float)) and float(inc_val) == 0.0)
        ext_nonzero = isinstance(ext_val, (int, float)) and float(ext_val) > 0.0
        if inc_missing_or_zero and ext_nonzero:
            merged[field] = ext_val
    return merged


@app.post("/api/v1/sync/batches")
def ingest_sync_batch(
    req: SyncBatchRequest,
    user_id: str = Depends(require_authenticated_user),
):
    """Idempotently ingest a bounded batch of Samsung Health SDK UPSERT/DELETE changes."""
    dtype = req.data_type.strip().upper()
    if dtype not in ALLOWED_SYNC_DATA_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported sync data_type: {req.data_type}")
    if len(req.items) > MAX_SYNC_BATCH_ITEMS:
        raise HTTPException(
            status_code=400,
            detail=f"Batch exceeds max allowed size ({MAX_SYNC_BATCH_ITEMS} items).",
        )

    repo = get_health_repository(user_id=user_id)
    if not isinstance(repo, DynamoDBHealthRepository):
        raise HTTPException(
            status_code=400,
            detail="Incremental sync batches require HEALTH_REPOSITORY=dynamodb.",
        )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    upserts: List[NormalizedHealthRecord] = []
    deletes: List[SourceDeleteTombstone] = []

    for it in req.items:
        item_type = it.source_data_type.strip().upper()
        if item_type != dtype:
            raise HTTPException(
                status_code=400,
                detail=f"Item source_data_type '{item_type}' does not match batch data_type '{dtype}'.",
            )
        if it.operation == "UPSERT":
            evt = it.event_time_utc or it.change_time_utc
            payload = it.payload
            if dtype == "EXERCISE":
                existing_payload = repo.get_source_record_payload(dtype, it.source_record_id)
                payload = _merge_exercise_payload(existing_payload, payload)
            upserts.append(NormalizedHealthRecord(
                source_system="SAMSUNG_HEALTH_DATA_SDK",
                source_data_type=dtype,
                source_record_id=it.source_record_id,
                event_time_utc=evt,
                change_time_utc=it.change_time_utc,
                date_ist=it.date_ist or evt[:10],
                source_device_id=it.source_device_id,
                payload=payload,
            ))
        else:
            deletes.append(SourceDeleteTombstone(
                source_data_type=dtype,
                source_record_id=it.source_record_id,
                change_time_utc=it.change_time_utc,
                deleted_at_utc=now_utc,
            ))

    up_res = repo.upsert_source_records(upserts) if upserts else None
    if upserts:
        repo.apply_sync_records_to_daily(upserts)
    del_res = repo.delete_source_records(deletes) if deletes else None
    accepted = up_res.accepted_count if up_res else 0
    deleted = del_res.deleted_count if del_res else 0

    repo.record_sync_status(dtype, {
        "sync_run_id": req.sync_run_id,
        "last_batch_id": req.batch_id,
        "window_start_utc": req.window_start_utc,
        "window_end_utc": req.window_end_utc,
        "last_sync_utc": now_utc,
        "last_accepted_count": accepted,
        "last_deleted_count": deleted,
        "status": "OK",
    })
    return {
        "batch_id": req.batch_id,
        "data_type": dtype,
        "accepted_count": accepted,
        "deleted_count": deleted,
        "rejected_count": 0,
        "committed": True,
    }


@app.post("/api/v1/admin/rebuild-daily")
def rebuild_daily_projections(
    days: int = 7,
    user_id: str = Depends(require_authenticated_user),
):
    """Backfill DAILY# / DAILY_SLEEP# projections from recently synced RECORD# items."""
    repo = get_health_repository(user_id=user_id)
    if not isinstance(repo, DynamoDBHealthRepository):
        raise HTTPException(
            status_code=400,
            detail="Rebuild daily requires HEALTH_REPOSITORY=dynamodb.",
        )
    return repo.rebuild_daily_from_source_records(days=max(1, min(days, 30)))


@app.get("/api/v1/sync/status")
def get_sync_status(user_id: str = Depends(require_authenticated_user)):
    """Return per-data-type incremental sync watermarks and latest batch counts."""
    repo = get_health_repository(user_id=user_id)
    if not isinstance(repo, DynamoDBHealthRepository):
        raise HTTPException(
            status_code=400,
            detail="Sync status requires HEALTH_REPOSITORY=dynamodb.",
        )
    return {"statuses": repo.get_sync_statuses()}


lambda_handler = Mangum(app, lifespan="off")
