"""
cloud/api_lambda.py
Lightweight Phase 1 FastAPI + Mangum Lambda entrypoint.
Exposes Cognito-protected health telemetry and admin ZIP import endpoints
backed by HealthRepository without importing heavy local ML dependencies.
"""

import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cloud.auth import require_authenticated_user
from cloud.zip_import_handler import create_presigned_zip_upload
from repository import DynamoDBHealthRepository, get_health_repository


class ImportUploadRequest(BaseModel):
    filename: str = Field(default="samsung_health_export.zip")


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


lambda_handler = Mangum(app, lifespan="off")
