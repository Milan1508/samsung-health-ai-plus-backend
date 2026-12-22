"""
cloud/zip_import_handler.py
Handles short-lived S3 presigned ZIP upload URLs and S3 ObjectCreated
Lambda ingestion using SamsungHealthZipIngester -> DynamoDBHealthRepository.
"""

import logging
import os
import tempfile
import urllib.parse
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from repository.base import ImportJobRecord
from repository.dynamodb_repo import DynamoDBHealthRepository
from scripts.ingest_samsung_export import SamsungHealthZipIngester

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_presigned_zip_upload(
    user_id: str,
    filename: str,
    repo: DynamoDBHealthRepository,
    bucket_name: Optional[str] = None,
    s3_client: Optional[Any] = None,
    expires_in_seconds: int = 900,
) -> Dict[str, Any]:
    """Generate a short-lived S3 PUT URL and record a PENDING_UPLOAD import job."""
    clean_name = Path(filename or "").name
    if not clean_name.lower().endswith(".zip"):
        raise ValueError("Only .zip Samsung Health export archives are supported.")

    bucket = (bucket_name or os.environ.get("IMPORT_BUCKET", "")).strip()
    if not bucket:
        raise RuntimeError("IMPORT_BUCKET environment variable is required for presigned uploads.")

    import_id = uuid.uuid4().hex
    object_key = f"imports/{user_id}/{import_id}.zip"
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    expires_at = (now_dt + timedelta(seconds=expires_in_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")

    if s3_client is None:
        import boto3
        from botocore.config import Config

        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-south-1"
        s3_client = boto3.client(
            "s3",
            region_name=region,
            endpoint_url=f"https://s3.{region}.amazonaws.com",
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
        )

    presigned_url = s3_client.generate_presigned_url(
        ClientMethod="put_object",
        Params={
            "Bucket": bucket,
            "Key": object_key,
            "ContentType": "application/zip",
        },
        ExpiresIn=expires_in_seconds,
    )

    repo.record_import_job(ImportJobRecord(
        import_id=import_id,
        object_key=object_key,
        status="PENDING_UPLOAD",
        created_at_utc=now_iso,
        updated_at_utc=now_iso,
        source_filename=clean_name,
    ))
    return {
        "import_id": import_id,
        "object_key": object_key,
        "presigned_url": presigned_url,
        "expires_at": expires_at,
    }


def import_zip_file_to_repo(
    zip_path: Path,
    repo: DynamoDBHealthRepository,
    import_id: str,
    object_key: str,
    source_filename: Optional[str] = None,
) -> ImportJobRecord:
    """Parse a local/tmp Samsung Health ZIP and idempotently write all datasets to DynamoDB."""
    existing = repo.get_import_job(import_id)
    created_at = existing.created_at_utc if existing else _utc_now_iso()
    filename = source_filename or (existing.source_filename if existing else Path(zip_path).name)

    repo.record_import_job(ImportJobRecord(
        import_id=import_id,
        object_key=object_key,
        status="PROCESSING",
        created_at_utc=created_at,
        updated_at_utc=_utc_now_iso(),
        source_filename=filename,
    ))

    try:
        ingester = SamsungHealthZipIngester()
        bundle = ingester.extract_normalized_bundle(Path(zip_path), user_id=repo.user_id)

        daily_n = repo.upsert_daily_items("DAILY#", "date", bundle["daily_biometrics"])
        cardio_n = repo.upsert_daily_items("DAILY_CARDIO#", "date_ist", bundle["daily_cardio_stress"])
        sleep_n = repo.upsert_daily_items("DAILY_SLEEP#", "date_ist", bundle["sleep_details_and_naps"])
        goals_n = repo.upsert_daily_items("GOAL#", "goal_type", bundle["user_health_goals"])
        workout_res = repo.upsert_source_records(bundle["workout_records"])

        counts = {
            "daily_biometrics": daily_n,
            "workouts": workout_res.accepted_count,
            "daily_cardio_stress": cardio_n,
            "sleep_details_and_naps": sleep_n,
            "user_health_goals": goals_n,
        }
        completed = ImportJobRecord(
            import_id=import_id,
            object_key=object_key,
            status="COMPLETED",
            created_at_utc=created_at,
            updated_at_utc=_utc_now_iso(),
            source_filename=filename,
            record_counts=counts,
        )
        repo.record_import_job(completed)
        logger.info("ZIP import completed import_id=%s counts=%s", import_id, counts)
        return completed
    except Exception as exc:
        failed = ImportJobRecord(
            import_id=import_id,
            object_key=object_key,
            status="FAILED",
            created_at_utc=created_at,
            updated_at_utc=_utc_now_iso(),
            source_filename=filename,
            error_message=str(exc)[:300],
        )
        repo.record_import_job(failed)
        logger.exception("ZIP import failed import_id=%s", import_id)
        raise


def _parse_import_key(object_key: str) -> tuple[str, str]:
    """Extract (user_id, import_id) from 'imports/<user_id>/<import_id>.zip'."""
    parts = Path(object_key).parts
    if len(parts) < 3 or parts[0] != "imports":
        raise ValueError(f"Unexpected staging S3 key format: {object_key}")
    user_id = parts[1]
    import_id = Path(parts[-1]).stem
    return user_id, import_id


def s3_import_lambda_handler(
    event: Dict[str, Any],
    context: Any,
    s3_client: Optional[Any] = None,
    repo_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """AWS Lambda entrypoint triggered by S3 ObjectCreated notifications for staging ZIPs."""
    if s3_client is None:
        import boto3
        from botocore.config import Config

        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-south-1"
        s3_client = boto3.client(
            "s3",
            region_name=region,
            endpoint_url=f"https://s3.{region}.amazonaws.com",
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
        )

    results = []
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        raw_key = record["s3"]["object"]["key"]
        object_key = urllib.parse.unquote_plus(raw_key)
        user_id, import_id = _parse_import_key(object_key)
        repo = (
            repo_factory(user_id)
            if repo_factory is not None
            else DynamoDBHealthRepository(user_id=user_id)
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            local_zip = Path(tmp_dir) / f"{import_id}.zip"
            s3_client.download_file(bucket, object_key, str(local_zip))
            job = import_zip_file_to_repo(
                zip_path=local_zip,
                repo=repo,
                import_id=import_id,
                object_key=object_key,
            )

        # Delete raw ZIP staging object immediately after verified import
        s3_client.delete_object(Bucket=bucket, Key=object_key)
        results.append(job.model_dump())

    return {"processed": len(results), "jobs": results}
