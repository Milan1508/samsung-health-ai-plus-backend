"""
tests/test_zip_import.py
End-to-end tests for Samsung Health ZIP normalization parity (SQLite vs DynamoDB),
S3 Lambda handler idempotency, presigned upload creation, and ZIP path-traversal rejection.
"""

import io
import zipfile
from pathlib import Path
from typing import Any, Dict

import pytest

from cloud.zip_import_handler import (
    create_presigned_zip_upload,
    import_zip_file_to_repo,
    s3_import_lambda_handler,
)
from repository import DynamoDBHealthRepository, SQLiteHealthRepository
from scripts.ingest_samsung_export import SamsungHealthZipIngester
from tests.test_repository_contract import FakeDynamoDBTable


def _csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    buf = io.StringIO()
    buf.write("com.samsung.health.export,1,metadata\n")
    buf.write(",".join(header) + "\n")
    for r in rows:
        buf.write(",".join(r) + "\n")
    return buf.getvalue().encode("utf-8")


def _build_sample_samsung_zip(zip_path: Path, malicious_entry: bool = False) -> None:
    with zipfile.ZipFile(zip_path, "w") as z:
        if malicious_entry:
            z.writestr("../escape.txt", "bad")
            return

        # 1. Sleep (UTC -> IST +05:30; 2026-11-21 17:30 UTC = 2026-11-21 23:00 IST)
        z.writestr(
            "com.samsung.shealth.sleep.20261122.csv",
            _csv_bytes(
                [
                    "com.samsung.health.sleep.datauuid",
                    "com.samsung.health.sleep.start_time",
                    "com.samsung.health.sleep.end_time",
                    "sleep_score",
                    "efficiency",
                    "sleep_duration",
                    "mental_recovery",
                    "physical_recovery",
                    "original_wake_up_time",
                ],
                [
                    ["slp-1", "2026-11-21 17:30:00.000", "2026-11-22 00:30:00.000", "81", "92.0", "420", "70", "75", ""],
                ],
            ),
        )
        z.writestr(
            "com.samsung.health.sleep_stage.20261122.csv",
            _csv_bytes(
                ["sleep_id", "stage", "start_time", "end_time"],
                [
                    ["slp-1", "40003", "2026-11-21 18:00:00.000", "2026-11-21 19:20:00.000"],  # 80m deep
                    ["slp-1", "40004", "2026-11-21 20:00:00.000", "2026-11-21 21:30:00.000"],  # 90m REM
                    ["slp-1", "40002", "2026-11-21 21:30:00.000", "2026-11-22 00:10:00.000"],  # 160m light
                ],
            ),
        )
        # 2. Vitality / Energy Score
        z.writestr(
            "com.samsung.shealth.vitality_score.20261122.csv",
            _csv_bytes(
                ["day_time", "total_score", "shr_value", "shrv_value"],
                [["2026-11-22 00:00:00", "85", "51.0", "74.5"]],
            ),
        )
        # 3. Steps & Calories
        z.writestr(
            "com.samsung.shealth.step_daily_trend.20261122.csv",
            _csv_bytes(
                ["day_time", "count", "calorie", "source_type"],
                [["2026-11-22 00:00:00", "10500", "420", "-2"]],
            ),
        )
        # 4. Exercise
        z.writestr(
            "com.samsung.shealth.exercise.20261122.csv",
            _csv_bytes(
                [
                    "com.samsung.health.exercise.datauuid",
                    "com.samsung.health.exercise.start_time",
                    "com.samsung.health.exercise.end_time",
                    "com.samsung.health.exercise.exercise_type",
                    "com.samsung.health.exercise.duration",
                    "com.samsung.health.exercise.calorie",
                    "com.samsung.health.exercise.distance",
                    "com.samsung.health.exercise.mean_heart_rate",
                    "com.samsung.health.exercise.max_heart_rate",
                    "com.samsung.health.exercise.min_heart_rate",
                    "com.samsung.health.exercise.vo2_max",
                ],
                [
                    ["ex-uuid-1", "2026-11-22 01:30:00.000", "2026-11-22 02:15:00.000", "1002", "2700000", "390", "6200", "150", "172", "95", "46.5"],
                ],
            ),
        )
        # 5. Sleep goal
        z.writestr(
            "com.samsung.shealth.sleep_goal.20261122.csv",
            _csv_bytes(
                ["bed_time", "wake_up_time", "update_time"],
                [["81000000", "21600000", "2026-11-20 03:00:00"]],
            ),
        )


class FakeS3Client:
    def __init__(self, initial_files: Dict[tuple[str, str], bytes] | None = None):
        self.objects: Dict[tuple[str, str], bytes] = dict(initial_files or {})
        self.deleted_keys: list[tuple[str, str]] = []

    def generate_presigned_url(self, ClientMethod: str, Params: Dict[str, Any], ExpiresIn: int) -> str:
        return f"https://s3.ap-south-1.amazonaws.com/{Params['Bucket']}/{Params['Key']}?expires={ExpiresIn}"

    def download_file(self, bucket: str, key: str, dest: str) -> None:
        Path(dest).write_bytes(self.objects[(bucket, key)])

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)
        self.deleted_keys.append((Bucket, Key))


def test_zip_import_sqlite_vs_dynamodb_parity_and_retry(tmp_path: Path):
    zip_file = tmp_path / "samsunghealth_milan_20261122.zip"
    db_file = tmp_path / "local.db"
    _build_sample_samsung_zip(zip_file)

    # 1. Local SQLite ingest
    SamsungHealthZipIngester(export_dir=zip_file, db_path=db_file).ingest()
    sqlite_repo = SQLiteHealthRepository(db_path=str(db_file))

    # 2. Cloud S3 Lambda ingest (including duplicate replay)
    fake_table = FakeDynamoDBTable(page_size=2)
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="cognito-sub-1", table=fake_table, sleep_fn=lambda _: None
    )
    object_key = "imports/cognito-sub-1/job-001.zip"
    fake_s3 = FakeS3Client({("staging-bucket", object_key): zip_file.read_bytes()})

    s3_event = {
        "Records": [{"s3": {"bucket": {"name": "staging-bucket"}, "object": {"key": object_key}}}]
    }
    resp1 = s3_import_lambda_handler(s3_event, None, s3_client=fake_s3, repo_factory=lambda _: ddb_repo)
    assert resp1["processed"] == 1
    assert resp1["jobs"][0]["status"] == "COMPLETED"
    assert ("staging-bucket", object_key) in fake_s3.deleted_keys

    # Replay S3 event -> must remain idempotent with zero duplicate workouts
    fake_s3.objects[("staging-bucket", object_key)] = zip_file.read_bytes()
    s3_import_lambda_handler(s3_event, None, s3_client=fake_s3, repo_factory=lambda _: ddb_repo)

    assert sqlite_repo.get_sleep_summary(7) == ddb_repo.get_sleep_summary(7)
    assert sqlite_repo.get_hrv_trend(14) == ddb_repo.get_hrv_trend(14)
    assert sqlite_repo.get_daily_readiness_snapshot(7) == ddb_repo.get_daily_readiness_snapshot(7)
    assert sqlite_repo.get_workout_history(14) == ddb_repo.get_workout_history(14)
    assert sqlite_repo.get_granular_sleep_and_goals(7) == ddb_repo.get_granular_sleep_and_goals(7)
    assert ddb_repo.get_workout_history(14).total_workouts == 1


def test_presigned_upload_and_path_traversal_rejection(tmp_path: Path):
    fake_table = FakeDynamoDBTable()
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="cognito-sub-1", table=fake_table, sleep_fn=lambda _: None
    )
    fake_s3 = FakeS3Client()

    presigned = create_presigned_zip_upload(
        user_id="cognito-sub-1",
        filename="export.zip",
        repo=ddb_repo,
        bucket_name="staging-bucket",
        s3_client=fake_s3,
    )
    assert presigned["object_key"].startswith("imports/cognito-sub-1/")
    job = ddb_repo.get_import_job(presigned["import_id"])
    assert job is not None and job.status == "PENDING_UPLOAD"

    with pytest.raises(ValueError):
        create_presigned_zip_upload(
            user_id="cognito-sub-1",
            filename="not_a_zip.txt",
            repo=ddb_repo,
            bucket_name="staging-bucket",
            s3_client=fake_s3,
        )

    bad_zip = tmp_path / "malicious.zip"
    _build_sample_samsung_zip(bad_zip, malicious_entry=True)
    with pytest.raises(ValueError, match="Path traversal"):
        import_zip_file_to_repo(
            zip_path=bad_zip,
            repo=ddb_repo,
            import_id=presigned["import_id"],
            object_key=presigned["object_key"],
        )
    failed_job = ddb_repo.get_import_job(presigned["import_id"])
    assert failed_job is not None and failed_job.status == "FAILED"
