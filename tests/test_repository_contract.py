"""
tests/test_repository_contract.py
Contract tests verifying 100% parity between SQLiteHealthRepository and
DynamoDBHealthRepository (backed by an in-memory DynamoDB fake supporting
KeyConditionExpression, GSI1, LastEvaluatedKey pagination, UnprocessedItems
retries, idempotent upserts, and DELETE tombstones).
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from repository import DynamoDBHealthRepository, SQLiteHealthRepository, get_health_repository
from repository.base import (
    ImportJobRecord,
    NormalizedHealthRecord,
    SourceDeleteTombstone,
)


def _eval_key_condition(expr: Any, item: Dict[str, Any]) -> bool:
    built = expr.get_expression()
    op = built["operator"]
    vals = built["values"]
    if op == "AND":
        return _eval_key_condition(vals[0], item) and _eval_key_condition(vals[1], item)
    key_name = vals[0].name
    target = vals[1]
    actual = item.get(key_name)
    if actual is None:
        return False
    if op == "=":
        return actual == target
    if op == "begins_with":
        return str(actual).startswith(str(target))
    if op == ">=":
        return str(actual) >= str(target)
    raise NotImplementedError(f"Unsupported Key condition operator: {op}")


class _FakeMetaClient:
    def __init__(self, fake_table: "FakeDynamoDBTable", fail_first_unprocessed: int = 0):
        self.fake_table = fake_table
        self.fail_first_unprocessed = fail_first_unprocessed

    def batch_write_item(self, RequestItems: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        batch = RequestItems[self.fake_table.table_name]
        unprocessed: List[Dict[str, Any]] = []
        for idx, req in enumerate(batch):
            if self.fail_first_unprocessed > 0 and idx == len(batch) - 1:
                self.fail_first_unprocessed -= 1
                unprocessed.append(req)
                continue
            item = dict(req["PutRequest"]["Item"])
            self.fake_table.put_item(Item=item)
        if unprocessed:
            return {"UnprocessedItems": {self.fake_table.table_name: unprocessed}}
        return {"UnprocessedItems": {}}


class _FakeMeta:
    def __init__(self, fake_table: "FakeDynamoDBTable", fail_first_unprocessed: int = 0):
        self.client = _FakeMetaClient(fake_table, fail_first_unprocessed=fail_first_unprocessed)


class FakeDynamoDBTable:
    """In-memory fake matching boto3 DynamoDB Table + pagination + UnprocessedItems."""

    def __init__(
        self,
        table_name: str = "HealthStore",
        page_size: int = 2,
        fail_first_unprocessed: int = 0,
    ):
        self.table_name = table_name
        self.page_size = page_size
        self.items: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.meta = _FakeMeta(self, fail_first_unprocessed=fail_first_unprocessed)

    def put_item(self, Item: Dict[str, Any]) -> None:
        self.items[(Item["PK"], Item["SK"])] = dict(Item)

    def get_item(self, Key: Dict[str, str]) -> Dict[str, Any]:
        found = self.items.get((Key["PK"], Key["SK"]))
        return {"Item": dict(found)} if found else {}

    def query(
        self,
        KeyConditionExpression: Any,
        IndexName: Optional[str] = None,
        ScanIndexForward: bool = True,
        Limit: Optional[int] = None,
        ExclusiveStartKey: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        matched = [
            dict(it)
            for it in self.items.values()
            if _eval_key_condition(KeyConditionExpression, it)
        ]
        sort_attr = "GSI1SK" if IndexName == "GSI1" else "SK"
        matched.sort(key=lambda it: str(it.get(sort_attr, "")), reverse=not ScanIndexForward)

        start_idx = 0
        if ExclusiveStartKey is not None:
            start_idx = int(ExclusiveStartKey["_cursor"])

        take = min(self.page_size, Limit) if Limit is not None else self.page_size
        page = matched[start_idx : start_idx + take]
        next_idx = start_idx + len(page)
        resp: Dict[str, Any] = {"Items": page}
        if next_idx < len(matched) and (Limit is None or len(page) < Limit):
            resp["LastEvaluatedKey"] = {"_cursor": next_idx}
        return resp


def _seed_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE daily_biometrics (
            date TEXT PRIMARY KEY, user_id TEXT, device_serial TEXT,
            total_sleep_min REAL, deep_sleep_min REAL, rem_sleep_min REAL,
            light_sleep_min REAL, awake_sleep_min REAL, sleep_score REAL,
            energy_score REAL, hrv_rmssd_ms REAL, hrv_sdnn_ms REAL,
            resting_hr_bpm REAL, hr_day_avg_bpm REAL, skin_temp_delta_c REAL,
            spo2_avg REAL, respiratory_rate_avg REAL, stress_avg REAL,
            alerted_stress_count INTEGER, step_count REAL, active_calories REAL
        );
        CREATE TABLE workouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, datauuid TEXT, date_ist TEXT,
            start_time_ist TEXT, exercise_name TEXT, duration_min REAL, calories REAL,
            distance_m REAL, mean_hr REAL, max_hr REAL, vo2_max REAL, recovery_hr_drop_1min REAL
        );
        CREATE TABLE daily_cardio_stress (
            date_ist TEXT PRIMARY KEY, stress_avg REAL, stress_max REAL,
            alerted_stress_count INTEGER, alerted_stress_times_ist TEXT,
            hr_avg_bpm REAL, hr_min_bpm REAL, hr_max_bpm REAL,
            hrv_rmssd_raw_ms REAL, hrv_sdnn_ms REAL, resp_rate_avg REAL,
            ecg_count INTEGER, breathing_cycles INTEGER, mindfulness_min REAL, mood_notes TEXT
        );
        CREATE TABLE sleep_details_and_naps (
            date_ist TEXT PRIMARY KEY, bedtime_ist TEXT, waketime_ist TEXT,
            total_sleep_min REAL, actual_sleep_min REAL, awake_min REAL,
            light_min REAL, deep_min REAL, rem_min REAL, sleep_score REAL,
            efficiency REAL, sleep_latency_min REAL, mental_recovery REAL,
            physical_recovery REAL, nap_count INTEGER, nap_total_min REAL, nap_energy_delta REAL
        );
        CREATE TABLE user_health_goals (
            goal_type TEXT PRIMARY KEY, target_value TEXT, updated_at_ist TEXT
        );
        CREATE TABLE user_context_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, date TEXT,
            event_type TEXT, trigger_reason TEXT, user_response TEXT,
            agent_guidance TEXT, context_summary TEXT
        );
    """)

    daily_rows = [
        ("2026-11-18", "u1", "GW7", 450.0, 85.0, 100.0, 240.0, 25.0, 82.0, 84.0, 72.0, 88.0, 52.0, 68.0, -0.1, 97.2, 14.1, 35.0, 0, 9500.0, 480.0),
        ("2026-11-19", "u1", "GW7", 440.0, 80.0, 95.0, 235.0, 30.0, 80.0, 81.0, 69.0, 84.0, 53.0, 70.0, 0.0, 97.0, 14.2, 42.0, 0, 10200.0, 520.0),
        ("2026-11-20", "u1", "GW7", 460.0, 90.0, 105.0, 240.0, 25.0, 86.0, 88.0, 75.0, 91.0, 51.0, 67.0, -0.05, 97.5, 13.9, 31.0, 0, 11400.0, 610.0),
        ("2026-11-21", "u1", "GW7", 435.0, 78.0, 92.0, 235.0, 30.0, 79.0, 80.0, 68.0, 82.0, 54.0, 71.0, 0.1, 96.8, 14.4, 48.0, 1, 8800.0, 440.0),
        ("2026-11-22", "u1", "GW7", 330.0, 45.0, 65.0, 190.0, 30.0, 62.0, 58.0, 42.0, 55.0, 62.0, 79.0, 0.65, 95.8, 15.6, 72.0, 3, 6200.0, 310.0),
    ]
    cur.executemany(
        "INSERT INTO daily_biometrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);",
        daily_rows,
    )
    cur.execute(
        "INSERT INTO workouts (datauuid, date_ist, start_time_ist, exercise_name, duration_min, calories, distance_m, mean_hr, max_hr, vo2_max, recovery_hr_drop_1min) "
        "VALUES ('ex-1', '2026-11-21', '2026-11-21 17:00:00', 'Running', 42.5, 410.0, 6500.0, 152.0, 174.0, 46.2, 28.0);"
    )
    cur.execute(
        "INSERT INTO workouts (datauuid, date_ist, start_time_ist, exercise_name, duration_min, calories, distance_m, mean_hr, max_hr, vo2_max, recovery_hr_drop_1min) "
        "VALUES ('ex-2', '2026-11-22', '2026-11-22 07:15:00', 'Walking', 30.0, 140.0, 2400.0, 108.0, 122.0, 0.0, 18.0);"
    )
    cur.execute(
        "INSERT INTO daily_cardio_stress VALUES ('2026-11-22', 72.0, 91.0, 3, ?, 79.0, 58.0, 132.0, 42.0, 55.0, 15.6, 1, 5, 10.0, ?);",
        (json.dumps(["11:20", "14:45", "16:10"]), json.dumps(["tense"])),
    )
    cur.execute(
        "INSERT INTO sleep_details_and_naps VALUES ('2026-11-22', '2026-11-21 23:45:00', '2026-11-22 05:15:00', 330.0, 300.0, 30.0, 190.0, 45.0, 65.0, 62.0, 90.9, 18.0, 55.0, 61.0, 0, 0.0, 0.0);"
    )
    cur.execute("INSERT INTO user_health_goals VALUES ('sleep_goal', '22:30 - 06:00', '2026-11-20 08:00:00');")
    conn.commit()
    conn.close()


def _seed_dynamo(repo: DynamoDBHealthRepository) -> None:
    repo.upsert_daily_items("DAILY#", "date", [
        {"date": "2026-11-18", "total_sleep_min": 450.0, "deep_sleep_min": 85.0, "rem_sleep_min": 100.0, "sleep_score": 82.0, "energy_score": 84.0, "hrv_rmssd_ms": 72.0, "resting_hr_bpm": 52.0, "skin_temp_delta_c": -0.1, "spo2_avg": 97.2, "stress_avg": 35.0, "step_count": 9500.0, "active_calories": 480.0},
        {"date": "2026-11-19", "total_sleep_min": 440.0, "deep_sleep_min": 80.0, "rem_sleep_min": 95.0, "sleep_score": 80.0, "energy_score": 81.0, "hrv_rmssd_ms": 69.0, "resting_hr_bpm": 53.0, "skin_temp_delta_c": 0.0, "spo2_avg": 97.0, "stress_avg": 42.0, "step_count": 10200.0, "active_calories": 520.0},
        {"date": "2026-11-20", "total_sleep_min": 460.0, "deep_sleep_min": 90.0, "rem_sleep_min": 105.0, "sleep_score": 86.0, "energy_score": 88.0, "hrv_rmssd_ms": 75.0, "resting_hr_bpm": 51.0, "skin_temp_delta_c": -0.05, "spo2_avg": 97.5, "stress_avg": 31.0, "step_count": 11400.0, "active_calories": 610.0},
        {"date": "2026-11-21", "total_sleep_min": 435.0, "deep_sleep_min": 78.0, "rem_sleep_min": 92.0, "sleep_score": 79.0, "energy_score": 80.0, "hrv_rmssd_ms": 68.0, "resting_hr_bpm": 54.0, "skin_temp_delta_c": 0.1, "spo2_avg": 96.8, "stress_avg": 48.0, "step_count": 8800.0, "active_calories": 440.0},
        {"date": "2026-11-22", "total_sleep_min": 330.0, "deep_sleep_min": 45.0, "rem_sleep_min": 65.0, "sleep_score": 62.0, "energy_score": 58.0, "hrv_rmssd_ms": 42.0, "resting_hr_bpm": 62.0, "skin_temp_delta_c": 0.65, "spo2_avg": 95.8, "stress_avg": 72.0, "step_count": 6200.0, "active_calories": 310.0},
    ])
    repo.upsert_source_records([
        NormalizedHealthRecord(
            source_system="SAMSUNG_HEALTH_ZIP",
            source_data_type="EXERCISE",
            source_record_id="ex-1",
            event_time_utc="2026-11-21T11:30:00Z",
            change_time_utc="2026-11-21T12:15:00Z",
            date_ist="2026-11-21",
            payload={
                "date_ist": "2026-11-21", "start_time_ist": "2026-11-21 17:00:00",
                "exercise_name": "Running", "duration_min": 42.5, "calories": 410.0,
                "distance_m": 6500.0, "mean_hr": 152.0, "max_hr": 174.0,
                "vo2_max": 46.2, "recovery_hr_drop_1min": 28.0,
            },
        ),
        NormalizedHealthRecord(
            source_system="SAMSUNG_HEALTH_ZIP",
            source_data_type="EXERCISE",
            source_record_id="ex-2",
            event_time_utc="2026-11-22T01:45:00Z",
            change_time_utc="2026-11-22T02:20:00Z",
            date_ist="2026-11-22",
            payload={
                "date_ist": "2026-11-22", "start_time_ist": "2026-11-22 07:15:00",
                "exercise_name": "Walking", "duration_min": 30.0, "calories": 140.0,
                "distance_m": 2400.0, "mean_hr": 108.0, "max_hr": 122.0,
                "vo2_max": 0.0, "recovery_hr_drop_1min": 18.0,
            },
        ),
    ])
    repo.upsert_daily_items("DAILY_CARDIO#", "date_ist", [{
        "date_ist": "2026-11-22", "stress_avg": 72.0, "stress_max": 91.0,
        "alerted_stress_count": 3, "alerted_stress_times_ist": ["11:20", "14:45", "16:10"],
        "hr_avg_bpm": 79.0, "hr_min_bpm": 58.0, "hr_max_bpm": 132.0,
        "hrv_rmssd_raw_ms": 42.0, "hrv_sdnn_ms": 55.0, "resp_rate_avg": 15.6,
        "ecg_count": 1, "breathing_cycles": 5, "mindfulness_min": 10.0, "mood_notes": ["tense"],
    }])
    repo.upsert_daily_items("DAILY_SLEEP#", "date_ist", [{
        "date_ist": "2026-11-22", "bedtime_ist": "2026-11-21 23:45:00",
        "waketime_ist": "2026-11-22 05:15:00", "total_sleep_min": 330.0,
        "actual_sleep_min": 300.0, "awake_min": 30.0, "light_min": 190.0,
        "deep_min": 45.0, "rem_min": 65.0, "sleep_score": 62.0, "efficiency": 90.9,
        "sleep_latency_min": 18.0, "mental_recovery": 55.0, "physical_recovery": 61.0,
        "nap_count": 0, "nap_total_min": 0.0, "nap_energy_delta": 0.0,
    }])
    repo.upsert_daily_items("GOAL#", "goal_type", [{
        "goal_type": "sleep_goal", "target_value": "22:30 - 06:00", "updated_at_ist": "2026-11-20 08:00:00",
    }])


def test_sqlite_and_dynamodb_parity(tmp_path: Path):
    db_file = tmp_path / "test_telemetry.db"
    _seed_sqlite(db_file)
    sqlite_repo = SQLiteHealthRepository(db_path=str(db_file))

    fake_table = FakeDynamoDBTable(page_size=2, fail_first_unprocessed=1)
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore",
        user_id="cognito-sub-1",
        table=fake_table,
        sleep_fn=lambda _: None,
    )
    _seed_dynamo(ddb_repo)

    assert sqlite_repo.get_sleep_summary(5) == ddb_repo.get_sleep_summary(5)
    assert sqlite_repo.get_hrv_trend(5) == ddb_repo.get_hrv_trend(5)
    assert sqlite_repo.detect_biometric_anomalies(1.5, 5) == ddb_repo.detect_biometric_anomalies(1.5, 5)
    assert sqlite_repo.get_daily_readiness_snapshot(5) == ddb_repo.get_daily_readiness_snapshot(5)
    assert sqlite_repo.get_workout_history(14) == ddb_repo.get_workout_history(14)
    assert sqlite_repo.get_stress_and_cardio_trends(14) == ddb_repo.get_stress_and_cardio_trends(14)
    assert sqlite_repo.get_granular_sleep_and_goals(7) == ddb_repo.get_granular_sleep_and_goals(7)
    assert sqlite_repo.get_history_series(14) == ddb_repo.get_history_series(14)

    s_count, s_latest = sqlite_repo.get_latest_daily_biometrics(2)
    d_count, d_latest = ddb_repo.get_latest_daily_biometrics(2)
    assert s_count == d_count == 5
    assert [r["date"] for r in s_latest] == [r["date"] for r in d_latest] == ["2026-11-22", "2026-11-21"]


def test_dynamodb_idempotency_tombstone_and_context_memory():
    fake_table = FakeDynamoDBTable(page_size=2)
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore", user_id="cognito-sub-1", table=fake_table, sleep_fn=lambda _: None
    )
    rec = NormalizedHealthRecord(
        source_system="SAMSUNG_HEALTH_DATA_SDK",
        source_data_type="EXERCISE",
        source_record_id="sdk-uid-99",
        event_time_utc="2026-11-22T06:00:00Z",
        change_time_utc="2026-11-22T06:30:00Z",
        date_ist="2026-11-22",
        payload={
            "date_ist": "2026-11-22", "start_time_ist": "2026-11-22 11:30:00",
            "exercise_name": "Cycling", "duration_min": 40.0, "calories": 350.0,
            "distance_m": 15000.0, "mean_hr": 140.0, "max_hr": 162.0,
            "vo2_max": 0.0, "recovery_hr_drop_1min": 22.0,
        },
    )
    ddb_repo.upsert_source_records([rec])
    ddb_repo.upsert_source_records([rec])  # Duplicate replay
    assert ddb_repo.get_workout_history(14).total_workouts == 1

    # Delete removes payload & excludes record from queries
    res = ddb_repo.delete_source_records([
        SourceDeleteTombstone(
            source_data_type="EXERCISE",
            source_record_id="sdk-uid-99",
            change_time_utc="2026-11-22T07:00:00Z",
            deleted_at_utc="2026-11-22T07:01:00Z",
        )
    ])
    assert res.deleted_count == 1
    assert ddb_repo.get_workout_history(14).total_workouts == 0
    raw_tombstone = fake_table.items[("USER#cognito-sub-1", "RECORD#EXERCISE#sdk-uid-99")]
    assert raw_tombstone["is_deleted"] is True
    assert "payload" not in raw_tombstone

    # Context memory + import job tracking
    ddb_repo.save_user_context_memory("2026-11-22", "proactive_checkin", "High stress", "Late work", "Breathe", "Late deadline")
    ctx = ddb_repo.get_recent_user_context(5)
    assert ctx.entries_returned == 1
    assert ctx.entries[0].context_summary == "Late deadline"

    job = ImportJobRecord(
        import_id="imp-123", object_key="imports/export.zip", status="COMPLETED",
        created_at_utc="2026-11-22T08:00:00Z", updated_at_utc="2026-11-22T08:01:00Z",
        source_filename="export.zip", record_counts={"daily_biometrics": 629},
    )
    ddb_repo.record_import_job(job)
    assert ddb_repo.get_import_job("imp-123") == job


def test_factory_fails_loudly_when_dynamodb_unconfigured(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEALTH_REPOSITORY", "dynamodb")
    monkeypatch.delenv("DYNAMODB_TABLE", raising=False)
    monkeypatch.delenv("HEALTH_USER_ID", raising=False)
    with pytest.raises(RuntimeError):
        get_health_repository()


def test_chat_history_and_coach_insight_parity(tmp_path: Path):
    db_path = tmp_path / "chat_test.db"
    _seed_sqlite(db_path)
    sqlite_repo = SQLiteHealthRepository(db_path=db_path)
    ddb_repo = DynamoDBHealthRepository(
        table_name="HealthStore",
        user_id="cognito-sub-chat",
        table=FakeDynamoDBTable(),
        sleep_fn=lambda _: None,
    )

    for repo in (sqlite_repo, ddb_repo):
        assert repo.get_chat_history("sess-1", limit=12) == []
        repo.append_chat_turns("sess-1", [
            {"role": "user", "content": "How was my sleep?"},
            {"role": "assistant", "content": "You slept 7h 15m."},
            {"role": "user", "content": "What about HRV?"},
            {"role": "assistant", "content": "HRV is stable."},
        ])
        assert repo.get_chat_history("sess-1", limit=2) == [
            {"role": "user", "content": "What about HRV?"},
            {"role": "assistant", "content": "HRV is stable."},
        ]
        assert len(repo.get_chat_history("sess-1", limit=12)) == 4
        assert repo.get_chat_history("sess-other", limit=12) == []

        assert repo.get_coach_insight("2026-12-22", cycle="daily") is None
        insight = {"readiness_score": 82.5, "summary": "Good recovery day"}
        repo.save_coach_insight("2026-12-22", insight, cycle="daily")
        assert repo.get_coach_insight("2026-12-22", cycle="daily") == insight
        assert repo.get_coach_insight("2026-12-22", cycle="evening") is None
