"""
repository/base.py
Persistence abstraction decoupling FastMCP tools, LangGraph agents, and FastAPI
from direct SQLite vs Amazon DynamoDB storage details.
"""

from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple
from pydantic import BaseModel, Field

from mcp_server.schemas import (
    AnomalyDetectionResponse,
    CardioStressTrendResponse,
    DailyReadinessSnapshotResponse,
    HRVTrendResponse,
    RecentUserContextResponse,
    SleepGoalsAndNapsResponse,
    SleepSummaryResponse,
    WorkoutHistoryResponse,
)


class NormalizedHealthRecord(BaseModel):
    """Canonical normalized record used by both ZIP bootstrap and SDK incremental sync."""

    source_system: Literal["SAMSUNG_HEALTH_ZIP", "SAMSUNG_HEALTH_DATA_SDK"]
    source_data_type: str
    source_record_id: str
    event_time_utc: str
    change_time_utc: str
    date_ist: str
    source_device_id: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class SourceDeleteTombstone(BaseModel):
    """Minimal tombstone stored when Samsung Health SDK reports a DELETE."""

    source_system: Literal["SAMSUNG_HEALTH_DATA_SDK"] = "SAMSUNG_HEALTH_DATA_SDK"
    source_data_type: str
    source_record_id: str
    change_time_utc: str
    deleted_at_utc: str


class BatchWriteResult(BaseModel):
    """Summary returned after idempotent batch persistence."""

    accepted_count: int = 0
    deleted_count: int = 0
    unprocessed_count: int = 0


class ImportJobRecord(BaseModel):
    """Status metadata for a one-time historical Samsung Health ZIP import."""

    import_id: str
    object_key: str
    status: Literal["PENDING_UPLOAD", "PROCESSING", "COMPLETED", "FAILED"]
    created_at_utc: str
    updated_at_utc: str
    source_filename: Optional[str] = None
    record_counts: Dict[str, int] = Field(default_factory=dict)
    error_message: Optional[str] = None


class HealthRepository(Protocol):
    """Storage-agnostic contract implemented by SQLite and DynamoDB repositories."""

    def get_sleep_summary(self, days: int = 7) -> SleepSummaryResponse: ...

    def get_hrv_trend(self, days: int = 14) -> HRVTrendResponse: ...

    def detect_biometric_anomalies(
        self, z_threshold: float = 1.5, lookback_days: int = 30
    ) -> AnomalyDetectionResponse: ...

    def get_daily_readiness_snapshot(
        self, days: int = 7
    ) -> DailyReadinessSnapshotResponse: ...

    def get_recent_user_context(self, limit: int = 5) -> RecentUserContextResponse: ...

    def get_workout_history(self, days: int = 14) -> WorkoutHistoryResponse: ...

    def get_stress_and_cardio_trends(
        self, days: int = 14
    ) -> CardioStressTrendResponse: ...

    def get_granular_sleep_and_goals(
        self, days: int = 7
    ) -> SleepGoalsAndNapsResponse: ...

    def get_latest_daily_biometrics(
        self, limit: int = 2
    ) -> Tuple[int, List[Dict[str, Any]]]: ...

    def get_history_series(self, days: int = 14) -> Dict[str, Any]: ...

    def save_user_context_memory(
        self,
        date: str,
        event_type: str,
        trigger_reason: str,
        user_response: str,
        agent_guidance: str,
        context_summary: str,
    ) -> int: ...

    def upsert_source_records(
        self, records: List[NormalizedHealthRecord]
    ) -> BatchWriteResult: ...

    def delete_source_records(
        self, tombstones: List[SourceDeleteTombstone]
    ) -> BatchWriteResult: ...

    def record_import_job(self, job: ImportJobRecord) -> None: ...

    def get_import_job(self, import_id: str) -> Optional[ImportJobRecord]: ...

    def get_chat_history(
        self, session_id: str, limit: int = 12
    ) -> List[Dict[str, str]]: ...

    def append_chat_turns(
        self, session_id: str, turns: List[Dict[str, str]]
    ) -> None: ...

    def get_coach_insight(
        self, date_ist: str, cycle: str = "daily"
    ) -> Optional[Dict[str, Any]]: ...

    def save_coach_insight(
        self, date_ist: str, insight: Dict[str, Any], cycle: str = "daily"
    ) -> None: ...
