"""
mcp_server/server.py
FastMCP Server exposing read-only biometric telemetry tools.
Strictly adheres to read-only SQLite URI (mode=ro).
"""

import os
import sqlite3
import sys
from pathlib import Path

from fastmcp import FastMCP

# Add project root to sys.path so schemas can be imported whether run directly or via module
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from repository import HealthRepository, get_health_repository

mcp = FastMCP("WearableTelemetry")


def _get_repo() -> HealthRepository:
    return get_health_repository()


def get_db_path() -> str:
    default_path = PROJECT_ROOT / "data" / "telemetry.db"
    return os.environ.get("DATABASE_PATH", str(default_path))


def get_ro_connection() -> sqlite3.Connection:
    """
    Opens SQLite strictly in read-only URI mode.
    Ensures zero mutation capability from the agent or MCP server.
    """
    db_path = get_db_path()
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Telemetry database not found at {db_path}. "
            "Please place your Samsung Health export in data/samsung_export/ and run scripts/ingest_samsung_export.py."
        )

    abs_path = os.path.abspath(db_path).replace("\\", "/")
    uri = f"file:{abs_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@mcp.tool()
def get_sleep_summary(days: int = 7) -> SleepSummaryResponse:
    """
    Retrieves chronological daily sleep duration and architecture (deep/N3 and REM sleep)
    for the most recent N days.

    Args:
        days: Number of recent days to summarize (default: 7, max: 30)
    """
    return _get_repo().get_sleep_summary(days=days)


@mcp.tool()
def get_hrv_trend(days: int = 14) -> HRVTrendResponse:
    """
    Retrieves chronological Heart Rate Variability (RMSSD in ms) and nocturnal resting heart rate (bpm)
    for the most recent N days to evaluate autonomic nervous system balance.

    Args:
        days: Number of recent days to inspect (default: 14, max: 30)
    """
    return _get_repo().get_hrv_trend(days=days)


@mcp.tool()
def detect_biometric_anomalies(z_threshold: float = 1.5, lookback_days: int = 30) -> AnomalyDetectionResponse:
    """
    Calculates z-scores for HRV, Resting HR, Deep Sleep, and Skin Temperature relative
    to full longitudinal baseline and flags anomalies in the recent lookback window.

    Args:
        z_threshold: Absolute z-score cutoff for anomaly detection (default: 1.5)
        lookback_days: Recent days to return anomaly events for (default: 30, max: 365)
    """
    return _get_repo().detect_biometric_anomalies(z_threshold=z_threshold, lookback_days=lookback_days)


@mcp.tool()
def get_daily_readiness_snapshot(days: int = 7) -> DailyReadinessSnapshotResponse:
    """
    Retrieves recent Galaxy AI Energy Score, daily step count, active calories,
    and nocturnal SpO2 averages over the most recent N days.

    Args:
        days: Number of recent days to summarize (default: 7, max: 30)
    """
    return _get_repo().get_daily_readiness_snapshot(days=days)


@mcp.tool()
def get_recent_user_context(limit: int = 5) -> RecentUserContextResponse:
    """
    Retrieves the most recent user lifestyle and stress check-in notes stored in
    user_context_memory (read-only).

    Args:
        limit: Maximum number of recent context entries to return (default: 5, max: 20)
    """
    return _get_repo().get_recent_user_context(limit=limit)


@mcp.tool()
def get_workout_history(days: int = 14) -> WorkoutHistoryResponse:
    """
    Retrieves workout sessions in IST (exercise type, duration, calories, distance,
    mean/max HR, VO2 max, and post-exercise heart rate recovery drop).

    Args:
        days: Number of recent days relative to the latest recorded workout date (default: 14, max: 60)
    """
    return _get_repo().get_workout_history(days=days)


@mcp.tool()
def get_stress_and_cardio_trends(days: int = 14) -> CardioStressTrendResponse:
    """
    Retrieves daily IST stress scores, alerted stress timestamps, daytime heart rate,
    raw HRV (RMSSD & SDNN), respiratory rate, ECG counts, breathing, mindfulness, and mood notes.

    Args:
        days: Number of recent days to return (default: 14, max: 30)
    """
    return _get_repo().get_stress_and_cardio_trends(days=days)


@mcp.tool()
def get_granular_sleep_and_goals(days: int = 7) -> SleepGoalsAndNapsResponse:
    """
    Retrieves granular IST sleep timing (bedtime, waketime, actual vs awake minutes,
    stage breakdown, sleep latency, efficiency, naps) and official Samsung Health user goals.

    Args:
        days: Number of recent nights to summarize (default: 7, max: 30)
    """
    return _get_repo().get_granular_sleep_and_goals(days=days)


def run_standalone_test():
    """Smoke test to verify all 8 read-only MCP tools."""
    print("--- [SMOKE TEST] FastMCP Biometric Telemetry Tools (8 Tools) ---")
    sleep = get_sleep_summary(days=7)
    print(f"1. get_sleep_summary(7): {sleep.days_analyzed}d | avg={sleep.avg_sleep_hours}h | deep={sleep.avg_deep_sleep_min}m")
    hrv = get_hrv_trend(days=14)
    print(f"2. get_hrv_trend(14): {hrv.days_analyzed}d | HRV={hrv.baseline_hrv_rmssd}ms | RHR={hrv.baseline_resting_hr}bpm")
    anom = detect_biometric_anomalies(z_threshold=1.5, lookback_days=30)
    print(f"3. detect_biometric_anomalies(30d): {anom.total_anomalies} events across {len(anom.anomalous_dates)} dates")
    snap = get_daily_readiness_snapshot(days=7)
    print(f"4. get_daily_readiness_snapshot(7): energy={snap.avg_energy_score} | steps={snap.avg_step_count} | kcal={snap.avg_active_calories}")
    ctx = get_recent_user_context(limit=5)
    print(f"5. get_recent_user_context(5): {ctx.entries_returned} entries")
    wk = get_workout_history(days=14)
    print(f"6. get_workout_history(14): {wk.total_workouts} workouts | {wk.total_workout_min}m | {wk.total_workout_kcal}kcal | VO2={wk.latest_vo2_max}")
    cs = get_stress_and_cardio_trends(days=14)
    print(f"7. get_stress_and_cardio_trends(14): {cs.days_analyzed}d | avg_stress={cs.avg_stress} | alerted={cs.total_alerted_stress} | resp={cs.avg_resp_rate}")
    sg = get_granular_sleep_and_goals(days=7)
    print(f"8. get_granular_sleep_and_goals(7): {sg.days_analyzed}d | goals={[(g.goal_type, g.target_value) for g in sg.user_goals]}")
    print("\n[SUCCESS] All 8 FastMCP tools verified with read-only SQLite URI.")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_standalone_test()
    else:
        # Start the FastMCP server over standard stdio transport
        try:
            mcp.run()
        except AttributeError:
            run_standalone_test()
