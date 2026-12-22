"""
repository/sqlite_repo.py
Local SQLite implementation of HealthRepository preserving strict ?mode=ro reads
and all existing Samsung Health AI+ telemetry semantics.
"""

import json
import math
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mcp_server.schemas import (
    AnomalyDetectionResponse,
    AnomalyItem,
    CardioStressTrendResponse,
    DailyCardioStressRecord,
    DailyHRVRecord,
    DailyReadinessRecord,
    DailyReadinessSnapshotResponse,
    DailySleepRecord,
    GranularSleepRecord,
    HRVTrendResponse,
    HealthGoalItem,
    RecentUserContextResponse,
    SleepGoalsAndNapsResponse,
    SleepSummaryResponse,
    UserContextEntry,
    WorkoutHistoryResponse,
    WorkoutItem,
)
from repository.base import (
    BatchWriteResult,
    ImportJobRecord,
    NormalizedHealthRecord,
    SourceDeleteTombstone,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _calc_stats(values: List[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 1.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 1.0
    return mean, math.sqrt(variance)


class SQLiteHealthRepository:
    """Read-only SQLite telemetry reader + user_context_memory writer for local dev."""

    def __init__(self, db_path: Optional[str] = None):
        default_path = PROJECT_ROOT / "data" / "telemetry.db"
        self.db_path = db_path or os.environ.get("DATABASE_PATH", str(default_path))

    def _get_ro_connection(self) -> sqlite3.Connection:
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(
                f"Telemetry database not found at {self.db_path}. "
                "Please place your Samsung Health export in data/samsung_export/ and run scripts/ingest_samsung_export.py."
            )
        abs_path = os.path.abspath(self.db_path).replace("\\", "/")
        conn = sqlite3.connect(f"file:{abs_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def get_sleep_summary(self, days: int = 7) -> SleepSummaryResponse:
        days = max(1, min(days, 30))
        conn = self._get_ro_connection()
        try:
            rows = list(reversed(conn.execute(
                "SELECT date, total_sleep_min, deep_sleep_min, rem_sleep_min, sleep_score "
                "FROM daily_biometrics ORDER BY date DESC LIMIT ?;",
                (days,),
            ).fetchall()))
        finally:
            conn.close()

        if not rows:
            return SleepSummaryResponse(
                days_analyzed=0, records=[], avg_sleep_hours=0.0,
                avg_deep_sleep_min=0.0, avg_rem_sleep_min=0.0,
                avg_sleep_score=None, sleep_debt_flag=False,
            )

        records: List[DailySleepRecord] = []
        tot_sleep = tot_deep = tot_rem = tot_score = 0.0
        score_count = 0
        for r in rows:
            t_min, d_min, rem_min = r["total_sleep_min"], r["deep_sleep_min"], r["rem_sleep_min"]
            s_score = r["sleep_score"] if "sleep_score" in r.keys() else 0.0
            t_hrs = round(t_min / 60.0, 2)
            tot_sleep += t_hrs
            tot_deep += d_min
            tot_rem += rem_min
            if s_score and s_score > 0:
                tot_score += s_score
                score_count += 1
            records.append(DailySleepRecord(
                date=r["date"],
                total_sleep_hours=t_hrs,
                deep_sleep_min=round(d_min, 1),
                rem_sleep_min=round(rem_min, 1),
                deep_sleep_pct=round((d_min / t_min * 100.0), 1) if t_min > 0 else 0.0,
                rem_sleep_pct=round((rem_min / t_min * 100.0), 1) if t_min > 0 else 0.0,
                sleep_score=round(s_score, 0) if s_score and s_score > 0 else None,
            ))

        n = len(records)
        avg_sleep = round(tot_sleep / n, 2)
        return SleepSummaryResponse(
            days_analyzed=n,
            records=records,
            avg_sleep_hours=avg_sleep,
            avg_deep_sleep_min=round(tot_deep / n, 1),
            avg_rem_sleep_min=round(tot_rem / n, 1),
            avg_sleep_score=round(tot_score / score_count, 1) if score_count > 0 else None,
            sleep_debt_flag=(avg_sleep < 7.0),
        )

    def get_hrv_trend(self, days: int = 14) -> HRVTrendResponse:
        days = max(1, min(days, 30))
        conn = self._get_ro_connection()
        try:
            rows = list(reversed(conn.execute(
                "SELECT date, hrv_rmssd_ms, resting_hr_bpm "
                "FROM daily_biometrics ORDER BY date DESC LIMIT ?;",
                (days,),
            ).fetchall()))
        finally:
            conn.close()

        if not rows:
            return HRVTrendResponse(
                days_analyzed=0, records=[], baseline_hrv_rmssd=0.0,
                baseline_resting_hr=0.0, trend_direction="insufficient_data",
            )

        records = [
            DailyHRVRecord(
                date=r["date"],
                hrv_rmssd_ms=round(r["hrv_rmssd_ms"], 1),
                resting_hr_bpm=round(r["resting_hr_bpm"], 1),
            )
            for r in rows
        ]
        n = len(records)
        avg_hrv = round(sum(r["hrv_rmssd_ms"] for r in rows) / n, 1)
        avg_rhr = round(sum(r["resting_hr_bpm"] for r in rows) / n, 1)
        recent_3 = records[-3:] if n >= 3 else records
        recent_avg_hrv = sum(x.hrv_rmssd_ms for x in recent_3) / len(recent_3)

        if recent_avg_hrv < (avg_hrv * 0.85):
            trend = "suppressed"
        elif recent_avg_hrv > (avg_hrv * 1.15):
            trend = "optimal"
        else:
            trend = "stable"

        return HRVTrendResponse(
            days_analyzed=n,
            records=records,
            baseline_hrv_rmssd=avg_hrv,
            baseline_resting_hr=avg_rhr,
            trend_direction=trend,
        )

    def detect_biometric_anomalies(
        self, z_threshold: float = 1.5, lookback_days: int = 30
    ) -> AnomalyDetectionResponse:
        lookback_days = max(1, min(lookback_days, 365))
        conn = self._get_ro_connection()
        try:
            rows = conn.execute(
                "SELECT date, total_sleep_min, deep_sleep_min, rem_sleep_min, "
                "hrv_rmssd_ms, resting_hr_bpm, skin_temp_delta_c "
                "FROM daily_biometrics ORDER BY date ASC;"
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            return AnomalyDetectionResponse(
                z_threshold=z_threshold, total_anomalies=0, anomalous_dates=[], anomalies=[]
            )

        metric_specs = [
            ("hrv_rmssd_ms", 1, "High parasympathetic recovery", "High autonomic strain / sympathetic dominance"),
            ("resting_hr_bpm", 1, "Elevated nocturnal cardiovascular strain", "Bradycardic nocturnal dip"),
            ("deep_sleep_min", 1, "Rebound slow-wave sleep", "Impaired physical recovery & slow-wave consolidation"),
            ("skin_temp_delta_c", 2, "Thermogenic immune response or elevated ambient sleeping temp", "Significant cooling"),
        ]
        stats = {m: _calc_stats([r[m] for r in rows]) for m, _, _, _ in metric_specs}
        anomalies: List[AnomalyItem] = []
        anomalous_dates: set[str] = set()

        for r in rows[-lookback_days:]:
            for metric, decimals, pos_note, neg_note in metric_specs:
                mean_v, std_v = stats[metric]
                z = (r[metric] - mean_v) / (std_v or 1.0)
                if abs(z) >= z_threshold:
                    anomalies.append(AnomalyItem(
                        date=r["date"],
                        metric=metric,
                        observed_value=round(r[metric], decimals),
                        baseline_mean=round(mean_v, decimals),
                        baseline_std=round(std_v, 2),
                        z_score=round(z, 2),
                        direction="elevated" if z > 0 else "depressed",
                        clinical_note=pos_note if z > 0 else neg_note,
                    ))
                    anomalous_dates.add(r["date"])

        return AnomalyDetectionResponse(
            z_threshold=z_threshold,
            total_anomalies=len(anomalies),
            anomalous_dates=sorted(anomalous_dates),
            anomalies=anomalies,
        )

    def get_daily_readiness_snapshot(
        self, days: int = 7
    ) -> DailyReadinessSnapshotResponse:
        days = max(1, min(days, 30))
        conn = self._get_ro_connection()
        try:
            rows = list(reversed(conn.execute(
                "SELECT date, energy_score, step_count, active_calories, spo2_avg "
                "FROM daily_biometrics ORDER BY date DESC LIMIT ?;",
                (days,),
            ).fetchall()))
        finally:
            conn.close()

        if not rows:
            return DailyReadinessSnapshotResponse(
                days_analyzed=0, start_date=None, end_date=None, records=[],
                avg_energy_score=0.0, avg_step_count=0.0, avg_active_calories=0.0, avg_spo2_avg=0.0,
            )

        records = [
            DailyReadinessRecord(
                date=r["date"],
                energy_score=round(float(r["energy_score"]), 1),
                step_count=round(float(r["step_count"]), 0),
                active_calories=round(float(r["active_calories"]), 1),
                spo2_avg=round(float(r["spo2_avg"]), 1),
            )
            for r in rows
        ]
        n = len(records)
        return DailyReadinessSnapshotResponse(
            days_analyzed=n,
            start_date=records[0].date,
            end_date=records[-1].date,
            records=records,
            avg_energy_score=round(sum(x.energy_score for x in records) / n, 1),
            avg_step_count=round(sum(x.step_count for x in records) / n, 0),
            avg_active_calories=round(sum(x.active_calories for x in records) / n, 1),
            avg_spo2_avg=round(sum(x.spo2_avg for x in records) / n, 1),
        )

    def get_recent_user_context(self, limit: int = 5) -> RecentUserContextResponse:
        limit = max(1, min(limit, 20))
        conn = self._get_ro_connection()
        try:
            rows = conn.execute(
                "SELECT id, timestamp, date, event_type, trigger_reason, "
                "user_response, context_summary "
                "FROM user_context_memory ORDER BY id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        finally:
            conn.close()

        entries = [
            UserContextEntry(
                id=int(r["id"]),
                timestamp=str(r["timestamp"]),
                date=str(r["date"]),
                event_type=str(r["event_type"]),
                trigger_reason=str(r["trigger_reason"]),
                user_response=str(r["user_response"]),
                context_summary=str(r["context_summary"]),
            )
            for r in rows
        ]
        return RecentUserContextResponse(entries_returned=len(entries), entries=entries)

    def get_workout_history(self, days: int = 14) -> WorkoutHistoryResponse:
        days = max(1, min(days, 60))
        conn = self._get_ro_connection()
        try:
            max_row = conn.execute("SELECT MAX(date_ist) FROM workouts;").fetchone()
            max_date = max_row[0] if max_row and max_row[0] else None
            if not max_date:
                return WorkoutHistoryResponse(
                    days_analyzed=days, total_workouts=0,
                    total_workout_min=0.0, total_workout_kcal=0.0, sessions=[],
                )
            cutoff = (datetime.strptime(max_date, "%Y-%m-%d") - timedelta(days=days - 1)).strftime("%Y-%m-%d")
            rows = conn.execute(
                "SELECT date_ist, start_time_ist, exercise_name, duration_min, calories, "
                "distance_m, mean_hr, max_hr, vo2_max, recovery_hr_drop_1min "
                "FROM workouts WHERE date_ist >= ? ORDER BY start_time_ist DESC LIMIT 40;",
                (cutoff,),
            ).fetchall()
        finally:
            conn.close()

        sessions = [
            WorkoutItem(
                date_ist=r["date_ist"],
                start_time_ist=r["start_time_ist"],
                exercise_name=r["exercise_name"],
                duration_min=float(r["duration_min"]),
                calories=float(r["calories"]),
                distance_m=float(r["distance_m"]),
                mean_hr=float(r["mean_hr"] or 0.0),
                max_hr=float(r["max_hr"] or 0.0),
                vo2_max=float(r["vo2_max"] or 0.0),
                recovery_hr_drop_1min=float(r["recovery_hr_drop_1min"] or 0.0),
            )
            for r in rows
        ]
        vo2s = [s.vo2_max for s in sessions if s.vo2_max > 0]
        return WorkoutHistoryResponse(
            days_analyzed=days,
            total_workouts=len(sessions),
            total_workout_min=round(sum(s.duration_min for s in sessions), 1),
            total_workout_kcal=round(sum(s.calories for s in sessions), 1),
            latest_vo2_max=vo2s[0] if vo2s else None,
            sessions=sessions,
        )

    def get_stress_and_cardio_trends(self, days: int = 14) -> CardioStressTrendResponse:
        days = max(1, min(days, 30))
        conn = self._get_ro_connection()
        try:
            rows = list(reversed(conn.execute(
                "SELECT date_ist, stress_avg, stress_max, alerted_stress_count, alerted_stress_times_ist, "
                "hr_avg_bpm, hr_min_bpm, hr_max_bpm, hrv_rmssd_raw_ms, hrv_sdnn_ms, "
                "resp_rate_avg, ecg_count, breathing_cycles, mindfulness_min, mood_notes "
                "FROM daily_cardio_stress ORDER BY date_ist DESC LIMIT ?;",
                (days,),
            ).fetchall()))
        finally:
            conn.close()

        records = [
            DailyCardioStressRecord(
                date_ist=r["date_ist"],
                stress_avg=float(r["stress_avg"] or 0.0),
                stress_max=float(r["stress_max"] or 0.0),
                alerted_stress_count=int(r["alerted_stress_count"] or 0),
                alerted_stress_times_ist=json.loads(r["alerted_stress_times_ist"] or "[]"),
                hr_avg_bpm=float(r["hr_avg_bpm"] or 0.0),
                hr_min_bpm=float(r["hr_min_bpm"] or 0.0),
                hr_max_bpm=float(r["hr_max_bpm"] or 0.0),
                hrv_rmssd_raw_ms=float(r["hrv_rmssd_raw_ms"] or 0.0),
                hrv_sdnn_ms=float(r["hrv_sdnn_ms"] or 0.0),
                resp_rate_avg=float(r["resp_rate_avg"] or 0.0),
                ecg_count=int(r["ecg_count"] or 0),
                breathing_cycles=int(r["breathing_cycles"] or 0),
                mindfulness_min=float(r["mindfulness_min"] or 0.0),
                mood_notes=json.loads(r["mood_notes"] or "[]"),
            )
            for r in rows
        ]
        stress_vals = [x.stress_avg for x in records if x.stress_avg > 0]
        resp_vals = [x.resp_rate_avg for x in records if x.resp_rate_avg > 0]
        return CardioStressTrendResponse(
            days_analyzed=len(records),
            avg_stress=round(sum(stress_vals) / len(stress_vals), 1) if stress_vals else 0.0,
            total_alerted_stress=sum(x.alerted_stress_count for x in records),
            avg_resp_rate=round(sum(resp_vals) / len(resp_vals), 1) if resp_vals else 0.0,
            records=records,
        )

    def get_granular_sleep_and_goals(self, days: int = 7) -> SleepGoalsAndNapsResponse:
        days = max(1, min(days, 30))
        conn = self._get_ro_connection()
        try:
            sleep_rows = list(reversed(conn.execute(
                "SELECT date_ist, bedtime_ist, waketime_ist, total_sleep_min, actual_sleep_min, "
                "awake_min, light_min, deep_min, rem_min, sleep_score, efficiency, "
                "sleep_latency_min, mental_recovery, physical_recovery, "
                "nap_count, nap_total_min, nap_energy_delta "
                "FROM sleep_details_and_naps ORDER BY date_ist DESC LIMIT ?;",
                (days,),
            ).fetchall()))
            goal_rows = conn.execute(
                "SELECT goal_type, target_value, updated_at_ist FROM user_health_goals;"
            ).fetchall()
        finally:
            conn.close()

        sleep_records = [
            GranularSleepRecord(
                date_ist=r["date_ist"], bedtime_ist=r["bedtime_ist"] or "", waketime_ist=r["waketime_ist"] or "",
                total_sleep_min=float(r["total_sleep_min"] or 0.0), actual_sleep_min=float(r["actual_sleep_min"] or 0.0),
                awake_min=float(r["awake_min"] or 0.0), light_min=float(r["light_min"] or 0.0),
                deep_min=float(r["deep_min"] or 0.0), rem_min=float(r["rem_min"] or 0.0),
                sleep_score=float(r["sleep_score"] or 0.0), efficiency=float(r["efficiency"] or 0.0),
                sleep_latency_min=float(r["sleep_latency_min"] or 0.0),
                mental_recovery=float(r["mental_recovery"] or 0.0), physical_recovery=float(r["physical_recovery"] or 0.0),
                nap_count=int(r["nap_count"] or 0), nap_total_min=float(r["nap_total_min"] or 0.0),
                nap_energy_delta=float(r["nap_energy_delta"] or 0.0),
            )
            for r in sleep_rows
        ]
        user_goals = [
            HealthGoalItem(
                goal_type=g["goal_type"],
                target_value=g["target_value"],
                updated_at_ist=g["updated_at_ist"] or "",
            )
            for g in goal_rows
        ]
        return SleepGoalsAndNapsResponse(
            days_analyzed=len(sleep_records), sleep_records=sleep_records, user_goals=user_goals
        )

    def get_latest_daily_biometrics(self, limit: int = 2) -> Tuple[int, List[Dict[str, Any]]]:
        limit = max(1, min(limit, 30))
        conn = self._get_ro_connection()
        try:
            total_days = int(conn.execute("SELECT COUNT(*) FROM daily_biometrics;").fetchone()[0])
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM daily_biometrics ORDER BY date DESC LIMIT ?;", (limit,)
                ).fetchall()
            ]
            return total_days, rows
        finally:
            conn.close()

    def get_history_series(self, days: int = 14) -> Dict[str, Any]:
        days = max(1, min(days, 90))
        conn = self._get_ro_connection()
        try:
            rows = list(reversed(conn.execute(
                "SELECT date, hrv_rmssd_ms, resting_hr_bpm, total_sleep_min, "
                "deep_sleep_min, stress_avg, energy_score "
                "FROM daily_biometrics ORDER BY date DESC LIMIT ?;",
                (days,),
            ).fetchall()))
            return {
                "labels": [r["date"][5:] for r in rows],
                "hrv": [r["hrv_rmssd_ms"] for r in rows],
                "rhr": [r["resting_hr_bpm"] for r in rows],
                "sleep_hours": [round(r["total_sleep_min"] / 60.0, 1) for r in rows],
                "stress": [round(float(r["stress_avg"] or 0.0), 1) for r in rows],
                "energy_score": [round(float(r["energy_score"] or 0.0), 1) for r in rows],
            }
        finally:
            conn.close()

    def save_user_context_memory(
        self,
        date: str,
        event_type: str,
        trigger_reason: str,
        user_response: str,
        agent_guidance: str,
        context_summary: str,
    ) -> int:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS user_context_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, date TEXT,
                    event_type TEXT, trigger_reason TEXT, user_response TEXT,
                    agent_guidance TEXT, context_summary TEXT
                );
            """)
            cur.execute(
                "INSERT INTO user_context_memory ("
                "timestamp, date, event_type, trigger_reason, user_response, agent_guidance, context_summary"
                ") VALUES (?, ?, ?, ?, ?, ?, ?);",
                (
                    datetime.now().isoformat(),
                    date,
                    event_type,
                    trigger_reason,
                    user_response,
                    agent_guidance,
                    context_summary,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def upsert_source_records(
        self, records: List[NormalizedHealthRecord]
    ) -> BatchWriteResult:
        raise NotImplementedError("Normalized source record upsert is implemented in DynamoDBHealthRepository.")

    def delete_source_records(
        self, tombstones: List[SourceDeleteTombstone]
    ) -> BatchWriteResult:
        raise NotImplementedError("Tombstone deletion is implemented in DynamoDBHealthRepository.")

    def record_import_job(self, job: ImportJobRecord) -> None:
        raise NotImplementedError("Import job persistence is implemented in DynamoDBHealthRepository.")

    def get_import_job(self, import_id: str) -> Optional[ImportJobRecord]:
        raise NotImplementedError("Import job retrieval is implemented in DynamoDBHealthRepository.")

    def get_chat_history(self, session_id: str, limit: int = 12) -> List[Dict[str, str]]:
        limit = max(1, min(limit, 40))
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
            """)
            rows = list(reversed(conn.execute(
                "SELECT role, content FROM chat_turns WHERE session_id = ? ORDER BY id DESC LIMIT ?;",
                (session_id, limit),
            ).fetchall()))
            return [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]
        finally:
            conn.close()

    def append_chat_turns(self, session_id: str, turns: List[Dict[str, str]]) -> None:
        if not turns:
            return
        now_utc = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
            """)
            conn.executemany(
                "INSERT INTO chat_turns (session_id, role, content, created_at_utc) VALUES (?, ?, ?, ?);",
                [(session_id, str(t["role"]), str(t["content"]), now_utc) for t in turns],
            )
            conn.commit()
        finally:
            conn.close()

    def get_coach_insight(self, date_ist: str, cycle: str = "daily") -> Optional[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS daily_coach_insights (
                    date_ist TEXT NOT NULL,
                    cycle TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (date_ist, cycle)
                );
            """)
            row = conn.execute(
                "SELECT payload_json FROM daily_coach_insights WHERE date_ist = ? AND cycle = ?;",
                (date_ist, cycle),
            ).fetchone()
            return json.loads(row["payload_json"]) if row else None
        finally:
            conn.close()

    def save_coach_insight(self, date_ist: str, insight: Dict[str, Any], cycle: str = "daily") -> None:
        now_utc = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS daily_coach_insights (
                    date_ist TEXT NOT NULL,
                    cycle TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (date_ist, cycle)
                );
            """)
            conn.execute(
                "INSERT OR REPLACE INTO daily_coach_insights (date_ist, cycle, payload_json, updated_at_utc) "
                "VALUES (?, ?, ?, ?);",
                (date_ist, cycle, json.dumps(insight), now_utc),
            )
            conn.commit()
        finally:
            conn.close()
