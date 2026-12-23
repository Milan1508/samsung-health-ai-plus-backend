"""
repository/dynamodb_repo.py
Amazon DynamoDB implementation of HealthRepository using the single-table
HealthStore design (PK/SK + GSI1), Decimal conversion, pagination,
idempotent batch upserts, and DELETE tombstones.
"""

import math
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Tuple

from boto3.dynamodb.conditions import Key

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


def _to_dynamodb(value: Any) -> Any:
    """Recursively convert floats to Decimal for DynamoDB compatibility."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_dynamodb(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamodb(v) for v in value]
    return value


def _from_dynamodb(value: Any) -> Any:
    """Recursively convert DynamoDB Decimals back to native Python int/float."""
    if isinstance(value, Decimal):
        return int(value) if value % 1 == 0 else float(value)
    if isinstance(value, dict):
        return {k: _from_dynamodb(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_dynamodb(v) for v in value]
    return value


def _calc_stats(values: List[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 1.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 1.0
    return mean, math.sqrt(variance)


class DynamoDBHealthRepository:
    """Cloud HealthRepository backed by Amazon DynamoDB HealthStore single-table schema."""

    def __init__(
        self,
        table_name: Optional[str] = None,
        user_id: Optional[str] = None,
        table: Optional[Any] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        resolved_user = (user_id or os.environ.get("HEALTH_USER_ID", "")).strip()
        if not resolved_user:
            raise RuntimeError("HEALTH_USER_ID (Cognito sub) is required for DynamoDBHealthRepository.")
        self.user_id = resolved_user
        self.pk = f"USER#{resolved_user}"
        self.sleep_fn = sleep_fn

        if table is not None:
            self.table = table
            self.table_name = getattr(table, "table_name", None) or table_name or "HealthStore"
        else:
            resolved_table = (table_name or os.environ.get("DYNAMODB_TABLE", "")).strip()
            if not resolved_table:
                raise RuntimeError("DYNAMODB_TABLE is required for DynamoDBHealthRepository.")
            import boto3

            self.table_name = resolved_table
            region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-south-1"
            self.table = boto3.resource("dynamodb", region_name=region).Table(resolved_table)

    def _query_items(
        self,
        key_condition: Any,
        index_name: Optional[str] = None,
        scan_forward: bool = True,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Paginated DynamoDB Query excluding tombstoned items."""
        collected: List[Dict[str, Any]] = []
        last_key: Optional[Dict[str, Any]] = None

        while True:
            kwargs: Dict[str, Any] = {
                "KeyConditionExpression": key_condition,
                "ScanIndexForward": scan_forward,
            }
            if index_name:
                kwargs["IndexName"] = index_name
            if last_key is not None:
                kwargs["ExclusiveStartKey"] = last_key
            if limit is not None:
                remaining = limit - len(collected)
                if remaining <= 0:
                    break
                kwargs["Limit"] = remaining

            resp = self.table.query(**kwargs)
            for raw_item in resp.get("Items", []):
                item = _from_dynamodb(raw_item)
                if item.get("is_deleted"):
                    continue
                collected.append(item)
                if limit is not None and len(collected) >= limit:
                    return collected

            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return collected

    def _batch_write_items(self, items: List[Dict[str, Any]]) -> int:
        """Write items in 25-item DynamoDB batches with exponential backoff on UnprocessedItems."""
        if not items:
            return 0
        written = 0
        client = self.table.meta.client

        for idx in range(0, len(items), 25):
            chunk = items[idx : idx + 25]
            pending = [
                {"PutRequest": {"Item": _to_dynamodb(it)}}
                for it in chunk
            ]
            request_items = {self.table_name: pending}
            attempts = 0
            while request_items and attempts < 6:
                resp = client.batch_write_item(RequestItems=request_items)
                unprocessed = resp.get("UnprocessedItems") or {}
                remaining = unprocessed.get(self.table_name) or []
                if not remaining:
                    request_items = {}
                    break
                attempts += 1
                self.sleep_fn(min(2.0, 0.05 * (2**attempts)))
                request_items = {self.table_name: remaining}

            if request_items:
                raise RuntimeError(
                    f"DynamoDB batch_write_item failed with {len(request_items[self.table_name])} unprocessed items."
                )
            written += len(chunk)
        return written

    def get_sleep_summary(self, days: int = 7) -> SleepSummaryResponse:
        days = max(1, min(days, 30))
        rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY#"),
            scan_forward=False,
            limit=days,
        )))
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
            t_min = float(r.get("total_sleep_min") or 0.0)
            d_min = float(r.get("deep_sleep_min") or 0.0)
            rem_min = float(r.get("rem_sleep_min") or 0.0)
            s_score = float(r.get("sleep_score") or 0.0)
            t_hrs = round(t_min / 60.0, 2)
            tot_sleep += t_hrs
            tot_deep += d_min
            tot_rem += rem_min
            if s_score > 0:
                tot_score += s_score
                score_count += 1
            records.append(DailySleepRecord(
                date=str(r["date"]),
                total_sleep_hours=t_hrs,
                deep_sleep_min=round(d_min, 1),
                rem_sleep_min=round(rem_min, 1),
                deep_sleep_pct=round((d_min / t_min * 100.0), 1) if t_min > 0 else 0.0,
                rem_sleep_pct=round((rem_min / t_min * 100.0), 1) if t_min > 0 else 0.0,
                sleep_score=round(s_score, 0) if s_score > 0 else None,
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
        rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY#"),
            scan_forward=False,
            limit=days,
        )))
        if not rows:
            return HRVTrendResponse(
                days_analyzed=0, records=[], baseline_hrv_rmssd=0.0,
                baseline_resting_hr=0.0, trend_direction="insufficient_data",
            )

        records = [
            DailyHRVRecord(
                date=str(r["date"]),
                hrv_rmssd_ms=round(float(r.get("hrv_rmssd_ms") or 0.0), 1),
                resting_hr_bpm=round(float(r.get("resting_hr_bpm") or 0.0), 1),
            )
            for r in rows
        ]
        n = len(records)
        avg_hrv = round(sum(float(r.get("hrv_rmssd_ms") or 0.0) for r in rows) / n, 1)
        avg_rhr = round(sum(float(r.get("resting_hr_bpm") or 0.0) for r in rows) / n, 1)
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
        rows = self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY#"),
            scan_forward=True,
        )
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
        stats = {m: _calc_stats([float(r.get(m) or 0.0) for r in rows]) for m, _, _, _ in metric_specs}
        anomalies: List[AnomalyItem] = []
        anomalous_dates: set[str] = set()

        for r in rows[-lookback_days:]:
            for metric, decimals, pos_note, neg_note in metric_specs:
                val = float(r.get(metric) or 0.0)
                mean_v, std_v = stats[metric]
                z = (val - mean_v) / (std_v or 1.0)
                if abs(z) >= z_threshold:
                    anomalies.append(AnomalyItem(
                        date=str(r["date"]),
                        metric=metric,
                        observed_value=round(val, decimals),
                        baseline_mean=round(mean_v, decimals),
                        baseline_std=round(std_v, 2),
                        z_score=round(z, 2),
                        direction="elevated" if z > 0 else "depressed",
                        clinical_note=pos_note if z > 0 else neg_note,
                    ))
                    anomalous_dates.add(str(r["date"]))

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
        rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY#"),
            scan_forward=False,
            limit=days,
        )))
        if not rows:
            return DailyReadinessSnapshotResponse(
                days_analyzed=0, start_date=None, end_date=None, records=[],
                avg_energy_score=0.0, avg_step_count=0.0, avg_active_calories=0.0, avg_spo2_avg=0.0,
            )

        records = [
            DailyReadinessRecord(
                date=str(r["date"]),
                energy_score=round(float(r.get("energy_score") or 0.0), 1),
                step_count=round(float(r.get("step_count") or 0.0), 0),
                active_calories=round(float(r.get("active_calories") or 0.0), 1),
                spo2_avg=round(float(r.get("spo2_avg") or 0.0), 1),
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
        rows = self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("CONTEXT#"),
            scan_forward=False,
            limit=limit,
        )
        entries = [
            UserContextEntry(
                id=int(r.get("entry_id") or 0),
                timestamp=str(r.get("timestamp") or ""),
                date=str(r.get("date") or ""),
                event_type=str(r.get("event_type") or ""),
                trigger_reason=str(r.get("trigger_reason") or ""),
                user_response=str(r.get("user_response") or ""),
                context_summary=str(r.get("context_summary") or ""),
            )
            for r in rows
        ]
        return RecentUserContextResponse(entries_returned=len(entries), entries=entries)

    def get_workout_history(self, days: int = 14) -> WorkoutHistoryResponse:
        days = max(1, min(days, 60))
        rows = self._query_items(
            Key("GSI1PK").eq(f"{self.pk}#TYPE#EXERCISE"),
            index_name="GSI1",
            scan_forward=False,
        )
        if not rows:
            return WorkoutHistoryResponse(
                days_analyzed=days, total_workouts=0,
                total_workout_min=0.0, total_workout_kcal=0.0, sessions=[],
            )

        payloads = [r.get("payload") or r for r in rows]
        max_date = max(str(p["date_ist"]) for p in payloads if p.get("date_ist"))
        cutoff = (datetime.strptime(max_date, "%Y-%m-%d") - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        filtered = sorted(
            [p for p in payloads if str(p.get("date_ist", "")) >= cutoff],
            key=lambda p: str(p.get("start_time_ist", "")),
            reverse=True,
        )[:40]

        sessions = [
            WorkoutItem(
                date_ist=str(p["date_ist"]),
                start_time_ist=str(p["start_time_ist"]),
                exercise_name=str(p["exercise_name"]),
                duration_min=float(p["duration_min"]),
                calories=float(p["calories"]),
                distance_m=float(p["distance_m"]),
                mean_hr=float(p.get("mean_hr") or 0.0),
                max_hr=float(p.get("max_hr") or 0.0),
                vo2_max=float(p.get("vo2_max") or 0.0),
                recovery_hr_drop_1min=float(p.get("recovery_hr_drop_1min") or 0.0),
            )
            for p in filtered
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
        rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY_CARDIO#"),
            scan_forward=False,
            limit=days,
        )))
        records = [
            DailyCardioStressRecord(
                date_ist=str(r["date_ist"]),
                stress_avg=float(r.get("stress_avg") or 0.0),
                stress_max=float(r.get("stress_max") or 0.0),
                alerted_stress_count=int(r.get("alerted_stress_count") or 0),
                alerted_stress_times_ist=list(r.get("alerted_stress_times_ist") or []),
                hr_avg_bpm=float(r.get("hr_avg_bpm") or 0.0),
                hr_min_bpm=float(r.get("hr_min_bpm") or 0.0),
                hr_max_bpm=float(r.get("hr_max_bpm") or 0.0),
                hrv_rmssd_raw_ms=float(r.get("hrv_rmssd_raw_ms") or 0.0),
                hrv_sdnn_ms=float(r.get("hrv_sdnn_ms") or 0.0),
                resp_rate_avg=float(r.get("resp_rate_avg") or 0.0),
                ecg_count=int(r.get("ecg_count") or 0),
                breathing_cycles=int(r.get("breathing_cycles") or 0),
                mindfulness_min=float(r.get("mindfulness_min") or 0.0),
                mood_notes=list(r.get("mood_notes") or []),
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
        sleep_rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY_SLEEP#"),
            scan_forward=False,
            limit=days,
        )))
        goal_rows = self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("GOAL#"),
            scan_forward=True,
        )
        sleep_records = [
            GranularSleepRecord(
                date_ist=str(r["date_ist"]),
                bedtime_ist=str(r.get("bedtime_ist") or ""),
                waketime_ist=str(r.get("waketime_ist") or ""),
                total_sleep_min=float(r.get("total_sleep_min") or 0.0),
                actual_sleep_min=float(r.get("actual_sleep_min") or 0.0),
                awake_min=float(r.get("awake_min") or 0.0),
                light_min=float(r.get("light_min") or 0.0),
                deep_min=float(r.get("deep_min") or 0.0),
                rem_min=float(r.get("rem_min") or 0.0),
                sleep_score=float(r.get("sleep_score") or 0.0),
                efficiency=float(r.get("efficiency") or 0.0),
                sleep_latency_min=float(r.get("sleep_latency_min") or 0.0),
                mental_recovery=float(r.get("mental_recovery") or 0.0),
                physical_recovery=float(r.get("physical_recovery") or 0.0),
                nap_count=int(r.get("nap_count") or 0),
                nap_total_min=float(r.get("nap_total_min") or 0.0),
                nap_energy_delta=float(r.get("nap_energy_delta") or 0.0),
            )
            for r in sleep_rows
        ]
        user_goals = [
            HealthGoalItem(
                goal_type=str(g["goal_type"]),
                target_value=str(g["target_value"]),
                updated_at_ist=str(g.get("updated_at_ist") or ""),
            )
            for g in goal_rows
        ]
        return SleepGoalsAndNapsResponse(
            days_analyzed=len(sleep_records), sleep_records=sleep_records, user_goals=user_goals
        )

    def get_latest_daily_biometrics(self, limit: int = 2) -> Tuple[int, List[Dict[str, Any]]]:
        limit = max(1, min(limit, 30))
        all_daily = self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY#"),
            scan_forward=False,
        )
        return len(all_daily), all_daily[:limit]

    def get_history_series(self, days: int = 14) -> Dict[str, Any]:
        days = max(1, min(days, 90))
        rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("DAILY#"),
            scan_forward=False,
            limit=days,
        )))
        return {
            "labels": [str(r["date"])[5:] for r in rows],
            "hrv": [float(r.get("hrv_rmssd_ms") or 0.0) for r in rows],
            "rhr": [float(r.get("resting_hr_bpm") or 0.0) for r in rows],
            "sleep_hours": [round(float(r.get("total_sleep_min") or 0.0) / 60.0, 1) for r in rows],
            "stress": [round(float(r.get("stress_avg") or 0.0), 1) for r in rows],
            "energy_score": [round(float(r.get("energy_score") or 0.0), 1) for r in rows],
        }

    def save_user_context_memory(
        self,
        date: str,
        event_type: str,
        trigger_reason: str,
        user_response: str,
        agent_guidance: str,
        context_summary: str,
    ) -> int:
        now_utc = datetime.now(timezone.utc)
        entry_id = int(now_utc.timestamp() * 1000)
        ts_iso = now_utc.isoformat()
        item = {
            "PK": self.pk,
            "SK": f"CONTEXT#{ts_iso}#{uuid.uuid4().hex[:8]}",
            "entry_id": entry_id,
            "timestamp": ts_iso,
            "date": date,
            "event_type": event_type,
            "trigger_reason": trigger_reason,
            "user_response": user_response,
            "agent_guidance": agent_guidance,
            "context_summary": context_summary,
        }
        self.table.put_item(Item=_to_dynamodb(item))
        return entry_id

    def upsert_daily_items(self, sk_prefix: str, date_key: str, rows: List[Dict[str, Any]]) -> int:
        """Idempotently batch-upsert daily summary, cardio/stress, sleep, or goal items."""
        items = []
        for row in rows:
            item = dict(row)
            item["PK"] = self.pk
            item["SK"] = f"{sk_prefix}{row[date_key]}"
            items.append(item)
        return self._batch_write_items(items)

    def get_source_record_payload(self, data_type: str, record_id: str) -> Optional[Dict[str, Any]]:
        """Fetch an existing non-deleted source record payload by data type and UID."""
        resp = self.table.get_item(Key={"PK": self.pk, "SK": f"RECORD#{data_type}#{record_id}"})
        raw = resp.get("Item")
        if not raw or raw.get("is_deleted"):
            return None
        data = _from_dynamodb(raw)
        payload = data.get("payload")
        return dict(payload) if isinstance(payload, dict) else None

    def upsert_source_records(
        self, records: List[NormalizedHealthRecord]
    ) -> BatchWriteResult:
        items: List[Dict[str, Any]] = []
        for rec in records:
            items.append({
                "PK": self.pk,
                "SK": f"RECORD#{rec.source_data_type}#{rec.source_record_id}",
                "GSI1PK": f"{self.pk}#TYPE#{rec.source_data_type}",
                "GSI1SK": f"{rec.event_time_utc}#{rec.source_record_id}",
                "source_system": rec.source_system,
                "source_data_type": rec.source_data_type,
                "source_record_id": rec.source_record_id,
                "source_device_id": rec.source_device_id,
                "event_time_utc": rec.event_time_utc,
                "change_time_utc": rec.change_time_utc,
                "date_ist": rec.date_ist,
                "is_deleted": False,
                "payload": rec.payload,
            })
        written = self._batch_write_items(items)
        return BatchWriteResult(accepted_count=written, deleted_count=0, unprocessed_count=0)

    def delete_source_records(
        self, tombstones: List[SourceDeleteTombstone]
    ) -> BatchWriteResult:
        """Remove old biometric payload while leaving a minimal idempotent tombstone."""
        items: List[Dict[str, Any]] = []
        for t in tombstones:
            items.append({
                "PK": self.pk,
                "SK": f"RECORD#{t.source_data_type}#{t.source_record_id}",
                "source_system": t.source_system,
                "source_data_type": t.source_data_type,
                "source_record_id": t.source_record_id,
                "change_time_utc": t.change_time_utc,
                "deleted_at_utc": t.deleted_at_utc,
                "is_deleted": True,
            })
        written = self._batch_write_items(items)
        return BatchWriteResult(accepted_count=0, deleted_count=written, unprocessed_count=0)

    def record_import_job(self, job: ImportJobRecord) -> None:
        item = job.model_dump()
        item["PK"] = self.pk
        item["SK"] = f"IMPORT#{job.import_id}"
        self.table.put_item(Item=_to_dynamodb(item))

    def get_import_job(self, import_id: str) -> Optional[ImportJobRecord]:
        resp = self.table.get_item(Key={"PK": self.pk, "SK": f"IMPORT#{import_id}"})
        raw = resp.get("Item")
        if not raw:
            return None
        data = _from_dynamodb(raw)
        data.pop("PK", None)
        data.pop("SK", None)
        return ImportJobRecord(**data)

    def record_sync_status(self, data_type: str, status_payload: Dict[str, Any]) -> None:
        """Persist per-data-type incremental sync status metadata under SK=SYNC#<data_type>."""
        item = dict(status_payload)
        item["PK"] = self.pk
        item["SK"] = f"SYNC#{data_type}"
        item["data_type"] = data_type
        self.table.put_item(Item=_to_dynamodb(item))

    def get_sync_statuses(self) -> List[Dict[str, Any]]:
        """Return all per-data-type sync status items for this user."""
        rows = self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with("SYNC#"),
            scan_forward=True,
        )
        for r in rows:
            r.pop("PK", None)
            r.pop("SK", None)
        return rows

    def get_chat_history(self, session_id: str, limit: int = 12) -> List[Dict[str, str]]:
        """Return bounded recent chat turns (oldest->newest) for a session from DynamoDB."""
        limit = max(1, min(limit, 40))
        rows = list(reversed(self._query_items(
            Key("PK").eq(self.pk) & Key("SK").begins_with(f"CHAT#{session_id}#"),
            scan_forward=False,
            limit=limit,
        )))
        return [{"role": str(r.get("role", "")), "content": str(r.get("content", ""))} for r in rows]

    def append_chat_turns(self, session_id: str, turns: List[Dict[str, str]]) -> None:
        """Persist chat turns under SK=CHAT#<session_id>#<ts_iso>#<idx>."""
        if not turns:
            return
        now_utc = datetime.now(timezone.utc)
        items: List[Dict[str, Any]] = []
        for idx, turn in enumerate(turns):
            ts_iso = (now_utc + timedelta(microseconds=idx)).isoformat()
            items.append({
                "PK": self.pk,
                "SK": f"CHAT#{session_id}#{ts_iso}#{idx:02d}",
                "session_id": session_id,
                "role": str(turn["role"]),
                "content": str(turn["content"]),
                "created_at_utc": ts_iso,
            })
        self._batch_write_items(items)

    def get_coach_insight(self, date_ist: str, cycle: str = "daily") -> Optional[Dict[str, Any]]:
        """Fetch persisted daily coach insight for an IST date and cycle."""
        resp = self.table.get_item(Key={"PK": self.pk, "SK": f"INSIGHT#{date_ist}#{cycle}"})
        raw = resp.get("Item")
        if not raw:
            return None
        data = _from_dynamodb(raw)
        payload = data.get("payload")
        return dict(payload) if isinstance(payload, dict) else None

    def save_coach_insight(self, date_ist: str, insight: Dict[str, Any], cycle: str = "daily") -> None:
        """Persist daily coach insight under SK=INSIGHT#<date_ist>#<cycle>."""
        item = {
            "PK": self.pk,
            "SK": f"INSIGHT#{date_ist}#{cycle}",
            "date_ist": date_ist,
            "cycle": cycle,
            "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "payload": insight,
        }
        self.table.put_item(Item=_to_dynamodb(item))

    def merge_daily_projection(self, sk_prefix: str, date_key: str, date_value: str, updates: Dict[str, Any]) -> None:
        """Non-destructively merge synced SDK fields into DAILY# / DAILY_SLEEP# / DAILY_CARDIO#."""
        if not updates or not date_value:
            return
        sk = f"{sk_prefix}{date_value}"
        existing_raw = self.table.get_item(Key={"PK": self.pk, "SK": sk}).get("Item")
        item: Dict[str, Any] = _from_dynamodb(existing_raw) if existing_raw else {}
        item["PK"] = self.pk
        item["SK"] = sk
        item[date_key] = date_value
        for k, v in updates.items():
            if v is not None:
                item[k] = v
        self.table.put_item(Item=_to_dynamodb(item))

    def apply_sync_records_to_daily(self, records: List[NormalizedHealthRecord]) -> Dict[str, int]:
        """Roll up incremental SDK source records into DAILY# / DAILY_SLEEP# projections."""
        updated_dates: set[str] = set()
        sleep_by_date: Dict[str, Dict[str, Any]] = {}
        daily_by_date: Dict[str, Dict[str, Any]] = {}
        hr_samples_by_date: Dict[str, List[float]] = {}
        hrv_samples_by_date: Dict[str, List[float]] = {}
        rhr_official_by_date: Dict[str, List[float]] = {}

        for rec in records:
            p = rec.payload or {}
            dtype = rec.source_data_type
            # Sleep belongs to the morning wake date (end_time_ist / waketime_ist) when available
            target_date = rec.date_ist
            if dtype == "SLEEP":
                wake_str = str(p.get("waketime_ist") or p.get("end_time_ist") or "")
                if len(wake_str) >= 10:
                    target_date = wake_str[:10]
            if not target_date:
                continue

            d_upd = daily_by_date.setdefault(target_date, {})
            if dtype == "SLEEP":
                dur = float(p.get("duration_min") or 0.0)
                score = float(p.get("sleep_score") or 0.0)
                deep = float(p.get("deep_sleep_min") or 0.0)
                rem = float(p.get("rem_sleep_min") or 0.0)
                light = float(p.get("light_sleep_min") or 0.0)
                awake = float(p.get("awake_min") or 0.0)
                if dur > 0:
                    d_upd["total_sleep_min"] = max(float(d_upd.get("total_sleep_min") or 0.0), dur)
                if score > 0:
                    d_upd["sleep_score"] = score
                if deep > 0:
                    d_upd["deep_sleep_min"] = deep
                if rem > 0:
                    d_upd["rem_sleep_min"] = rem
                if light > 0:
                    d_upd["light_sleep_min"] = light
                if awake > 0:
                    d_upd["awake_sleep_min"] = awake
                s_upd = sleep_by_date.setdefault(target_date, {})
                if dur > 0:
                    s_upd["total_sleep_min"] = max(float(s_upd.get("total_sleep_min") or 0.0), dur)
                if score > 0:
                    s_upd["sleep_score"] = score
                if deep > 0:
                    s_upd["deep_min"] = deep
                if rem > 0:
                    s_upd["rem_min"] = rem
                if light > 0:
                    s_upd["light_min"] = light
                if awake > 0:
                    s_upd["awake_min"] = awake
                if p.get("bedtime_ist"):
                    s_upd["bedtime_ist"] = str(p["bedtime_ist"])
                if p.get("waketime_ist"):
                    s_upd["waketime_ist"] = str(p["waketime_ist"])
            elif dtype == "ENERGY_SCORE":
                val = float(p.get("energy_score") or 0.0)
                if val > 0:
                    d_upd["energy_score"] = val
            elif dtype == "BLOOD_OXYGEN":
                val = float(p.get("spo2_avg") or 0.0)
                if val > 0:
                    d_upd["spo2_avg"] = val
            elif dtype == "STEPS":
                val = float(p.get("step_count") or 0.0)
                if val >= 0:
                    d_upd["step_count"] = val
            elif dtype == "ACTIVITY_SUMMARY":
                val = float(p.get("active_calories") or 0.0)
                if val >= 0:
                    d_upd["active_calories"] = val
            elif dtype == "SLEEP_GOAL":
                bed = str(p.get("bed_time") or "")
                wake = str(p.get("wake_up_time") or "")
                if bed or wake:
                    self.merge_daily_projection("GOAL#", "goal_type", "sleep_target", {
                        "target_value": f"{bed} - {wake}".strip(" -"),
                        "updated_at_ist": target_date,
                    })
            elif dtype == "STEPS_GOAL":
                sg = p.get("step_goal")
                if sg is not None and float(sg) > 0:
                    self.merge_daily_projection("GOAL#", "goal_type", "steps_target", {
                        "target_value": str(int(float(sg))),
                        "updated_at_ist": target_date,
                    })
            elif dtype == "HEART_RATE":
                for k in ("min_hr_bpm", "heart_rate_bpm"):
                    raw_hr = p.get(k)
                    if raw_hr is not None:
                        val = float(raw_hr)
                        if 30.0 <= val <= 110.0:
                            hr_samples_by_date.setdefault(target_date, []).append(val)
            elif dtype == "HRV":
                raw_hrv = p.get("hrv_rmssd_ms")
                if raw_hrv is not None:
                    val = float(raw_hrv)
                    if 5.0 <= val <= 300.0:
                        hrv_samples_by_date.setdefault(target_date, []).append(val)
            elif dtype == "RESTING_HEART_RATE":
                raw_rhr = p.get("resting_hr_bpm")
                if raw_rhr is not None:
                    val = float(raw_rhr)
                    if 30.0 <= val <= 110.0:
                        rhr_official_by_date.setdefault(target_date, []).append(val)

        # Roll up Health Connect HRV (mean RMSSD) & official RHR first
        for dt, vals in hrv_samples_by_date.items():
            daily_by_date.setdefault(dt, {})["hrv_rmssd_ms"] = round(sum(vals) / len(vals), 1)
        for dt, vals in rhr_official_by_date.items():
            daily_by_date.setdefault(dt, {})["resting_hr_bpm"] = round(sum(vals) / len(vals), 1)

        # Derive resting HR from lowest 20% of synced HEART_RATE readings ONLY if official RHR is missing
        for dt, samples in hr_samples_by_date.items():
            if dt in rhr_official_by_date or not samples:
                continue
            existing_raw = self.table.get_item(Key={"PK": self.pk, "SK": f"DAILY#{dt}"}).get("Item")
            existing = _from_dynamodb(existing_raw) if existing_raw else {}
            if float(existing.get("resting_hr_bpm") or 0.0) > 0:
                continue
            ordered = sorted(samples)
            take = max(1, len(ordered) // 5)
            rhr_est = round(sum(ordered[:take]) / take, 1)
            daily_by_date.setdefault(dt, {})["resting_hr_bpm"] = rhr_est

        for dt, upd in daily_by_date.items():
            if upd:
                self.merge_daily_projection("DAILY#", "date", dt, upd)
                updated_dates.add(dt)
        for dt, upd in sleep_by_date.items():
            if upd:
                self.merge_daily_projection("DAILY_SLEEP#", "date_ist", dt, upd)
        return {"daily_updated": len(updated_dates), "sleep_updated": len(sleep_by_date)}

    def rebuild_daily_from_source_records(self, days: int = 7) -> Dict[str, Any]:
        """Re-project recent RECORD#<TYPE>#* items already stored in DynamoDB into DAILY# / DAILY_SLEEP#."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        collected: List[NormalizedHealthRecord] = []
        counts: Dict[str, int] = {}
        for dtype in ("SLEEP", "ENERGY_SCORE", "BLOOD_OXYGEN", "HEART_RATE", "HRV", "RESTING_HEART_RATE", "STEPS", "ACTIVITY_SUMMARY", "SLEEP_GOAL", "STEPS_GOAL"):
            rows = self._query_items(
                Key("GSI1PK").eq(f"{self.pk}#TYPE#{dtype}"),
                index_name="GSI1",
                scan_forward=False,
            )
            recent = [r for r in rows if str(r.get("date_ist") or "") >= cutoff]
            counts[dtype] = len(recent)
            for r in recent:
                collected.append(NormalizedHealthRecord(
                    source_system=r.get("source_system") or "SAMSUNG_HEALTH_DATA_SDK",
                    source_data_type=dtype,
                    source_record_id=str(r["source_record_id"]),
                    event_time_utc=str(r.get("event_time_utc") or ""),
                    change_time_utc=str(r.get("change_time_utc") or ""),
                    date_ist=str(r.get("date_ist") or ""),
                    source_device_id=r.get("source_device_id"),
                    payload=r.get("payload") or {},
                ))
        summary = self.apply_sync_records_to_daily(collected)
        return {"scanned": counts, **summary}
