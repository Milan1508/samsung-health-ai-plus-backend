"""
scripts/ingest_samsung_export.py
Samsung Health Data SDK 1.1.0 aligned ingestion engine.
Streams CSVs and companion JSON payloads directly from the export ZIP in-memory,
translates all timestamps to IST (UTC+05:30), and populates normalized SQLite tables
while preserving user_context_memory.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from repository.base import NormalizedHealthRecord
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "data" / "samsung_export"
DB_PATH = PROJECT_ROOT / "data" / "telemetry.db"
IST_OFFSET = timedelta(hours=5, minutes=30)

# Samsung Health SDK DataType.ExerciseType.PredefinedExerciseType codes
EXERCISE_TYPE_NAMES: Dict[str, str] = {
    "0": "Other",
    "1001": "Walking",
    "1002": "Running",
    "10002": "Jump Rope",
    "10012": "Squats",
    "11007": "Cycling",
    "14001": "Swimming",
    "15001": "Hiking",
    "15002": "Yoga",
    "15003": "Pilates",
}

# Samsung Health SDK DataType.SleepType.StageType codes
STAGE_AWAKE = "40001"
STAGE_LIGHT = "40002"
STAGE_DEEP = "40003"
STAGE_REM = "40004"


def _to_ist_dt(ts_str: str) -> Optional[datetime]:
    """Convert a Samsung UTC timestamp string ('YYYY-MM-DD HH:MM:SS...') to IST."""
    if not ts_str or len(ts_str) < 19:
        return None
    try:
        return datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S") + IST_OFFSET
    except ValueError:
        return None


def _to_ist_str(ts_str: str) -> str:
    dt = _to_ist_dt(ts_str)
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt else ""


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (ValueError, TypeError):
        return default


def _ms_to_hhmm(ms_val: float) -> str:
    mins = int(round(ms_val / 60000.0)) % (24 * 60)
    return f"{mins // 60:02d}:{mins % 60:02d}"


def _ist_str_to_utc_iso(ist_str: str) -> str:
    """Convert 'YYYY-MM-DD HH:MM:SS' IST string to canonical UTC ISO-8601."""
    if not ist_str or len(ist_str) < 19:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dt_utc = datetime.strptime(ist_str[:19], "%Y-%m-%d %H:%M:%S") - IST_OFFSET
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_zip_members(z: zipfile.ZipFile) -> None:
    """Reject path traversal, absolute paths, or Windows drive-letter ZIP entries."""
    for info in z.infolist():
        name = info.filename
        if name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":"):
            raise ValueError(f"Unsafe absolute ZIP entry rejected: {name}")
        parts = PurePosixPath(name.replace("\\", "/")).parts
        if ".." in parts:
            raise ValueError(f"Path traversal ZIP entry rejected: {name}")


def _open_samsung_csv(z: zipfile.ZipFile, csv_path: str) -> Tuple[List[str], csv.reader]:
    raw_f = z.open(csv_path)
    reader = csv.reader(io.TextIOWrapper(raw_f, "utf-8", errors="replace"))
    next(reader, None)  # metadata line
    header = next(reader, None) or []
    return header, reader


class SamsungHealthZipIngester:
    def __init__(self, export_dir: Path = DEFAULT_EXPORT_DIR, db_path: Path = DB_PATH):
        self.export_dir = Path(export_dir)
        self.db_path = Path(db_path)

    def locate_zip(self) -> Path:
        if self.export_dir.is_file() and self.export_dir.suffix.lower() == ".zip":
            return self.export_dir
        zips = list(self.export_dir.glob("*samsunghealth*.zip")) or list(self.export_dir.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"No Samsung Health .zip archive found in {self.export_dir}")
        return zips[0]

    def locate_csv(self, z: zipfile.ZipFile, prefix: str) -> Optional[str]:
        pattern = re.compile(rf"^{re.escape(prefix)}\.\d+\.csv$")
        for name in z.namelist():
            if pattern.match(Path(name).name):
                return name
        return None

    def build_json_index(self, z: zipfile.ZipFile) -> Dict[str, str]:
        return {Path(n).name: n for n in z.namelist() if n.endswith(".json")}

    def _read_json(self, z: zipfile.ZipFile, json_idx: Dict[str, str], filename: str) -> Any:
        full_name = json_idx.get(Path(filename).name) if filename else None
        if not full_name:
            return None
        raw = z.read(full_name).decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else None

    def parse_sleep_stages(self, z: zipfile.ZipFile) -> Dict[str, Dict[str, float]]:
        """Aggregate SleepType.StageType (40001-40004) durations per sleep_id."""
        csv_path = self.locate_csv(z, "com.samsung.health.sleep_stage")
        by_sleep_id: Dict[str, Dict[str, float]] = {}
        if not csv_path:
            return by_sleep_id

        h, reader = _open_samsung_csv(z, csv_path)
        i_sid, i_stg = h.index("sleep_id"), h.index("stage")
        i_st, i_et = h.index("start_time"), h.index("end_time")

        for row in reader:
            if len(row) <= max(i_sid, i_stg, i_st, i_et):
                continue
            dt_st, dt_et = _to_ist_dt(row[i_st]), _to_ist_dt(row[i_et])
            if not dt_st or not dt_et:
                continue
            mins = max(0.0, (dt_et - dt_st).total_seconds() / 60.0)
            rec = by_sleep_id.setdefault(row[i_sid], {"awake": 0.0, "light": 0.0, "deep": 0.0, "rem": 0.0})
            stg = row[i_stg]
            if stg == STAGE_AWAKE:
                rec["awake"] += mins
            elif stg == STAGE_LIGHT:
                rec["light"] += mins
            elif stg == STAGE_DEEP:
                rec["deep"] += mins
            elif stg == STAGE_REM:
                rec["rem"] += mins
        return by_sleep_id

    def parse_sleep_and_naps(self, z: zipfile.ZipFile) -> Dict[str, Dict[str, Any]]:
        """Parse sleep sessions (IST), verify stages via sleep_stage, merge sleep_combined & naps."""
        stages_by_sid = self.parse_sleep_stages(z)
        daily: Dict[str, Dict[str, Any]] = {}
        sleep_csv = self.locate_csv(z, "com.samsung.shealth.sleep")
        if sleep_csv:
            h, reader = _open_samsung_csv(z, sleep_csv)
            idx = {k: h.index(k) if k in h else -1 for k in [
                "com.samsung.health.sleep.start_time", "com.samsung.health.sleep.end_time",
                "com.samsung.health.sleep.datauuid", "sleep_duration", "sleep_score",
                "total_rem_duration", "total_light_duration", "efficiency",
                "sleep_latency", "mental_recovery", "physical_recovery",
            ]}
            for row in reader:
                dt_st = _to_ist_dt(row[idx["com.samsung.health.sleep.start_time"]]) if idx["com.samsung.health.sleep.start_time"] >= 0 else None
                dt_et = _to_ist_dt(row[idx["com.samsung.health.sleep.end_time"]]) if idx["com.samsung.health.sleep.end_time"] >= 0 else None
                if not dt_st or not dt_et:
                    continue
                dur = _safe_float(row[idx["sleep_duration"]])
                if dur <= 0:
                    continue
                date_ist = dt_et.strftime("%Y-%m-%d")
                sid = row[idx["com.samsung.health.sleep.datauuid"]] if idx["com.samsung.health.sleep.datauuid"] >= 0 else ""
                stg = stages_by_sid.get(sid)
                if stg:
                    awake_m, light_m, deep_m, rem_m = stg["awake"], stg["light"], stg["deep"], stg["rem"]
                else:
                    rem_m = _safe_float(row[idx["total_rem_duration"]]) if idx["total_rem_duration"] >= 0 else 0.0
                    light_m = _safe_float(row[idx["total_light_duration"]]) if idx["total_light_duration"] >= 0 else 0.0
                    deep_m = max(0.0, dur - rem_m - light_m)
                    awake_m = 0.0

                cur = daily.setdefault(date_ist, {
                    "bedtime_ist": dt_st.strftime("%Y-%m-%d %H:%M:%S"),
                    "waketime_ist": dt_et.strftime("%Y-%m-%d %H:%M:%S"),
                    "session_count": 0, "total_sleep_min": 0.0, "awake_min": 0.0,
                    "light_min": 0.0, "deep_min": 0.0, "rem_min": 0.0,
                    "score_weighted": 0.0, "eff_weighted": 0.0, "latency_vals": [],
                    "mental_vals": [], "physical_vals": [], "has_stage_data": False,
                    "raw_sensor_sessions": 0, "nap_count": 0, "nap_total_min": 0.0, "nap_energy_delta": 0.0,
                })
                cur["bedtime_ist"] = min(cur["bedtime_ist"], dt_st.strftime("%Y-%m-%d %H:%M:%S"))
                cur["waketime_ist"] = max(cur["waketime_ist"], dt_et.strftime("%Y-%m-%d %H:%M:%S"))
                cur["session_count"] += 1
                cur["total_sleep_min"] += dur
                cur["awake_min"] += awake_m
                cur["light_min"] += light_m
                cur["deep_min"] += deep_m
                cur["rem_min"] += rem_m
                if stg:
                    cur["has_stage_data"] = True
                sc = _safe_float(row[idx["sleep_score"]]) if idx["sleep_score"] >= 0 else 0.0
                eff = _safe_float(row[idx["efficiency"]]) if idx["efficiency"] >= 0 else 0.0
                cur["score_weighted"] += sc * dur
                cur["eff_weighted"] += eff * dur
                for col, key in [("sleep_latency", "latency_vals"), ("mental_recovery", "mental_vals"), ("physical_recovery", "physical_vals")]:
                    if idx[col] >= 0 and row[idx[col]]:
                        cur[key].append(_safe_float(row[idx[col]]))

        self._merge_combined_sleep(z, daily)
        self._merge_raw_and_naps(z, daily)
        for d, v in daily.items():
            tot = max(1.0, v["total_sleep_min"])
            v["sleep_score"] = round(v.get("combined_score") or (v["score_weighted"] / tot), 1)
            v["efficiency"] = round(v.get("combined_eff") or (v["eff_weighted"] / tot), 1)
            v["actual_sleep_min"] = round(max(0.0, v["total_sleep_min"] - v["awake_min"]), 1)
            v["sleep_latency_min"] = round((sum(v["latency_vals"]) / len(v["latency_vals"])) / 60000.0, 1) if v["latency_vals"] else 0.0
            v["mental_recovery"] = round(sum(v["mental_vals"]) / len(v["mental_vals"]), 1) if v["mental_vals"] else 0.0
            v["physical_recovery"] = round(sum(v["physical_vals"]) / len(v["physical_vals"]), 1) if v["physical_vals"] else 0.0
        return daily

    def _merge_combined_sleep(self, z: zipfile.ZipFile, daily: Dict[str, Dict[str, Any]]) -> None:
        comb_csv = self.locate_csv(z, "com.samsung.shealth.sleep_combined")
        if not comb_csv:
            return
        h, reader = _open_samsung_csv(z, comb_csv)
        i_et, i_dur, i_sc, i_eff = h.index("end_time"), h.index("sleep_duration"), h.index("sleep_score"), h.index("efficiency")
        for row in reader:
            dt_et = _to_ist_dt(row[i_et])
            if not dt_et:
                continue
            d = dt_et.strftime("%Y-%m-%d")
            if d in daily:
                sc = _safe_float(row[i_sc])
                eff = _safe_float(row[i_eff])
                dur = _safe_float(row[i_dur])
                if sc > 0:
                    daily[d]["combined_score"] = sc
                if eff > 0:
                    daily[d]["combined_eff"] = eff
                if dur > 0:
                    daily[d]["total_sleep_min"] = dur

    def _merge_raw_and_naps(self, z: zipfile.ZipFile, daily: Dict[str, Dict[str, Any]]) -> None:
        raw_csv = self.locate_csv(z, "com.samsung.shealth.sleep_raw_data")
        if raw_csv:
            h, reader = _open_samsung_csv(z, raw_csv)
            i_ut = h.index("update_time")
            for row in reader:
                dt = _to_ist_dt(row[i_ut])
                if dt and dt.strftime("%Y-%m-%d") in daily:
                    daily[dt.strftime("%Y-%m-%d")]["raw_sensor_sessions"] += 1

        nap_csv = self.locate_csv(z, "com.samsung.shealth.vitality.nap_data")
        if nap_csv:
            h, reader = _open_samsung_csv(z, nap_csv)
            i_st, i_et, i_day = h.index("start_time"), h.index("end_time"), h.index("vitality_day_time")
            i_sb, i_sa = h.index("score_before"), h.index("score_after")
            for row in reader:
                dt_st, dt_et = _to_ist_dt(row[i_st]), _to_ist_dt(row[i_et])
                d = (row[i_day][:10] if row[i_day] else (dt_et.strftime("%Y-%m-%d") if dt_et else ""))
                if not d or not dt_st or not dt_et:
                    continue
                cur = daily.setdefault(d, {
                    "bedtime_ist": "", "waketime_ist": "", "session_count": 0,
                    "total_sleep_min": 0.0, "awake_min": 0.0, "light_min": 0.0,
                    "deep_min": 0.0, "rem_min": 0.0, "score_weighted": 0.0,
                    "eff_weighted": 0.0, "latency_vals": [], "mental_vals": [],
                    "physical_vals": [], "raw_sensor_sessions": 0,
                    "nap_count": 0, "nap_total_min": 0.0, "nap_energy_delta": 0.0,
                })
                cur["nap_count"] += 1
                cur["nap_total_min"] += round(max(0.0, (dt_et - dt_st).total_seconds() / 60.0), 1)
                cur["nap_energy_delta"] += round(_safe_float(row[i_sa]) - _safe_float(row[i_sb]), 2)

    def parse_vitality_and_activity(self, z: zipfile.ZipFile) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        """Parse official vitality_score (Energy Score, SHR, SHRV), step_daily_trend, and calories_burned.details."""
        autonomics: Dict[str, Dict[str, float]] = {}
        vit_csv = self.locate_csv(z, "com.samsung.shealth.vitality_score")
        if vit_csv:
            h, reader = _open_samsung_csv(z, vit_csv)
            i_dt, i_tot, i_shr, i_shrv = h.index("day_time"), h.index("total_score"), h.index("shr_value"), h.index("shrv_value")
            for row in reader:
                if row[i_dt]:
                    autonomics[row[i_dt][:10]] = {
                        "energy_score": round(_safe_float(row[i_tot], 80.0), 1),
                        "resting_hr_bpm": round(_safe_float(row[i_shr], 52.0), 1),
                        "hrv_rmssd_ms": round(_safe_float(row[i_shrv], 130.0), 1),
                    }

        activity: Dict[str, Dict[str, float]] = {}
        step_csv = self.locate_csv(z, "com.samsung.shealth.step_daily_trend")
        if step_csv:
            h, reader = _open_samsung_csv(z, step_csv)
            i_dt, i_cnt, i_cal, i_src = h.index("day_time"), h.index("count"), h.index("calorie"), h.index("source_type")
            for row in reader:
                if row[i_src] == "-2" and row[i_dt]:
                    d = row[i_dt][:10]
                    activity.setdefault(d, {})["step_count"] = round(_safe_float(row[i_cnt]), 0)
                    activity[d]["step_calories"] = round(_safe_float(row[i_cal]), 1)

        cal_csv = self.locate_csv(z, "com.samsung.shealth.calories_burned.details")
        if cal_csv:
            h, reader = _open_samsung_csv(z, cal_csv)
            i_dt = h.index("com.samsung.shealth.calories_burned.day_time")
            i_act = h.index("com.samsung.shealth.calories_burned.active_calorie")
            i_ex = h.index("total_exercise_calories")
            for row in reader:
                if row[i_dt]:
                    d = row[i_dt][:10]
                    cur = activity.setdefault(d, {})
                    cur["active_calories"] = round(_safe_float(row[i_act]), 1)
                    cur["exercise_calories"] = round(_safe_float(row[i_ex]), 1)
        return autonomics, activity

    def parse_skin_temp_and_spo2(self, z: zipfile.ZipFile) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Parse nocturnal skin temperature (using Samsung baseline when present) and SpO2 in IST."""
        temp_delta: Dict[str, float] = {}
        temp_csv = self.locate_csv(z, "com.samsung.health.skin_temperature")
        if temp_csv:
            h, reader = _open_samsung_csv(z, temp_csv)
            i_st, i_et, i_m1, i_base = h.index("start_time"), h.index("end_time"), h.index("stat_m1"), h.index("baseline")
            by_date: Dict[str, List[Tuple[float, Optional[float]]]] = {}
            for row in reader:
                dt = _to_ist_dt(row[i_et]) or _to_ist_dt(row[i_st])
                val = _safe_float(row[i_m1], -1.0)
                if dt and 28.0 <= val <= 40.0:
                    base = _safe_float(row[i_base], -1.0)
                    by_date.setdefault(dt.strftime("%Y-%m-%d"), []).append((val, base if base > 0 else None))
            all_vals = [v for pts in by_date.values() for v, _ in pts]
            global_base = sum(all_vals) / len(all_vals) if all_vals else 33.5
            for d, pts in by_date.items():
                mean_t = sum(v for v, _ in pts) / len(pts)
                bases = [b for _, b in pts if b is not None]
                ref = (sum(bases) / len(bases)) if bases else global_base
                temp_delta[d] = round(mean_t - ref, 2)

        spo2: Dict[str, Dict[str, float]] = {}
        spo2_csv = self.locate_csv(z, "com.samsung.shealth.tracker.oxygen_saturation")
        if spo2_csv:
            h, reader = _open_samsung_csv(z, spo2_csv)
            i_et = h.index("com.samsung.health.oxygen_saturation.end_time")
            i_sp = h.index("com.samsung.health.oxygen_saturation.spo2")
            i_mn = h.index("com.samsung.health.oxygen_saturation.min")
            for row in reader:
                dt = _to_ist_dt(row[i_et])
                val = _safe_float(row[i_sp], -1.0)
                if dt and 70.0 <= val <= 100.0:
                    mn = _safe_float(row[i_mn], val)
                    spo2[dt.strftime("%Y-%m-%d")] = {"spo2_avg": round(val, 1), "spo2_min": round(mn, 1)}
        return temp_delta, spo2

    def parse_workouts(self, z: zipfile.ZipFile, json_idx: Dict[str, str]) -> List[Dict[str, Any]]:
        """Parse exercises, HR zone thresholds, and recovery heart rate curves in IST."""
        hr_zones_by_date: Dict[str, Tuple[int, int, int]] = {}
        hz_csv = self.locate_csv(z, "com.samsung.shealth.exercise.hr_zone")
        if hz_csv:
            h, reader = _open_samsung_csv(z, hz_csv)
            i_st, i_at, i_ant, i_mx = h.index("start_time"), h.index("at"), h.index("ant"), h.index("max_hr_auto")
            for row in reader:
                dt = _to_ist_dt(row[i_st])
                if dt:
                    hr_zones_by_date[dt.strftime("%Y-%m-%d")] = (int(_safe_float(row[i_at])), int(_safe_float(row[i_ant])), int(_safe_float(row[i_mx])))

        rec_hr_by_ex: Dict[str, float] = {}
        rec_csv = self.locate_csv(z, "com.samsung.shealth.exercise.recovery_heart_rate")
        if rec_csv:
            h, reader = _open_samsung_csv(z, rec_csv)
            i_eid, i_hrj = h.index("exercise_id"), h.index("heart_rate")
            for row in reader:
                blob = self._read_json(z, json_idx, row[i_hrj])
                pts = blob.get("chart_data", []) if isinstance(blob, dict) else []
                if len(pts) >= 2:
                    drop = _safe_float(pts[0].get("heart_rate")) - _safe_float(pts[-1].get("heart_rate"))
                    rec_hr_by_ex[row[i_eid]] = round(drop, 1)

        ex_csv = self.locate_csv(z, "com.samsung.shealth.exercise")
        workouts: List[Dict[str, Any]] = []
        if not ex_csv:
            return workouts
        h, reader = _open_samsung_csv(z, ex_csv)
        cols = {c: h.index(c) if c in h else -1 for c in [
            "com.samsung.health.exercise.datauuid", "com.samsung.health.exercise.start_time",
            "com.samsung.health.exercise.end_time", "com.samsung.health.exercise.exercise_type",
            "com.samsung.health.exercise.duration", "com.samsung.health.exercise.calorie",
            "com.samsung.health.exercise.distance", "com.samsung.health.exercise.mean_heart_rate",
            "com.samsung.health.exercise.max_heart_rate", "com.samsung.health.exercise.min_heart_rate",
            "com.samsung.health.exercise.vo2_max",
        ]}
        for row in reader:
            dt_st = _to_ist_dt(row[cols["com.samsung.health.exercise.start_time"]])
            dt_et = _to_ist_dt(row[cols["com.samsung.health.exercise.end_time"]])
            if not dt_st:
                continue
            uid = row[cols["com.samsung.health.exercise.datauuid"]]
            etype = row[cols["com.samsung.health.exercise.exercise_type"]]
            d_ist = dt_st.strftime("%Y-%m-%d")
            at_hr, ant_hr, mx_hr = hr_zones_by_date.get(d_ist, (0, 0, 0))
            workouts.append({
                "datauuid": uid, "date_ist": d_ist,
                "start_time_ist": dt_st.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time_ist": dt_et.strftime("%Y-%m-%d %H:%M:%S") if dt_et else "",
                "exercise_type_code": etype,
                "exercise_name": EXERCISE_TYPE_NAMES.get(etype, f"Exercise({etype})"),
                "duration_min": round(_safe_float(row[cols["com.samsung.health.exercise.duration"]]) / 60000.0, 1),
                "calories": round(_safe_float(row[cols["com.samsung.health.exercise.calorie"]]), 1),
                "distance_m": round(_safe_float(row[cols["com.samsung.health.exercise.distance"]]), 1),
                "mean_hr": round(_safe_float(row[cols["com.samsung.health.exercise.mean_heart_rate"]]), 1),
                "max_hr": round(_safe_float(row[cols["com.samsung.health.exercise.max_heart_rate"]]), 1),
                "min_hr": round(_safe_float(row[cols["com.samsung.health.exercise.min_heart_rate"]]), 1),
                "vo2_max": round(_safe_float(row[cols["com.samsung.health.exercise.vo2_max"]]), 2),
                "recovery_hr_drop_1min": rec_hr_by_ex.get(uid, 0.0),
                "hr_zone_at": at_hr, "hr_zone_ant": ant_hr, "hr_zone_max": mx_hr,
            })
        return workouts

    def parse_cardio_and_stress(self, z: zipfile.ZipFile, json_idx: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
        """Aggregate stress, alerted_stress, respiratory_rate, heart_rate, HRV JSONs, ECG, breathing, mood in IST."""
        daily: Dict[str, Dict[str, Any]] = {}

        def bucket(d: str) -> Dict[str, Any]:
            return daily.setdefault(d, {
                "stress_vals": [], "alerted_times": [], "hr_vals": [], "hr_min": [], "hr_max": [],
                "rmssd_vals": [], "sdnn_vals": [], "hrv_sessions": 0, "resp_vals": [],
                "ecg_count": 0, "ecg_latest_cls": "", "ecg_latest_hr": 0.0,
                "breathing_cycles": 0, "mindfulness_min": 0.0, "mood_notes": [],
            })

        # 1. Stress + Alerted Stress
        if (p := self.locate_csv(z, "com.samsung.shealth.stress")):
            h, r = _open_samsung_csv(z, p)
            i_st, i_sc = h.index("start_time"), h.index("score")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                sc = _safe_float(row[i_sc], -1.0)
                if dt and sc >= 0:
                    bucket(dt.strftime("%Y-%m-%d"))["stress_vals"].append(sc)

        if (p := self.locate_csv(z, "com.samsung.shealth.alerted_stress")):
            h, r = _open_samsung_csv(z, p)
            i_st = h.index("start_time")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                if dt:
                    bucket(dt.strftime("%Y-%m-%d"))["alerted_times"].append(dt.strftime("%H:%M"))

        # 2. Continuous Heart Rate
        if (p := self.locate_csv(z, "com.samsung.shealth.tracker.heart_rate")):
            h, r = _open_samsung_csv(z, p)
            i_st = h.index("com.samsung.health.heart_rate.start_time")
            i_hr = h.index("com.samsung.health.heart_rate.heart_rate")
            i_mn = h.index("com.samsung.health.heart_rate.min")
            i_mx = h.index("com.samsung.health.heart_rate.max")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                hr = _safe_float(row[i_hr], -1.0)
                if dt and 30.0 <= hr <= 220.0:
                    b = bucket(dt.strftime("%Y-%m-%d"))
                    b["hr_vals"].append(hr)
                    if (mn := _safe_float(row[i_mn], -1.0)) > 0:
                        b["hr_min"].append(mn)
                    if (mx := _safe_float(row[i_mx], -1.0)) > 0:
                        b["hr_max"].append(mx)

        # 3. Raw HRV JSONs (RMSSD & SDNN)
        if (p := self.locate_csv(z, "com.samsung.health.hrv")):
            h, r = _open_samsung_csv(z, p)
            i_et, i_bd = h.index("end_time"), h.index("binning_data")
            for row in r:
                dt = _to_ist_dt(row[i_et])
                pts = self._read_json(z, json_idx, row[i_bd]) if dt else None
                if dt and isinstance(pts, list) and pts:
                    b = bucket(dt.strftime("%Y-%m-%d"))
                    b["hrv_sessions"] += 1
                    for pt in pts:
                        if isinstance(pt, dict):
                            if (rv := _safe_float(pt.get("rmssd"), -1.0)) > 0:
                                b["rmssd_vals"].append(rv)
                            if (sv := _safe_float(pt.get("sdnn"), -1.0)) > 0:
                                b["sdnn_vals"].append(sv)

        # 4. Respiratory Rate, ECG, Breathing, Mindfulness, Mood
        if (p := self.locate_csv(z, "com.samsung.health.respiratory_rate")):
            h, r = _open_samsung_csv(z, p)
            i_et, i_av = h.index("end_time"), h.index("average")
            for row in r:
                dt = _to_ist_dt(row[i_et])
                av = _safe_float(row[i_av], -1.0)
                if dt and 5.0 <= av <= 40.0:
                    bucket(dt.strftime("%Y-%m-%d"))["resp_vals"].append(av)

        if (p := self.locate_csv(z, "com.samsung.health.ecg")):
            h, r = _open_samsung_csv(z, p)
            i_st, i_hr, i_cl = h.index("start_time"), h.index("mean_heart_rate"), h.index("classification")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                if dt:
                    b = bucket(dt.strftime("%Y-%m-%d"))
                    b["ecg_count"] += 1
                    b["ecg_latest_cls"] = str(row[i_cl])
                    b["ecg_latest_hr"] = round(_safe_float(row[i_hr]), 1)

        if (p := self.locate_csv(z, "com.samsung.shealth.breathing")):
            h, r = _open_samsung_csv(z, p)
            i_st, i_cy = h.index("start_time"), h.index("cycle")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                if dt:
                    bucket(dt.strftime("%Y-%m-%d"))["breathing_cycles"] += int(_safe_float(row[i_cy]))

        if (p := self.locate_csv(z, "com.samsung.shealth.mindfulness.history")):
            h, r = _open_samsung_csv(z, p)
            i_st, i_du = h.index("start_time"), h.index("duration")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                if dt:
                    bucket(dt.strftime("%Y-%m-%d"))["mindfulness_min"] += round(_safe_float(row[i_du]) / 60000.0, 1)

        if (p := self.locate_csv(z, "com.samsung.shealth.mood")):
            h, r = _open_samsung_csv(z, p)
            i_st, i_mt = h.index("start_time"), h.index("mood_type")
            for row in r:
                dt = _to_ist_dt(row[i_st])
                if dt:
                    bucket(dt.strftime("%Y-%m-%d"))["mood_notes"].append(f"mood_type={row[i_mt]}")
        return daily

    def parse_user_goals(self, z: zipfile.ZipFile) -> List[Dict[str, Any]]:
        """Parse sleep_goal, exercise_calorie.goal, training_load.goal, and sleep_coaching summaries."""
        goals: List[Dict[str, Any]] = []
        if (p := self.locate_csv(z, "com.samsung.shealth.sleep_goal")):
            h, r = _open_samsung_csv(z, p)
            rows = list(r)
            if rows:
                last = rows[-1]
                bed = _ms_to_hhmm(_safe_float(last[h.index("bed_time")]))
                wake = _ms_to_hhmm(_safe_float(last[h.index("wake_up_time")]))
                goals.append({
                    "goal_type": "sleep_goal",
                    "updated_at_ist": _to_ist_str(last[h.index("update_time")]),
                    "target_value": f"{bed} - {wake}",
                    "details_json": json.dumps({"bedtime_ist": bed, "waketime_ist": wake}),
                })

        if (p := self.locate_csv(z, "com.samsung.shealth.exercise_calorie.goal")):
            h, r = _open_samsung_csv(z, p)
            rows = list(r)
            if rows:
                last = rows[-1]
                val = _safe_float(last[h.index("value")])
                goals.append({
                    "goal_type": "exercise_calorie_goal",
                    "updated_at_ist": _to_ist_str(last[h.index("update_time")]),
                    "target_value": f"{int(val)} kcal",
                    "details_json": json.dumps({"daily_exercise_kcal": val}),
                })

        if (p := self.locate_csv(z, "com.samsung.shealth.training_load.goal")):
            h, r = _open_samsung_csv(z, p)
            rows = list(r)
            if rows:
                last = rows[-1]
                goals.append({
                    "goal_type": "training_load_goal",
                    "updated_at_ist": _to_ist_str(last[h.index("update_time")]),
                    "target_value": str(last[h.index("goal_value")]),
                    "details_json": json.dumps({"goal_value": last[h.index("goal_value")]}),
                })

        sess_csv = self.locate_csv(z, "com.samsung.shealth.program.sleep_coaching.session")
        miss_csv = self.locate_csv(z, "com.samsung.shealth.program.sleep_coaching.mission")
        if sess_csv or miss_csv:
            sess_count, done_count, total_m = 0, 0, 0
            if sess_csv:
                _, r = _open_samsung_csv(z, sess_csv)
                sess_count = sum(1 for _ in r)
            if miss_csv:
                h, r = _open_samsung_csv(z, miss_csv)
                i_done = h.index("is_done")
                for row in r:
                    total_m += 1
                    if row[i_done] == "1":
                        done_count += 1
            goals.append({
                "goal_type": "sleep_coaching_program",
                "updated_at_ist": "",
                "target_value": f"{done_count}/{total_m} missions",
                "details_json": json.dumps({"sessions": sess_count, "missions_done": done_count, "missions_total": total_m}),
            })
        return goals

    def _build_normalized_datasets(
        self, z: zipfile.ZipFile, user_id: str
    ) -> Dict[str, Any]:
        """Parse an open Samsung Health ZIP into normalized dict lists shared by SQLite & DynamoDB."""
        _validate_zip_members(z)
        json_idx = self.build_json_index(z)
        sleep_data = self.parse_sleep_and_naps(z)
        autonomics, activity = self.parse_vitality_and_activity(z)
        temp_delta, spo2_data = self.parse_skin_temp_and_spo2(z)
        workouts = self.parse_workouts(z, json_idx)
        cardio_stress = self.parse_cardio_and_stress(z, json_idx)
        goals = self.parse_user_goals(z)

        workouts_by_date: Dict[str, List[Dict[str, Any]]] = {}
        for w in workouts:
            workouts_by_date.setdefault(w["date_ist"], []).append(w)

        all_dates = sorted(
            d for d in set(sleep_data) | set(autonomics) | set(activity) | set(cardio_stress)
            if d.startswith("20")
        )
        all_hrvs = [v["hrv_rmssd_ms"] for v in autonomics.values()]
        all_rhrs = [v["resting_hr_bpm"] for v in autonomics.values()]
        med_hrv = round(sum(all_hrvs) / len(all_hrvs), 1) if all_hrvs else 135.0
        med_rhr = round(sum(all_rhrs) / len(all_rhrs), 1) if all_rhrs else 50.0

        daily_biometrics: List[Dict[str, Any]] = []
        for d in all_dates:
            s = sleep_data.get(d, {})
            auto = autonomics.get(d, {})
            act = activity.get(d, {})
            cs = cardio_stress.get(d, {})
            sp = spo2_data.get(d, {})
            w_list = workouts_by_date.get(d, [])
            rmssd_raw = round(sum(cs["rmssd_vals"]) / len(cs["rmssd_vals"]), 1) if cs.get("rmssd_vals") else med_hrv
            sdnn_raw = round(sum(cs["sdnn_vals"]) / len(cs["sdnn_vals"]), 1) if cs.get("sdnn_vals") else 0.0
            hr_avg = round(sum(cs["hr_vals"]) / len(cs["hr_vals"]), 1) if cs.get("hr_vals") else 0.0
            resp_avg = round(sum(cs["resp_vals"]) / len(cs["resp_vals"]), 1) if cs.get("resp_vals") else 0.0
            stress_avg = round(sum(cs["stress_vals"]) / len(cs["stress_vals"]), 1) if cs.get("stress_vals") else 0.0
            vo2s = [w["vo2_max"] for w in w_list if w["vo2_max"] > 0]
            daily_biometrics.append({
                "date": d,
                "user_id": user_id,
                "device_serial": "Galaxy-Watch-7",
                "total_sleep_min": round(s.get("total_sleep_min", 0.0), 1),
                "deep_sleep_min": round(s.get("deep_min", 0.0), 1),
                "rem_sleep_min": round(s.get("rem_min", 0.0), 1),
                "sleep_score": round(s.get("sleep_score", 0.0), 1),
                "energy_score": round(auto.get("energy_score", 80.0), 1),
                "hrv_rmssd_ms": round(auto.get("hrv_rmssd_ms", rmssd_raw), 1),
                "resting_hr_bpm": round(auto.get("resting_hr_bpm", med_rhr), 1),
                "skin_temp_delta_c": round(temp_delta.get(d, 0.0), 2),
                "step_count": round(act.get("step_count", 0.0), 0),
                "active_calories": round(act.get("active_calories", act.get("step_calories", 0.0)), 1),
                "spo2_avg": round(sp.get("spo2_avg", 95.0), 1),
                "awake_sleep_min": round(s.get("awake_min", 0.0), 1),
                "light_sleep_min": round(s.get("light_min", 0.0), 1),
                "hrv_sdnn_ms": sdnn_raw,
                "hr_day_avg_bpm": hr_avg,
                "spo2_min": round(sp.get("spo2_min", 95.0), 1),
                "respiratory_rate_avg": resp_avg,
                "stress_avg": stress_avg,
                "alerted_stress_count": len(cs.get("alerted_times", [])),
                "exercise_calories": round(act.get("exercise_calories", 0.0), 1),
                "workout_count": len(w_list),
                "vo2_max": round(max(vo2s), 2) if vo2s else 0.0,
            })

        daily_cardio_rows: List[Dict[str, Any]] = []
        for d, cs in sorted(cardio_stress.items()):
            if not d.startswith("20"):
                continue
            sv, hv, rv = cs["stress_vals"], cs["hr_vals"], cs["resp_vals"]
            daily_cardio_rows.append({
                "date_ist": d,
                "stress_avg": round(sum(sv) / len(sv), 1) if sv else 0.0,
                "stress_min": round(min(sv), 1) if sv else 0.0,
                "stress_max": round(max(sv), 1) if sv else 0.0,
                "stress_samples": len(sv),
                "alerted_stress_count": len(cs["alerted_times"]),
                "alerted_stress_times_ist": list(cs["alerted_times"]),
                "hr_avg_bpm": round(sum(hv) / len(hv), 1) if hv else 0.0,
                "hr_min_bpm": round(min(cs["hr_min"]), 1) if cs["hr_min"] else (round(min(hv), 1) if hv else 0.0),
                "hr_max_bpm": round(max(cs["hr_max"]), 1) if cs["hr_max"] else (round(max(hv), 1) if hv else 0.0),
                "hr_samples": len(hv),
                "hrv_rmssd_raw_ms": round(sum(cs["rmssd_vals"]) / len(cs["rmssd_vals"]), 1) if cs["rmssd_vals"] else 0.0,
                "hrv_sdnn_ms": round(sum(cs["sdnn_vals"]) / len(cs["sdnn_vals"]), 1) if cs["sdnn_vals"] else 0.0,
                "hrv_sessions": cs["hrv_sessions"],
                "resp_rate_avg": round(sum(rv) / len(rv), 1) if rv else 0.0,
                "resp_rate_min": round(min(rv), 1) if rv else 0.0,
                "resp_rate_max": round(max(rv), 1) if rv else 0.0,
                "ecg_count": cs["ecg_count"],
                "ecg_latest_classification": cs["ecg_latest_cls"],
                "ecg_latest_hr": cs["ecg_latest_hr"],
                "breathing_cycles": cs["breathing_cycles"],
                "mindfulness_min": round(cs["mindfulness_min"], 1),
                "mood_notes": list(cs["mood_notes"]),
            })

        sleep_details_rows: List[Dict[str, Any]] = [
            {
                "date_ist": d,
                "bedtime_ist": v["bedtime_ist"],
                "waketime_ist": v["waketime_ist"],
                "session_count": v["session_count"],
                "total_sleep_min": round(v["total_sleep_min"], 1),
                "actual_sleep_min": v["actual_sleep_min"],
                "awake_min": round(v["awake_min"], 1),
                "light_min": round(v["light_min"], 1),
                "deep_min": round(v["deep_min"], 1),
                "rem_min": round(v["rem_min"], 1),
                "sleep_score": v["sleep_score"],
                "efficiency": v["efficiency"],
                "sleep_latency_min": v["sleep_latency_min"],
                "mental_recovery": v["mental_recovery"],
                "physical_recovery": v["physical_recovery"],
                "raw_sensor_sessions": v["raw_sensor_sessions"],
                "nap_count": v["nap_count"],
                "nap_total_min": round(v["nap_total_min"], 1),
                "nap_energy_delta": round(v["nap_energy_delta"], 2),
            }
            for d, v in sorted(sleep_data.items()) if d.startswith("20")
        ]

        workout_records: List[NormalizedHealthRecord] = []
        for w in workouts:
            uid = w["datauuid"] or hashlib.sha256(
                f"{w['start_time_ist']}|{w['exercise_name']}|{w['duration_min']}".encode("utf-8")
            ).hexdigest()[:16]
            evt_utc = _ist_str_to_utc_iso(w["start_time_ist"])
            workout_records.append(NormalizedHealthRecord(
                source_system="SAMSUNG_HEALTH_ZIP",
                source_data_type="EXERCISE",
                source_record_id=uid,
                event_time_utc=evt_utc,
                change_time_utc=evt_utc,
                date_ist=w["date_ist"],
                source_device_id="Galaxy-Watch-7",
                payload=w,
            ))

        return {
            "daily_biometrics": daily_biometrics,
            "workouts": workouts,
            "workout_records": workout_records,
            "daily_cardio_stress": daily_cardio_rows,
            "sleep_details_and_naps": sleep_details_rows,
            "user_health_goals": goals,
        }

    def extract_normalized_bundle(
        self, zip_path: Path, user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Validate and parse a Samsung Health ZIP archive for cloud or local persistence."""
        resolved_zip = Path(zip_path)
        uid = user_id or (resolved_zip.stem.split("_")[1] if "_" in resolved_zip.stem else "user_samsung")
        with zipfile.ZipFile(resolved_zip, "r") as z:
            return self._build_normalized_datasets(z, uid)

    def ingest(self):
        print("=" * 80)
        print(" SAMSUNG HEALTH SDK 1.1.0 IST MULTI-TABLE INGESTION ENGINE")
        print("=" * 80)
        zip_path = self.locate_zip()
        print(f"Archive: {zip_path.name} -> {self.db_path}")

        user_id = zip_path.stem.split("_")[1] if "_" in zip_path.stem else "user_samsung"
        bundle = self.extract_normalized_bundle(zip_path, user_id=user_id)

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        self._write_tables(conn, bundle)
        conn.commit()
        conn.close()

        daily = bundle["daily_biometrics"]
        date_span = f"{daily[0]['date']} to {daily[-1]['date']} IST" if daily else "no dates"
        print(f"  * daily_biometrics:       {len(daily)} days ({date_span})")
        print(f"  * workouts:               {len(bundle['workouts'])} sessions")
        print(f"  * daily_cardio_stress:    {len(bundle['daily_cardio_stress'])} days")
        print(f"  * sleep_details_and_naps: {len(bundle['sleep_details_and_naps'])} days")
        print(f"  * user_health_goals:      {len(bundle['user_health_goals'])} goals")
        print("=" * 80)

    def _write_tables(self, conn: sqlite3.Connection, bundle: Dict[str, Any]) -> None:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_context_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, date TEXT,
                event_type TEXT, trigger_reason TEXT, user_response TEXT,
                agent_guidance TEXT, context_summary TEXT
            );
        """)
        for tbl in ("daily_biometrics", "workouts", "daily_cardio_stress", "sleep_details_and_naps", "user_health_goals"):
            cur.execute(f"DROP TABLE IF EXISTS {tbl};")

        cur.execute("""
            CREATE TABLE daily_biometrics (
                date TEXT PRIMARY KEY, user_id TEXT NOT NULL, device_serial TEXT NOT NULL,
                total_sleep_min REAL NOT NULL, deep_sleep_min REAL NOT NULL, rem_sleep_min REAL NOT NULL,
                sleep_score REAL NOT NULL, energy_score REAL NOT NULL,
                hrv_rmssd_ms REAL NOT NULL, resting_hr_bpm REAL NOT NULL, skin_temp_delta_c REAL NOT NULL,
                step_count REAL NOT NULL, active_calories REAL NOT NULL, spo2_avg REAL NOT NULL,
                awake_sleep_min REAL NOT NULL, light_sleep_min REAL NOT NULL, hrv_sdnn_ms REAL NOT NULL,
                hr_day_avg_bpm REAL NOT NULL, spo2_min REAL NOT NULL, respiratory_rate_avg REAL NOT NULL,
                stress_avg REAL NOT NULL, alerted_stress_count INTEGER NOT NULL,
                exercise_calories REAL NOT NULL, workout_count INTEGER NOT NULL, vo2_max REAL NOT NULL
            );
        """)
        cur.execute("""
            CREATE TABLE workouts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, datauuid TEXT, date_ist TEXT NOT NULL,
                start_time_ist TEXT NOT NULL, end_time_ist TEXT, exercise_type_code TEXT,
                exercise_name TEXT NOT NULL, duration_min REAL NOT NULL, calories REAL NOT NULL,
                distance_m REAL NOT NULL, mean_hr REAL, max_hr REAL, min_hr REAL, vo2_max REAL,
                recovery_hr_drop_1min REAL, hr_zone_at INTEGER, hr_zone_ant INTEGER, hr_zone_max INTEGER
            );
        """)
        cur.execute("""
            CREATE TABLE daily_cardio_stress (
                date_ist TEXT PRIMARY KEY, stress_avg REAL, stress_min REAL, stress_max REAL,
                stress_samples INTEGER, alerted_stress_count INTEGER, alerted_stress_times_ist TEXT,
                hr_avg_bpm REAL, hr_min_bpm REAL, hr_max_bpm REAL, hr_samples INTEGER,
                hrv_rmssd_raw_ms REAL, hrv_sdnn_ms REAL, hrv_sessions INTEGER,
                resp_rate_avg REAL, resp_rate_min REAL, resp_rate_max REAL,
                ecg_count INTEGER, ecg_latest_classification TEXT, ecg_latest_hr REAL,
                breathing_cycles INTEGER, mindfulness_min REAL, mood_notes TEXT
            );
        """)
        cur.execute("""
            CREATE TABLE sleep_details_and_naps (
                date_ist TEXT PRIMARY KEY, bedtime_ist TEXT, waketime_ist TEXT,
                session_count INTEGER, total_sleep_min REAL, actual_sleep_min REAL,
                awake_min REAL, light_min REAL, deep_min REAL, rem_min REAL,
                sleep_score REAL, efficiency REAL, sleep_latency_min REAL,
                mental_recovery REAL, physical_recovery REAL, raw_sensor_sessions INTEGER,
                nap_count INTEGER, nap_total_min REAL, nap_energy_delta REAL
            );
        """)
        cur.execute("""
            CREATE TABLE user_health_goals (
                goal_type TEXT PRIMARY KEY, updated_at_ist TEXT,
                target_value TEXT NOT NULL, details_json TEXT NOT NULL
            );
        """)

        bio_cols = (
            "date", "user_id", "device_serial", "total_sleep_min", "deep_sleep_min", "rem_sleep_min",
            "sleep_score", "energy_score", "hrv_rmssd_ms", "resting_hr_bpm", "skin_temp_delta_c",
            "step_count", "active_calories", "spo2_avg", "awake_sleep_min", "light_sleep_min",
            "hrv_sdnn_ms", "hr_day_avg_bpm", "spo2_min", "respiratory_rate_avg", "stress_avg",
            "alerted_stress_count", "exercise_calories", "workout_count", "vo2_max",
        )
        cur.executemany(
            f"INSERT INTO daily_biometrics VALUES ({','.join('?' * 25)});",
            [tuple(row[c] for c in bio_cols) for row in bundle["daily_biometrics"]],
        )

        cur.executemany(
            "INSERT INTO workouts (datauuid, date_ist, start_time_ist, end_time_ist, exercise_type_code, exercise_name, "
            "duration_min, calories, distance_m, mean_hr, max_hr, min_hr, vo2_max, recovery_hr_drop_1min, "
            "hr_zone_at, hr_zone_ant, hr_zone_max) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);",
            [(w["datauuid"], w["date_ist"], w["start_time_ist"], w["end_time_ist"], w["exercise_type_code"],
              w["exercise_name"], w["duration_min"], w["calories"], w["distance_m"], w["mean_hr"], w["max_hr"],
              w["min_hr"], w["vo2_max"], w["recovery_hr_drop_1min"], w["hr_zone_at"], w["hr_zone_ant"], w["hr_zone_max"])
             for w in bundle["workouts"]],
        )

        cs_cols = (
            "date_ist", "stress_avg", "stress_min", "stress_max", "stress_samples",
            "alerted_stress_count", "alerted_stress_times_ist", "hr_avg_bpm", "hr_min_bpm",
            "hr_max_bpm", "hr_samples", "hrv_rmssd_raw_ms", "hrv_sdnn_ms", "hrv_sessions",
            "resp_rate_avg", "resp_rate_min", "resp_rate_max", "ecg_count",
            "ecg_latest_classification", "ecg_latest_hr", "breathing_cycles",
            "mindfulness_min", "mood_notes",
        )
        cur.executemany(
            f"INSERT INTO daily_cardio_stress VALUES ({','.join('?' * 23)});",
            [
                tuple(
                    json.dumps(row[c]) if c in ("alerted_stress_times_ist", "mood_notes") else row[c]
                    for c in cs_cols
                )
                for row in bundle["daily_cardio_stress"]
            ],
        )

        sl_cols = (
            "date_ist", "bedtime_ist", "waketime_ist", "session_count", "total_sleep_min",
            "actual_sleep_min", "awake_min", "light_min", "deep_min", "rem_min",
            "sleep_score", "efficiency", "sleep_latency_min", "mental_recovery",
            "physical_recovery", "raw_sensor_sessions", "nap_count", "nap_total_min",
            "nap_energy_delta",
        )
        cur.executemany(
            f"INSERT INTO sleep_details_and_naps VALUES ({','.join('?' * 19)});",
            [tuple(row[c] for c in sl_cols) for row in bundle["sleep_details_and_naps"]],
        )
        cur.executemany(
            "INSERT INTO user_health_goals VALUES (?,?,?,?);",
            [(g["goal_type"], g["updated_at_ist"], g["target_value"], g["details_json"]) for g in bundle["user_health_goals"]],
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_biometrics_date ON daily_biometrics(date);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_workouts_date ON workouts(date_ist);")


def main():
    parser = argparse.ArgumentParser(description="Ingest Official Samsung Health Telemetry (IST)")
    parser.add_argument("--dir", "-d", type=str, default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument("--db", type=str, default=str(DB_PATH))
    args = parser.parse_args()
    SamsungHealthZipIngester(export_dir=Path(args.dir), db_path=Path(args.db)).ingest()


if __name__ == "__main__":
    main()
