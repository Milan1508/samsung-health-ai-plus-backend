"""
agent/specialists.py
Specialist Agent Engines for the Multi-Agent Clinical & Lifestyle Decision-Support Coach.

Specialists:
1. TelemetrySpecialist: Interfaces with FastMCP tools (sleep, HRV, resting HR, anomalies).
2. ReadinessEngine: Computes composite 0-100 Readiness Score and Energy Budget.
3. ClinicalEvidenceSpecialist: Retrieves Hybrid RAG evidence and enforces FDA SaMD boundaries.
"""

import sys
from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.state import UserGoals, ReadinessAssessment
from mcp_server.server import get_sleep_summary, get_hrv_trend, detect_biometric_anomalies
from rag.hybrid_retriever import HybridRetriever


class TelemetrySpecialist:
    """
    Agent 1: Biometric Telemetry Specialist.
    Retrieves and formats real longitudinal telemetry from the FastMCP server.
    """
    def __init__(self):
        pass

    def run(self) -> Dict[str, Any]:
        sleep_summary = get_sleep_summary(days=7)
        hrv_trend = get_hrv_trend(days=14)
        anomalies = detect_biometric_anomalies(z_threshold=1.5)

        recent_sleep = sleep_summary.records[-1] if sleep_summary.records else None
        recent_hrv = hrv_trend.records[-1] if hrv_trend.records else None

        tool_logs = [
            f"get_sleep_summary(days=7) -> {sleep_summary.days_analyzed} records",
            f"get_hrv_trend(days=14) -> baseline HRV {hrv_trend.baseline_hrv_rmssd}ms, RHR {hrv_trend.baseline_resting_hr}bpm",
            f"detect_biometric_anomalies(z_threshold=1.5) -> {anomalies.total_anomalies} flagged events"
        ]

        return {
            "sleep_summary": sleep_summary.model_dump(),
            "hrv_trend": hrv_trend.model_dump(),
            "anomalies": anomalies.model_dump(),
            "recent_sleep": recent_sleep.model_dump() if recent_sleep else None,
            "recent_hrv": recent_hrv.model_dump() if recent_hrv else None,
            "tool_logs": tool_logs
        }


class ReadinessEngine:
    """
    Agent 2: Physiological Readiness & Energy Management Specialist.
    Synthesizes autonomic reserve (HRV RMSSD), Slow-Wave N3 deep sleep restoration,
    and nocturnal resting heart rate into a 0-100 Readiness Score and Energy Budget.
    """
    def compute_readiness(self, telemetry: Dict[str, Any], user_goals: UserGoals) -> ReadinessAssessment:
        recent_sleep = telemetry.get("recent_sleep") or {}
        recent_hrv = telemetry.get("recent_hrv") or {}
        hrv_meta = telemetry.get("hrv_trend") or {}
        sleep_meta = telemetry.get("sleep_summary") or {}

        # 1. Total sleep ratio (relative to 8.0 hours target)
        total_hours = recent_sleep.get("total_sleep_hours", 7.0)
        sleep_ratio = min(1.0, total_hours / 8.0)
        sleep_score_pts = sleep_ratio * 35.0  # Max 35 pts

        # 2. Deep sleep ratio (N3 Slow-Wave restoration)
        deep_min = recent_sleep.get("deep_sleep_min", 60.0)
        deep_target = 75.0  # healthy adult target ~75 mins
        deep_ratio = min(1.2, deep_min / deep_target)
        deep_score_pts = min(25.0, deep_ratio * 25.0)  # Max 25 pts

        # 3. Autonomic HRV RMSSD component
        observed_hrv = recent_hrv.get("hrv_rmssd_ms", 60.0)
        baseline_hrv = hrv_meta.get("baseline_hrv_rmssd", 60.0) or 60.0
        hrv_delta_pct = (observed_hrv - baseline_hrv) / baseline_hrv
        if hrv_delta_pct >= 0.10:
            hrv_score_pts = 25.0
            ans_balance = "Parasympathetic Dominance (High Recovery)"
        elif hrv_delta_pct >= -0.10:
            hrv_score_pts = 20.0
            ans_balance = "Autonomously Balanced"
        else:
            hrv_score_pts = 10.0
            ans_balance = "Sympathetic Strain / Fatigue"

        # 4. Nocturnal Resting Heart Rate Dip
        observed_rhr = recent_hrv.get("resting_hr_bpm", 60.0)
        baseline_rhr = hrv_meta.get("baseline_resting_hr", 60.0) or 60.0
        rhr_delta = observed_rhr - baseline_rhr
        if rhr_delta <= -2.0:
            rhr_pts = 15.0  # healthy cardiovascular dip
        elif rhr_delta <= +2.0:
            rhr_pts = 12.0
        else:
            rhr_pts = 5.0   # elevated nocturnal cardiac workload

        raw_score = int(round(sleep_score_pts + deep_score_pts + hrv_score_pts + rhr_pts))
        final_score = max(15, min(99, raw_score))

        # Classify recovery tier and budget
        if final_score >= 82:
            tier = "Optimal Strain (High Recovery Capacity)"
            budget_kcal = 750
        elif final_score >= 65:
            tier = "Moderate Strain (Sustainable Capacity)"
            budget_kcal = 550
        else:
            tier = "Active Recovery (Autonomic Deload Required)"
            budget_kcal = 350

        return ReadinessAssessment(
            readiness_score=final_score,
            recovery_tier=tier,
            energy_budget_kcal=budget_kcal,
            ans_balance=ans_balance,
            deep_sleep_ratio=round((deep_min / (total_hours * 60)) * 100, 1) if total_hours > 0 else 0.0,
            rhr_delta_bpm=round(rhr_delta, 1),
            hrv_rmssd_z=round(hrv_delta_pct * 2.0, 2)
        )


class ClinicalEvidenceSpecialist:
    """
    Agent 4: Clinical Safety & Evidence Specialist.
    Retrieves peer-reviewed mechanisms via Hybrid RAG (FAISS + BM25 with RRF)
    and enforces FDA SaMD regulatory boundaries.
    """
    def __init__(self):
        self.retriever = HybridRetriever()

    def run(self, query: str) -> Dict[str, Any]:
        results = self.retriever.retrieve(query, top_k=3)
        disclaimer = (
            "Regulatory Notice: This multi-agent decision-support briefing provides evidence-based physiological "
            "and lifestyle performance insights. It does not provide medical diagnoses, treatment prescriptions, "
            "or clinical disease management. Consult a licensed physician for clinical concerns."
        )
        return {
            "rag_results": results,
            "disclaimer": disclaimer
        }
