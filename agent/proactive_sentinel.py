"""
agent/proactive_sentinel.py
Proactive Autonomous Sentinel Agent.
Evaluates latest IST biometrics (sleep, HRV, RHR, daytime stress, respiratory rate, Samsung goals),
conducts empathetic check-ins, generates live LLM-grounded relief guidance via OpenRouter/OpenAI + Hybrid RAG,
and persists longitudinal context to user_context_memory in SQLite.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.output_validator import OutputValidator, build_chat_llm
from guardrails.pii_scrubber import PIIScrubber
from mcp_server.server import (
    detect_biometric_anomalies,
    get_granular_sleep_and_goals,
    get_recent_user_context,
    get_stress_and_cardio_trends,
    get_workout_history,
)
from rag.hybrid_retriever import HybridRetriever
from repository import HealthRepository, get_health_repository


class SentinelInterventionResponse(BaseModel):
    guidance: str = Field(
        description="Complete, ready-to-read 3-to-5 bullet physiological coaching message written directly to the user (NOT an instruction). Acknowledge their reply as user-reported, cite real biometrics [Metric: YYYY-MM-DD], and cite retrieved docs [source_file#section]."
    )
    context_summary: str = Field(
        description="Concise 1-sentence summary of user situation and plan for longitudinal SQLite memory"
    )
    citations: List[str] = Field(
        default_factory=list,
        description="List of metric dates and document sources cited",
    )


class ProactiveSentinelAgent:
    def __init__(self, repo: Optional[HealthRepository] = None):
        self.repo = repo or get_health_repository()
        self.retriever = HybridRetriever()
        self.scrubber = PIIScrubber()
        self.validator = OutputValidator()

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        _, rows = self.repo.get_latest_daily_biometrics(limit=1)
        return rows[0] if rows else None

    def evaluate_daily_status(self) -> Dict[str, Any]:
        """Evaluate latest day IST biometrics, stress, and goals for proactive check-in."""
        latest = self.get_latest_telemetry()
        if not latest:
            raise RuntimeError("No rows found in daily_biometrics to evaluate sentinel status.")

        total_sleep_h = round(float(latest.get("total_sleep_min") or 0.0) / 60.0, 2)
        deep_sleep_m = float(latest.get("deep_sleep_min") or 0.0)
        hrv = float(latest.get("hrv_rmssd_ms") or 0.0)
        rhr = float(latest.get("resting_hr_bpm") or 0.0)
        stress_avg = float(latest.get("stress_avg") or 0.0)
        alerted_stress = int(latest.get("alerted_stress_count") or 0)
        resp_rate = float(latest.get("respiratory_rate_avg") or 0.0)
        energy_score = float(latest.get("energy_score") or 0.0)
        date = latest["date"]

        sleep_goals_data = get_granular_sleep_and_goals(days=3)
        goal_map = {g.goal_type: g.target_value for g in sleep_goals_data.user_goals}
        sleep_goal = goal_map.get("sleep_goal", "22:30 - 06:00")

        recent_memories = self.get_memory_history(limit=2)
        memory_context = ""
        if recent_memories:
            memory_context = f" (Following up on your recent note: '{recent_memories[0].get('context_summary', '')}')"

        is_sleep_deprived = total_sleep_h > 0 and total_sleep_h < 6.0
        is_hrv_suppressed = hrv > 0 and hrv < 60.0
        is_rhr_elevated = rhr > 0 and rhr > 65.0
        is_high_stress = stress_avg >= 65.0 or alerted_stress >= 2

        if is_sleep_deprived or is_hrv_suppressed or is_rhr_elevated or is_high_stress:
            drivers = []
            if is_sleep_deprived:
                drivers.append(f"short sleep ({total_sleep_h}h vs goal {sleep_goal})")
            if is_high_stress:
                drivers.append(f"elevated daytime stress ({stress_avg:.1f}/100, {alerted_stress} alerts)")
            if is_hrv_suppressed:
                drivers.append(f"suppressed HRV ({hrv:.1f} ms)")
            if is_rhr_elevated:
                drivers.append(f"elevated resting HR ({rhr:.1f} bpm)")

            trigger_reason = (
                f"Recovery strain detected on {date}: {', '.join(drivers)} "
                f"(deep sleep {deep_sleep_m:.1f}m, RHR {rhr:.1f} bpm, RMSSD {hrv:.1f} ms, Resp {resp_rate:.1f} br/min)."
            )
            proactive_message = (
                f"Samsung Health AI+ Check-in for {date}{memory_context}\n\n"
                f"Your watch logged {', '.join(drivers)} — with {total_sleep_h}h total sleep "
                f"({deep_sleep_m:.1f}m deep), {hrv:.1f} ms HRV, {rhr:.1f} bpm resting HR, and "
                f"Energy Score {energy_score:.0f}/100.\n\n"
                f"How are you feeling right now, and what contributed most to today's load or sleep timing?"
            )
            return {
                "triggered": True,
                "status": "stress_fatigue_alert",
                "date": date,
                "trigger_reason": trigger_reason,
                "proactive_message": proactive_message,
                "prompt_question": "What is the primary driver of your stress or recovery load today?",
            }

        return {
            "triggered": True,
            "status": "optimal_recovery",
            "date": date,
            "trigger_reason": f"Balanced recovery on {date} ({total_sleep_h}h sleep, {hrv:.1f} ms HRV, {rhr:.1f} bpm RHR).",
            "proactive_message": (
                f"Samsung Health AI+ Check-in for {date}{memory_context}\n\n"
                f"Your metrics look solid: {total_sleep_h}h sleep ({deep_sleep_m:.1f}m deep), "
                f"{hrv:.1f} ms HRV, {rhr:.1f} bpm resting HR, stress {stress_avg:.1f}/100, and "
                f"Energy Score {energy_score:.0f}/100 (target window {sleep_goal}).\n\n"
                f"What workout or focus goal are you prioritizing today?"
            ),
            "prompt_question": "How are you feeling and what is your main goal today?",
        }

    def process_user_response(self, user_reply: str, trigger_reason: str, date: str) -> Dict[str, Any]:
        """Evaluate user reply with live FAST_MODEL + MCP telemetry + Hybrid RAG and store to SQLite."""
        t0 = time.perf_counter()
        scrubbed_reply, _ = self.scrubber.scrub(user_reply)

        if self.validator.check_clinical_diagnosis_intent(scrubbed_reply):
            return {
                "status": "clinical_refusal",
                "memory_id": None,
                "guidance": OutputValidator.STANDARD_REFUSAL_MESSAGE,
                "context_summary": "Clinical diagnosis request safely declined.",
                "citations": ["[Safety: Clinical Refusal Policy]"],
                "date": date,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        anomalies = detect_biometric_anomalies(z_threshold=1.5, lookback_days=14)
        stress_cardio = get_stress_and_cardio_trends(days=5)
        sleep_goals = get_granular_sleep_and_goals(days=3)
        workouts = get_workout_history(days=7)

        telemetry_payload = {
            "date": date,
            "trigger_reason": trigger_reason,
            "latest_stress_cardio": [r.model_dump() for r in stress_cardio.records[-2:]],
            "latest_sleep": [r.model_dump() for r in sleep_goals.sleep_records[-2:]],
            "user_goals": [g.model_dump() for g in sleep_goals.user_goals],
            "recent_workouts": [w.model_dump() for w in workouts.sessions[:4]],
            "recent_anomalies": [a.model_dump() for a in anomalies.anomalies[-5:]],
        }
        telemetry_json = json.dumps(telemetry_payload, indent=2)

        rag_query = f"autonomic recovery stress breathwork caffeine sleep workout adjustment for {scrubbed_reply}"
        rag_chunks = self.retriever.retrieve(rag_query, top_k=3)
        rag_block = "\n\n".join(f"[{c.source_file}#{c.section_header}]\n{c.text}" for c in rag_chunks)
        retrieved_refs = [f"{c.source_file}#{c.section_header}" for c in rag_chunks]

        structured_llm, model_name = build_chat_llm(
            tier="fast", temperature=0.2, structured_schema=SentinelInterventionResponse
        )
        system_prompt = (
            "You are the Samsung Health AI+ Wellness Sentinel. Respond empathetically and practically to the user's "
            "check-in reply. Tailor every recommendation specifically to what the user reported, their real IST telemetry, "
            "and retrieved evidence. Cite dates inline as [Metric: YYYY-MM-DD] and sources as [source_file#section]. "
            "Never use generic boilerplate or medical diagnoses."
        )
        human_prompt = (
            f"User Check-in Reply: {scrubbed_reply}\n\n"
            f"Telemetry Context:\n{telemetry_json}\n\n"
            f"Retrieved Evidence:\n{rag_block}"
        )
        res = structured_llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
        parsed: SentinelInterventionResponse = res["parsed"]
        raw_msg = res["raw"]
        usage = getattr(raw_msg, "usage_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))

        grounding, g_in, g_out = self.validator.audit_grounding(
            parsed.guidance, telemetry_json, retrieved_refs, user_input=scrubbed_reply
        )
        in_tok += g_in
        out_tok += g_out

        latest_stress = stress_cardio.records[-1].stress_avg if stress_cardio.records else None
        disclaimer = self.validator.build_contextual_disclaimer(stress_avg=latest_stress)
        full_guidance = f"{parsed.guidance.strip()}\n\n*{disclaimer}*"

        memory_id = self.repo.save_user_context_memory(
            date=date,
            event_type="proactive_checkin_intervention",
            trigger_reason=trigger_reason,
            user_response=scrubbed_reply,
            agent_guidance=full_guidance,
            context_summary=parsed.context_summary,
        )

        return {
            "status": "intervention_completed",
            "memory_id": memory_id,
            "guidance": full_guidance,
            "context_summary": parsed.context_summary,
            "citations": parsed.citations or [f"[{c.source_file}#{c.section_header}]" for c in rag_chunks],
            "grounding": grounding.model_dump(),
            "model_name": model_name,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "date": date,
        }

    def get_memory_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve past stored context memories via read-only MCP tool (fails loudly on DB errors)."""
        resp = get_recent_user_context(limit=limit)
        return [e.model_dump() for e in resp.entries]
