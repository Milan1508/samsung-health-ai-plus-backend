"""
agent/multi_agent_graph.py
Multi-Agent Orchestrator for the Clinical & Lifestyle Decision-Support Coach.
Keeps biometric calculations deterministic in Python (ReadinessEngine) and delegates
next-day chronobiological schedule synthesis + grounding verification to live OpenRouter/OpenAI LLMs.
"""

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.specialists import ClinicalEvidenceSpecialist, ReadinessEngine, TelemetrySpecialist
from agent.state import MultiAgentCoachState, ReadinessAssessment, ScheduleItem, UserGoals
from guardrails.output_validator import OutputValidator, build_chat_llm
from guardrails.pii_scrubber import PIIScrubber
from mcp_server.server import (
    get_daily_readiness_snapshot,
    get_granular_sleep_and_goals,
    get_recent_user_context,
    get_stress_and_cardio_trends,
    get_workout_history,
)

IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")


class DailyScheduleResponse(BaseModel):
    recovery_analysis: str = Field(
        description="Concise physiological analysis of sleep stages, HRV, resting HR, stress, and workouts citing [Metric: YYYY-MM-DD]"
    )
    training_guidance: str = Field(
        description="Specific next-day training zone & calorie prescription grounded in Readiness Score and [source_file#section]"
    )
    schedule: List[ScheduleItem] = Field(
        description="5 to 7 chronological IST daily itinerary touchpoints tailored to user goals and telemetry"
    )
    citations: List[str] = Field(
        default_factory=list,
        description="List of inline sources and metric dates cited",
    )


class MultiAgentHealthCoach:
    def __init__(self):
        self.scrubber = PIIScrubber()
        self.telemetry_specialist = TelemetrySpecialist()
        self.readiness_engine = ReadinessEngine()
        self.evidence_specialist = ClinicalEvidenceSpecialist()
        self.validator = OutputValidator()

    def scrub_pii_node(self, state: MultiAgentCoachState) -> MultiAgentCoachState:
        t0 = time.perf_counter()
        scrubbed, redactions = self.scrubber.scrub(state["original_prompt"])
        state["scrubbed_prompt"] = scrubbed
        state["pii_redactions"] = redactions
        state["execution_trace"].append({
            "agent": "PIIScrubber",
            "action": "redact_pii_phi",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "redactions": redactions,
        })
        return state

    def telemetry_agent_node(self, state: MultiAgentCoachState) -> MultiAgentCoachState:
        """Pull comprehensive IST telemetry across all 8 read-only MCP tools."""
        t0 = time.perf_counter()
        base = self.telemetry_specialist.run()
        readiness_snap = get_daily_readiness_snapshot(days=7)
        workouts = get_workout_history(days=7)
        stress_cardio = get_stress_and_cardio_trends(days=7)
        sleep_goals = get_granular_sleep_and_goals(days=3)
        user_ctx = get_recent_user_context(limit=3)

        # Align bedtime/wake defaults to Samsung sleep_goal when present
        for g in sleep_goals.user_goals:
            if g.goal_type == "sleep_goal" and " - " in g.target_value and not state["user_goals"].get("_explicit_sleep_goal"):
                bed, wake = g.target_value.split(" - ", 1)
                state["user_goals"]["bedtime_target"] = bed.strip()
                state["user_goals"]["wake_target"] = wake.strip()

        base["readiness_snapshot"] = readiness_snap.model_dump()
        base["workouts"] = workouts.model_dump()
        base["stress_cardio"] = stress_cardio.model_dump()
        base["granular_sleep_goals"] = sleep_goals.model_dump()
        base["recent_user_context"] = user_ctx.model_dump()
        base["tool_logs"].extend([
            f"get_daily_readiness_snapshot(days=7) -> avg_energy {readiness_snap.avg_energy_score}",
            f"get_workout_history(days=7) -> {workouts.total_workouts} workouts, VO2={workouts.latest_vo2_max}",
            f"get_stress_and_cardio_trends(days=7) -> avg_stress {stress_cardio.avg_stress}",
            f"get_granular_sleep_and_goals(days=3) -> {len(sleep_goals.user_goals)} goals",
            f"get_recent_user_context(limit=3) -> {user_ctx.entries_returned} memories",
        ])
        state["telemetry_summary"] = base
        state["mcp_tool_logs"] = base["tool_logs"]
        state["execution_trace"].append({
            "agent": "TelemetrySpecialist (FastMCP)",
            "action": "query_all_ist_biometric_tools",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "tool_calls": base["tool_logs"],
        })
        return state

    def readiness_agent_node(self, state: MultiAgentCoachState) -> MultiAgentCoachState:
        """Deterministic Python physiological readiness & active calorie budget."""
        t0 = time.perf_counter()
        goals = UserGoals(**{k: v for k, v in state["user_goals"].items() if k in UserGoals.model_fields})
        assessment: ReadinessAssessment = self.readiness_engine.compute_readiness(
            telemetry=state["telemetry_summary"],
            user_goals=goals,
        )
        state["readiness"] = assessment.model_dump()
        state["execution_trace"].append({
            "agent": "ReadinessEngine (Deterministic)",
            "action": "compute_readiness_and_energy_budget",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "readiness_score": assessment.readiness_score,
            "energy_budget_kcal": assessment.energy_budget_kcal,
        })
        return state

    def clinical_evidence_node(self, state: MultiAgentCoachState) -> MultiAgentCoachState:
        """Retrieve top-3 Cross-Encoder re-ranked Hybrid RAG evidence chunks."""
        t0 = time.perf_counter()
        r = state["readiness"]
        rag_query = (
            f"sleep architecture circadian timing caffeine cutoff hydration and training load for "
            f"{r['recovery_tier']} {r['ans_balance']} {state['scrubbed_prompt']}"
        )
        evidence = self.evidence_specialist.run(rag_query)
        serialized = [
            chunk.model_dump() if hasattr(chunk, "model_dump") else dict(chunk)
            for chunk in evidence["rag_results"]
        ]
        state["rag_citations"] = serialized
        state["clinical_disclaimer"] = evidence["disclaimer"]
        state["execution_trace"].append({
            "agent": "ClinicalEvidenceSpecialist (Hybrid RAG)",
            "action": "faiss_bm25_rrf_cross_encoder",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "citations_retrieved": len(serialized),
        })
        return state

    def lead_orchestrator_node(self, state: MultiAgentCoachState) -> MultiAgentCoachState:
        """Synthesize dynamic next-day IST schedule via REASONING_MODEL and audit grounding."""
        t0 = time.perf_counter()
        now_ist = datetime.now(IST_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
        telemetry = state["telemetry_summary"]
        r = state["readiness"]
        goals = state["user_goals"]
        anomalies = telemetry.get("anomalies", {}).get("anomalies", [])[-6:]
        stress_rec = telemetry.get("stress_cardio", {}).get("records", [])[-3:]
        sleep_rec = telemetry.get("granular_sleep_goals", {}).get("sleep_records", [])[-2:]
        workouts = telemetry.get("workouts", {}).get("sessions", [])[:5]
        memories = telemetry.get("recent_user_context", {}).get("entries", [])

        context_payload = {
            "current_time_ist": now_ist,
            "deterministic_readiness": r,
            "user_goals": goals,
            "recent_sleep_details": sleep_rec,
            "recent_stress_cardio": stress_rec,
            "recent_workouts": workouts,
            "recent_anomalies": anomalies,
            "user_context_memory": memories,
        }
        telemetry_json = json.dumps(context_payload, indent=2)
        rag_block = "\n\n".join(
            f"[{c['source_file']}#{c['section_header']}]\n{c['text']}"
            for c in state["rag_citations"]
        )
        retrieved_refs = [f"[{c['source_file']}#{c['section_header']}]\n{c['text']}" for c in state["rag_citations"]]

        planner, model_name = build_chat_llm(
            tier="reasoning", temperature=0.2, structured_schema=DailyScheduleResponse
        )
        system_prompt = (
            "You are the Lead Health Orchestrator generating a personalized, time-blocked next-day chronobiological plan in IST. "
            "Use ONLY exact numbers from the deterministic readiness and MCP telemetry payload; never invent biometrics or "
            "arbitrary per-session kcal sub-splits out of energy_budget_kcal. "
            "Anchor morning light, caffeine cutoff, workout intensity/window, dinner fasting cutoff, and wind-down strictly to "
            "the user's goals, recent workouts/stress/sleep stages, and retrieved evidence. "
            "Cite biometrics inline as [Metric: YYYY-MM-DD] and literature as [source_file#section]."
        )
        human_prompt = (
            f"User Request: {state['scrubbed_prompt']}\n\n"
            f"Deterministic Telemetry & Goals:\n{telemetry_json}\n\n"
            f"Retrieved Clinical/Lifestyle Evidence:\n{rag_block}"
        )
        res = planner.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
        parsed: DailyScheduleResponse = res["parsed"]
        raw_msg = res["raw"]
        usage = getattr(raw_msg, "usage_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))

        state["chrono_schedule"] = [item.model_dump() for item in parsed.schedule]
        combined_text = f"{parsed.recovery_analysis}\n\n{parsed.training_guidance}"
        grounding, g_in, g_out = self.validator.audit_grounding(
            combined_text, telemetry_json, retrieved_refs, user_input=state["scrubbed_prompt"]
        )
        in_tok += g_in
        out_tok += g_out

        snap_recs = telemetry.get("readiness_snapshot", {}).get("records", [])
        latest_spo2 = snap_recs[-1]["spo2_avg"] if snap_recs else None
        latest_stress = stress_rec[-1]["stress_avg"] if stress_rec else None
        disclaimer = self.validator.build_contextual_disclaimer(
            spo2_avg=latest_spo2,
            rhr_z=None,
            stress_avg=latest_stress,
        )
        state["clinical_disclaimer"] = disclaimer

        rows = [
            f"| **{s['time_window']}** | **{s['activity_title']}** | {s['physiological_purpose']} |"
            for s in state["chrono_schedule"]
        ]
        table = "| Time Window (IST) | Chrono-Action | Physiological Rationale |\n| :--- | :--- | :--- |\n" + "\n".join(rows)
        latest_date = (sleep_rec[-1]["date_ist"] if sleep_rec else "Latest")

        briefing = (
            f"### Daily Physiological Recovery & Next-Day Plan ({latest_date})\n\n"
            f"#### 1. Overnight & Autonomic Analysis\n{parsed.recovery_analysis}\n\n"
            f"#### 2. Readiness ({r['readiness_score']}/100) & Training Guidance (~{r['energy_budget_kcal']} kcal)\n{parsed.training_guidance}\n\n"
            f"#### 3. Personalized Chronobiological Schedule (Sleep Goal: {goals.get('bedtime_target')} – {goals.get('wake_target')} IST)\n"
            f"{table}\n\n---\n*{disclaimer}*"
        )
        state["synthesized_briefing"] = briefing
        state["structured_prescription"] = {
            "date": latest_date,
            "readiness_score": r["readiness_score"],
            "recovery_tier": r["recovery_tier"],
            "energy_budget_kcal": r["energy_budget_kcal"],
            "ans_balance": r["ans_balance"],
            "schedule": state["chrono_schedule"],
            "citations": parsed.citations,
            "grounding": grounding.model_dump(),
            "model_name": model_name,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }
        state["execution_trace"].append({
            "agent": f"LeadHealthOrchestrator ({model_name})",
            "action": "synthesize_and_audit_next_day_plan",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "grounding_passed": grounding.is_grounded,
        })
        return state

    def run(self, prompt: str = "Daily morning briefing", user_goals: Optional[Dict[str, Any]] = None) -> MultiAgentCoachState:
        t0 = time.perf_counter()
        default_goals: Dict[str, Any] = {
            "bedtime_target": "22:30",
            "wake_target": "06:00",
            "workout_preference": "Strength & Conditioning",
            "caffeine_habit": True,
            "meal_fasting_hours": 3.0,
        }
        if user_goals:
            default_goals.update(user_goals)
            if "bedtime_target" in user_goals or "wake_target" in user_goals:
                default_goals["_explicit_sleep_goal"] = True

        initial_state: MultiAgentCoachState = {
            "original_prompt": prompt,
            "scrubbed_prompt": "",
            "pii_redactions": {},
            "user_goals": default_goals,
            "telemetry_summary": {},
            "anomalies_detected": [],
            "mcp_tool_logs": [],
            "readiness": None,
            "chrono_schedule": [],
            "rag_citations": [],
            "clinical_disclaimer": "",
            "synthesized_briefing": "",
            "structured_prescription": None,
            "execution_trace": [],
            "total_latency_ms": 0.0,
        }

        state = self.scrub_pii_node(initial_state)
        if self.validator.check_clinical_diagnosis_intent(prompt):
            state["synthesized_briefing"] = OutputValidator.STANDARD_REFUSAL_MESSAGE
            state["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return state

        state = self.telemetry_agent_node(state)
        state = self.readiness_agent_node(state)
        state = self.clinical_evidence_node(state)
        state = self.lead_orchestrator_node(state)
        state["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return state


def run_phase3_verification():
    print("=" * 80)
    print(" PHASE 3 LIVE VERIFICATION: MULTI-AGENT COACH + SENTINEL + GROUNDING CRITIC")
    print("=" * 80)
    coach = MultiAgentHealthCoach()
    res = coach.run("Build my next-day recovery and training schedule considering my stress and sleep goal.")
    for step in res["execution_trace"]:
        print(f"  * [{step['agent']}] -> {step['action']} ({step['duration_ms']} ms)")
    p = res["structured_prescription"]
    print(f"\nModel: {p['model_name']} | Tokens: in={p['input_tokens']}, out={p['output_tokens']} | Latency: {res['total_latency_ms']} ms")
    print(f"Grounding Verdict: {p['grounding']}")
    print(f"Schedule Items ({len(res['chrono_schedule'])}):")
    for item in res["chrono_schedule"]:
        print(f"  - [{item['time_window']}] {item['activity_title']}")


if __name__ == "__main__":
    run_phase3_verification()
