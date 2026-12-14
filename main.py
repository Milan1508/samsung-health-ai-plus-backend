"""
main.py
Interactive CLI runner and FastAPI server for Samsung-Health-AI-Plus.
Provides:
  1. Web UI Dashboard: http://127.0.0.1:8000 (Samsung Health AI+ Aesthetic)
  2. Multi-Agent Coach CLI: python main.py --coach [--bedtime 22:00] [--waketime 06:00]
  3. Proactive Autonomous Sentinel CLI: python main.py --checkin
  4. On-Demand Query CLI: python main.py --query "What was my sleep summary for the past 7 days?"
  5. Interactive Chat Shell: python main.py --interactive
  6. Production FastAPI Server: python main.py --serve (or uvicorn main:app)
"""

import os
import sys
import json
import uuid
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, List

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.graph import BiometricAgentGraph
from agent.multi_agent_graph import MultiAgentHealthCoach
from agent.proactive_sentinel import ProactiveSentinelAgent
from cloud.auth import require_authenticated_user
from cloud.zip_import_handler import create_presigned_zip_upload
from mcp_server.server import (
    detect_biometric_anomalies,
    get_granular_sleep_and_goals,
    get_stress_and_cardio_trends,
    get_workout_history,
)
from repository import DynamoDBHealthRepository, get_health_repository

# Optional FastAPI integration
try:
    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    app = FastAPI(
        title="Samsung-Health-AI-Plus API",
        description="Agentic Multi-Agent Biometric Decision-Support Engine for Galaxy Watch 7 Telemetry",
        version="2.2.0"
    )

    cors_origins = [
        origin.strip()
        for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class CoachRequest(BaseModel):
        prompt: str = Field(default="Daily morning recovery and lifestyle briefing")
        bedtime_target: str = Field(default="22:30")
        wake_target: str = Field(default="06:00")
        workout_preference: str = Field(default="Strength & Resistance Training")
        caffeine_habit: bool = Field(default=True)
        meal_fasting_hours: float = Field(default=3.0)

    class SentinelReplyRequest(BaseModel):
        user_reply: str
        trigger_reason: str = Field(default="Recovery strain check-in")
        date: Optional[str] = None

    class ImportUploadRequest(BaseModel):
        filename: str = Field(default="samsung_health_export.zip")

    agent = BiometricAgentGraph()
    coach = MultiAgentHealthCoach()
    sentinel = ProactiveSentinelAgent()

    # In-memory multi-turn chat sliding window (last 6 turns per session_id)
    CHAT_SESSIONS: Dict[str, List[Dict[str, str]]] = {}
    DASHBOARD_COACH_CACHE: Dict[str, Dict[str, Any]] = {}

    # Serve the Samsung Health AI+ Dashboard Web UI
    @app.get("/", response_class=HTMLResponse)
    def render_dashboard_ui():
        template_path = PROJECT_ROOT / "templates" / "index.html"
        if not template_path.exists():
            raise HTTPException(status_code=404, detail="templates/index.html not found")
        return HTMLResponse(content=template_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/api/v1/dashboard")
    def get_dashboard_summary(
        refresh: bool = False,
        user_id: str = Depends(require_authenticated_user),
    ):
        """Returns real IST biometrics, Samsung Health goals, workouts, stress, and AI coach plan."""
        total_days, rows = get_health_repository(user_id=user_id).get_latest_daily_biometrics(limit=2)

        if not rows:
            raise HTTPException(status_code=404, detail="No biometric telemetry found in data/telemetry.db")

        latest = rows[0]
        prev = rows[1] if len(rows) > 1 else latest
        latest_date = latest["date"]

        if refresh or latest_date not in DASHBOARD_COACH_CACHE:
            DASHBOARD_COACH_CACHE[latest_date] = coach.run(
                prompt="Generate my personalized daily recovery insight and IST schedule."
            )
        coach_res = DASHBOARD_COACH_CACHE[latest_date]

        workouts_res = get_workout_history(days=14)
        stress_res = get_stress_and_cardio_trends(days=7)
        sleep_goals_res = get_granular_sleep_and_goals(days=7)

        latest_sleep = sleep_goals_res.sleep_records[-1].model_dump() if sleep_goals_res.sleep_records else {}
        latest_stress = stress_res.records[-1].model_dump() if stress_res.records else {}
        goals_map = {g.goal_type: g.target_value for g in sleep_goals_res.user_goals}

        sleep_hours = round(float(latest["total_sleep_min"]) / 60.0, 2)
        actual_sleep_hours = round(float(latest_sleep.get("actual_sleep_min", latest["total_sleep_min"])) / 60.0, 2)
        deep_min = round(float(latest["deep_sleep_min"]), 1)
        rem_min = round(float(latest["rem_sleep_min"]), 1)
        light_min = round(float(latest.get("light_sleep_min", 0.0)), 1)
        awake_min = round(float(latest.get("awake_sleep_min", 0.0)), 1)
        sleep_score = int(round(float(latest["sleep_score"])))
        energy_score = int(round(float(latest["energy_score"])))
        resting_hr = round(float(latest["resting_hr_bpm"]), 1)
        hrv_ms = round(float(latest["hrv_rmssd_ms"]), 1)
        skin_temp = round(float(latest["skin_temp_delta_c"]), 2)
        spo2 = round(float(latest["spo2_avg"]), 1)
        step_count = int(round(float(latest["step_count"])))
        active_calories = round(float(latest["active_calories"]), 1)
        prev_step_count = int(round(float(prev["step_count"])))
        prev_active_calories = round(float(prev["active_calories"]), 1)

        prescription = coach_res.get("structured_prescription") or {}

        return {
            "user_id": latest.get("user_id", "milansood15"),
            "device": latest.get("device_serial", "Galaxy Watch 7"),
            "date": latest_date,
            "total_days": total_days,
            "official_samsung": {
                "energy_score": energy_score,
                "sleep_score": sleep_score,
                "sleeping_resting_hr": resting_hr,
                "sleeping_hrv": hrv_ms,
                "sleep_hours": sleep_hours,
                "actual_sleep_hours": actual_sleep_hours,
                "deep_sleep_min": deep_min,
                "rem_sleep_min": rem_min,
                "light_sleep_min": light_min,
                "awake_sleep_min": awake_min,
                "step_count": step_count,
                "active_calories": active_calories,
                "prev_day_steps": prev_step_count,
                "prev_day_active_calories": prev_active_calories,
                "skin_temp_delta_c": skin_temp,
                "spo2_avg": spo2,
            },
            "sleep": {
                "total_sleep_hours": sleep_hours,
                "actual_sleep_hours": actual_sleep_hours,
                "deep_sleep_min": deep_min,
                "rem_sleep_min": rem_min,
                "light_sleep_min": light_min,
                "awake_sleep_min": awake_min,
                "sleep_score": sleep_score,
                "bedtime_ist": latest_sleep.get("bedtime_ist", ""),
                "waketime_ist": latest_sleep.get("waketime_ist", ""),
                "efficiency": latest_sleep.get("efficiency", 0.0),
                "sleep_latency_min": latest_sleep.get("sleep_latency_min", 0.0),
                "physical_recovery": latest_sleep.get("physical_recovery", 0.0),
                "mental_recovery": latest_sleep.get("mental_recovery", 0.0),
            },
            "hrv": {
                "hrv_rmssd_ms": hrv_ms,
                "resting_hr_bpm": resting_hr,
                "hrv_sdnn_ms": round(float(latest.get("hrv_sdnn_ms", 0.0)), 1),
            },
            "stress_cardio": {
                "stress_avg": round(float(latest_stress.get("stress_avg", latest.get("stress_avg", 0.0))), 1),
                "stress_max": round(float(latest_stress.get("stress_max", 0.0)), 1),
                "alerted_stress_count": int(latest_stress.get("alerted_stress_count", 0)),
                "resp_rate_avg": round(float(latest_stress.get("resp_rate_avg", latest.get("respiratory_rate_avg", 0.0))), 1),
                "hr_avg_bpm": round(float(latest_stress.get("hr_avg_bpm", latest.get("hr_day_avg_bpm", 0.0))), 1),
                "period_avg_stress": stress_res.avg_stress,
                "period_alerted_stress": stress_res.total_alerted_stress,
            },
            "workouts": {
                "total_workouts_14d": workouts_res.total_workouts,
                "total_minutes_14d": workouts_res.total_workout_min,
                "total_calories_14d": workouts_res.total_workout_kcal,
                "latest_vo2_max": workouts_res.latest_vo2_max,
                "recent_sessions": [s.model_dump() for s in workouts_res.sessions[:5]],
            },
            "user_goals": goals_map,
            "readiness": coach_res.get("readiness"),
            "ai_insight": {
                "briefing": coach_res.get("synthesized_briefing", ""),
                "model_name": prescription.get("model_name"),
                "latency_ms": coach_res.get("total_latency_ms"),
                "grounding": prescription.get("grounding"),
            },
            "schedule": coach_res.get("chrono_schedule") or [],
        }

    @app.get("/api/v1/history")
    def get_history_trends(
        days: int = 14,
        user_id: str = Depends(require_authenticated_user),
    ):
        """Returns chronological daily history for charting (HRV, RHR, Sleep, Stress, Energy)."""
        return get_health_repository(user_id=user_id).get_history_series(days=days)

    @app.get("/api/v1/sentinel/checkin")
    def get_proactive_checkin(user_id: str = Depends(require_authenticated_user)):
        """Evaluates current day recovery and initiates proactive check-in if strain detected."""
        return sentinel.evaluate_daily_status()

    @app.post("/api/v1/sentinel/reply")
    def reply_to_sentinel(
        req: SentinelReplyRequest,
        user_id: str = Depends(require_authenticated_user),
    ):
        """Processes user response to check-in, retrieves relief plan via RAG, and saves to memory."""
        if not req.user_reply.strip():
            raise HTTPException(status_code=400, detail="User reply cannot be empty")
        target_date = req.date
        if not target_date:
            latest = sentinel.get_latest_telemetry()
            if not latest:
                raise HTTPException(status_code=404, detail="No telemetry date available for check-in.")
            target_date = latest["date"]
        return sentinel.process_user_response(
            user_reply=req.user_reply,
            trigger_reason=req.trigger_reason,
            date=target_date,
        )

    @app.get("/api/v1/sentinel/memory")
    def get_memory_history(user_id: str = Depends(require_authenticated_user)):
        """Returns stored longitudinal context memories."""
        return sentinel.get_memory_history(limit=10)

    @app.post("/api/v1/query")
    def process_query(
        req: QueryRequest,
        user_id: str = Depends(require_authenticated_user),
    ):
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        session_id = (req.session_id or "").strip() or str(uuid.uuid4())
        history = CHAT_SESSIONS.get(session_id, [])

        if history:
            recent_turns = "\n".join(
                f"{t['role'].capitalize()}: {t['content']}" for t in history[-12:]
            )
            prompt_with_history = (
                f"Recent conversation context:\n{recent_turns}\n\n"
                f"Current user question:\n{req.query}"
            )
        else:
            prompt_with_history = req.query

        try:
            result = agent.run(prompt_with_history)
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RateLimitError" in type(exc).__name__:
                raise HTTPException(
                    status_code=429,
                    detail="Free AI provider is temporarily busy (rate limit 429). Please retry in a few seconds."
                ) from exc
            raise HTTPException(status_code=500, detail=f"AI Coach error: {msg[:240]}") from exc
        final_resp = result.get("final_response") or {}
        answer_text = final_resp.get("answer", "")

        updated = list(history) + [
            {"role": "user", "content": req.query},
            {"role": "assistant", "content": answer_text},
        ]
        CHAT_SESSIONS[session_id] = updated[-12:]  # Sliding window of last 6 user+assistant turns

        result["session_id"] = session_id
        result["history_turns"] = len(CHAT_SESSIONS[session_id]) // 2
        return result

    @app.post("/api/v1/coach")
    def run_multi_agent_coach(
        req: CoachRequest,
        user_id: str = Depends(require_authenticated_user),
    ):
        goals = {
            "bedtime_target": req.bedtime_target,
            "wake_target": req.wake_target,
            "workout_preference": req.workout_preference,
            "caffeine_habit": req.caffeine_habit,
            "meal_fasting_hours": req.meal_fasting_hours
        }
        res = coach.run(prompt=req.prompt, user_goals=goals)
        return res

    @app.get("/api/v1/anomalies")
    def get_anomalies(
        z_threshold: float = 1.5,
        lookback_days: int = 30,
        user_id: str = Depends(require_authenticated_user),
    ):
        anomalies = detect_biometric_anomalies(z_threshold=z_threshold, lookback_days=lookback_days)
        return anomalies.model_dump()

    @app.post("/api/v1/admin/imports/request-upload")
    def request_zip_import_upload(
        req: ImportUploadRequest,
        user_id: str = Depends(require_authenticated_user),
    ):
        """Issue a short-lived S3 presigned PUT URL for one-time historical ZIP bootstrap."""
        repo = get_health_repository(user_id=user_id)
        if not isinstance(repo, DynamoDBHealthRepository):
            raise HTTPException(
                status_code=400,
                detail="Cloud ZIP upload requires HEALTH_REPOSITORY=dynamodb.",
            )
        try:
            return create_presigned_zip_upload(
                user_id=user_id,
                filename=req.filename,
                repo=repo,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/admin/imports/{import_id}")
    def get_zip_import_status(
        import_id: str,
        user_id: str = Depends(require_authenticated_user),
    ):
        """Fetch status and record counts for a historical ZIP import job."""
        repo = get_health_repository(user_id=user_id)
        try:
            job = repo.get_import_job(import_id)
        except NotImplementedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if job is None:
            raise HTTPException(status_code=404, detail=f"Import job '{import_id}' not found.")
        return job.model_dump()

except ImportError:
    app = None


def run_cli_query(query: str):
    graph = BiometricAgentGraph()
    print("\n" + "=" * 70)
    print(f"QUERY: {query}")
    print("=" * 70)
    
    result = graph.run(query)
    final = result["final_response"]

    print(f"\n[AGENT DECISION TRACE]")
    print(f"  * Detected Intent:     {result['intent']}")
    print(f"  * Model Tier Used:     {result['model_tier']}")
    print(f"  * PII Redactions:      {result['pii_redactions']}")
    print(f"  * Tool Invocations:    {result['tool_calls']}")
    print(f"  * Latency:             {result['latency_ms']} ms")
    print(f"  * Clinical Refusal:    {final['is_refusal']}")

    print(f"\n[RESPONSE]")
    print(final["answer"])

    if final.get("citations"):
        print(f"\n[CITATIONS / GROUNDING]")
        for c in final["citations"]:
            print(f"  - {c}")

    print(f"\n[REGULATORY DISCLAIMER]")
    print(f"  {final['clinical_disclaimer']}")
    print("=" * 70 + "\n")


def run_cli_coach(bedtime: str = "22:00", waketime: str = "06:00", workout: str = "Strength Training"):
    coach = MultiAgentHealthCoach()
    print("\n" + "=" * 80)
    print(" EXECUTING MULTI-AGENT CLINICAL & LIFESTYLE DECISION-SUPPORT ENGINE")
    print("=" * 80)
    print(f"User Goals: Bedtime {bedtime} -> Wake {waketime} | Workout: {workout}")

    goals = {
        "bedtime_target": bedtime,
        "wake_target": waketime,
        "workout_preference": workout
    }

    result = coach.run(
        prompt=f"Generate my daily physician-coach briefing for sleep target {bedtime} to {waketime} and workout {workout}",
        user_goals=goals
    )

    print("\n[MULTI-AGENT COORDINATION TRACE]")
    for step in result["execution_trace"]:
        print(f"  * [{step['agent']}] -> {step['action']} ({step['duration_ms']} ms)")
    print(f"  Total Multi-Agent Latency: {result['total_latency_ms']} ms\n")

    print(result["synthesized_briefing"])


def run_cli_sentinel():
    sentinel = ProactiveSentinelAgent()
    print("\n" + "=" * 80)
    print(" PROACTIVE AUTONOMOUS SENTINEL CHECK-IN")
    print("=" * 80)

    status = sentinel.evaluate_daily_status()
    print(f"Status: {status['status']} | Date: {status.get('date')}")
    print(f"Trigger Reason: {status['trigger_reason']}\n")
    print(status['proactive_message'])

    if status.get("triggered"):
        print("\n" + "-" * 60)
        try:
            reply = input("Your Reply >> ").strip()
            if reply:
                intervention = sentinel.process_user_response(
                    user_reply=reply,
                    trigger_reason=status["trigger_reason"],
                    date=status.get("date", "2026-11-22")
                )
                print("\n[PHYSICIAN-COACH RELIEF GUIDANCE]")
                print(intervention["guidance"])
                print(f"\n* Stored to Context Memory (ID: {intervention['memory_id']}) *")
        except (KeyboardInterrupt, EOFError):
            print("\nCheck-in cancelled.")


def run_interactive_shell():
    graph = BiometricAgentGraph()
    coach = MultiAgentHealthCoach()

    print("\n========================================================")
    print(" Samsung Health AI+: Interactive Biometric Assistant")
    print(" Type 'coach' to run the Multi-Agent Physician-Coach")
    print(" Type 'checkin' to trigger the Proactive Sentinel Check-in")
    print(" Type 'exit' or 'quit' to stop.")
    print("========================================================\n")

    while True:
        try:
            query = input("User >> ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit", "q"]:
                print("Exiting session. Goodbye!")
                break
            if query.lower() == "coach":
                run_cli_coach()
                continue
            if query.lower() == "checkin":
                run_cli_sentinel()
                continue

            result = graph.run(query)
            final = result["final_response"]

            print(f"\nAssistant [{result['model_tier']} | {result['latency_ms']}ms]:")
            print(final["answer"])

            if final.get("citations"):
                print("\nCitations: " + ", ".join(final["citations"]))
            print("-" * 56)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting session. Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="Samsung-Health-AI-Plus CLI & API Runner")
    parser.add_argument("--query", "-q", type=str, help="Single query to execute through the agent graph")
    parser.add_argument("--coach", "-c", action="store_true", help="Run the Multi-Agent Clinical & Lifestyle Decision-Support Coach")
    parser.add_argument("--checkin", action="store_true", help="Trigger Proactive Autonomous Sentinel Check-in")
    parser.add_argument("--bedtime", type=str, default="22:00", help="Target bedtime in HH:MM (default: 22:00)")
    parser.add_argument("--waketime", type=str, default="06:00", help="Target wake time in HH:MM (default: 06:00)")
    parser.add_argument("--workout", type=str, default="Strength & Hypertrophy", help="Workout preference (default: Strength & Hypertrophy)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive chat session")
    parser.add_argument("--serve", "-s", action="store_true", help="Launch FastAPI REST server on port 8000")
    parser.add_argument("--port", type=int, default=8000, help="Port for FastAPI server (default: 8000)")

    args = parser.parse_args()

    if args.serve:
        if app is None:
            print("[ERROR] fastapi or uvicorn not installed. Please install them to run the API server.")
            sys.exit(1)
        import uvicorn
        print(f"Starting Samsung Health AI+ on http://127.0.0.1:{args.port} ...")
        uvicorn.run("main:app", host="127.0.0.1", port=args.port, reload=False)
    elif args.coach:
        run_cli_coach(bedtime=args.bedtime, waketime=args.waketime, workout=args.workout)
    elif args.checkin:
        run_cli_sentinel()
    elif args.interactive:
        run_interactive_shell()
    elif args.query:
        run_cli_query(args.query)
    else:
        # Default demo query if no arguments provided
        default_q = "Why did my deep sleep and HRV drop around November 15th?"
        run_cli_query(default_q)


if __name__ == "__main__":
    main()
