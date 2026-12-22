"""
cloud/ai_lambda.py
Phase 3 dedicated FastAPI + Mangum Lambda entrypoint for AI workloads:
- /api/v1/dashboard (persistent daily coach insight via HealthRepository)
- /api/v1/query (bounded multi-turn BiometricAgentGraph chat persisted via HealthRepository)
- /api/v1/coach (MultiAgentHealthCoach daily briefing)
- /api/v1/sentinel/checkin, /api/v1/sentinel/reply, /api/v1/sentinel/memory

Kept separate from cloud/api_lambda.py so lightweight telemetry/sync endpoints
never load torch, sentence-transformers, or FAISS dependencies.
"""

import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from mangum import Mangum
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cloud.auth import require_authenticated_user
from repository import get_health_repository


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


_AI_SERVICES: Optional[Tuple[Any, Any, Any]] = None


def _get_ai_services(user_id: str) -> Tuple[Any, Any, Any]:
    """Lazily initialize AI graphs once per Lambda execution environment."""
    os.environ["HEALTH_USER_ID"] = user_id
    global _AI_SERVICES
    if _AI_SERVICES is None:
        from agent.graph import BiometricAgentGraph
        from agent.multi_agent_graph import MultiAgentHealthCoach
        from agent.proactive_sentinel import ProactiveSentinelAgent

        _AI_SERVICES = (
            BiometricAgentGraph(),
            MultiAgentHealthCoach(),
            ProactiveSentinelAgent(),
        )
    return _AI_SERVICES


def _build_dashboard_payload(
    total_days: int,
    rows: list,
    coach_res: Dict[str, Any],
    repo: Any,
) -> Dict[str, Any]:
    latest = rows[0]
    prev = rows[1] if len(rows) > 1 else latest
    workouts_res = repo.get_workout_history(days=14)
    stress_res = repo.get_stress_and_cardio_trends(days=7)
    sleep_goals_res = repo.get_granular_sleep_and_goals(days=7)

    latest_sleep = sleep_goals_res.sleep_records[-1].model_dump() if sleep_goals_res.sleep_records else {}
    latest_stress = stress_res.records[-1].model_dump() if stress_res.records else {}
    goals_map = {g.goal_type: g.target_value for g in sleep_goals_res.user_goals}

    sleep_hours = round(float(latest.get("total_sleep_min") or 0.0) / 60.0, 2)
    actual_sleep_hours = round(float(latest_sleep.get("actual_sleep_min", latest.get("total_sleep_min") or 0.0)) / 60.0, 2)
    prescription = coach_res.get("structured_prescription") or {}

    return {
        "user_id": latest.get("user_id", ""),
        "device": latest.get("device_serial", "Galaxy Watch 7"),
        "date": latest["date"],
        "total_days": total_days,
        "official_samsung": {
            "energy_score": int(round(float(latest.get("energy_score") or 0.0))),
            "sleep_score": int(round(float(latest.get("sleep_score") or 0.0))),
            "sleep_hours": sleep_hours,
            "actual_sleep_hours": actual_sleep_hours,
            "deep_sleep_min": round(float(latest.get("deep_sleep_min") or 0.0), 1),
            "rem_sleep_min": round(float(latest.get("rem_sleep_min") or 0.0), 1),
            "light_sleep_min": round(float(latest.get("light_sleep_min") or 0.0), 1),
            "awake_sleep_min": round(float(latest.get("awake_sleep_min") or 0.0), 1),
            "step_count": int(round(float(latest.get("step_count") or 0.0))),
            "active_calories": round(float(latest.get("active_calories") or 0.0), 1),
            "prev_day_steps": int(round(float(prev.get("step_count") or 0.0))),
            "prev_day_active_calories": round(float(prev.get("active_calories") or 0.0), 1),
            "skin_temp_delta_c": round(float(latest.get("skin_temp_delta_c") or 0.0), 2),
            "spo2_avg": round(float(latest.get("spo2_avg") or 0.0), 1),
        },
        "workouts": {
            "total_workouts_14d": workouts_res.total_workouts,
            "total_minutes_14d": workouts_res.total_workout_min,
            "total_calories_14d": workouts_res.total_workout_kcal,
            "latest_vo2_max": workouts_res.latest_vo2_max,
            "recent_sessions": [s.model_dump() for s in workouts_res.sessions[:5]],
        },
        "stress_cardio": {
            "stress_avg": round(float(latest_stress.get("stress_avg", latest.get("stress_avg") or 0.0)), 1),
            "stress_max": round(float(latest_stress.get("stress_max") or 0.0), 1),
            "alerted_stress_count": int(latest_stress.get("alerted_stress_count") or 0),
            "period_avg_stress": stress_res.avg_stress,
            "period_alerted_stress": stress_res.total_alerted_stress,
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


app = FastAPI(
    title="Samsung-Health-AI-Plus Cloud AI API (Phase 3)",
    version="3.0.0",
)

cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:8000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    import traceback
    tb_last = traceback.extract_tb(exc.__traceback__)[-1] if exc.__traceback__ else None
    loc = f"{Path(tb_last.filename).name}:{tb_last.lineno}" if tb_last else "unknown"
    return JSONResponse(
        status_code=500,
        content={
            "error": type(exc).__name__,
            "location": loc,
            "detail": str(exc)[:300],
        },
    )


@app.get("/health")
def health():
    return {"status": "healthy", "service": "ai-lambda"}


@app.get("/api/v1/dashboard")
def get_dashboard_summary(
    refresh: bool = False,
    user_id: str = Depends(require_authenticated_user),
):
    repo = get_health_repository(user_id=user_id)
    total_days, rows = repo.get_latest_daily_biometrics(limit=2)
    if not rows:
        raise HTTPException(status_code=404, detail="No biometric telemetry found.")
    latest_date = rows[0]["date"]
    coach_res = None if refresh else repo.get_coach_insight(latest_date, cycle="daily")
    if coach_res is None:
        _, coach, _ = _get_ai_services(user_id)
        try:
            coach_res = coach.run(
                prompt="Generate my personalized daily recovery insight and IST schedule."
            )
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RateLimitError" in type(exc).__name__:
                raise HTTPException(
                    status_code=429,
                    detail="AI provider is temporarily rate limited. Please retry shortly.",
                ) from exc
            raise
        repo.save_coach_insight(latest_date, coach_res, cycle="daily")
    return _build_dashboard_payload(total_days, rows, coach_res, repo)


@app.post("/api/v1/query")
def process_query(
    req: QueryRequest,
    user_id: str = Depends(require_authenticated_user),
):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    repo = get_health_repository(user_id=user_id)
    session_id = (req.session_id or "").strip() or str(uuid.uuid4())
    history = repo.get_chat_history(session_id, limit=12)

    if history:
        recent_turns = "\n".join(
            f"{t['role'].capitalize()}: {t['content']}" for t in history[-12:]
        )
        prompt = f"Recent conversation context:\n{recent_turns}\n\nCurrent user question:\n{req.query}"
    else:
        prompt = req.query

    agent, _, _ = _get_ai_services(user_id)
    try:
        result = agent.run(prompt)
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "RateLimitError" in type(exc).__name__:
            raise HTTPException(
                status_code=429,
                detail="AI provider is temporarily rate limited. Please retry shortly.",
            ) from exc
        raise HTTPException(status_code=500, detail=f"AI Coach error: {msg[:240]}") from exc

    answer_text = (result.get("final_response") or {}).get("answer", "")
    repo.append_chat_turns(session_id, [
        {"role": "user", "content": req.query},
        {"role": "assistant", "content": answer_text},
    ])
    updated = repo.get_chat_history(session_id, limit=12)
    result["session_id"] = session_id
    result["history_turns"] = len(updated) // 2
    return result


@app.post("/api/v1/coach")
def run_multi_agent_coach(
    req: CoachRequest,
    user_id: str = Depends(require_authenticated_user),
):
    _, coach, _ = _get_ai_services(user_id)
    try:
        return coach.run(
            prompt=req.prompt,
            user_goals={
                "bedtime_target": req.bedtime_target,
                "wake_target": req.wake_target,
                "workout_preference": req.workout_preference,
                "caffeine_habit": req.caffeine_habit,
                "meal_fasting_hours": req.meal_fasting_hours,
            },
        )
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "RateLimitError" in type(exc).__name__:
            raise HTTPException(
                status_code=429,
                detail="AI provider is temporarily rate limited. Please retry shortly.",
            ) from exc
        raise


@app.get("/api/v1/sentinel/checkin")
def get_proactive_checkin(user_id: str = Depends(require_authenticated_user)):
    _, _, sentinel = _get_ai_services(user_id)
    return sentinel.evaluate_daily_status()


@app.post("/api/v1/sentinel/reply")
def reply_to_sentinel(
    req: SentinelReplyRequest,
    user_id: str = Depends(require_authenticated_user),
):
    if not req.user_reply.strip():
        raise HTTPException(status_code=400, detail="User reply cannot be empty")
    _, _, sentinel = _get_ai_services(user_id)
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
    return [
        e.model_dump()
        for e in get_health_repository(user_id=user_id).get_recent_user_context(limit=10).entries
    ]


lambda_handler = Mangum(app, lifespan="off")
