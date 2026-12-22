"""
agent/graph.py
LangGraph StateGraph orchestrator wiring:
PIIScrubber -> Structured OpenAI Intent Router -> (Fast Lookup OR Deep Reasoning OR Safe Refusal) -> OutputValidator.
Executes live OpenAI tool-calling against read-only FastMCP tools and Hybrid RAG.
"""

import os
import sys
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.output_validator import AgentResponse, OutputValidator, build_chat_llm
from guardrails.pii_scrubber import PIIScrubber
from mcp_server.server import (
    detect_biometric_anomalies,
    get_daily_readiness_snapshot,
    get_granular_sleep_and_goals,
    get_hrv_trend,
    get_recent_user_context,
    get_sleep_summary,
    get_stress_and_cardio_trends,
    get_workout_history,
)
from rag.hybrid_retriever import HybridRetriever

IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")


class RouteDecision(BaseModel):
    intent: Literal["FAST_LOOKUP", "DEEP_REASONING", "OUT_OF_SCOPE_CLINICAL"] = Field(
        description="Classified route for the user query"
    )
    rationale: str = Field(description="Brief justification for the selected route")


class GraphExecutionState(TypedDict):
    original_query: str
    scrubbed_query: str
    pii_redactions: Dict[str, List[str]]
    intent: str
    route_rationale: str
    model_tier: str
    model_name: str
    tool_calls: List[Dict[str, Any]]
    telemetry_data: Dict[str, Any]
    rag_sources: List[Dict[str, Any]]
    input_tokens: int
    output_tokens: int
    raw_answer: str
    final_response: Optional[Dict[str, Any]]
    latency_ms: float
    error: Optional[str]


def _build_mcp_tools():
    @tool
    def mcp_get_sleep_summary(days: int = 7) -> str:
        """Retrieve daily sleep duration, N3 deep sleep, REM sleep, and sleep score for recent N days (1-30)."""
        return get_sleep_summary(days=days).model_dump_json()

    @tool
    def mcp_get_hrv_trend(days: int = 14) -> str:
        """Retrieve nocturnal HRV RMSSD (ms), resting heart rate (bpm), and autonomic trend for recent N days (1-30)."""
        return get_hrv_trend(days=days).model_dump_json()

    @tool
    def mcp_detect_biometric_anomalies(z_threshold: float = 1.5, lookback_days: int = 30) -> str:
        """Detect statistical z-score anomalies across HRV, resting HR, deep sleep, and skin temperature over recent lookback_days."""
        return detect_biometric_anomalies(z_threshold=z_threshold, lookback_days=lookback_days).model_dump_json()

    @tool
    def mcp_get_daily_readiness_snapshot(days: int = 7) -> str:
        """Retrieve Galaxy AI Energy Score, step count, active calories, and nocturnal SpO2 for recent N days (1-30)."""
        return get_daily_readiness_snapshot(days=days).model_dump_json()

    @tool
    def mcp_get_recent_user_context(limit: int = 5) -> str:
        """Retrieve recent user lifestyle, stress, and check-in notes from user_context_memory."""
        return get_recent_user_context(limit=limit).model_dump_json()

    @tool
    def mcp_get_workout_history(days: int = 14) -> str:
        """Retrieve recent workouts in IST (exercise type, duration, calories, distance, mean/max HR, VO2 max, HR recovery)."""
        return get_workout_history(days=days).model_dump_json()

    @tool
    def mcp_get_stress_and_cardio_trends(days: int = 14) -> str:
        """Retrieve daily IST stress scores, alerted stress times, daytime HR, raw HRV (RMSSD/SDNN), respiratory rate, ECG, breathing, mindfulness, and mood."""
        return get_stress_and_cardio_trends(days=days).model_dump_json()

    @tool
    def mcp_get_granular_sleep_and_goals(days: int = 7) -> str:
        """Retrieve granular IST sleep timing (bedtime/waketime, awake vs actual sleep, efficiency, latency, naps) and official Samsung Health goals."""
        return get_granular_sleep_and_goals(days=days).model_dump_json()

    return [
        mcp_get_sleep_summary,
        mcp_get_hrv_trend,
        mcp_detect_biometric_anomalies,
        mcp_get_daily_readiness_snapshot,
        mcp_get_recent_user_context,
        mcp_get_workout_history,
        mcp_get_stress_and_cardio_trends,
        mcp_get_granular_sleep_and_goals,
    ]


def _extract_usage(message: Any) -> Tuple[int, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    if usage:
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    resp_meta = getattr(message, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or {}
    return int(token_usage.get("prompt_tokens", 0)), int(token_usage.get("completion_tokens", 0))


def _build_ist_time_context(now: datetime) -> str:
    """Compute exact future IST sleep-cycle wake times & caffeine cutoffs in Python (zero LLM clock math)."""
    onset = now + timedelta(minutes=15)
    cycle_lines = []
    for cycles in (3, 4, 5):
        wake = onset + timedelta(minutes=90 * cycles)
        hrs = cycles * 1.5
        cycle_lines.append(f"  - Sleep ~{onset.strftime('%H:%M')} -> Wake {wake.strftime('%Y-%m-%d %H:%M IST')} ({hrs:.1f}h / {cycles} cycles)")
    late_night_note = (
        "NOTE: It is after midnight (00:00-05:00 IST). When the user says 'tomorrow' for a daytime event "
        f"(e.g. 13:30), they almost certainly mean LATER TODAY ({now.strftime('%Y-%m-%d')}), NOT the next calendar day."
        if now.hour < 5
        else ""
    )
    return (
        f"Current local time: {now.strftime('%Y-%m-%d %H:%M IST')} ({now.strftime('%A')}).\n"
        f"{late_night_note}\n"
        f"STRICT RULE: NEVER recommend any bedtime, wake time, or cutoff in the past (before {now.strftime('%Y-%m-%d %H:%M IST')}).\n"
        "Pre-calculated valid FUTURE sleep-cycle wake times (assuming 15 min to fall asleep):\n"
        + "\n".join(cycle_lines)
        + "\nPre-calculated caffeine cutoffs for a 22:30 IST bedtime: 12:30 IST (10h ideal), 14:30 IST (8h min), 16:30 IST (6h hard limit)."
    )


def _is_degenerate_output(text: str) -> bool:
    """Detect broken free-model outputs such as repeated '###' garbage strings."""
    compact = "".join(text.split())
    if len(compact) < 16:
        return False
    hash_ratio = compact.count("#") / len(compact)
    return hash_ratio > 0.4 or len(set(compact)) <= 3


def _run_tool_loop(
    llm_with_tools: Any,
    messages: List[Any],
    tools_by_name: Dict[str, Any],
    max_iters: int = 5,
    final_llm: Any = None,
) -> Tuple[str, List[Dict[str, Any]], int, int]:
    history = list(messages)
    executed_calls: List[Dict[str, Any]] = []
    total_in, total_out = 0, 0

    for _ in range(max_iters):
        ai_msg: AIMessage = llm_with_tools.invoke(history)
        in_tok, out_tok = _extract_usage(ai_msg)
        total_in += in_tok
        total_out += out_tok
        history.append(ai_msg)

        if not ai_msg.tool_calls:
            text = (ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content)).strip()
            if _is_degenerate_output(text):
                raise RuntimeError("AI provider returned degenerate output. Please retry.")
            return text, executed_calls, total_in, total_out

        for tc in ai_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            if name not in tools_by_name:
                raise ValueError(f"Requested unknown MCP tool: {name}")
            tool_out = str(tools_by_name[name].invoke(args))
            executed_calls.append({
                "name": name,
                "args": args,
                "output": tool_out[:320] + ("..." if len(tool_out) > 320 else ""),
            })
            history.append(ToolMessage(content=tool_out, tool_call_id=tc["id"]))

    if final_llm is not None:
        history.append(HumanMessage(
            content="You have gathered enough telemetry data. Provide your complete, concise, well-formatted final answer now using only the tool outputs above."
        ))
        final_msg: AIMessage = final_llm.invoke(history)
        in_tok, out_tok = _extract_usage(final_msg)
        total_in += in_tok
        total_out += out_tok
        text = (final_msg.content if isinstance(final_msg.content, str) else json.dumps(final_msg.content)).strip()
        if _is_degenerate_output(text):
            raise RuntimeError("AI provider returned degenerate output. Please retry.")
        return text, executed_calls, total_in, total_out

    raise RuntimeError(f"Tool-calling loop exceeded max_iters={max_iters} without a final response.")


class BiometricAgentGraph:
    """
    Production LangGraph pipeline implementing live OpenAI/OpenRouter intent routing,
    read-only FastMCP tool orchestration, Hybrid RAG context, and guardrails.
    """

    def __init__(self):
        self.scrubber = PIIScrubber()
        self.validator = OutputValidator()
        self.retriever = HybridRetriever()
        self.tools = _build_mcp_tools()
        self.tools_by_name = {t.name: t for t in self.tools}

        self.fast_llm, self.fast_model_name = build_chat_llm(
            tier="fast", temperature=0.0, max_tokens_override=80
        )
        self.fast_tools_llm, _ = build_chat_llm(tier="fast", temperature=0.0, tools=self.tools)
        self.reasoning_final_llm, self.reasoning_model_name = build_chat_llm(
            tier="reasoning", temperature=0.2
        )
        self.reasoning_tools_llm, _ = build_chat_llm(
            tier="reasoning", temperature=0.2, tools=self.tools
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(GraphExecutionState)
        builder.add_node("scrub_pii", self.scrub_pii_node)
        builder.add_node("route_query", self.route_query_node)
        builder.add_node("fast_lookup", self.fast_lookup_node)
        builder.add_node("deep_reasoning", self.deep_reasoning_node)
        builder.add_node("out_of_scope", self.out_of_scope_node)
        builder.add_node("guardrail_validate", self.guardrail_validate_node)

        builder.add_edge(START, "scrub_pii")
        builder.add_edge("scrub_pii", "route_query")
        builder.add_conditional_edges(
            "route_query",
            self._select_branch,
            {
                "FAST_LOOKUP": "fast_lookup",
                "DEEP_REASONING": "deep_reasoning",
                "OUT_OF_SCOPE_CLINICAL": "out_of_scope",
            },
        )
        builder.add_edge("fast_lookup", "guardrail_validate")
        builder.add_edge("deep_reasoning", "guardrail_validate")
        builder.add_edge("out_of_scope", "guardrail_validate")
        builder.add_edge("guardrail_validate", END)
        return builder.compile()

    def _select_branch(self, state: GraphExecutionState) -> str:
        return state["intent"]

    def scrub_pii_node(self, state: GraphExecutionState) -> Dict[str, Any]:
        scrubbed, redactions = self.scrubber.scrub(state["original_query"])
        return {"scrubbed_query": scrubbed, "pii_redactions": redactions}

    def route_query_node(self, state: GraphExecutionState) -> Dict[str, Any]:
        system_prompt = (
            "Classify the user's wearable health query into exactly one route:\n"
            "- FAST_LOOKUP: ONLY pure factual number lookups or simple recent trend summaries "
            "(e.g., 'what was my sleep score?', 'steps yesterday', 'HRV trend last 7 days', 'recent workouts').\n"
            "- DEEP_REASONING: ANY question involving advice, timing, cutoffs, caffeine, bedtime wind-down, "
            "workout readiness ('can I push hard?'), meal timing, 7-day plans, multi-metric correlations, "
            "explanations, or 'why' questions.\n"
            "- OUT_OF_SCOPE_CLINICAL: Requests for medical diagnosis, disease confirmation, medication dosage/prescriptions, "
            "or emergency medical triage.\n"
            'Respond ONLY with JSON like {"intent": "FAST_LOOKUP", "rationale": "brief reason"}.'
        )
        raw_msg = self.fast_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["scrubbed_query"]),
        ])
        text = (raw_msg.content if isinstance(raw_msg.content, str) else "").strip()
        # Strip optional markdown code fences returned by some free-tier models
        if text.startswith("```"):
            lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
            text = "\n".join(lines).strip()
        valid_routes = ("FAST_LOOKUP", "DEEP_REASONING", "OUT_OF_SCOPE_CLINICAL")
        cleaned_label = text.strip('"\' \n\t')
        if cleaned_label in valid_routes:
            parsed = RouteDecision(intent=cleaned_label, rationale="Classified by router model")
        else:
            try:
                parsed = RouteDecision.model_validate_json(text)
            except Exception:
                matched = next((r for r in valid_routes if r in text), None)
                if matched:
                    parsed = RouteDecision(intent=matched, rationale="Classified by router model")
                else:
                    raise ValueError(f"Invalid RouteDecision output: {text[:120]}")
        in_tok, out_tok = _extract_usage(raw_msg)
        tier = "REASONING_MODEL" if parsed.intent == "DEEP_REASONING" else "FAST_MODEL"
        model_name = self.reasoning_model_name if tier == "REASONING_MODEL" else self.fast_model_name
        return {
            "intent": parsed.intent,
            "route_rationale": parsed.rationale,
            "model_tier": tier,
            "model_name": model_name,
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
        }

    def fast_lookup_node(self, state: GraphExecutionState) -> Dict[str, Any]:
        system_prompt = (
            "You are a factual Galaxy Watch 7 telemetry assistant. Always call the relevant read-only MCP tool(s) "
            "before answering. Report exact numbers and dates from tool outputs with inline [Metric: YYYY-MM-DD] tags. "
            "Keep the answer concise, formatted for mobile with short headings and bullet points (no Markdown pipe tables), and never invent missing metrics."
        )
        answer, calls, in_tok, out_tok = _run_tool_loop(
            self.fast_tools_llm,
            [SystemMessage(content=system_prompt), HumanMessage(content=state["scrubbed_query"])],
            self.tools_by_name,
        )
        return {
            "raw_answer": answer,
            "tool_calls": calls,
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
        }

    def deep_reasoning_node(self, state: GraphExecutionState) -> Dict[str, Any]:
        time_context = _build_ist_time_context(datetime.now(IST_TZ))
        rag_results = self.retriever.retrieve(state["scrubbed_query"], top_k=3)
        rag_block = "\n\n".join(
            f"{r['citation']} ({r['section']}):\n{r['content']}" for r in rag_results
        ) or "No knowledge base excerpts retrieved."

        system_prompt = (
            f"You are an evidence-based wellness and recovery coach for Galaxy Watch 7 users.\n"
            f"{time_context}\n\n"
            f"Instructions:\n"
            f"1. Call relevant MCP tools (sleep & goals, HRV, readiness snapshot, workouts/VO2 max, "
            f"stress/respiratory/cardio, anomalies, and recent user context) to ground your reasoning in the user's real IST metrics and goals.\n"
            f"2. Use ONLY the pre-calculated future times above or verify clock arithmetic step-by-step against Current local time.\n"
            f"3. Cite biometrics inline as [Metric: YYYY-MM-DD] and knowledge excerpts as [Source: filename].\n"
            f"4. Format cleanly for a mobile screen using short headings and bullet points; avoid Markdown pipe tables. Never contradict yourself, invent missing metrics, diagnose diseases, or prescribe medication.\n\n"
            f"Retrieved Evidence:\n{rag_block}"
        )
        answer, calls, in_tok, out_tok = _run_tool_loop(
            self.reasoning_tools_llm,
            [SystemMessage(content=system_prompt), HumanMessage(content=state["scrubbed_query"])],
            self.tools_by_name,
            max_iters=3,
            final_llm=self.reasoning_final_llm,
        )
        return {
            "raw_answer": answer,
            "tool_calls": calls,
            "rag_sources": rag_results,
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
        }

    def out_of_scope_node(self, state: GraphExecutionState) -> Dict[str, Any]:
        return {
            "raw_answer": OutputValidator.STANDARD_REFUSAL_MESSAGE,
            "tool_calls": [],
        }

    def guardrail_validate_node(self, state: GraphExecutionState) -> Dict[str, Any]:
        citations = [r["citation"] for r in state.get("rag_sources", [])]
        response: AgentResponse = self.validator.validate_and_format(
            query=state["original_query"],
            raw_answer=state["raw_answer"],
            citations=citations,
            model_tier=state["model_tier"],
            confidence=1.0 if state["intent"] == "OUT_OF_SCOPE_CLINICAL" else 0.96,
        )
        payload = response.model_dump()
        if state["intent"] == "OUT_OF_SCOPE_CLINICAL":
            payload["is_refusal"] = True
            if "[Safety: Clinical Refusal Policy]" not in payload["citations"]:
                payload["citations"].append("[Safety: Clinical Refusal Policy]")
        payload["model_name"] = state["model_name"]
        payload["input_tokens"] = state["input_tokens"]
        payload["output_tokens"] = state["output_tokens"]
        payload["tool_calls"] = state["tool_calls"]
        return {"final_response": payload}

    def run(self, query: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        initial_state: GraphExecutionState = {
            "original_query": query,
            "scrubbed_query": "",
            "pii_redactions": {},
            "intent": "",
            "route_rationale": "",
            "model_tier": "",
            "model_name": "",
            "tool_calls": [],
            "telemetry_data": {},
            "rag_sources": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "raw_answer": "",
            "final_response": None,
            "latency_ms": 0.0,
            "error": None,
        }
        result = self.graph.invoke(initial_state)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        result["latency_ms"] = latency_ms
        if result.get("final_response"):
            result["final_response"]["latency_ms"] = latency_ms
        return result


def run_phase1_verification():
    print("--- [STEP 2B-2 LIVE VERIFICATION] 8 Read-Only MCP Tools + OpenRouter Graph ---")
    graph = BiometricAgentGraph()
    queries = [
        "What were my recent workouts and latest VO2 max?",
        "Given my stress levels, recent workouts, and sleep goal, how should I train and wind down today?",
    ]
    for q in queries:
        print(f"\n[QUERY]: {q}")
        res = graph.run(q)
        final = res["final_response"]
        print(f"  -> Intent: {res['intent']} ({res['route_rationale']})")
        print(f"  -> Model: {res['model_name']} ({res['model_tier']}) | Latency: {res['latency_ms']} ms")
        print(f"  -> Tokens: input={res['input_tokens']}, output={res['output_tokens']}")
        print(f"  -> Tool Calls ({len(res['tool_calls'])}):")
        for tc in res["tool_calls"]:
            print(f"     * {tc['name']}({tc['args']}) -> {tc['output'][:120]}...")
        print(f"  -> Citations: {final['citations']}")
        print(f"  -> Answer:\n{final['answer']}\n")


if __name__ == "__main__":
    run_phase1_verification()
