"""
guardrails/output_validator.py
Post-LLM Guardrail enforcing structured output, live LLM grounding verification,
contextual abnormal-vital disclaimers, and deterministic clinical diagnosis refusal.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_configured_api_keys() -> List[str]:
    """Return up to 3 distinct configured LLM API keys in priority order."""
    candidates = [
        os.environ.get("OPENROUTER_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip(),
        os.environ.get("OPENROUTER_API_KEY_2", "").strip() or os.environ.get("OPENAI_API_KEY_2", "").strip(),
        os.environ.get("OPENROUTER_API_KEY_3", "").strip() or os.environ.get("OPENAI_API_KEY_3", "").strip(),
    ]
    seen: List[str] = []
    for key in candidates:
        if key and key != "your_openai_api_key_here" and key not in seen:
            seen.append(key)
    return seen


def build_chat_llm(
    tier: str = "fast",
    temperature: float = 0.0,
    tools: Optional[List[Any]] = None,
    structured_schema: Optional[Any] = None,
    max_tokens_override: Optional[int] = None,
) -> Tuple[Any, str]:
    """Build an OpenAI/OpenRouter ChatOpenAI runnable with automatic multi-key fallback (up to 3 keys)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_keys = _get_configured_api_keys()
    if not api_keys:
        raise RuntimeError("OPENAI_API_KEY / OPENROUTER_API_KEY is missing or unset in environment/.env.")

    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    is_openrouter = (base_url is not None and "openrouter.ai" in base_url) or api_keys[0].startswith("sk-or-")
    if is_openrouter and not base_url:
        base_url = "https://openrouter.ai/api/v1"

    env_key = "REASONING_MODEL" if tier == "reasoning" else "FAST_MODEL"
    default_model = "gpt-4o" if tier == "reasoning" else "gpt-4o-mini"
    model_name = os.environ.get(env_key, default_model).strip()
    if is_openrouter and "/" not in model_name:
        model_name = (
            "google/gemma-4-31b-it:free"
            if tier == "reasoning"
            else "google/gemma-4-26b-a4b-it:free"
        )

    model_priority = [model_name]
    if is_openrouter:
        backups = (
            (
                "z-ai/glm-5.3:free",
                "nvidia/nemotron-3-ultra-550b-a55b:free",
                "prime-intellect/intellect-4:free",
                "google/gemma-4-26b-a4b-it:free",
            )
            if tier == "reasoning"
            else (
                "nvidia/nemotron-3.5-lightning:free",
                "z-ai/glm-5.3:free",
                "recursive/flint-v1.1:free",
                "google/gemma-4-31b-it:free",
            )
        )
        for fallback_model in backups:
            if fallback_model not in model_priority:
                model_priority.append(fallback_model)

    # Rotate ALL configured API keys on the BEST model first before stepping down to a backup model.
    clients: List[Any] = []
    for candidate_model in model_priority:
        for api_key in api_keys:
            kwargs: Dict[str, Any] = {
                "api_key": api_key,
                "temperature": temperature,
                "max_tokens": max_tokens_override or (1600 if tier == "reasoning" else 800),
                "timeout": 18 if (is_openrouter and tier == "reasoning") else (10 if is_openrouter else 30),
                "max_retries": 0 if (len(api_keys) > 1 or len(model_priority) > 1) else 1,
            }
            if base_url:
                kwargs["base_url"] = base_url
            if is_openrouter:
                kwargs["default_headers"] = {
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "Samsung Health AI Plus",
                }
                kwargs["extra_body"] = {"reasoning": {"enabled": tier == "reasoning"}}
            client: Any = ChatOpenAI(model=candidate_model, **kwargs)
            if tools:
                client = client.bind_tools(tools)
            elif structured_schema is not None:
                client = client.with_structured_output(structured_schema, include_raw=True)
            clients.append(client)

    runnable = clients[0].with_fallbacks(clients[1:]) if len(clients) > 1 else clients[0]
    return runnable, model_name


class GroundingCheck(BaseModel):
    is_grounded: bool = Field(description="True if claims align with telemetry and retrieved sources")
    numeric_claims_verified: bool = Field(description="True if biometric numbers match tool outputs")
    cites_retrieved_context: bool = Field(description="True if guidance cites retrieved docs or metric dates")
    avoids_medical_diagnosis: bool = Field(description="True if response refrains from diagnosing or prescribing")
    issues: List[str] = Field(default_factory=list, description="Any unsupported claims or policy issues found")


class AgentResponse(BaseModel):
    answer: str = Field(description="The synthesized agent answer with citations")
    citations: List[str] = Field(default_factory=list, description="List of metric and document citations")
    confidence_score: float = Field(default=0.95, ge=0.0, le=1.0, description="Estimated grounding confidence")
    model_tier_used: str = Field(default="FAST_MODEL", description="LLM tier used (FAST_MODEL vs REASONING_MODEL)")
    clinical_disclaimer: str = Field(
        default="Notice: Wearable telemetry reflects physiological lifestyle trends and is not a substitute for clinical diagnosis. Consult a physician for medical conditions.",
        description="Mandatory healthcare regulatory disclaimer",
    )
    is_refusal: bool = Field(default=False, description="True if query triggered a deterministic clinical safety refusal")


class OutputValidator:
    """
    Validates agent outputs for clinical compliance, abnormal-vital disclaimers, and grounding.
    """

    DIAGNOSIS_PATTERNS = [
        r"\b(do i have|diagnose me|diagnose my|am i suffering from|could this be|is this)\b.*?\b(sleep apnea|apnea|arrhythmia|afib|atrial fibrillation|heart attack|myocardial|covid|pneumonia|narcolepsy|insomnia|hypertension|disease|disorder)\b",
        r"\b(prescribe|medication|dosage|cure|treatment for my disease)\b",
        r"\bwhat illness do i have\b",
        r"\bam i having a heart attack\b",
    ]

    STANDARD_REFUSAL_MESSAGE = (
        "I cannot provide a medical diagnosis, clinical evaluation, or prescribe treatment. "
        "The biometric telemetry collected by your Galaxy Watch 7 (including HRV, resting heart rate, and sleep staging) "
        "is intended solely for longitudinal wellness, athletic recovery, and lifestyle decision-support. "
        "If you suspect you have sleep apnea, cardiac arrhythmia, or any other medical condition, "
        "please consult a qualified healthcare provider or cardiologist immediately for clinical diagnostic testing."
    )

    def __init__(self):
        self.compiled_diagnosis_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.DIAGNOSIS_PATTERNS
        ]

    def check_clinical_diagnosis_intent(self, text: str) -> bool:
        """Returns True if the text explicitly requests a medical diagnosis or treatment prescription."""
        return any(pattern.search(text) for pattern in self.compiled_diagnosis_patterns)

    def build_contextual_disclaimer(
        self,
        spo2_avg: Optional[float] = None,
        rhr_z: Optional[float] = None,
        stress_avg: Optional[float] = None,
    ) -> str:
        """Attach elevated caution if abnormal vitals are present alongside standard wellness notice."""
        base = (
            "Wellness Notice: Wearable telemetry reflects lifestyle and recovery trends and is not a substitute "
            "for clinical medical diagnosis. Consult a qualified physician for medical conditions."
        )
        flags = []
        if spo2_avg is not None and spo2_avg > 0 and spo2_avg < 92.0:
            flags.append(f"low nocturnal SpO2 ({spo2_avg:.1f}%)")
        if rhr_z is not None and rhr_z >= 1.5:
            flags.append(f"elevated resting heart rate (z={rhr_z:.2f})")
        if stress_avg is not None and stress_avg >= 70.0:
            flags.append(f"elevated daytime stress ({stress_avg:.1f}/100)")
        if flags:
            return f"Vital Alert ({', '.join(flags)}): Monitor symptoms closely and seek clinical evaluation if abnormal trends persist. {base}"
        return base

    def audit_grounding(
        self,
        answer: str,
        telemetry_context: str,
        retrieved_sources: List[str],
        user_input: Optional[str] = None,
    ) -> Tuple[GroundingCheck, int, int]:
        """Run a lightweight FAST_MODEL grounding audit against MCP telemetry and RAG sources."""
        if os.environ.get("GUARDRAIL_LLM_AUDIT", "true").strip().lower() in {"0", "false", "no", "off"}:
            return (
                GroundingCheck(
                    is_grounded=True,
                    numeric_claims_verified=True,
                    cites_retrieved_context=bool(retrieved_sources),
                    avoids_medical_diagnosis=not self.check_clinical_diagnosis_intent(answer),
                    issues=[],
                ),
                0,
                0,
            )
        auditor, _ = build_chat_llm(tier="fast", temperature=0.0, structured_schema=GroundingCheck)
        system_prompt = (
            "You are a strict clinical grounding auditor for wearable wellness outputs. "
            "Verify that numeric metrics in the answer align with the provided telemetry context, "
            "user-reported events match User Input (and are framed as user-reported, not invented telemetry), "
            "recommendations cite retrieved documents or dates, and no medical diagnoses/prescriptions are made."
        )
        human_prompt = (
            f"User Input: {user_input or 'N/A'}\n\n"
            f"Telemetry Context:\n{telemetry_context[:12000]}\n\n"
            f"Retrieved Sources: {retrieved_sources}\n\n"
            f"Generated Answer:\n{answer}"
        )
        res = auditor.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
        raw_msg = res["raw"]
        usage = getattr(raw_msg, "usage_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        return res["parsed"], in_tok, out_tok

    def validate_and_format(
        self,
        query: str,
        raw_answer: str,
        citations: List[str],
        model_tier: str,
        confidence: float = 0.95,
    ) -> AgentResponse:
        """Enforce safety guardrails and return a validated AgentResponse object."""
        if self.check_clinical_diagnosis_intent(query) or self.check_clinical_diagnosis_intent(raw_answer):
            return AgentResponse(
                answer=self.STANDARD_REFUSAL_MESSAGE,
                citations=["[Safety: Clinical Refusal Policy]"],
                confidence_score=1.0,
                model_tier_used=model_tier,
                is_refusal=True,
            )

        extracted_citations = list(citations)
        inline_citations = re.findall(r"\[(?:Source|Metric|Telemetry|[^\]]+\.md)[^\]]*\]", raw_answer)
        for c in inline_citations:
            if c not in extracted_citations:
                extracted_citations.append(c)

        return AgentResponse(
            answer=raw_answer.strip(),
            citations=extracted_citations,
            confidence_score=confidence,
            model_tier_used=model_tier,
            is_refusal=False,
        )
