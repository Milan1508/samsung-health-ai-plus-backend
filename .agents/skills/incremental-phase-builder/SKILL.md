---
name: incremental-phase-builder
description: Enforces strict single-phase, diff-first incremental development with human approval gates, small readable code edits, and zero hardcoded stubs or mock LLM fallbacks. Use whenever implementing features, refactoring code, or executing any phase from LLM_UPGRADE_README.md in this repository.
---

# Incremental Phase Builder (Diff-First & Zero-Mock Discipline)

## Goal
Ensure the human developer can read, understand, and verify every single line of code changed. Prevent sweeping multi-file rewrites, silent hardcoding shortcuts, and mock/template fallbacks.

---

## Mandatory 4-Stage Execution Protocol (Autonomous Mode)

Keep commits small, readable, and verified, but **do not stop to ask for `"go"` between sub-steps**. Execute continuously through all approved phase sub-steps until the phase is complete or genuine user input/credentials/hardware is required.

### Stage 1: Brief Scope Note (No Blocking Prompt)
Before editing a sub-step:
1. Inspect the current target files so edits reflect real symbols and line structures.
2. Keep each logical edit batch small, readable, and independently testable.
3. Briefly note the files/purpose and proceed immediately into Stage 2.

### Stage 2: Surgical, Readable Implementation
1. Write clean, explicit code that the developer can explain live in a technical interview:
   * Keep helper functions concise (target under 40 lines per function).
   * Use explicit Pydantic models for structured LLM outputs, API requests, and tool schemas.
   * Avoid unnecessary abstractions, clever metaprogramming, or mega-refactors of untouched code.
2. Preserve existing working code outside the current phase scope.

### Stage 3: Live Verification (Real Data, Real Tests)
1. Run the relevant tests and live verification commands (local SQLite, pytest, or live API endpoints).
2. Report the **actual observed output**.
3. If a command fails due to a missing dependency, schema mismatch, or bug, diagnose and fix the real root cause—never hide it behind a mock.

### Stage 4: Concise Summary & When to Stop
1. Summarize completed files, test results, and commits concisely.
2. **Continue automatically** to the next sub-step of the assigned phase.
3. **Stop only when:**
   * The requested phase is completely built and verified, OR
   * User input is genuinely required (credentials, external console steps, connecting a physical device like Galaxy S25, or an ambiguous product decision).

---

## Strict Anti-Blunder & Zero-Hardcoding Rules

You are **strictly forbidden** from doing any of the following:
* **NO Fake LLM Responses:** Never write keyword `if/else` routing or canned string templates where an LLM call is specified.
* **NO Silent Mock Fallbacks:** Never write `except Exception: return "<default response>"` to mask API, SQLite, or FAISS failures. Always log and surface explicit errors.
* **NO Hardcoded Metrics or UI Copy:** Never hardcode latencies (e.g., `"2.1 ms"`), biometric values (e.g., `"52 bpm"`, `"172.5ms"`), dataset sizes (e.g., `"629 days"`), or static daily schedules.
* **NO Deterministic Math via LLM:** Never prompt an LLM to calculate averages, z-scores, or readiness scores—compute them in Python and pass the results to the LLM.
* **NO Scope Creep:** Do not touch files outside the current phase's allowed file list, and do not implement out-of-scope features (cron schedulers, OAuth, auth flows, full UI rewrites).

---

## Pre-Delivery Self-Audit Checklist
Before presenting Stage 4 to the user, verify internally:
- [ ] Did I touch ONLY the files approved in Stage 1?
- [ ] Are there zero canned/template responses or fake metrics left in the modified files?
- [ ] Are all new LLM outputs or MCP tool payloads typed with Pydantic?
- [ ] Can every new function be read and explained in under 60 seconds?
- [ ] Did live verification actually execute against real SQLite data and OpenAI?

---

## Example Behavior

**Good Stage 1 Response:**
> **Scope Lock:** Phase 1 — Real Multi-Model Routing & Expanded MCP Tools
> **Target Files:** `server.py`, `schemas.py`, `graph.py`
> **Blueprint:**
> - `schemas.py`: Add `ReadinessSnapshot` and `UserContextEntry` Pydantic models.
> - `server.py`: Add read-only tools `get_daily_readiness_snapshot(days)` and `get_recent_user_context(limit)` using existing `mode=ro` SQLite helper.
> - `graph.py`: Delete keyword `if "hrv" in query` branch and hardcoded 7-day sleep/reasoning templates. Add `gpt-4o-mini` Pydantic `RouteDecision` router, live `gpt-4o-mini` fast lookup node, and live `gpt-4o` deep reasoning node with IST time + real token/latency capture.
> **Verification:** Run a 2-query Python check against `graph.py` verifying real routing, live MCP calls, and OpenAI token metadata.
>
> Do you approve this blueprint? Reply **go** to apply these edits.

**Bad Behavior (NEVER DO THIS):**
> Immediately editing 7 files across Phases 1–4 without asking, adding a `try/except` that falls back to a static recovery plan, and claiming "Everything is upgraded!"