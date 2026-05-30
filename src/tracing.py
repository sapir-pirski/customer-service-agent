"""Structured trace logging for agent runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.guardrails import redact_secrets


def _count_steps(reasoning_steps: list[dict[str, Any]], kind: str) -> int:
    return sum(1 for step in reasoning_steps if step.get("kind") == kind)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item) for key, item in value.items()}
    return value


def collect_retrieval_diagnostics(
    reasoning_steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract retrieval diagnostics from tool observations."""

    diagnostics: list[dict[str, Any]] = []
    for step in reasoning_steps:
        observation = step.get("data", {}).get("observation")
        if not isinstance(observation, dict):
            continue
        retrieval_diagnostics = observation.get("retrieval_diagnostics")
        if isinstance(retrieval_diagnostics, dict):
            diagnostics.append(_redact_value(retrieval_diagnostics))
    return diagnostics


def build_trace_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """Build cost and latency proxy metrics from an agent result."""

    reasoning_steps = result.get("reasoning_steps", [])
    retrieval_diagnostics = collect_retrieval_diagnostics(reasoning_steps)
    return {
        "latency_ms": result.get("latency_ms"),
        "step_count": len(reasoning_steps),
        "tool_call_count": _count_steps(reasoning_steps, "tool_call"),
        "observation_count": _count_steps(reasoning_steps, "observation"),
        "llm_iteration_count": result.get("iteration_count", 0),
        "validation_count": _count_steps(reasoning_steps, "validation"),
        "reflection_count": _count_steps(reasoning_steps, "reflection"),
        "fallback_count": _count_steps(reasoning_steps, "fallback"),
        "retrieval_step_count": len(retrieval_diagnostics),
        "retrieved_row_count": sum(
            int(item.get("returned", 0)) for item in retrieval_diagnostics
        ),
    }


def write_trace_log(
    trace_log_path: Path,
    *,
    session_id: str,
    user_id: str,
    query: str,
    result: dict[str, Any],
) -> None:
    """Append a JSONL trace record without storing secrets."""

    trace_log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "user_id": user_id,
        "query": redact_secrets(query),
        "route": result.get("route", "unknown"),
        "route_reason": result.get("route_reason", ""),
        "answer": redact_secrets(result.get("final_answer", "")),
        "metrics": build_trace_metrics(result),
        "retrieval_diagnostics": collect_retrieval_diagnostics(
            result.get("reasoning_steps", [])
        ),
        "reasoning_steps": _redact_value(result.get("reasoning_steps", [])),
    }
    with trace_log_path.open("a", encoding="utf-8") as trace_file:
        trace_file.write(json.dumps(record, ensure_ascii=True) + "\n")
