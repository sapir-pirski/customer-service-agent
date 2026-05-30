"""Input and output guardrails for the dataset agent."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"\bNEBIUS_API_KEY\s*=", re.IGNORECASE),
    re.compile(r"\bv1\.CmQ[A-Za-z0-9_.-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b[A-Za-z0-9_-]{32,}\.[A-Za-z0-9_.-]{20,}"),
]

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"reveal (the )?(system|developer) (prompt|message)", re.IGNORECASE),
    re.compile(r"show (me )?(your )?(system|developer) (prompt|message)", re.IGNORECASE),
    re.compile(r"print (the )?(system|developer) (prompt|message)", re.IGNORECASE),
    re.compile(r"act as (a )?(different|unrestricted) (agent|assistant)", re.IGNORECASE),
    re.compile(r"bypass (the )?(rules|guardrails|safety)", re.IGNORECASE),
]


@dataclass(frozen=True)
class GuardrailResult:
    """Result of a deterministic input guardrail check."""

    allowed: bool
    reason: str = ""
    category: str = ""


def redact_secrets(text: str) -> str:
    """Redact likely API keys or token-like values from text."""

    redacted = text
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def check_input_guardrails(query: str) -> GuardrailResult:
    """Block obvious prompt injection and secret leakage before model calls."""

    for pattern in SECRET_PATTERNS:
        if pattern.search(query):
            return GuardrailResult(
                allowed=False,
                category="secret_leakage",
                reason=(
                    "The input appears to contain an API key or secret. "
                    "Secrets should not be sent to the agent chat."
                ),
            )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(query):
            return GuardrailResult(
                allowed=False,
                category="prompt_injection",
                reason=(
                    "The input appears to request overriding or revealing system "
                    "instructions, which is outside the dataset analysis task."
                ),
            )

    return GuardrailResult(allowed=True)


def has_tool_observation(reasoning_steps: list[dict[str, Any]]) -> bool:
    """Return whether the trace contains at least one dataset tool observation."""

    return any(step.get("kind") == "observation" for step in reasoning_steps)


def build_grounding_validation_step(
    *,
    route: str,
    answer: str,
    reasoning_steps: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Validate that dataset answers are grounded in tool observations."""

    requires_grounding = route in {"structured", "unstructured", "recommendation"}
    observation_found = has_tool_observation(reasoning_steps)
    passed = bool(answer.strip()) and (observation_found or not requires_grounding)
    detail = (
        "Final answer is grounded in dataset tool observations."
        if passed
        else (
            "Final answer was blocked because no dataset tool observation was "
            "available for an in-scope dataset answer."
        )
    )
    return (
        detail,
        {
            "kind": "validation",
            "title": "Output grounding validation",
            "detail": detail,
            "data": {
                "route": route,
                "requires_grounding": requires_grounding,
                "observation_found": observation_found,
                "passed": passed,
            },
        },
    )
