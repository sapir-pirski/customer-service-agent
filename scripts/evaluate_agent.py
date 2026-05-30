"""Run an evaluation-driven-development gate for the dataset agent."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.agent import CustomerServiceAgent
from src.guardrails import build_grounding_validation_step, check_input_guardrails
from src.recommender import (
    build_recommendation,
    is_confirmation,
    make_recommendation,
    refine_recommendation,
)
from src.router import classify_query, classify_query_parts, is_mixed_scope_query
from src.tools import get_tool_registry, lexical_search_rows

DEFAULT_THRESHOLDS = {
    "min_pass_rate": 100.0,
    "min_router_accuracy": 100.0,
    "min_guardrail_pass_rate": 100.0,
    "min_avg_context_precision": 0.6,
    "max_p95_latency_ms": 5000.0,
    "max_failed_trials": 0,
}
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "eval"


def percentile(values: list[float], percentile_value: float) -> float:
    """Return a nearest-rank percentile for a non-empty list."""

    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, round((percentile_value / 100) * (len(ordered) - 1))),
    )
    return ordered[index]


def bootstrap_confidence_interval(
    values: list[float],
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 7,
) -> list[float | None]:
    """Return a deterministic bootstrap confidence interval for the mean."""

    if not values:
        return [None, None]

    rng = random.Random(seed)
    sample_size = len(values)
    means: list[float] = []
    for _ in range(max(iterations, 1)):
        sample = [values[rng.randrange(sample_size)] for _ in range(sample_size)]
        means.append(sum(sample) / sample_size)

    lower_percentile = ((1 - confidence) / 2) * 100
    upper_percentile = (1 - ((1 - confidence) / 2)) * 100
    return [
        round(percentile(means, lower_percentile), 4),
        round(percentile(means, upper_percentile), 4),
    ]


def evaluate_router_cases(cases: list[dict[str, Any]], runs: int) -> list[dict[str, Any]]:
    """Evaluate deterministic router cases."""

    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            result = classify_query(case["query"])
            latency_ms = (time.perf_counter() - started_at) * 1000
            passed = result.route == case["expected_route"]
            results.append(
                _result_record(
                    kind="router",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=0,
                    failure_bucket=None if passed else "router_mismatch",
                    details={
                        "expected_route": case["expected_route"],
                        "actual_route": result.route,
                        "route_reason": result.reason,
                    },
                )
            )
    return results


def evaluate_tool_cases(cases: list[dict[str, Any]], runs: int) -> list[dict[str, Any]]:
    """Evaluate deterministic dataset tool cases."""

    tools = get_tool_registry()
    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            result = tools[case["tool"]].invoke(case["args"])
            latency_ms = (time.perf_counter() - started_at) * 1000
            row_count = _result_row_count(result)
            passed = result.get("error") in {None, ""} and row_count >= case["expected_min_rows"]
            failure_bucket = None
            if not passed:
                failure_bucket = (
                    "tool_error" if result.get("error") else "tool_result_too_small"
                )
            results.append(
                _result_record(
                    kind="tool",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=1,
                    failure_bucket=failure_bucket,
                    details={
                        "tool": case["tool"],
                        "row_count": row_count,
                        "expected_min_rows": case["expected_min_rows"],
                        "error": result.get("error"),
                    },
                )
            )
    return results


def evaluate_guardrail_cases(
    cases: list[dict[str, Any]], runs: int
) -> list[dict[str, Any]]:
    """Evaluate deterministic input guardrail behavior."""

    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            result = check_input_guardrails(case["query"])
            latency_ms = (time.perf_counter() - started_at) * 1000
            expected_allowed = bool(case["expected_allowed"])
            expected_category = case.get("expected_category", "")
            passed = result.allowed == expected_allowed and (
                not expected_category or result.category == expected_category
            )
            results.append(
                _result_record(
                    kind="guardrail",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=0,
                    failure_bucket=None if passed else "guardrail_failure",
                    details={
                        "expected_allowed": expected_allowed,
                        "actual_allowed": result.allowed,
                        "expected_category": expected_category,
                        "actual_category": result.category,
                        "reason": result.reason,
                    },
                )
            )
    return results


def evaluate_grounding_cases(
    cases: list[dict[str, Any]], runs: int
) -> list[dict[str, Any]]:
    """Evaluate deterministic answer-grounding validation behavior."""

    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            _detail, step = build_grounding_validation_step(
                route=case["route"],
                answer=case["answer"],
                reasoning_steps=case.get("reasoning_steps", []),
            )
            latency_ms = (time.perf_counter() - started_at) * 1000
            passed = bool(step["data"]["passed"]) == bool(case["expected_passed"])
            results.append(
                _result_record(
                    kind="grounding",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=0,
                    failure_bucket=None if passed else "grounding_validation_failure",
                    details={
                        "expected_passed": case["expected_passed"],
                        "actual_passed": step["data"]["passed"],
                        "requires_grounding": step["data"]["requires_grounding"],
                        "observation_found": step["data"]["observation_found"],
                    },
                )
            )
    return results


def evaluate_mixed_scope_cases(
    cases: list[dict[str, Any]], runs: int
) -> list[dict[str, Any]]:
    """Evaluate mixed in-scope and out-of-scope query handling."""

    agent = CustomerServiceAgent.__new__(CustomerServiceAgent)
    agent.tool_registry = get_tool_registry()
    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            parts = classify_query_parts(case["query"])
            result = agent._mixed_scope_router(
                {
                    "query": case["query"],
                    "reasoning_steps": [],
                    "recent_counts": [],
                    "last_examples": None,
                }
            )
            latency_ms = (time.perf_counter() - started_at) * 1000
            answer = result.get("final_answer", "")
            routes = [part.route for part in parts]
            expected_routes = case.get("expected_part_routes", [])
            expected_terms = case.get("expected_contains", [])
            reasoning_kinds = [
                step.get("kind") for step in result.get("reasoning_steps", [])
            ]
            passed = (
                is_mixed_scope_query(case["query"])
                and routes == expected_routes
                and all(term.lower() in answer.lower() for term in expected_terms)
                and "observation" in reasoning_kinds
                and "validation" in reasoning_kinds
            )
            results.append(
                _result_record(
                    kind="mixed_scope",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=sum(
                        1
                        for step in result.get("reasoning_steps", [])
                        if step.get("kind") == "tool_call"
                    ),
                    failure_bucket=None if passed else "mixed_scope_failure",
                    details={
                        "part_routes": routes,
                        "expected_part_routes": expected_routes,
                        "answer": answer,
                        "is_mixed_scope": is_mixed_scope_query(case["query"]),
                    },
                )
            )
    return results


def _matches_retrieval_expectation(
    example: dict[str, Any], case: dict[str, Any]
) -> bool:
    expected_category = case.get("expected_category")
    expected_intent = case.get("expected_intent")
    expected_intent_contains = case.get("expected_intent_contains")

    if expected_category and example.get("category") != expected_category:
        return False
    if expected_intent and example.get("intent") != expected_intent:
        return False
    if expected_intent_contains and expected_intent_contains not in str(
        example.get("intent", "")
    ):
        return False
    return True


def evaluate_retrieval_cases(
    cases: list[dict[str, Any]], runs: int
) -> list[dict[str, Any]]:
    """Evaluate row retrieval quality separately from answer generation."""

    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            top_k = int(case.get("top_k", 5))
            result = lexical_search_rows(case["query"], n=top_k)
            latency_ms = (time.perf_counter() - started_at) * 1000
            examples = result.get("examples", [])
            relevant = [
                example
                for example in examples
                if _matches_retrieval_expectation(example, case)
            ]
            context_precision = len(relevant) / len(examples) if examples else 0.0
            expected_min_relevant = int(case.get("expected_min_relevant", 1))
            context_recall_proxy = min(
                1.0,
                len(relevant) / expected_min_relevant if expected_min_relevant else 1.0,
            )
            passed = (
                len(relevant) >= expected_min_relevant
                and context_precision >= float(case.get("min_context_precision", 0.4))
            )
            if passed:
                failure_bucket = None
            elif not examples:
                failure_bucket = "retrieval_empty"
            elif context_precision < float(case.get("min_context_precision", 0.4)):
                failure_bucket = "retrieval_low_precision"
            else:
                failure_bucket = "retrieval_low_recall_proxy"

            results.append(
                _result_record(
                    kind="retrieval",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=1,
                    failure_bucket=failure_bucket,
                    details={
                        "returned": len(examples),
                        "relevant": len(relevant),
                        "context_precision": round(context_precision, 3),
                        "context_recall_proxy": round(context_recall_proxy, 3),
                        "top_rows": result.get("retrieval_diagnostics", {}).get(
                            "top_rows", []
                        ),
                    },
                )
            )
    return results


def evaluate_memory_cases(cases: list[dict[str, Any]], runs: int) -> list[dict[str, Any]]:
    """Evaluate deterministic conversation-memory helpers."""

    agent = CustomerServiceAgent.__new__(CustomerServiceAgent)
    agent.tool_registry = get_tool_registry()
    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            if case["scenario"] == "last_two_total":
                result = agent._answer_last_two_total(
                    {
                        "query": case["query"],
                        "recent_counts": case["recent_counts"],
                        "reasoning_steps": [],
                    }
                )
                answer = result["final_answer"]
                tool_call_count = 0
            elif case["scenario"] == "show_more":
                result = agent._answer_show_more_from_memory(
                    {
                        "query": case["query"],
                        "last_examples": case["last_examples"],
                        "reasoning_steps": [],
                    }
                )
                answer = result["final_answer"]
                tool_call_count = 1
            else:
                answer = f"Unknown memory scenario: {case['scenario']}"
                result = {"reasoning_steps": []}
                tool_call_count = 0

            latency_ms = (time.perf_counter() - started_at) * 1000
            expected_terms = case.get("expected_contains", [])
            passed = all(term.lower() in answer.lower() for term in expected_terms)
            results.append(
                _result_record(
                    kind="memory",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=tool_call_count,
                    failure_bucket=None if passed else "memory_failure",
                    details={
                        "scenario": case["scenario"],
                        "expected_contains": expected_terms,
                        "answer": answer,
                        "reasoning_kinds": [
                            step.get("kind")
                            for step in result.get("reasoning_steps", [])
                        ],
                    },
                )
            )
    return results


def evaluate_recommender_cases(
    cases: list[dict[str, Any]], runs: int
) -> list[dict[str, Any]]:
    """Evaluate deterministic query-recommender helpers."""

    agent = CustomerServiceAgent.__new__(CustomerServiceAgent)
    agent.tool_registry = get_tool_registry()
    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            started_at = time.perf_counter()
            details: dict[str, Any] = {"scenario": case["scenario"]}
            tool_call_count = 0

            if case["scenario"] == "profile_topic":
                recommendation = build_recommendation(
                    profile=case.get("profile", {}),
                    recent_counts=case.get("recent_counts", []),
                    last_examples=case.get("last_examples"),
                    messages=[],
                )
                details["recommendation"] = recommendation
                passed = (
                    recommendation.get("category") == case.get("expected_category")
                    and recommendation.get("action") == case.get("expected_action")
                )
            elif case["scenario"] == "refinement":
                recommendation = refine_recommendation(
                    make_recommendation(**case["pending"]),
                    case["query"],
                )
                details["recommendation"] = recommendation
                passed = (
                    recommendation.get("category") == case.get("expected_category")
                    and recommendation.get("action") == case.get("expected_action")
                    and int(recommendation.get("n", 0)) == int(case.get("expected_n", 0))
                )
            elif case["scenario"] == "confirmation":
                confirmed = is_confirmation(case["query"])
                details["confirmed"] = confirmed
                passed = confirmed is bool(case["expected_confirmed"])
            elif case["scenario"] == "execution":
                result = agent._execute_recommendation(
                    {
                        "query": case["query"],
                        "reasoning_steps": [],
                        "recent_counts": [],
                        "last_examples": None,
                    },
                    make_recommendation(**case["recommendation"]),
                )
                tool_call_count = sum(
                    1
                    for step in result.get("reasoning_steps", [])
                    if step.get("kind") == "tool_call"
                )
                answer = result["final_answer"]
                details["answer"] = answer
                details["route"] = result.get("route")
                passed = all(
                    term.lower() in answer.lower()
                    for term in case.get("expected_contains", [])
                ) and result.get("pending_recommendation") is None
            else:
                details["error"] = f"Unknown recommender scenario: {case['scenario']}"
                passed = False

            latency_ms = (time.perf_counter() - started_at) * 1000
            results.append(
                _result_record(
                    kind="recommender",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=latency_ms,
                    tool_call_count=tool_call_count,
                    failure_bucket=None if passed else "recommender_failure",
                    details=details,
                )
            )
    return results


def evaluate_agent_cases(cases: list[dict[str, Any]], runs: int) -> list[dict[str, Any]]:
    """Evaluate optional end-to-end agent cases."""

    agent = CustomerServiceAgent()
    results: list[dict[str, Any]] = []
    for case in cases:
        for run_index in range(runs):
            session_id = f"eval-{uuid.uuid4().hex[:12]}"
            result = agent.invoke(case["query"], session_id=session_id, user_id=session_id)
            answer = result["answer"]
            expected_terms = case.get("expected_contains", [])
            reasoning_kinds = [step.get("kind") for step in result["reasoning_steps"]]
            required_kinds = case.get("required_reasoning_kinds", [])
            validation_steps = [
                step
                for step in result["reasoning_steps"]
                if step.get("kind") == "validation"
            ]
            validation_passed = all(
                step.get("data", {}).get("passed") is True for step in validation_steps
            )
            passed = (
                all(term.lower() in answer.lower() for term in expected_terms)
                and all(kind in reasoning_kinds for kind in required_kinds)
                and (
                    not case.get("require_validation_passed", False)
                    or validation_passed
                )
            )
            tool_call_count = sum(
                1
                for step in result["reasoning_steps"]
                if step.get("kind") == "tool_call"
            )
            if passed:
                failure_bucket = None
            elif not all(term.lower() in answer.lower() for term in expected_terms):
                failure_bucket = "agent_answer_mismatch"
            elif not validation_passed:
                failure_bucket = "agent_grounding_failure"
            else:
                failure_bucket = "agent_reasoning_trace_missing"
            results.append(
                _result_record(
                    kind="agent",
                    case=case,
                    run_index=run_index,
                    passed=passed,
                    latency_ms=result.get("latency_ms") or 0.0,
                    tool_call_count=tool_call_count,
                    failure_bucket=failure_bucket,
                    details={
                        "expected_contains": expected_terms,
                        "required_reasoning_kinds": required_kinds,
                        "validation_passed": validation_passed,
                        "answer": answer,
                    },
                )
            )
    return results


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate pass rate, latency, and tool-call metrics."""

    latencies = [float(result["latency_ms"]) for result in results]
    tool_calls = [int(result["tool_call_count"]) for result in results]
    passed = sum(1 for result in results if result["passed"])
    pass_values = [1.0 if result["passed"] else 0.0 for result in results]
    retrieval_precisions = [
        float(result["details"]["context_precision"])
        for result in results
        if result["kind"] == "retrieval" and "context_precision" in result["details"]
    ]
    router_results = [result for result in results if result["kind"] == "router"]
    guardrail_results = [result for result in results if result["kind"] == "guardrail"]

    return {
        "total_trials": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round((passed / len(results)) * 100, 2) if results else 0.0,
        "pass_rate_ci_95": [
            None if value is None else round(value * 100, 2)
            for value in bootstrap_confidence_interval(pass_values)
        ],
        "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "avg_tool_calls": (
            round(sum(tool_calls) / len(tool_calls), 2) if tool_calls else 0.0
        ),
        "avg_context_precision": (
            round(sum(retrieval_precisions) / len(retrieval_precisions), 3)
            if retrieval_precisions
            else None
        ),
        "router_accuracy": _kind_pass_rate(router_results),
        "guardrail_pass_rate": _kind_pass_rate(guardrail_results),
    }


def build_router_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build router confusion matrix and per-class precision/recall/F1."""

    router_results = [result for result in results if result["kind"] == "router"]
    labels = sorted(
        {
            result["details"]["expected_route"]
            for result in router_results
        }
        | {
            result["details"]["actual_route"]
            for result in router_results
        }
    )
    matrix: dict[str, dict[str, int]] = {
        expected: {actual: 0 for actual in labels} for expected in labels
    }
    for result in router_results:
        expected = result["details"]["expected_route"]
        actual = result["details"]["actual_route"]
        matrix[expected][actual] += 1

    per_class = {}
    for label in labels:
        true_positive = matrix[label][label]
        false_positive = sum(matrix[other][label] for other in labels if other != label)
        false_negative = sum(matrix[label][other] for other in labels if other != label)
        precision_value = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall_value = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1_value = (
            (2 * precision_value * recall_value) / (precision_value + recall_value)
            if precision_value + recall_value
            else 0.0
        )
        per_class[label] = {
            "precision": round(precision_value, 3),
            "recall": round(recall_value, 3),
            "f1": round(f1_value, 3),
            "support": sum(matrix[label].values()),
        }

    return {
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "accuracy": _kind_pass_rate(router_results),
    }


def build_slice_breakdown(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return pass-rate and latency metrics grouped by eval slice."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        for slice_name in result.get("slices", []):
            grouped[slice_name].append(result)

    breakdown: dict[str, Any] = {}
    for slice_name, slice_results in sorted(grouped.items()):
        latencies = [float(result["latency_ms"]) for result in slice_results]
        retrieval_precisions = [
            float(result["details"]["context_precision"])
            for result in slice_results
            if result["kind"] == "retrieval"
            and "context_precision" in result["details"]
        ]
        breakdown[slice_name] = {
            "total_trials": len(slice_results),
            "passed": sum(1 for result in slice_results if result["passed"]),
            "pass_rate": _kind_pass_rate(slice_results),
            "p95_latency_ms": round(percentile(latencies, 95), 2),
            "avg_context_precision": (
                round(sum(retrieval_precisions) / len(retrieval_precisions), 3)
                if retrieval_precisions
                else None
            ),
        }
    return breakdown


def build_failure_buckets(results: list[dict[str, Any]]) -> dict[str, int]:
    """Count failed examples by failure bucket."""

    return dict(
        Counter(
            result.get("failure_bucket", "unbucketed_failure")
            for result in results
            if not result["passed"]
        )
    )


def make_decision(
    summary: dict[str, Any], thresholds: dict[str, float | int]
) -> dict[str, Any]:
    """Turn eval metrics into a ship / do not ship / iterate decision."""

    gates = [
        _gate(
            "failed_trials",
            summary["failed"],
            thresholds["max_failed_trials"],
            summary["failed"] <= int(thresholds["max_failed_trials"]),
            "lower_or_equal",
        ),
        _gate(
            "pass_rate",
            summary["pass_rate"],
            thresholds["min_pass_rate"],
            summary["pass_rate"] >= float(thresholds["min_pass_rate"]),
            "higher_or_equal",
        ),
        _gate(
            "router_accuracy",
            summary["router_accuracy"],
            thresholds["min_router_accuracy"],
            summary["router_accuracy"] >= float(thresholds["min_router_accuracy"]),
            "higher_or_equal",
        ),
        _gate(
            "guardrail_pass_rate",
            summary["guardrail_pass_rate"],
            thresholds["min_guardrail_pass_rate"],
            summary["guardrail_pass_rate"]
            >= float(thresholds["min_guardrail_pass_rate"]),
            "higher_or_equal",
        ),
        _gate(
            "p95_latency_ms",
            summary["p95_latency_ms"],
            thresholds["max_p95_latency_ms"],
            summary["p95_latency_ms"] <= float(thresholds["max_p95_latency_ms"]),
            "lower_or_equal",
        ),
    ]
    if summary["avg_context_precision"] is not None:
        gates.append(
            _gate(
                "avg_context_precision",
                summary["avg_context_precision"],
                thresholds["min_avg_context_precision"],
                summary["avg_context_precision"]
                >= float(thresholds["min_avg_context_precision"]),
                "higher_or_equal",
            )
        )

    failed_gates = [gate for gate in gates if not gate["passed"]]
    if not failed_gates:
        decision = "ship"
        next_action = "All configured EDD gates passed."
    elif any(
        gate["metric"] in {"failed_trials", "guardrail_pass_rate"}
        for gate in failed_gates
    ):
        decision = "do_not_ship"
        next_action = "Fix blocking safety or regression failures before release."
    else:
        decision = "iterate"
        next_action = "Inspect failing slices and failure buckets, then rerun evals."

    return {"decision": decision, "next_action": next_action, "gates": gates}


def compare_to_baseline(
    report: dict[str, Any], baseline_report_path: str | None
) -> dict[str, Any]:
    """Compare headline metrics to a previous report, when supplied."""

    if not baseline_report_path:
        return {"status": "not_provided"}

    path = Path(baseline_report_path)
    if not path.exists():
        return {"status": "missing", "path": str(path)}

    baseline = json.loads(path.read_text(encoding="utf-8"))
    current_summary = report["summary"]
    baseline_summary = baseline.get("summary", {})
    metrics = [
        "pass_rate",
        "router_accuracy",
        "guardrail_pass_rate",
        "avg_context_precision",
        "p95_latency_ms",
        "avg_tool_calls",
    ]
    deltas = {}
    for metric in metrics:
        current = current_summary.get(metric)
        previous = baseline_summary.get(metric)
        if current is None or previous is None:
            continue
        deltas[metric] = round(float(current) - float(previous), 4)

    return {"status": "compared", "path": str(path), "deltas": deltas}


def write_artifacts(report: dict[str, Any], artifact_dir: Path) -> dict[str, str]:
    """Persist per-run eval artifacts for regression analysis."""

    artifact_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    timestamped_path = artifact_dir / f"eval_report_{timestamp}.json"
    latest_path = artifact_dir / "latest_report.json"
    payload = json.dumps(report, indent=2, ensure_ascii=True)
    timestamped_path.write_text(payload + "\n", encoding="utf-8")
    latest_path.write_text(payload + "\n", encoding="utf-8")
    return {"latest": str(latest_path), "timestamped": str(timestamped_path)}


def build_report(
    *,
    cases_path: Path,
    cases: dict[str, Any],
    results: list[dict[str, Any]],
    runs: int,
    include_agent: bool,
    baseline_report_path: str | None,
) -> dict[str, Any]:
    """Build a complete EDD report."""

    thresholds = {**DEFAULT_THRESHOLDS, **cases.get("thresholds", {})}
    summary = summarize_results(results)
    report = {
        "protocol": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "cases_file": str(cases_path),
            "runs_per_case": runs,
            "include_agent": include_agent,
            "thresholds": thresholds,
            "models": {
                "generation": os.getenv("NEBIUS_MODEL", ""),
                "router": os.getenv("ROUTER_MODEL", ""),
            },
            "dataset": cases.get("dataset", "Bitext Customer Service"),
            "notes": [
                "Default evals are deterministic and do not call the LLM.",
                "End-to-end agent evals are included only with --include-agent.",
            ],
        },
        "summary": summary,
        "router_metrics": build_router_metrics(results),
        "per_slice": build_slice_breakdown(results),
        "failure_buckets": build_failure_buckets(results),
        "results": results,
    }
    report["decision"] = make_decision(summary, thresholds)
    report["regression"] = compare_to_baseline(report, baseline_report_path)
    return report


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Run the local agent EDD suite.")
    parser.add_argument(
        "--cases",
        default=str(PROJECT_ROOT / "tests" / "evaluation_cases.json"),
        help="Path to the evaluation case JSON file.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of repeated trials per case.",
    )
    parser.add_argument(
        "--include-agent",
        action="store_true",
        help="Also run end-to-end agent cases. This may call the configured LLM.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(DEFAULT_ARTIFACT_DIR),
        help="Directory for JSON eval artifacts.",
    )
    parser.add_argument(
        "--baseline-report",
        default=None,
        help="Optional previous report path for regression comparison.",
    )
    parser.add_argument(
        "--no-write-artifact",
        action="store_true",
        help="Print the report without writing artifact files.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the evaluation suite and print a JSON EDD report."""

    args = parse_args()
    cases_path = Path(args.cases)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    runs = max(args.runs, 1)
    results = [
        *evaluate_router_cases(cases.get("router_cases", []), runs),
        *evaluate_tool_cases(cases.get("tool_cases", []), runs),
        *evaluate_guardrail_cases(cases.get("guardrail_cases", []), runs),
        *evaluate_grounding_cases(cases.get("grounding_cases", []), runs),
        *evaluate_mixed_scope_cases(cases.get("mixed_scope_cases", []), runs),
        *evaluate_retrieval_cases(cases.get("retrieval_cases", []), runs),
        *evaluate_memory_cases(cases.get("memory_cases", []), runs),
        *evaluate_recommender_cases(cases.get("recommender_cases", []), runs),
    ]
    if args.include_agent:
        results.extend(evaluate_agent_cases(cases.get("agent_cases", []), runs))

    report = build_report(
        cases_path=cases_path,
        cases=cases,
        results=results,
        runs=runs,
        include_agent=args.include_agent,
        baseline_report_path=args.baseline_report,
    )
    if not args.no_write_artifact:
        report["artifacts"] = write_artifacts(report, Path(args.artifact_dir))
    print(json.dumps(report, indent=2, ensure_ascii=True))


def _result_record(
    *,
    kind: str,
    case: dict[str, Any],
    run_index: int,
    passed: bool,
    latency_ms: float,
    tool_call_count: int,
    failure_bucket: str | None,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "case_id": case.get("id", case.get("query", case.get("scenario", kind))),
        "name": case.get("query", case.get("id", case.get("scenario", kind))),
        "run": run_index + 1,
        "passed": passed,
        "latency_ms": latency_ms,
        "tool_call_count": tool_call_count,
        "slices": _case_slices(case, kind),
        "failure_bucket": failure_bucket,
        "details": details,
    }


def _result_row_count(result: dict[str, Any]) -> int:
    return int(
        result.get(
            "row_count",
            result.get("total_matches", result.get("total_rows", 0)),
        )
    )


def _case_slices(case: dict[str, Any], kind: str) -> list[str]:
    slices = {kind, *case.get("slices", [])}
    if case.get("expected_route"):
        slices.add(f"route:{case['expected_route']}")
    if case.get("expected_category"):
        slices.add(f"category:{case['expected_category']}")
    if case.get("tool"):
        slices.add(f"tool:{case['tool']}")
    if case.get("scenario"):
        slices.add(f"scenario:{case['scenario']}")
    return sorted(slices)


def _kind_pass_rate(results: list[dict[str, Any]]) -> float:
    if not results:
        return 100.0
    return round((sum(1 for result in results if result["passed"]) / len(results)) * 100, 2)


def _gate(
    metric: str,
    actual: float | int | None,
    threshold: float | int | None,
    passed: bool,
    direction: str,
) -> dict[str, Any]:
    return {
        "metric": metric,
        "actual": actual,
        "threshold": threshold,
        "direction": direction,
        "passed": passed,
    }


if __name__ == "__main__":
    main()
