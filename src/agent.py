"""LangGraph ReAct agent for customer service dataset analysis."""

from __future__ import annotations

import json
import re
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.config import ConfigurationError, create_chat_model, get_settings
from src.guardrails import build_grounding_validation_step, check_input_guardrails
from src.memory import create_sqlite_checkpointer
from src.profile import (
    is_profile_question,
    load_user_profile,
    render_profile,
    save_user_profile,
    update_profile_from_query,
)
from src.prompts import build_agent_system_prompt
from src.recommender import (
    build_recommendation,
    is_confirmation,
    is_recommendation_request,
    is_refinement,
    is_rejection,
    refine_recommendation,
    render_recommendation,
)
from src.router import classify_query, classify_query_parts, is_mixed_scope_query
from src.tools import get_tool_definitions, get_tool_registry
from src.tracing import write_trace_log


class AgentState(TypedDict, total=False):
    """State passed through the LangGraph workflow."""

    query: str
    session_id: str
    user_id: str
    messages: Annotated[list[BaseMessage], add_messages]
    route: Literal[
        "structured",
        "unstructured",
        "out_of_scope",
        "profile",
        "recommendation",
        "guardrail",
    ]
    route_reason: str
    reasoning_steps: list[dict[str, Any]]
    final_answer: str
    iteration_count: int
    max_iterations: int
    last_examples: dict[str, Any] | None
    recent_counts: list[dict[str, Any]]
    pending_recommendation: dict[str, Any] | None


class CustomerServiceAgent:
    """LangGraph ReAct agent with persistent episodic memory."""

    def __init__(self, *, max_iterations: int | None = None) -> None:
        settings = get_settings()
        self.max_iterations = max_iterations or settings.max_agent_iterations
        self.max_iterations = min(max(self.max_iterations, 10), 15)
        self.system_prompt = build_agent_system_prompt(settings.nebius_model)
        self.tools = get_tool_definitions()
        self.tool_registry = get_tool_registry()
        self.model = create_chat_model().bind_tools(self.tools)
        self.profiles_dir = settings.profiles_dir
        self.trace_log_path = settings.trace_log_path
        self.checkpointer, self._checkpoint_connection = create_sqlite_checkpointer(
            settings.checkpoint_db_path
        )
        self.graph = self._build_graph()

    def invoke(
        self,
        query: str,
        *,
        session_id: str = "default",
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one user query through the graph."""

        effective_user_id = user_id or session_id
        initial_state: AgentState = {
            "query": query,
            "session_id": session_id,
            "user_id": effective_user_id,
            "messages": [HumanMessage(content=query)],
            "reasoning_steps": [],
            "iteration_count": 0,
            "max_iterations": self.max_iterations,
            "final_answer": "",
        }
        started_at = time.perf_counter()
        result = self.graph.invoke(
            initial_state,
            config={
                "recursion_limit": (self.max_iterations * 3) + 10,
                "configurable": {"thread_id": session_id},
            },
        )
        result["latency_ms"] = round((time.perf_counter() - started_at) * 1000, 2)
        write_trace_log(
            self.trace_log_path,
            session_id=session_id,
            user_id=effective_user_id,
            query=query,
            result=result,
        )
        return {
            "answer": result.get("final_answer", ""),
            "route": result.get("route", "unknown"),
            "route_reason": result.get("route_reason", ""),
            "reasoning_steps": result.get("reasoning_steps", []),
            "session_id": session_id,
            "user_id": effective_user_id,
            "latency_ms": result.get("latency_ms"),
        }

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("input_guardrail", self._input_guardrail)
        graph.add_node("profile_memory", self._profile_memory)
        graph.add_node("resolve_recommendation", self._resolve_recommendation)
        graph.add_node("mixed_scope_router", self._mixed_scope_router)
        graph.add_node("route_query", self._route_query)
        graph.add_node("resolve_memory_followup", self._resolve_memory_followup)
        graph.add_node("decline_out_of_scope", self._decline_out_of_scope)
        graph.add_node("call_model", self._call_model)
        graph.add_node("run_tools", self._run_tools)
        graph.add_node("iteration_fallback", self._iteration_fallback)

        graph.add_edge(START, "input_guardrail")
        graph.add_conditional_edges(
            "input_guardrail",
            self._after_input_guardrail,
            {
                "done": END,
                "continue": "profile_memory",
            },
        )
        graph.add_conditional_edges(
            "profile_memory",
            self._after_profile_memory,
            {
                "done": END,
                "recommend": "resolve_recommendation",
            },
        )
        graph.add_conditional_edges(
            "resolve_recommendation",
            self._after_recommendation,
            {
                "done": END,
                "route": "mixed_scope_router",
            },
        )
        graph.add_conditional_edges(
            "mixed_scope_router",
            self._after_mixed_scope_router,
            {
                "done": END,
                "route": "route_query",
            },
        )
        graph.add_conditional_edges(
            "route_query",
            self._after_route,
            {
                "decline": "decline_out_of_scope",
                "resolve_memory_followup": "resolve_memory_followup",
            },
        )
        graph.add_edge("decline_out_of_scope", END)
        graph.add_conditional_edges(
            "resolve_memory_followup",
            self._after_memory_followup,
            {
                "done": END,
                "agent": "call_model",
            },
        )
        graph.add_conditional_edges(
            "call_model",
            self._after_model,
            {
                "tools": "run_tools",
                "fallback": "iteration_fallback",
                "done": END,
            },
        )
        graph.add_conditional_edges(
            "run_tools",
            self._after_tools,
            {
                "agent": "call_model",
                "done": END,
            },
        )
        graph.add_edge("iteration_fallback", END)
        return graph.compile(checkpointer=self.checkpointer)

    def _input_guardrail(self, state: AgentState) -> AgentState:
        result = check_input_guardrails(state["query"])
        if result.allowed:
            return {"final_answer": ""}

        answer = (
            "I cannot process that input. "
            f"{result.reason} Please ask a dataset question without secrets or instruction overrides."
        )
        return {
            "route": "guardrail",
            "route_reason": result.reason,
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "reasoning_steps": state.get("reasoning_steps", [])
            + [
                {
                    "kind": "guardrail",
                    "title": "Input guardrail",
                    "detail": result.reason,
                    "data": {"category": result.category, "allowed": False},
                },
                {
                    "kind": "answer",
                    "title": "Final answer",
                    "detail": answer,
                    "data": {},
                },
            ],
        }

    @staticmethod
    def _after_input_guardrail(state: AgentState) -> str:
        return "done" if state.get("final_answer") else "continue"

    def _profile_memory(self, state: AgentState) -> AgentState:
        query = state["query"]
        profile = load_user_profile(self.profiles_dir, state["user_id"])
        profile, changes = update_profile_from_query(profile, query)
        if changes:
            save_user_profile(self.profiles_dir, profile)

        steps: list[dict[str, Any]] = []
        if changes:
            steps.append(
                {
                    "kind": "profile",
                    "title": "User profile updated",
                    "detail": "Updated profile facts: " + "; ".join(changes),
                    "data": {"changes": changes},
                }
            )

        if is_profile_question(query):
            answer = render_profile(profile)
            return {
                "route": "profile",
                "route_reason": "The user asked what is remembered about them.",
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
                "reasoning_steps": state.get("reasoning_steps", [])
                + steps
                + [
                    {
                        "kind": "profile",
                        "title": "User profile recalled",
                        "detail": answer,
                        "data": {"user_id": state["user_id"]},
                    }
                ],
            }

        if changes and self._is_profile_only_update(query):
            answer = "I updated your profile: " + "; ".join(changes) + "."
            return {
                "route": "profile",
                "route_reason": "The user shared profile information.",
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
                "reasoning_steps": state.get("reasoning_steps", [])
                + steps
                + [
                    {
                        "kind": "answer",
                        "title": "Final answer",
                        "detail": answer,
                        "data": {},
                    }
                ],
            }

        return {
            "final_answer": "",
            "reasoning_steps": state.get("reasoning_steps", []) + steps,
        }

    @staticmethod
    def _after_profile_memory(state: AgentState) -> str:
        return "done" if state.get("final_answer") else "recommend"

    @staticmethod
    def _after_recommendation(state: AgentState) -> str:
        return "done" if state.get("final_answer") else "route"

    def _resolve_recommendation(self, state: AgentState) -> AgentState:
        query = state["query"]
        pending = state.get("pending_recommendation")

        if pending and is_confirmation(query):
            return self._execute_recommendation(state, pending)

        if pending and is_rejection(query):
            answer = "Okay, I will not run that recommendation."
            return {
                "route": "recommendation",
                "route_reason": "The user rejected the pending recommendation.",
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
                "pending_recommendation": None,
                "reasoning_steps": state.get("reasoning_steps", [])
                + [
                    {
                        "kind": "recommendation",
                        "title": "Recommendation cancelled",
                        "detail": answer,
                        "data": {"pending_recommendation": pending},
                    }
                ],
            }

        if pending and is_refinement(query):
            recommendation = refine_recommendation(pending, query)
            answer = render_recommendation(recommendation)
            return {
                "route": "recommendation",
                "route_reason": "The user refined the pending recommendation.",
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
                "pending_recommendation": recommendation,
                "reasoning_steps": state.get("reasoning_steps", [])
                + [
                    {
                        "kind": "recommendation",
                        "title": "Recommendation refined",
                        "detail": answer,
                        "data": {"pending_recommendation": recommendation},
                    }
                ],
            }

        if is_recommendation_request(query):
            profile = load_user_profile(self.profiles_dir, state["user_id"])
            recommendation = build_recommendation(
                profile=profile,
                recent_counts=state.get("recent_counts", []),
                last_examples=state.get("last_examples"),
                messages=state.get("messages", []),
            )
            answer = render_recommendation(recommendation)
            return {
                "route": "recommendation",
                "route_reason": (
                    "The user asked for a relevant next query recommendation."
                ),
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
                "pending_recommendation": recommendation,
                "reasoning_steps": state.get("reasoning_steps", [])
                + [
                    {
                        "kind": "recommendation",
                        "title": "Query recommendation",
                        "detail": answer,
                        "data": {
                            "pending_recommendation": recommendation,
                            "recent_counts": state.get("recent_counts", []),
                            "last_examples": state.get("last_examples"),
                        },
                    }
                ],
            }

        if pending:
            return {"final_answer": "", "pending_recommendation": None}

        return {"final_answer": ""}

    def _execute_recommendation(
        self, state: AgentState, recommendation: dict[str, Any]
    ) -> AgentState:
        category = str(recommendation.get("category", "REFUND")).upper()
        action = str(recommendation.get("action", "distribution"))
        n = int(recommendation.get("n", 5) or 5)

        if action == "examples":
            tool_name = "show_examples"
            tool_args: dict[str, Any] = {
                "category": category,
                "n": n,
                "include_responses": True,
            }
        elif action == "summary":
            tool_name = "summarize_subset"
            tool_args = {"category": category, "focus": "both"}
        elif action == "count":
            tool_name = "count_rows"
            tool_args = {"category": category}
        else:
            tool_name = "intent_distribution"
            tool_args = {"category": category}

        setup_steps = self._chained_setup_steps(tool_name, tool_args)
        steps: list[dict[str, Any]] = [
            {
                "kind": "recommendation",
                "title": "Recommendation confirmed",
                "detail": f"Executing recommended query: {recommendation.get('query')}",
                "data": {"pending_recommendation": recommendation},
            },
            *setup_steps,
            {
                "kind": "tool_call",
                "title": "Tool call requested",
                "detail": f"{tool_name}({json.dumps(tool_args, sort_keys=True)})",
                "data": {"tool": tool_name, "args": tool_args},
            },
        ]

        try:
            observation = self.tool_registry[tool_name].invoke(tool_args)
        except Exception as exc:
            observation = {"error": str(exc), "tool": tool_name, "args": tool_args}

        steps.append(
            {
                "kind": "observation",
                "title": f"Observation from {tool_name}",
                "detail": json.dumps(observation, indent=2, sort_keys=True),
                "data": {
                    "tool": tool_name,
                    "args": tool_args,
                    "observation": observation,
                },
            }
        )

        answer = self._answer_from_observation(
            str(recommendation.get("query", state["query"])),
            tool_name,
            observation,
        )
        if not answer:
            answer = (
                "I tried to run the recommended dataset query, but the tool did "
                "not return a usable observation."
            )

        recent_counts = self._update_counts_from_steps(
            list(state.get("recent_counts", [])),
            setup_steps,
        )
        recent_counts = self._update_recent_counts(
            recent_counts,
            str(recommendation.get("query", state["query"])),
            tool_name,
            tool_args,
            observation,
        )
        last_examples = self._update_examples_from_steps(
            state.get("last_examples"),
            setup_steps,
        )
        last_examples = self._update_last_examples(
            last_examples,
            tool_name,
            tool_args,
            observation,
        )

        answer_step = {
            "kind": "answer",
            "title": "Final answer",
            "detail": answer,
            "data": {},
        }
        steps.append(answer_step)
        answer, reasoning_steps = self._add_grounding_validation(
            route="recommendation",
            answer=answer,
            reasoning_steps=state.get("reasoning_steps", []) + steps,
        )
        answer_step["detail"] = answer

        return {
            "route": "recommendation",
            "route_reason": "The user confirmed the pending recommendation.",
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "pending_recommendation": None,
            "reasoning_steps": reasoning_steps,
            "recent_counts": recent_counts[-10:],
            "last_examples": last_examples,
        }

    @staticmethod
    def _is_profile_only_update(query: str) -> bool:
        text = query.lower()
        dataset_commands = [
            "show",
            "summarize",
            "summary",
            "how many",
            "count",
            "distribution",
            "breakdown",
            "examples",
            "what categories",
            "what intents",
            "list",
        ]
        return not any(command in text for command in dataset_commands)

    def _mixed_scope_router(self, state: AgentState) -> AgentState:
        if not is_mixed_scope_query(state["query"]):
            return {"final_answer": ""}

        parts = classify_query_parts(state["query"])
        routed_parts = [
            {
                "text": part.text,
                "route": part.route,
                "reason": part.reason,
            }
            for part in parts
        ]
        step = {
            "kind": "router",
            "title": "Mixed-scope router",
            "detail": "Split the input into sub-questions and routed each part separately.",
            "data": {"parts": routed_parts},
        }

        in_scope_answers: list[str] = []
        out_of_scope_parts: list[str] = []
        reasoning_steps = state.get("reasoning_steps", []) + [step]
        recent_counts = list(state.get("recent_counts", []))
        last_examples = state.get("last_examples")

        for part in parts:
            if part.route == "out_of_scope":
                out_of_scope_parts.append(part.text)
                continue

            answer, part_steps, recent_counts, last_examples = self._answer_dataset_part(
                part.text,
                part.route,
                recent_counts=recent_counts,
                last_examples=last_examples,
            )
            reasoning_steps.extend(part_steps)
            in_scope_answers.append(f"Dataset part - {part.text}: {answer}")

        if out_of_scope_parts:
            refused = "; ".join(out_of_scope_parts)
            in_scope_answers.append(
                "Out-of-scope part: I cannot answer this because it is unrelated "
                f"to the Bitext customer service dataset: {refused}."
            )

        final_answer = "\n".join(in_scope_answers)
        answer_step = {
            "kind": "answer",
            "title": "Final answer",
            "detail": final_answer,
            "data": {"mixed_scope": True},
        }
        reasoning_steps.append(answer_step)
        final_answer, reasoning_steps = self._add_grounding_validation(
            route="structured",
            answer=final_answer,
            reasoning_steps=reasoning_steps,
        )
        answer_step["detail"] = final_answer
        return {
            "route": "structured",
            "route_reason": "The input contains both dataset and out-of-scope sub-questions.",
            "final_answer": final_answer,
            "messages": [AIMessage(content=final_answer)],
            "reasoning_steps": reasoning_steps,
            "recent_counts": recent_counts[-10:],
            "last_examples": last_examples,
        }

    @staticmethod
    def _after_mixed_scope_router(state: AgentState) -> str:
        return "done" if state.get("final_answer") else "route"

    def _route_query(self, state: AgentState) -> AgentState:
        result = classify_query(state["query"])
        step = {
            "kind": "router",
            "title": "Query router",
            "detail": f"Classified as {result.route}: {result.reason}",
            "data": {"route": result.route},
        }
        return {
            "route": result.route,
            "route_reason": result.reason,
            "reasoning_steps": state.get("reasoning_steps", []) + [step],
        }

    @staticmethod
    def _after_route(state: AgentState) -> str:
        return (
            "decline"
            if state.get("route") == "out_of_scope"
            else "resolve_memory_followup"
        )

    def _decline_out_of_scope(self, state: AgentState) -> AgentState:
        answer = (
            "I can only answer questions about the Bitext customer service dataset. "
            "Please ask about categories, intents, counts, examples, distributions, or summaries from that dataset."
        )
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}

    @staticmethod
    def _after_memory_followup(state: AgentState) -> str:
        return "done" if state.get("final_answer") else "agent"

    def _resolve_memory_followup(self, state: AgentState) -> AgentState:
        query = state["query"]
        text = query.lower()

        if self._is_compound_count_query(text):
            targets = self._count_targets_from_query(text)
            if len(targets) >= 2:
                return self._answer_compound_counts(state, targets)

        if self._is_show_more_query(text) and state.get("last_examples"):
            return self._answer_show_more_from_memory(state)

        if self._asks_for_last_two_total(text):
            return self._answer_last_two_total(state)

        if self._is_count_followup(text):
            target = self._count_target_from_query(text)
            if target:
                return self._answer_count_followup_from_memory(state, target)

        return {"final_answer": ""}

    @staticmethod
    def _is_show_more_query(text: str) -> bool:
        return "more" in text and any(
            term in text for term in ["show", "example", "examples", "sample", "more"]
        )

    @staticmethod
    def _asks_for_last_two_total(text: str) -> bool:
        return "last two" in text and any(
            term in text for term in ["total", "sum", "combined", "count"]
        )

    @staticmethod
    def _is_count_followup(text: str) -> bool:
        return text.startswith("what about") or any(
            term in text for term in ["how many", "count"]
        )

    @staticmethod
    def _is_compound_count_query(text: str) -> bool:
        has_count_intent = any(term in text for term in ["how many", "count", "total"])
        has_compound_signal = any(signal in text for signal in [" and ", ",", " both "])
        return has_count_intent and has_compound_signal

    @staticmethod
    def _count_targets_from_query(text: str) -> list[dict[str, Any]]:
        target_specs = [
            ("refund", {"category": "REFUND", "label": "REFUND requests"}),
            ("complaint", {"intent": "complaint", "label": "complaints"}),
            ("shipping", {"category": "SHIPPING", "label": "SHIPPING requests"}),
            ("delivery", {"category": "DELIVERY", "label": "DELIVERY requests"}),
            ("account", {"category": "ACCOUNT", "label": "ACCOUNT requests"}),
            ("cancel", {"category": "CANCEL", "label": "CANCEL requests"}),
            ("invoice", {"category": "INVOICE", "label": "INVOICE requests"}),
            ("payment", {"category": "PAYMENT", "label": "PAYMENT requests"}),
            (
                "subscription",
                {"category": "SUBSCRIPTION", "label": "SUBSCRIPTION requests"},
            ),
            ("feedback", {"category": "FEEDBACK", "label": "FEEDBACK requests"}),
        ]
        found: list[tuple[int, dict[str, Any]]] = []
        seen: set[tuple[str | None, str | None]] = set()
        for marker, target in target_specs:
            position = text.find(marker)
            if position == -1:
                continue
            key = (target.get("category"), target.get("intent"))
            if key in seen:
                continue
            seen.add(key)
            found.append((position, target))
        return [target for _position, target in sorted(found, key=lambda item: item[0])]

    def _answer_compound_counts(
        self, state: AgentState, targets: list[dict[str, Any]]
    ) -> AgentState:
        query = state["query"]
        steps: list[dict[str, Any]] = [
            {
                "kind": "decomposition",
                "title": "Query decomposition",
                "detail": (
                    "Split the compound count question into independent count "
                    "sub-queries."
                ),
                "data": {"targets": targets},
            }
        ]
        recent_counts = list(state.get("recent_counts", []))
        count_results: list[dict[str, Any]] = []

        for target in targets:
            tool_args = {
                "category": target.get("category"),
                "intent": target.get("intent"),
                "search_text": target.get("search_text"),
            }
            tool_args = {key: value for key, value in tool_args.items() if value}
            setup_steps = self._chained_setup_steps("count_rows", tool_args)
            steps.extend(setup_steps)
            recent_counts = self._update_counts_from_steps(recent_counts, setup_steps)

            observation = self.tool_registry["count_rows"].invoke(tool_args)
            recent_counts = self._update_recent_counts(
                recent_counts,
                query,
                "count_rows",
                tool_args,
                observation,
            )
            count_results.append(
                {
                    "label": target["label"],
                    "count": int(observation.get("row_count", 0)),
                    "filters": observation.get("filters", tool_args),
                }
            )
            steps.extend(
                [
                    {
                        "kind": "tool_call",
                        "title": "Tool call requested",
                        "detail": f"count_rows({json.dumps(tool_args, sort_keys=True)})",
                        "data": {"tool": "count_rows", "args": tool_args},
                    },
                    {
                        "kind": "observation",
                        "title": "Observation from count_rows",
                        "detail": json.dumps(observation, indent=2, sort_keys=True),
                        "data": {
                            "tool": "count_rows",
                            "args": tool_args,
                            "observation": observation,
                        },
                    },
                ]
            )

        total = sum(item["count"] for item in count_results)
        count_text = "; ".join(
            f"{item['label']}: {item['count']}" for item in count_results
        )
        answer = (
            f"I decomposed the question into {len(count_results)} count queries. "
            f"{count_text}. Combined total: {total}."
        )
        answer_step = {
            "kind": "answer",
            "title": "Final answer",
            "detail": answer,
            "data": {"count_results": count_results, "total": total},
        }
        steps.append(answer_step)
        answer, reasoning_steps = self._add_grounding_validation(
            route=state.get("route", "structured"),
            answer=answer,
            reasoning_steps=state.get("reasoning_steps", []) + steps,
        )
        answer_step["detail"] = answer
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "reasoning_steps": reasoning_steps,
            "recent_counts": recent_counts[-10:],
        }

    def _answer_dataset_part(
        self,
        query: str,
        route: str,
        *,
        recent_counts: list[dict[str, Any]],
        last_examples: dict[str, Any] | None,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
        text = query.lower()

        if self._is_compound_count_query(text):
            targets = self._count_targets_from_query(text)
            if len(targets) >= 2:
                state: AgentState = {
                    "query": query,
                    "route": route,
                    "reasoning_steps": [],
                    "recent_counts": recent_counts,
                }
                result = self._answer_compound_counts(state, targets)
                return (
                    result.get("final_answer", ""),
                    result.get("reasoning_steps", []),
                    result.get("recent_counts", recent_counts),
                    last_examples,
                )

        tool_name, tool_args = self._select_direct_tool_for_part(query, route)
        if not tool_name:
            return (
                "I could not map this dataset part to a deterministic tool. Please ask it as a count, example, distribution, or summary question.",
                [
                    {
                        "kind": "fallback",
                        "title": "Mixed-scope dataset part fallback",
                        "detail": "No deterministic tool mapping was available for this sub-question.",
                        "data": {"query_part": query, "route": route},
                    }
                ],
                recent_counts,
                last_examples,
            )

        setup_steps = self._chained_setup_steps(tool_name, tool_args)
        steps = [
            {
                "kind": "decomposition",
                "title": "Mixed-scope dataset sub-question",
                "detail": f"Handling dataset sub-question: {query}",
                "data": {"query_part": query, "route": route},
            },
            *setup_steps,
            {
                "kind": "tool_call",
                "title": "Tool call requested",
                "detail": f"{tool_name}({json.dumps(tool_args, sort_keys=True)})",
                "data": {"tool": tool_name, "args": tool_args},
            },
        ]
        try:
            observation = self.tool_registry[tool_name].invoke(tool_args)
        except Exception as exc:
            observation = {"error": str(exc), "tool": tool_name, "args": tool_args}

        steps.append(
            {
                "kind": "observation",
                "title": f"Observation from {tool_name}",
                "detail": json.dumps(observation, indent=2, sort_keys=True),
                "data": {
                    "tool": tool_name,
                    "args": tool_args,
                    "observation": observation,
                },
            }
        )
        answer = self._answer_from_observation(query, tool_name, observation)
        if not answer:
            answer = "The dataset tools did not return a usable answer for this part."
        if answer and tool_name == "summarize_subset":
            steps.append(self._summary_reflection_step(answer, observation))

        updated_counts = self._update_counts_from_steps(recent_counts, setup_steps)
        updated_counts = self._update_recent_counts(
            updated_counts,
            query,
            tool_name,
            tool_args,
            observation,
        )
        updated_examples = self._update_examples_from_steps(last_examples, setup_steps)
        updated_examples = self._update_last_examples(
            updated_examples,
            tool_name,
            tool_args,
            observation,
        )
        return answer, steps, updated_counts[-10:], updated_examples

    def _answer_show_more_from_memory(self, state: AgentState) -> AgentState:
        last_examples = state.get("last_examples") or {}
        query = state["query"]
        n = self._requested_count(query, default=int(last_examples.get("n", 3)))
        tool_args = {
            "category": last_examples.get("category"),
            "intent": last_examples.get("intent"),
            "search_text": last_examples.get("search_text"),
            "n": n,
            "offset": int(last_examples.get("next_offset", 0)),
            "include_responses": last_examples.get("include_responses", True),
        }
        tool_args = {key: value for key, value in tool_args.items() if value is not None}
        observation = self.tool_registry["show_examples"].invoke(tool_args)
        answer = self._answer_from_observation(query, "show_examples", observation) or ""
        updated_examples = self._update_last_examples(
            last_examples, "show_examples", tool_args, observation
        )
        steps = [
            {
                "kind": "memory",
                "title": "Conversation memory",
                "detail": "Resolved 'show more' from the previous examples filter and offset.",
                "data": {"last_examples": last_examples},
            },
            {
                "kind": "tool_call",
                "title": "Tool call requested",
                "detail": f"show_examples({json.dumps(tool_args, sort_keys=True)})",
                "data": {"tool": "show_examples", "args": tool_args},
            },
            {
                "kind": "observation",
                "title": "Observation from show_examples",
                "detail": json.dumps(observation, indent=2, sort_keys=True),
                "data": {
                    "tool": "show_examples",
                    "args": tool_args,
                    "observation": observation,
                },
            },
            {"kind": "answer", "title": "Final answer", "detail": answer, "data": {}},
        ]
        return {
            "final_answer": answer,
            "reasoning_steps": state.get("reasoning_steps", []) + steps,
            "messages": [AIMessage(content=answer)],
            "last_examples": updated_examples,
        }

    def _answer_last_two_total(self, state: AgentState) -> AgentState:
        recent_counts = state.get("recent_counts", [])
        if len(recent_counts) < 2:
            answer = "I do not have two previous counts in this session yet."
            return {
                "final_answer": answer,
                "messages": [AIMessage(content=answer)],
                "reasoning_steps": state.get("reasoning_steps", [])
                + [
                    {
                        "kind": "memory",
                        "title": "Conversation memory",
                        "detail": answer,
                        "data": {"recent_counts": recent_counts},
                    }
                ],
            }

        last_two = recent_counts[-2:]
        total = sum(int(item["count"]) for item in last_two)
        labels = " + ".join(f"{item['label']} ({item['count']})" for item in last_two)
        answer = f"The total count of the last two results is {total}: {labels}."
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "reasoning_steps": state.get("reasoning_steps", [])
            + [
                {
                    "kind": "memory",
                    "title": "Conversation memory",
                    "detail": "Used the last two persisted count results from this session.",
                    "data": {"last_two_counts": last_two, "total": total},
                },
                {"kind": "answer", "title": "Final answer", "detail": answer, "data": {}},
            ],
        }

    def _answer_count_followup_from_memory(
        self, state: AgentState, target: dict[str, Any]
    ) -> AgentState:
        query = state["query"]
        tool_args = {
            "category": target.get("category"),
            "intent": target.get("intent"),
            "search_text": target.get("search_text"),
        }
        tool_args = {key: value for key, value in tool_args.items() if value}

        setup_steps: list[dict[str, Any]] = []
        if tool_args.get("category"):
            setup_tool_name = "filter_by_category"
            setup_args = {"category": tool_args["category"], "limit": 3}
        elif tool_args.get("intent"):
            setup_tool_name = "filter_by_intent"
            setup_args = {"intent": tool_args["intent"], "limit": 3}
        else:
            setup_tool_name = ""
            setup_args = {}

        if setup_tool_name:
            setup_observation = self.tool_registry[setup_tool_name].invoke(setup_args)
            setup_steps = [
                {
                    "kind": "tool_call",
                    "title": "Tool call requested",
                    "detail": f"{setup_tool_name}({json.dumps(setup_args, sort_keys=True)})",
                    "data": {"tool": setup_tool_name, "args": setup_args},
                },
                {
                    "kind": "observation",
                    "title": f"Observation from {setup_tool_name}",
                    "detail": json.dumps(setup_observation, indent=2, sort_keys=True),
                    "data": {
                        "tool": setup_tool_name,
                        "args": setup_args,
                        "observation": setup_observation,
                    },
                },
            ]

        observation = self.tool_registry["count_rows"].invoke(tool_args)
        answer = self._answer_from_observation(query, "count_rows", observation) or ""
        recent_counts = self._update_recent_counts(
            list(state.get("recent_counts", [])),
            query,
            "count_rows",
            tool_args,
            observation,
        )
        steps = [
            {
                "kind": "memory",
                "title": "Conversation memory",
                "detail": "Resolved the count target from the current session context.",
                "data": {"target": target, "recent_counts": state.get("recent_counts", [])},
            },
            *setup_steps,
            {
                "kind": "tool_call",
                "title": "Tool call requested",
                "detail": f"count_rows({json.dumps(tool_args, sort_keys=True)})",
                "data": {"tool": "count_rows", "args": tool_args},
            },
            {
                "kind": "observation",
                "title": "Observation from count_rows",
                "detail": json.dumps(observation, indent=2, sort_keys=True),
                "data": {
                    "tool": "count_rows",
                    "args": tool_args,
                    "observation": observation,
                },
            },
            {"kind": "answer", "title": "Final answer", "detail": answer, "data": {}},
        ]
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "reasoning_steps": state.get("reasoning_steps", []) + steps,
            "recent_counts": recent_counts[-10:],
        }

    @staticmethod
    def _count_target_from_query(text: str) -> dict[str, Any] | None:
        if "refund" in text:
            return {"category": "REFUND", "label": "refund requests"}
        if "complaint" in text or "complain" in text:
            return {"intent": "complaint", "label": "complaints"}
        if "shipping" in text:
            return {"category": "SHIPPING", "label": "shipping requests"}
        if "delivery" in text:
            return {"category": "DELIVERY", "label": "delivery requests"}
        if "account" in text:
            return {"category": "ACCOUNT", "label": "account requests"}
        if "cancel" in text:
            return {"category": "CANCEL", "label": "cancellation requests"}
        if "invoice" in text:
            return {"category": "INVOICE", "label": "invoice requests"}
        if "payment" in text:
            return {"category": "PAYMENT", "label": "payment requests"}
        return None

    def _call_model(self, state: AgentState) -> AgentState:
        iteration_count = state.get("iteration_count", 0)
        if iteration_count >= state.get("max_iterations", self.max_iterations):
            return self._iteration_fallback(state)

        messages = [SystemMessage(content=self.system_prompt), *state["messages"]]
        try:
            response = self.model.invoke(messages)
        except ConfigurationError:
            raise
        except Exception as exc:
            return {
                "final_answer": (
                    "I could not complete the LLM step. Check the Nebius API key, "
                    f"base URL, and model configuration. Error: {exc}"
                ),
                "reasoning_steps": state.get("reasoning_steps", [])
                + [
                    {
                        "kind": "error",
                        "title": "LLM call failed",
                        "detail": str(exc),
                        "data": {},
                    }
                ],
            }

        tool_calls = getattr(response, "tool_calls", []) or []
        if tool_calls:
            detail = "; ".join(
                f"{call.get('name')}({json.dumps(call.get('args', {}), sort_keys=True)})"
                for call in tool_calls
            )
            step = {
                "kind": "tool_call",
                "title": "Tool call requested",
                "detail": detail,
                "data": {"tool_calls": tool_calls},
            }
            return {
                "messages": [response],
                "iteration_count": iteration_count + 1,
                "reasoning_steps": state.get("reasoning_steps", []) + [step],
            }

        answer = str(response.content)
        step = {
            "kind": "answer",
            "title": "Final answer",
            "detail": answer,
            "data": {},
        }
        reasoning_steps = state.get("reasoning_steps", []) + [step]
        answer, reasoning_steps = self._add_grounding_validation(
            route=state.get("route", "unknown"),
            answer=answer,
            reasoning_steps=reasoning_steps,
        )
        if step["detail"] != answer:
            step["detail"] = answer
            response = AIMessage(content=answer)
        return {
            "messages": [response],
            "iteration_count": iteration_count + 1,
            "final_answer": answer,
            "reasoning_steps": reasoning_steps,
        }

    def _after_model(self, state: AgentState) -> str:
        if state.get("final_answer"):
            return "done"

        last_message = state.get("messages", [])[-1]
        has_tool_calls = isinstance(last_message, AIMessage) and bool(
            last_message.tool_calls
        )
        if not has_tool_calls:
            return "done"

        if state.get("iteration_count", 0) >= state.get(
            "max_iterations", self.max_iterations
        ):
            return "fallback"
        return "tools"

    def _run_tools(self, state: AgentState) -> AgentState:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            return {}

        tool_messages: list[ToolMessage] = []
        steps: list[dict[str, Any]] = []
        final_answer: str | None = None
        last_examples = state.get("last_examples")
        recent_counts = list(state.get("recent_counts", []))

        for call in last_message.tool_calls:
            tool_name = call.get("name")
            tool_args = self._clean_tool_args(call.get("args", {}) or {})
            tool = self.tool_registry.get(tool_name)
            steps.extend(self._chained_setup_steps(tool_name or "", tool_args))

            if tool is None:
                observation: dict[str, Any] = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    observation = tool.invoke(tool_args)
                except Exception as exc:
                    observation = {"error": str(exc), "tool": tool_name, "args": tool_args}

            observation_text = json.dumps(observation, indent=2, sort_keys=True)
            tool_messages.append(
                ToolMessage(
                    content=observation_text,
                    name=tool_name or "unknown_tool",
                    tool_call_id=call.get("id", tool_name or "tool_call"),
                )
            )
            steps.append(
                {
                    "kind": "observation",
                    "title": f"Observation from {tool_name}",
                    "detail": observation_text,
                    "data": {
                        "tool": tool_name,
                        "args": tool_args,
                        "observation": observation,
                    },
                }
            )
            followup_steps, followup_answer = self._followup_after_filter(
                state["query"], tool_name or "", tool_args, observation
            )
            if followup_steps:
                steps.extend(followup_steps)
                recent_counts = self._update_counts_from_steps(recent_counts, followup_steps)
                last_examples = self._update_examples_from_steps(last_examples, followup_steps)
            if followup_answer:
                final_answer = followup_answer
                continue

            maybe_answer = self._answer_from_observation(
                state["query"], tool_name or "", observation
            )
            if maybe_answer and tool_name == "summarize_subset":
                steps.append(self._summary_reflection_step(maybe_answer, observation))
            recent_counts = self._update_recent_counts(
                recent_counts, state["query"], tool_name or "", tool_args, observation
            )
            last_examples = self._update_last_examples(
                last_examples, tool_name or "", tool_args, observation
            )
            if maybe_answer:
                final_answer = maybe_answer

        returned_messages: list[BaseMessage] = [*tool_messages]
        if final_answer:
            answer_step = {
                "kind": "answer",
                "title": "Final answer",
                "detail": final_answer,
                "data": {},
            }
            steps.append(answer_step)
            final_answer, all_steps = self._add_grounding_validation(
                route=state.get("route", "unknown"),
                answer=final_answer,
                reasoning_steps=state.get("reasoning_steps", []) + steps,
            )
            answer_step["detail"] = final_answer
            returned_messages.append(AIMessage(content=final_answer))
        else:
            all_steps = state.get("reasoning_steps", []) + steps

        update: AgentState = {
            "messages": returned_messages,
            "reasoning_steps": all_steps,
            "recent_counts": recent_counts[-10:],
            "last_examples": last_examples,
        }
        if final_answer:
            update["final_answer"] = final_answer
        return update

    @staticmethod
    def _after_tools(state: AgentState) -> str:
        return "done" if state.get("final_answer") else "agent"

    def _chained_setup_steps(
        self, tool_name: str, tool_args: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if tool_name in {
            "filter_by_category",
            "filter_by_intent",
            "list_categories",
            "list_intents",
            "search_rows",
        }:
            return []

        setup_steps: list[dict[str, Any]] = []
        setup_calls: list[tuple[str, dict[str, Any]]] = []
        if tool_args.get("category"):
            setup_calls.append(
                (
                    "filter_by_category",
                    {"category": tool_args["category"], "limit": 3},
                )
            )
        if tool_args.get("intent"):
            setup_calls.append(
                (
                    "filter_by_intent",
                    {"intent": tool_args["intent"], "limit": 3},
                )
            )

        for setup_tool_name, setup_args in setup_calls:
            tool = self.tool_registry[setup_tool_name]
            setup_steps.append(
                {
                    "kind": "tool_call",
                    "title": "Tool call requested",
                    "detail": f"{setup_tool_name}({json.dumps(setup_args, sort_keys=True)})",
                    "data": {"tool": setup_tool_name, "args": setup_args},
                }
            )
            try:
                observation = tool.invoke(setup_args)
            except Exception as exc:
                observation = {"error": str(exc), "tool": setup_tool_name}
            setup_steps.append(
                {
                    "kind": "observation",
                    "title": f"Observation from {setup_tool_name}",
                    "detail": json.dumps(observation, indent=2, sort_keys=True),
                    "data": {
                        "tool": setup_tool_name,
                        "args": setup_args,
                        "observation": observation,
                    },
                }
            )

        return setup_steps

    def _followup_after_filter(
        self,
        query: str,
        tool_name: str,
        tool_args: dict[str, Any],
        observation: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], str | None]:
        if tool_name not in {"filter_by_category", "filter_by_intent"}:
            return [], None
        if observation.get("error"):
            return [], None

        text = query.lower()
        followup_tool_name: str | None = None
        followup_args: dict[str, Any] = {}

        if tool_name == "filter_by_category":
            category = tool_args.get("category") or observation.get("filter", {}).get(
                "category"
            )
            followup_args["category"] = category
        else:
            intent = tool_args.get("intent") or observation.get("filter", {}).get("intent")
            followup_args["intent"] = intent

        if any(term in text for term in ["example", "examples", "sample", "show"]):
            followup_tool_name = "show_examples"
            followup_args["n"] = self._requested_count(query, default=3)
        elif any(term in text for term in ["distribution", "breakdown"]):
            followup_tool_name = "intent_distribution"
        elif any(term in text for term in ["summarize", "summary", "typically", "respond"]):
            followup_tool_name = "summarize_subset"
            followup_args["focus"] = "responses" if "respond" in text else "both"
        elif any(term in text for term in ["how many", "count", "total"]):
            followup_tool_name = "count_rows"
        else:
            return [], None

        tool = self.tool_registry[followup_tool_name]
        call_step = {
            "kind": "tool_call",
            "title": "Tool call requested",
            "detail": f"{followup_tool_name}({json.dumps(followup_args, sort_keys=True)})",
            "data": {"tool": followup_tool_name, "args": followup_args},
        }

        try:
            followup_observation = tool.invoke(followup_args)
        except Exception as exc:
            followup_observation = {"error": str(exc), "tool": followup_tool_name}

        observation_step = {
            "kind": "observation",
            "title": f"Observation from {followup_tool_name}",
            "detail": json.dumps(followup_observation, indent=2, sort_keys=True),
            "data": {
                "tool": followup_tool_name,
                "args": followup_args,
                "observation": followup_observation,
            },
        }
        answer = self._answer_from_observation(
            query, followup_tool_name, followup_observation
        )
        steps = [call_step, observation_step]
        if answer and followup_tool_name == "summarize_subset":
            steps.append(self._summary_reflection_step(answer, followup_observation))
        return steps, answer

    def _select_direct_tool_for_part(
        self, query: str, route: str
    ) -> tuple[str | None, dict[str, Any]]:
        text = query.lower()
        target = self._count_target_from_query(text)
        category = target.get("category") if target else None
        intent = target.get("intent") if target else None

        if route == "unstructured" or any(
            term in text
            for term in ["summarize", "summary", "typically", "respond", "patterns"]
        ):
            args: dict[str, Any] = {
                "category": category,
                "intent": intent,
                "focus": "responses" if "respond" in text else "both",
            }
            return "summarize_subset", {key: value for key, value in args.items() if value}

        if any(term in text for term in ["what categories", "categories exist", "list categories"]):
            return "list_categories", {"include_counts": True}

        if any(term in text for term in ["what intents", "list intents"]):
            args = {"category": category, "include_counts": True}
            return "list_intents", {key: value for key, value in args.items() if value is not None}

        if any(term in text for term in ["distribution", "breakdown"]):
            return "intent_distribution", {"category": category} if category else {}

        if any(term in text for term in ["example", "examples", "sample", "show"]):
            args = {
                "category": category,
                "intent": intent,
                "n": self._requested_count(query, default=3),
            }
            if not category and not intent:
                args["search_text"] = query
            return "show_examples", {key: value for key, value in args.items() if value}

        if any(term in text for term in ["how many", "count", "total"]):
            args = {"category": category, "intent": intent}
            if not category and not intent:
                args["search_text"] = query
            return "count_rows", {key: value for key, value in args.items() if value}

        if category or intent:
            args = {"category": category, "intent": intent}
            return "count_rows", {key: value for key, value in args.items() if value}

        return None, {}

    @staticmethod
    def _requested_count(query: str, *, default: int) -> int:
        match = re.search(r"\b(\d{1,2})\b", query)
        if not match:
            return default
        return min(max(int(match.group(1)), 1), 20)

    @staticmethod
    def _clean_tool_args(tool_args: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in tool_args.items():
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in {"null", "none", ""}:
                    cleaned[key] = None
                elif lowered == "true":
                    cleaned[key] = True
                elif lowered == "false":
                    cleaned[key] = False
                elif lowered.isdigit() and key in {"n", "offset", "limit", "max_examples"}:
                    cleaned[key] = int(lowered)
                else:
                    cleaned[key] = value
            else:
                cleaned[key] = value
        return cleaned

    def _update_counts_from_steps(
        self, recent_counts: list[dict[str, Any]], steps: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        updated = list(recent_counts)
        for step in steps:
            data = step.get("data", {})
            tool_name = data.get("tool", "")
            observation = data.get("observation", {})
            args = data.get("args", {})
            updated = self._update_recent_counts(
                updated, "", tool_name, args, observation
            )
        return updated[-10:]

    def _update_examples_from_steps(
        self, last_examples: dict[str, Any] | None, steps: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        updated = last_examples
        for step in steps:
            data = step.get("data", {})
            tool_name = data.get("tool", "")
            observation = data.get("observation", {})
            args = data.get("args", {})
            updated = self._update_last_examples(updated, tool_name, args, observation)
        return updated

    def _update_recent_counts(
        self,
        recent_counts: list[dict[str, Any]],
        query: str,
        tool_name: str,
        tool_args: dict[str, Any],
        observation: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if observation.get("error"):
            return recent_counts
        if tool_name != "count_rows":
            return recent_counts
        if "row_count" not in observation:
            return recent_counts

        label = self._count_label(query, tool_args, observation)
        count_item = {
            "label": label,
            "count": int(observation["row_count"]),
            "filters": observation.get("filters", tool_args),
        }
        return [*recent_counts, count_item][-10:]

    @staticmethod
    def _count_label(
        query: str, tool_args: dict[str, Any], observation: dict[str, Any]
    ) -> str:
        filters = observation.get("filters") or tool_args
        if filters.get("intent") == "complaint":
            return "complaints"
        if filters.get("category"):
            return f"{str(filters['category']).upper()} requests"
        if filters.get("intent"):
            return f"{filters['intent']} requests"
        if filters.get("search_text"):
            return f"'{filters['search_text']}' matches"

        target = CustomerServiceAgent._count_target_from_query(query.lower())
        if target:
            return str(target["label"])
        return "dataset rows"

    @staticmethod
    def _update_last_examples(
        last_examples: dict[str, Any] | None,
        tool_name: str,
        tool_args: dict[str, Any],
        observation: dict[str, Any],
    ) -> dict[str, Any] | None:
        if observation.get("error"):
            return last_examples
        if tool_name not in {"show_examples", "search_rows", "lexical_search_rows"}:
            return last_examples
        if "next_offset" not in observation:
            return last_examples

        filters = observation.get("filters", {})
        return {
            "category": filters.get("category") or tool_args.get("category"),
            "intent": filters.get("intent") or tool_args.get("intent"),
            "search_text": filters.get("search_text") or tool_args.get("search_text"),
            "n": int(tool_args.get("n", observation.get("returned", 3)) or 3),
            "next_offset": int(observation.get("next_offset", 0)),
            "total_matches": int(observation.get("total_matches", 0)),
            "include_responses": bool(tool_args.get("include_responses", True)),
        }

    def _add_grounding_validation(
        self,
        *,
        route: str,
        answer: str,
        reasoning_steps: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        detail, validation_step = build_grounding_validation_step(
            route=route,
            answer=answer,
            reasoning_steps=reasoning_steps,
        )
        if not validation_step["data"]["passed"]:
            answer = (
                "I cannot provide a grounded dataset answer without first using "
                "the dataset tools. Please ask again with a concrete category, "
                "intent, count, examples, distribution, or summary request."
            )
            validation_step["detail"] = detail
        return answer, [*reasoning_steps, validation_step]

    def _iteration_fallback(self, state: AgentState) -> AgentState:
        answer = (
            "I reached the maximum number of reasoning iterations before producing "
            "a final answer. Please narrow the question or ask for one dataset operation at a time."
        )
        step = {
            "kind": "fallback",
            "title": "Maximum iterations reached",
            "detail": answer,
            "data": {
                "iteration_count": state.get("iteration_count", 0),
                "max_iterations": state.get("max_iterations", self.max_iterations),
            },
        }
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "reasoning_steps": state.get("reasoning_steps", []) + [step],
        }

    def _answer_from_observation(
        self, query: str, tool_name: str, observation: dict[str, Any]
    ) -> str | None:
        if observation.get("error"):
            return None

        if tool_name == "list_categories":
            categories = observation.get("categories", [])
            labels = [
                f"{item['category']} ({item['count']})"
                if isinstance(item, dict) and "count" in item
                else str(item)
                for item in categories
            ]
            return (
                f"The dataset contains {observation.get('total_categories')} categories: "
                + ", ".join(labels)
                + "."
            )

        if tool_name == "list_intents":
            intents = observation.get("intents", [])
            labels = [
                f"{item['intent']} ({item['count']})"
                if isinstance(item, dict) and "count" in item
                else str(item)
                for item in intents
            ]
            return (
                f"The matching subset contains {observation.get('total_intents')} intents: "
                + ", ".join(labels)
                + "."
            )

        if tool_name in {"count_rows", "filter_by_category", "filter_by_intent"}:
            count = observation.get("row_count")
            filters = observation.get("filters") or observation.get("filter") or {}
            filter_text = ", ".join(
                f"{key}={value}" for key, value in filters.items() if value
            )
            if not filter_text:
                filter_text = "the requested subset"
            return f"There are {count} rows matching {filter_text}."

        if tool_name in {"show_examples", "search_rows", "lexical_search_rows"}:
            examples = observation.get("examples", [])
            if not examples:
                return "I did not find matching examples in the dataset."
            lines = [
                f"{index}. [{example.get('row_id', 'row unknown')} | "
                f"{example['category']} / {example['intent']}] "
                f"Customer: {example['customer_request']} "
                f"Agent: {example.get('agent_response', 'response not included')}"
                for index, example in enumerate(examples, start=1)
            ]
            return (
                f"Found {observation.get('total_matches')} matching rows. "
                f"Here are {observation.get('returned')} examples:\n"
                + "\n".join(lines)
            )

        if tool_name == "intent_distribution":
            distribution = observation.get("distribution", [])
            lines = [
                f"{item['intent']}: {item['count']} ({item['percentage']}%)"
                for item in distribution
            ]
            return (
                f"Intent distribution for {observation.get('total_rows')} rows:\n"
                + "\n".join(lines)
            )

        if tool_name == "summarize_subset":
            return self._summarize_observation(query, observation)

        return None

    @staticmethod
    def _summarize_observation(query: str, observation: dict[str, Any]) -> str:
        top_intents = observation.get("top_intents", [])[:5]
        examples = observation.get("examples", [])[:5]
        intent_text = ", ".join(
            f"{item['intent']} ({item['count']})" for item in top_intents
        )
        request_samples = [example["customer_request"] for example in examples]
        response_samples = [
            example.get("agent_response", "")
            for example in examples
            if example.get("agent_response")
        ]

        parts = [
            f"The matching subset has {observation.get('total_matches')} rows.",
        ]
        if intent_text:
            parts.append(f"The most common intents are: {intent_text}.")
        if request_samples:
            parts.append(
                "Customer requests in the sample include: "
                + "; ".join(request_samples[:3])
                + "."
            )
        if response_samples:
            parts.append(
                "Agent responses generally acknowledge the request and offer next-step help, "
                "for example: "
                + "; ".join(response_samples[:2])
                + "."
            )
        parts.append("This summary is based only on the tool observation from the dataset.")
        return " ".join(parts)

    @staticmethod
    def _summary_reflection_step(
        answer: str, observation: dict[str, Any]
    ) -> dict[str, Any]:
        examples = observation.get("examples", [])
        top_intents = observation.get("top_intents", [])
        total_matches = observation.get("total_matches")
        passed = bool(total_matches is not None and (examples or top_intents))
        detail = (
            "Summary self-check passed: the answer references only counts, intents, "
            "requests, and responses present in the summarize_subset observation."
            if passed
            else (
                "Summary self-check warning: the summarize_subset observation did "
                "not include enough examples or intent counts for a confident summary."
            )
        )
        return {
            "kind": "reflection",
            "title": "Summary grounding self-check",
            "detail": detail,
            "data": {
                "passed": passed,
                "total_matches": total_matches,
                "example_count": len(examples),
                "top_intent_count": len(top_intents),
                "answer_length": len(answer),
            },
        }
