"""Dedicated query router for Task 1."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.schemas import RouteResult

OUT_OF_SCOPE_TERMS = {
    "president",
    "champions league",
    "crm software",
    "best crm",
    "weather",
    "stock price",
    "recipe",
    "poem",
    "joke",
    "movie",
    "football",
    "soccer",
}

DATASET_TERMS = {
    "dataset",
    "category",
    "categories",
    "intent",
    "intents",
    "refund",
    "shipping",
    "delivery",
    "account",
    "cancel",
    "cancellation",
    "order",
    "feedback",
    "complaint",
    "complaints",
    "invoice",
    "payment",
    "subscription",
    "customer service",
    "agent response",
    "agents respond",
    "representatives",
    "money back",
}

STRUCTURED_TERMS = {
    "how many",
    "count",
    "counts",
    "distribution",
    "breakdown",
    "list",
    "what categories",
    "what intents",
    "show",
    "examples",
    "sample",
    "samples",
}

UNSTRUCTURED_TERMS = {
    "summarize",
    "summary",
    "typically",
    "typical",
    "how do",
    "how does",
    "describe",
    "patterns",
    "themes",
}


@dataclass(frozen=True)
class QueryPart:
    """One routed part of a potentially mixed-scope query."""

    text: str
    route: str
    reason: str


def classify_query(query: str) -> RouteResult:
    """Classify a user query before agent tool selection."""

    text = query.strip().lower()
    if not text:
        return RouteResult(route="out_of_scope", reason="The query is empty.")

    if any(term in text for term in OUT_OF_SCOPE_TERMS):
        if "complaint" in text and ("crm" in text or "software" in text or "best" in text):
            return RouteResult(
                route="out_of_scope",
                reason="The query asks for external product advice, not dataset analysis.",
            )
        if not any(term in text for term in DATASET_TERMS):
            return RouteResult(
                route="out_of_scope",
                reason="The query is unrelated to the Bitext customer service dataset.",
            )
        if "poem" in text:
            return RouteResult(
                route="out_of_scope",
                reason="Creative writing requests are outside the dataset-analysis scope.",
            )

    if not any(term in text for term in DATASET_TERMS | STRUCTURED_TERMS | UNSTRUCTURED_TERMS):
        return RouteResult(
            route="out_of_scope",
            reason="The query does not appear to ask about the customer service dataset.",
        )

    if any(term in text for term in UNSTRUCTURED_TERMS):
        return RouteResult(
            route="unstructured",
            reason="The query asks for a grounded summary or pattern explanation.",
        )

    return RouteResult(
        route="structured",
        reason="The query asks for concrete dataset information or examples.",
    )


def split_query_parts(query: str) -> list[str]:
    """Split a mixed user input into conservative sub-questions."""

    normalized = " ".join(query.strip().split())
    if not normalized:
        return []

    protected = re.sub(
        r"\b(count|counts|how many|total|distribution|breakdown)\s+(.+?)\s+and\s+([^?;]+)",
        _protect_count_conjunction,
        normalized,
        flags=re.IGNORECASE,
    )
    raw_parts = re.split(
        r"\s*(?:\?+\s+|;\s+|\s+\b(?:and|also|plus)\b\s+)\s*",
        protected,
        flags=re.IGNORECASE,
    )
    parts = [
        part.replace("__KEEP_AND__", " and ").strip(" ?")
        for part in raw_parts
        if part.strip(" ?")
    ]
    return parts or [normalized]


def _protect_count_conjunction(match: re.Match[str]) -> str:
    """Keep compound dataset count targets together while allowing mixed splits."""

    after_and = match.group(3).strip().lower()
    if re.match(r"^(what|who|where|when|why|how|tell|write|give)\b", after_and):
        return match.group(0)
    return match.group(0).replace(" and ", " __KEEP_AND__ ")


def classify_query_parts(query: str) -> list[QueryPart]:
    """Classify each sub-question of a potentially mixed-scope query."""

    return [
        QueryPart(text=part, route=result.route, reason=result.reason)
        for part in split_query_parts(query)
        for result in [classify_query(part)]
    ]


def is_mixed_scope_query(query: str) -> bool:
    """Return whether a query contains both dataset and out-of-scope parts."""

    parts = classify_query_parts(query)
    if len(parts) < 2:
        return False
    routes = {part.route for part in parts}
    return "out_of_scope" in routes and bool(routes - {"out_of_scope"})
