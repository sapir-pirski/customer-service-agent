"""Interactive query recommendation helpers."""

from __future__ import annotations

from typing import Any

CATEGORY_BY_TOPIC = {
    "refund": "REFUND",
    "shipping": "SHIPPING",
    "delivery": "DELIVERY",
    "complaints": "FEEDBACK",
    "feedback": "FEEDBACK",
    "account": "ACCOUNT",
    "orders": "ORDER",
    "cancellations": "CANCEL",
    "invoices": "INVOICE",
    "payments": "PAYMENT",
    "subscriptions": "SUBSCRIPTION",
}


def is_recommendation_request(query: str) -> bool:
    """Return whether the user is asking for a next-query recommendation."""

    text = query.lower()
    return any(
        phrase in text
        for phrase in [
            "what should i query next",
            "what should i ask next",
            "suggest a query",
            "recommend a query",
            "what next should i ask",
            "what should we query next",
        ]
    )


def is_confirmation(query: str) -> bool:
    """Return whether the user confirmed a pending recommendation."""

    text = query.strip().lower().rstrip(".!")
    return text in {
        "yes",
        "yes do it",
        "yes, do it",
        "yes please",
        "do it",
        "go ahead",
        "sure",
        "run it",
        "execute it",
        "please do",
    }


def is_rejection(query: str) -> bool:
    """Return whether the user rejected a pending recommendation."""

    text = query.strip().lower().rstrip(".!")
    return text in {"no", "no thanks", "cancel", "never mind", "stop"}


def is_refinement(query: str) -> bool:
    """Return whether the user is refining a pending recommendation."""

    text = query.lower()
    return _category_from_text(text) is not None or any(
        term in text
        for term in [
            "make it",
            "rather",
            "instead",
            "examples",
            "distribution",
            "summary",
            "summarize",
            "count",
            "how many",
        ]
    )


def build_recommendation(
    *,
    profile: dict[str, Any],
    recent_counts: list[dict[str, Any]],
    last_examples: dict[str, Any] | None,
    messages: list[Any],
) -> dict[str, Any]:
    """Build a pending recommendation from episodic memory and user profile."""

    category = _category_from_last_examples(last_examples)
    source = "last examples"

    if not category:
        category = _category_from_recent_counts(recent_counts)
        source = "recent counts"

    if not category:
        category = _category_from_profile(profile)
        source = "user profile"

    if not category:
        category = _category_from_messages(messages)
        source = "conversation history"

    if not category:
        category = "REFUND"
        source = "default dataset starting point"

    return make_recommendation(category=category, action="distribution", source=source)


def refine_recommendation(
    pending: dict[str, Any], query: str
) -> dict[str, Any]:
    """Refine a pending recommendation from the user's follow-up."""

    text = query.lower()
    category = _category_from_text(text) or pending.get("category") or "REFUND"
    previous_action = str(pending.get("action", "distribution"))
    previous_n = int(pending.get("n", 5) or 5)

    if "example" in text or "examples" in text:
        return make_recommendation(
            category=category,
            action="examples",
            source="user refinement",
            n=_requested_count(query, default=5),
        )
    if "summarize" in text or "summary" in text:
        return make_recommendation(
            category=category,
            action="summary",
            source="user refinement",
        )
    if "count" in text or "how many" in text:
        return make_recommendation(
            category=category,
            action="count",
            source="user refinement",
        )
    if "distribution" in text or "breakdown" in text:
        return make_recommendation(
            category=category,
            action="distribution",
            source="user refinement",
        )

    if category != pending.get("category"):
        return make_recommendation(
            category=category,
            action=previous_action,
            source="user refinement",
            n=previous_n,
        )

    return pending


def make_recommendation(
    *,
    category: str,
    action: str,
    source: str,
    n: int = 5,
) -> dict[str, Any]:
    """Create a normalized pending recommendation."""

    category = category.upper()
    if action == "examples":
        query = f"Show {n} examples from the {category} category."
    elif action == "summary":
        query = f"Summarize the {category} category."
    elif action == "count":
        query = f"How many {category} requests did we get?"
    else:
        action = "distribution"
        query = f"What is the distribution of intents in the {category} category?"

    return {
        "category": category,
        "action": action,
        "query": query,
        "source": source,
        "n": n,
    }


def render_recommendation(recommendation: dict[str, Any]) -> str:
    """Render a recommendation without executing it."""

    source = recommendation.get("source", "conversation context")
    query = recommendation["query"]
    return (
        f"Based on your {source}, I suggest: {query} "
        "Should I go ahead?"
    )


def _category_from_last_examples(last_examples: dict[str, Any] | None) -> str | None:
    if not last_examples:
        return None
    category = last_examples.get("category")
    return str(category).upper() if category else None


def _category_from_recent_counts(recent_counts: list[dict[str, Any]]) -> str | None:
    if not recent_counts:
        return None
    filters = recent_counts[-1].get("filters", {})
    category = filters.get("category")
    if category:
        return str(category).upper()
    if filters.get("intent") == "complaint":
        return "FEEDBACK"
    return None


def _category_from_profile(profile: dict[str, Any]) -> str | None:
    topics = profile.get("frequent_topics", {})
    if not topics:
        return None

    sorted_topics = sorted(
        topics.items(), key=lambda item: (-int(item[1]), str(item[0]))
    )
    for topic, _count in sorted_topics:
        category = CATEGORY_BY_TOPIC.get(str(topic))
        if category:
            return category
    return None


def _category_from_messages(messages: list[Any]) -> str | None:
    text = " ".join(str(getattr(message, "content", "")) for message in messages[-10:])
    return _category_from_text(text.lower())


def _category_from_text(text: str) -> str | None:
    for topic, category in CATEGORY_BY_TOPIC.items():
        if topic in text:
            return category
    if "refund" in text or "money back" in text:
        return "REFUND"
    if "complaint" in text or "complain" in text:
        return "FEEDBACK"
    if "cancel" in text:
        return "CANCEL"
    return None


def _requested_count(query: str, *, default: int) -> int:
    import re

    match = re.search(r"\b(\d{1,2})\b", query)
    if not match:
        return default
    return min(max(int(match.group(1)), 1), 20)
