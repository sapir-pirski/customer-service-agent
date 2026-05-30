"""Persistent distilled user profile memory."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROFILE_VERSION = 1

TOPIC_ALIASES = {
    "refund": ["refund", "reimbursement", "money back"],
    "shipping": ["shipping", "shipment", "ship"],
    "delivery": ["delivery", "deliver"],
    "complaints": ["complaint", "complaints", "complain"],
    "account": ["account", "password", "login"],
    "orders": ["order", "orders"],
    "cancellations": ["cancel", "cancellation"],
    "invoices": ["invoice", "receipt"],
    "payments": ["payment", "payments"],
    "subscriptions": ["subscription", "newsletter"],
    "feedback": ["feedback", "review"],
}


def safe_user_id(user_id: str) -> str:
    """Return a filesystem-safe user identifier."""

    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", user_id.strip())
    return safe or "default_user"


def profile_path(profiles_dir: Path, user_id: str) -> Path:
    """Return the profile JSON path for a user."""

    return profiles_dir / f"{safe_user_id(user_id)}.json"


def new_profile(user_id: str) -> dict[str, Any]:
    """Create an empty distilled profile."""

    now = _now()
    return {
        "version": PROFILE_VERSION,
        "user_id": user_id,
        "name": None,
        "preferences": [],
        "frequent_topics": {},
        "facts": [],
        "created_at": now,
        "updated_at": now,
    }


def load_user_profile(profiles_dir: Path, user_id: str) -> dict[str, Any]:
    """Load a persisted user profile or create a new one."""

    path = profile_path(profiles_dir, user_id)
    if not path.exists():
        return new_profile(user_id)

    with path.open("r", encoding="utf-8") as file:
        profile = json.load(file)

    profile.setdefault("version", PROFILE_VERSION)
    profile.setdefault("user_id", user_id)
    profile.setdefault("name", None)
    profile.setdefault("preferences", [])
    profile.setdefault("frequent_topics", {})
    profile.setdefault("facts", [])
    profile.setdefault("created_at", _now())
    profile.setdefault("updated_at", _now())
    return profile


def save_user_profile(profiles_dir: Path, profile: dict[str, Any]) -> None:
    """Persist a user profile as JSON."""

    profiles_dir.mkdir(parents=True, exist_ok=True)
    path = profile_path(profiles_dir, str(profile["user_id"]))
    profile["updated_at"] = _now()
    with path.open("w", encoding="utf-8") as file:
        json.dump(profile, file, indent=2, sort_keys=True)
        file.write("\n")


def is_profile_question(query: str) -> bool:
    """Return whether the user is asking what the agent remembers about them."""

    text = query.lower()
    return any(
        phrase in text
        for phrase in [
            "what do you remember about me",
            "what do you know about me",
            "what have you remembered about me",
            "tell me what you remember about me",
        ]
    )


def update_profile_from_query(
    profile: dict[str, Any], query: str
) -> tuple[dict[str, Any], list[str]]:
    """Distill durable user facts from a query into the profile."""

    changes: list[str] = []
    name = _extract_name(query)
    if name and profile.get("name") != name:
        profile["name"] = name
        changes.append(f"name: {name}")

    for preference in _extract_preferences(query):
        if _append_unique(profile["preferences"], preference):
            changes.append(f"preference: {preference}")

    for fact in _extract_facts(query):
        if _append_unique(profile["facts"], fact):
            changes.append(f"fact: {fact}")

    topics = profile.setdefault("frequent_topics", {})
    for topic in _extract_topics(query):
        topics[topic] = int(topics.get(topic, 0)) + 1

    if changes or _extract_topics(query):
        profile["updated_at"] = _now()

    return profile, changes


def render_profile(profile: dict[str, Any]) -> str:
    """Render the distilled user profile for the user."""

    parts: list[str] = []
    if profile.get("name"):
        parts.append(f"Your name is {profile['name']}.")

    preferences = profile.get("preferences", [])
    if preferences:
        parts.append("Preferences I remember: " + "; ".join(preferences) + ".")

    facts = profile.get("facts", [])
    if facts:
        parts.append("Other facts I remember: " + "; ".join(facts) + ".")

    topics = sorted(
        profile.get("frequent_topics", {}).items(),
        key=lambda item: (-int(item[1]), item[0]),
    )
    if topics:
        topic_text = ", ".join(f"{topic} ({count})" for topic, count in topics[:5])
        parts.append(f"Dataset topics you often ask about: {topic_text}.")

    if not parts:
        return "I do not have any saved profile facts about you yet."

    return " ".join(parts)


def _extract_name(query: str) -> str | None:
    patterns = [
        r"\bmy name is ([A-Za-z][A-Za-z '-]{0,60})",
        r"\bi am ([A-Z][A-Za-z '-]{0,60})",
        r"\bi'm ([A-Z][A-Za-z '-]{0,60})",
        r"\bcall me ([A-Za-z][A-Za-z '-]{0,60})",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            name = _clean_phrase(match.group(1))
            if name and not _looks_like_preference(name):
                return name
    return None


def _extract_preferences(query: str) -> list[str]:
    preferences: list[str] = []
    patterns = [
        r"\bi prefer ([^.?!]{3,120})",
        r"\bi like ([^.?!]{3,120})",
        r"\bi'm interested in ([^.?!]{3,120})",
        r"\bi am interested in ([^.?!]{3,120})",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, query, flags=re.IGNORECASE):
            preferences.append(_clean_phrase(match.group(1)))
    return [preference for preference in preferences if preference]


def _extract_facts(query: str) -> list[str]:
    facts: list[str] = []
    patterns = [
        r"\bi work (?:as|in|on|with) ([^.?!]{3,120})",
        r"\bmy role is ([^.?!]{3,120})",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, query, flags=re.IGNORECASE):
            facts.append(_clean_phrase(match.group(0)))
    return [fact for fact in facts if fact]


def _extract_topics(query: str) -> list[str]:
    text = query.lower()
    topics: list[str] = []
    for topic, aliases in TOPIC_ALIASES.items():
        if any(alias in text for alias in aliases):
            topics.append(topic)
    return topics


def _append_unique(items: list[str], value: str) -> bool:
    normalized = value.lower()
    if any(item.lower() == normalized for item in items):
        return False
    items.append(value)
    return True


def _clean_phrase(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip(" .,!?:;\"'")).strip()


def _looks_like_preference(value: str) -> bool:
    text = value.lower()
    return any(word in text for word in ["interested", "working", "asking", "looking"])


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
