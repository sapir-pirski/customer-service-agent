"""Dataset analysis tools for the LangGraph ReAct agent."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd
from langchain_core.tools import StructuredTool

from src.data_loader import load_customer_support_dataset, normalize_label
from src.schemas import (
    CountRowsInput,
    FilterByCategoryInput,
    FilterByIntentInput,
    IntentDistributionInput,
    LexicalSearchRowsInput,
    ListCategoriesInput,
    ListIntentsInput,
    SearchRowsInput,
    ShowExamplesInput,
    SummarizeSubsetInput,
)
from src.prompts import SUMMARY_INSTRUCTION

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "about",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "show",
    "the",
    "to",
    "want",
    "what",
    "with",
}

QUERY_EXPANSIONS = {
    "agent": {"representative", "support", "assistant", "rep"},
    "back": {"refund", "rebate", "return"},
    "cancel": {"cancellation", "unsubscribe", "stop"},
    "complain": {"complaint", "feedback", "issue", "problem"},
    "complaint": {"complain", "feedback", "issue", "problem"},
    "delay": {"delayed", "late", "waiting", "status"},
    "delivery": {"deliver", "shipment", "shipping", "arrival"},
    "escalation": {"escalate", "representative", "human", "agent"},
    "human": {"representative", "agent", "support", "person"},
    "money": {"refund", "rebate", "return"},
    "refund": {"rebate", "reimburse", "money", "back"},
    "representative": {"human", "agent", "support", "rep"},
    "ship": {"shipping", "shipment", "delivery"},
    "shipping": {"ship", "shipment", "delivery", "tracking"},
}

PHRASE_EXPANSIONS = {
    "money back": {"refund", "rebate", "return"},
    "human representative": {"agent", "support", "escalate"},
    "shipping delay": {"shipment", "delivery", "late", "tracking"},
    "delivery delay": {"shipment", "shipping", "late", "tracking"},
    "wanting their money back": {"refund", "rebate", "return"},
}


def _display_category(value: str) -> str:
    return normalize_label(value).upper()


def _display_intent(value: str) -> str:
    return normalize_label(value)


def _match_normalized(df: pd.DataFrame, column: str, value: str) -> pd.Series:
    normalized = normalize_label(value)
    normalized_column = f"{column}_normalized"
    exact = df[normalized_column] == normalized
    if exact.any():
        return exact
    return df[normalized_column].str.contains(normalized, regex=False, na=False)


def _infer_filters(search_text: str | None) -> dict[str, str]:
    text = (search_text or "").lower()
    filters: dict[str, str] = {}

    if any(term in text for term in ["money back", "refund", "reimburse"]):
        filters["category"] = "REFUND"
    elif any(term in text for term in ["shipping", "shipment", "ship"]):
        filters["category"] = "SHIPPING"
    elif any(term in text for term in ["delivery", "deliver"]):
        filters["category"] = "DELIVERY"
    elif any(term in text for term in ["complaint", "complain"]):
        filters["category"] = "FEEDBACK"
        filters["intent"] = "complaint"
    elif "feedback" in text or "review" in text:
        filters["category"] = "FEEDBACK"
    elif any(term in text for term in ["cancel", "cancellation"]):
        filters["category"] = "CANCEL"
    elif any(term in text for term in ["account", "password", "login"]):
        filters["category"] = "ACCOUNT"
    elif any(term in text for term in ["invoice", "receipt"]):
        filters["category"] = "INVOICE"
    elif "payment" in text:
        filters["category"] = "PAYMENT"
    elif "subscription" in text or "newsletter" in text:
        filters["category"] = "SUBSCRIPTION"

    return filters


def _tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9_]+", text.lower())
        if len(token) > 1 and token not in STOP_WORDS
    ]


def _expanded_query_terms(query: str) -> list[str]:
    """Return query terms plus small domain-specific synonym expansions."""

    tokens = set(_tokenize(query))
    lowered = query.lower()
    expanded = set(tokens)
    for token in tokens:
        expanded.update(QUERY_EXPANSIONS.get(token, set()))
    for phrase, terms in PHRASE_EXPANSIONS.items():
        if phrase in lowered:
            expanded.update(terms)
    return sorted(expanded)


def _row_metadata(row: pd.Series) -> dict[str, Any]:
    return {
        "row_id": str(row.get("row_id", "")),
        "category": _display_category(row["category"]),
        "intent": _display_intent(row["intent"]),
    }


def _filter_rows(
    *,
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
) -> pd.DataFrame:
    df = load_customer_support_dataset()
    inferred = _infer_filters(search_text)
    category = category or inferred.get("category")
    intent = intent or inferred.get("intent")

    if category:
        df = df[_match_normalized(df, "category", category)]
    if intent:
        df = df[_match_normalized(df, "intent", intent)]
    if search_text:
        search = search_text.lower().strip()
        mask = df["search_text"].str.contains(search, regex=False, na=False)
        if not mask.any() and "money back" in search:
            mask = df["search_text"].str.contains("refund", regex=False, na=False)
        if mask.any():
            df = df[mask]
        elif not category and not intent:
            df = df.iloc[0:0]

    return df.copy()


def _empty_result_hint(
    *,
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
) -> str:
    if search_text:
        return (
            "No exact matches were found. Try lexical_search_rows with broader "
            "keywords, or remove the search_text filter and search by category or intent."
        )
    if category:
        return (
            "No rows matched this category. Use list_categories to inspect the "
            "available category labels."
        )
    if intent:
        return (
            "No rows matched this intent. Use list_intents to inspect the available "
            "intent labels, optionally filtered by category."
        )
    return "No rows matched. Try a broader category, intent, or search phrase."


def _row_to_example(row: pd.Series, *, include_responses: bool = True) -> dict[str, Any]:
    metadata = _row_metadata(row)
    example: dict[str, Any] = {
        **metadata,
        "customer_request": row["instruction"],
        "evidence": metadata,
    }
    if include_responses:
        example["agent_response"] = row["response"]
    return example


def _retrieval_diagnostics(
    *,
    strategy: str,
    query: str | None,
    category: str | None,
    intent: str | None,
    n: int,
    offset: int,
    total_candidates: int,
    total_matches: int,
    examples: list[dict[str, Any]],
    query_terms: list[str] | None = None,
    expanded_terms: list[str] | None = None,
    inferred_filters: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build diagnostics that separate retrieval quality from answer quality."""

    top_rows = []
    for example in examples:
        top_row: dict[str, Any] = {
            "row_id": example.get("row_id"),
            "category": example.get("category"),
            "intent": example.get("intent"),
        }
        if "lexical_score" in example:
            top_row["score"] = example["lexical_score"]
        if "matched_terms" in example:
            top_row["matched_terms"] = example["matched_terms"]
        top_rows.append(top_row)

    return {
        "is_full_rag": False,
        "retrieval_scope": "bitext_dataset_rows",
        "strategy": strategy,
        "query": query,
        "filters": {
            "category": category,
            "intent": intent,
            "inferred": inferred_filters or {},
        },
        "top_k": n,
        "offset": offset,
        "total_candidates": total_candidates,
        "total_matches": total_matches,
        "returned": len(examples),
        "query_terms": query_terms or [],
        "expanded_terms": expanded_terms or [],
        "top_rows": top_rows,
    }


def _value_counts(
    df: pd.DataFrame, column: str, *, limit: int = 20
) -> list[dict[str, Any]]:
    counts = df[column].value_counts().head(limit)
    key = "category" if column == "category" else "intent"
    return [
        {
            key: (
                _display_category(value)
                if key == "category"
                else _display_intent(value)
            ),
            "count": int(count),
        }
        for value, count in counts.items()
    ]


def list_categories(include_counts: bool = True) -> dict[str, Any]:
    """Return customer support categories in the dataset."""

    df = load_customer_support_dataset()
    if include_counts:
        categories: list[Any] = _value_counts(df, "category", limit=100)
    else:
        categories = sorted({_display_category(value) for value in df["category"]})
    return {
        "error": None,
        "total_rows": int(len(df)),
        "total_categories": len(df["category"].unique()),
        "categories": categories,
        "next_step_hint": "Use a category value with list_intents, count_rows, show_examples, intent_distribution, or summarize_subset.",
    }


def list_intents(
    category: str | None = None, include_counts: bool = True
) -> dict[str, Any]:
    """Return customer support intents, optionally within a category."""

    df = _filter_rows(category=category)
    if include_counts:
        intents: list[Any] = _value_counts(df, "intent", limit=100)
    else:
        intents = sorted({_display_intent(value) for value in df["intent"]})
    return {
        "error": None,
        "category_filter": category,
        "total_rows": int(len(df)),
        "total_intents": len(df["intent"].unique()),
        "intents": intents,
        "next_step_hint": (
            "Use an intent value with filter_by_intent, count_rows, show_examples, or summarize_subset."
            if len(df)
            else _empty_result_hint(category=category)
        ),
    }


def filter_by_category(category: str, limit: int = 5) -> dict[str, Any]:
    """Filter rows by category and return a preview for the next tool step."""

    df = _filter_rows(category=category)
    next_step_hint = (
        "Use count_rows, show_examples, intent_distribution, or summarize_subset with this category."
        if len(df)
        else _empty_result_hint(category=category)
    )
    return {
        "error": None,
        "filter": {"category": category},
        "row_count": int(len(df)),
        "matched_categories": sorted(
            {_display_category(value) for value in df["category"]}
        ),
        "top_intents": _value_counts(df, "intent", limit=10),
        "preview": [
            _row_to_example(row, include_responses=False)
            for _, row in df.head(limit).iterrows()
        ],
        "next_step_hint": next_step_hint,
    }


def filter_by_intent(intent: str, limit: int = 5) -> dict[str, Any]:
    """Filter rows by intent and return a preview for the next tool step."""

    df = _filter_rows(intent=intent)
    next_step_hint = (
        "Use count_rows or show_examples with this intent."
        if len(df)
        else _empty_result_hint(intent=intent)
    )
    return {
        "error": None,
        "filter": {"intent": intent},
        "row_count": int(len(df)),
        "matched_intents": sorted({_display_intent(value) for value in df["intent"]}),
        "matched_categories": sorted(
            {_display_category(value) for value in df["category"]}
        ),
        "preview": [
            _row_to_example(row, include_responses=False)
            for _, row in df.head(limit).iterrows()
        ],
        "next_step_hint": next_step_hint,
    }


def count_rows(
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
) -> dict[str, Any]:
    """Count rows matching optional category, intent, or free-text filters."""

    df = _filter_rows(category=category, intent=intent, search_text=search_text)
    next_step_hint = (
        "Use show_examples, intent_distribution, or summarize_subset to inspect this subset."
        if len(df)
        else _empty_result_hint(
            category=category, intent=intent, search_text=search_text
        )
    )
    return {
        "error": None,
        "filters": {
            "category": category,
            "intent": intent,
            "search_text": search_text,
        },
        "row_count": int(len(df)),
        "matched_categories": sorted(
            {_display_category(value) for value in df["category"]}
        ),
        "matched_intents": sorted({_display_intent(value) for value in df["intent"]})[:30],
        "next_step_hint": next_step_hint,
    }


def show_examples(
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
    n: int = 3,
    offset: int = 0,
    include_responses: bool = True,
) -> dict[str, Any]:
    """Show representative customer support examples from a filtered subset."""

    source_df = load_customer_support_dataset()
    df = _filter_rows(category=category, intent=intent, search_text=search_text)
    rows = df.iloc[offset : offset + n]
    examples = [
        _row_to_example(row, include_responses=include_responses)
        for _, row in rows.iterrows()
    ]
    return {
        "error": None,
        "filters": {
            "category": category,
            "intent": intent,
            "search_text": search_text,
        },
        "total_matches": int(len(df)),
        "offset": offset,
        "returned": len(examples),
        "next_offset": offset + len(examples),
        "examples": examples,
        "next_step_hint": (
            "Use the same filters with a higher offset to fetch more examples."
            if examples
            else _empty_result_hint(
                category=category, intent=intent, search_text=search_text
            )
        ),
        "retrieval_diagnostics": _retrieval_diagnostics(
            strategy="filter_scan",
            query=search_text,
            category=category,
            intent=intent,
            n=n,
            offset=offset,
            total_candidates=int(len(source_df)),
            total_matches=int(len(df)),
            examples=examples,
            inferred_filters=_infer_filters(search_text),
        ),
    }


def search_rows(search_text: str, n: int = 5, offset: int = 0) -> dict[str, Any]:
    """Search rows using a natural-language phrase."""

    exact_result = show_examples(search_text=search_text, n=n, offset=offset)
    exact_result["search_strategy"] = "exact_or_inferred_filter"
    exact_result["retrieval_diagnostics"]["strategy"] = "exact_or_inferred_filter"
    if exact_result["total_matches"]:
        return exact_result

    lexical_result = lexical_search_rows(query=search_text, n=n, offset=offset)
    lexical_result["search_strategy"] = "lexical_fallback"
    lexical_result["retrieval_diagnostics"]["strategy"] = "lexical_fallback"
    return lexical_result


def lexical_search_rows(
    query: str,
    category: str | None = None,
    intent: str | None = None,
    n: int = 5,
    offset: int = 0,
) -> dict[str, Any]:
    """Search rows using BM25-style lexical scoring over dataset text."""

    inferred_filters = _infer_filters(query)
    category = category or inferred_filters.get("category")
    intent = intent or inferred_filters.get("intent")
    source_df = load_customer_support_dataset()
    df = _filter_rows(category=category, intent=intent)
    query_tokens = _tokenize(query)
    expanded_terms = _expanded_query_terms(query)
    if not query_tokens or df.empty:
        examples: list[dict[str, Any]] = []
        return {
            "error": "empty_query",
            "filters": {
                "category": category,
                "intent": intent,
                "query": query,
            },
            "total_matches": 0,
            "offset": offset,
            "returned": 0,
            "next_offset": offset,
            "examples": [],
            "search_strategy": "lexical_bm25_style",
            "retrieval_diagnostics": _retrieval_diagnostics(
                strategy="lexical_bm25_style",
                query=query,
                category=category,
                intent=intent,
                n=n,
                offset=offset,
                total_candidates=int(len(source_df)),
                total_matches=0,
                examples=examples,
                query_terms=query_tokens,
                expanded_terms=expanded_terms,
                inferred_filters=inferred_filters,
            ),
            "next_step_hint": (
                "No lexical query terms were available. Try broader keywords, "
                "or search by category or intent."
            ),
        }

    documents = [
        _tokenize(str(text)) for text in df["search_text"].fillna("").astype(str)
    ]
    total_docs = len(documents)
    avg_doc_len = (
        sum(len(document) for document in documents) / total_docs if total_docs else 0
    )
    unique_query_tokens = sorted(set(query_tokens))
    scoring_terms = expanded_terms or unique_query_tokens
    document_frequency = {
        token: sum(1 for document in documents if token in set(document))
        for token in scoring_terms
    }

    scored_rows: list[tuple[float, int]] = []
    k1 = 1.5
    b = 0.75
    for position, document in enumerate(documents):
        if not document:
            continue
        score = 0.0
        doc_len = len(document)
        for token in scoring_terms:
            term_frequency = document.count(token)
            if not term_frequency:
                continue
            doc_freq = document_frequency[token]
            inverse_doc_freq = math.log(
                1 + ((total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            )
            denominator = term_frequency + k1 * (
                1 - b + b * (doc_len / max(avg_doc_len, 1))
            )
            score += inverse_doc_freq * (
                (term_frequency * (k1 + 1)) / denominator
            )
        if score > 0:
            scored_rows.append((score, position))

    scored_rows.sort(key=lambda item: item[0], reverse=True)
    selected = scored_rows[offset : offset + n]
    examples = [
        {
            **_row_to_example(df.iloc[position], include_responses=True),
            "lexical_score": round(score, 4),
            "matched_terms": [
                term for term in scoring_terms if term in set(documents[position])
            ],
        }
        for score, position in selected
    ]
    return {
        "error": None,
        "filters": {
            "category": category,
            "intent": intent,
            "query": query,
        },
        "total_matches": len(scored_rows),
        "offset": offset,
        "returned": len(examples),
        "next_offset": offset + len(examples),
        "examples": examples,
        "search_strategy": "lexical_bm25_style",
        "query_terms": unique_query_tokens,
        "expanded_terms": expanded_terms,
        "retrieval_diagnostics": _retrieval_diagnostics(
            strategy="lexical_bm25_style",
            query=query,
            category=category,
            intent=intent,
            n=n,
            offset=offset,
            total_candidates=int(len(source_df)),
            total_matches=len(scored_rows),
            examples=examples,
            query_terms=unique_query_tokens,
            expanded_terms=expanded_terms,
            inferred_filters=inferred_filters,
        ),
        "next_step_hint": (
            "Use the same query with a higher offset to inspect more lexical matches."
            if examples
            else "No lexical matches were found. Try broader or fewer keywords."
        ),
    }


def intent_distribution(category: str | None = None) -> dict[str, Any]:
    """Return the intent distribution for all rows or a category subset."""

    df = _filter_rows(category=category)
    total = len(df)
    distribution = []
    for intent, count in df["intent"].value_counts().items():
        distribution.append(
            {
                "intent": _display_intent(intent),
                "count": int(count),
                "percentage": round((int(count) / total) * 100, 2) if total else 0.0,
            }
        )
    return {
        "error": None,
        "category_filter": category,
        "total_rows": int(total),
        "total_intents": len(distribution),
        "distribution": distribution,
        "next_step_hint": (
            "Use show_examples or summarize_subset with this category to inspect representative rows."
            if total
            else _empty_result_hint(category=category)
        ),
    }


def summarize_subset(
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
    focus: str = "both",
    max_examples: int = 30,
) -> dict[str, Any]:
    """Collect grounded samples and counts for LLM summarization."""

    source_df = load_customer_support_dataset()
    df = _filter_rows(category=category, intent=intent, search_text=search_text)
    sample = df.head(max_examples)
    include_responses = focus in {"responses", "both"}
    examples = [
        _row_to_example(row, include_responses=include_responses)
        for _, row in sample.iterrows()
    ]
    return {
        "error": None,
        "filters": {
            "category": category,
            "intent": intent,
            "search_text": search_text,
            "focus": focus,
        },
        "total_matches": int(len(df)),
        "top_categories": _value_counts(df, "category", limit=10),
        "top_intents": _value_counts(df, "intent", limit=15),
        "examples": examples,
        "evidence_rows": [
            {
                "row_id": example.get("row_id"),
                "category": example.get("category"),
                "intent": example.get("intent"),
            }
            for example in examples
        ],
        "retrieval_diagnostics": _retrieval_diagnostics(
            strategy="summary_filter_scan",
            query=search_text,
            category=category,
            intent=intent,
            n=max_examples,
            offset=0,
            total_candidates=int(len(source_df)),
            total_matches=int(len(df)),
            examples=examples,
            inferred_filters=_infer_filters(search_text),
        ),
        "summary_instruction": SUMMARY_INSTRUCTION,
        "next_step_hint": (
            "Use these grounded examples and counts only; do not add outside knowledge."
            if len(df)
            else _empty_result_hint(
                category=category, intent=intent, search_text=search_text
            )
        ),
    }


def get_tool_definitions() -> list[StructuredTool]:
    """Return LangChain tools with clear descriptions and Pydantic schemas."""

    return [
        StructuredTool.from_function(
            func=list_categories,
            name="list_categories",
            description="List customer support categories in the Bitext dataset, with optional counts.",
            args_schema=ListCategoriesInput,
        ),
        StructuredTool.from_function(
            func=list_intents,
            name="list_intents",
            description="List customer support intents globally or inside a category such as ACCOUNT.",
            args_schema=ListIntentsInput,
        ),
        StructuredTool.from_function(
            func=filter_by_category,
            name="filter_by_category",
            description="First-step tool for questions about a category. Confirms matching rows before counting, examples, distributions, or summaries.",
            args_schema=FilterByCategoryInput,
        ),
        StructuredTool.from_function(
            func=filter_by_intent,
            name="filter_by_intent",
            description="First-step tool for questions about an intent. Confirms matching rows before counting or examples.",
            args_schema=FilterByIntentInput,
        ),
        StructuredTool.from_function(
            func=count_rows,
            name="count_rows",
            description="Count dataset rows matching optional category, intent, or search text filters.",
            args_schema=CountRowsInput,
        ),
        StructuredTool.from_function(
            func=show_examples,
            name="show_examples",
            description="Show example customer requests and responses from a filtered dataset subset.",
            args_schema=ShowExamplesInput,
        ),
        StructuredTool.from_function(
            func=search_rows,
            name="search_rows",
            description="Search rows by a natural-language phrase like 'people wanting their money back'.",
            args_schema=SearchRowsInput,
        ),
        StructuredTool.from_function(
            func=lexical_search_rows,
            name="lexical_search_rows",
            description=(
                "BM25-style lexical keyword search over customer requests and "
                "agent responses. Use when exact search has no matches or the "
                "user gives a vague phrase."
            ),
            args_schema=LexicalSearchRowsInput,
        ),
        StructuredTool.from_function(
            func=intent_distribution,
            name="intent_distribution",
            description="Return a count and percentage distribution of intents, optionally within a category.",
            args_schema=IntentDistributionInput,
        ),
        StructuredTool.from_function(
            func=summarize_subset,
            name="summarize_subset",
            description="Collect grounded rows and statistics for open-ended summarization questions.",
            args_schema=SummarizeSubsetInput,
        ),
    ]


def get_tool_registry() -> dict[str, StructuredTool]:
    """Return tools indexed by tool name."""

    return {tool.name: tool for tool in get_tool_definitions()}
