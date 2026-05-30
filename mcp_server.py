"""FastMCP server exposing customer service dataset analysis tools."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP

from src.prompts import MCP_SERVER_INSTRUCTIONS
from src.tools import (
    count_rows as count_rows_impl,
    intent_distribution as intent_distribution_impl,
    lexical_search_rows as lexical_search_rows_impl,
    list_categories as list_categories_impl,
    list_intents as list_intents_impl,
    search_rows as search_rows_impl,
    show_examples as show_examples_impl,
    summarize_subset as summarize_subset_impl,
)

mcp = FastMCP(
    name="customer-service-data-analyst",
    instructions=MCP_SERVER_INSTRUCTIONS,
)


@mcp.tool(name="list_categories")
def list_categories(include_counts: bool = True) -> dict[str, Any]:
    """List customer support categories in the Bitext dataset."""

    return list_categories_impl(include_counts=include_counts)


@mcp.tool(name="list_intents")
def list_intents(
    category: str | None = None, include_counts: bool = True
) -> dict[str, Any]:
    """List customer support intents, optionally filtered by category."""

    return list_intents_impl(category=category, include_counts=include_counts)


@mcp.tool(name="count_rows")
def count_rows(
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
) -> dict[str, Any]:
    """Count dataset rows matching optional category, intent, or text filters."""

    return count_rows_impl(category=category, intent=intent, search_text=search_text)


@mcp.tool(name="show_examples")
def show_examples(
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
    n: int = 3,
    offset: int = 0,
    include_responses: bool = True,
) -> dict[str, Any]:
    """Show representative dataset examples for category, intent, or search filters."""

    return show_examples_impl(
        category=category,
        intent=intent,
        search_text=search_text,
        n=n,
        offset=offset,
        include_responses=include_responses,
    )


@mcp.tool(name="search_rows")
def search_rows(search_text: str, n: int = 5, offset: int = 0) -> dict[str, Any]:
    """Search customer requests and responses using natural-language text."""

    return search_rows_impl(search_text=search_text, n=n, offset=offset)


@mcp.tool(name="lexical_search_rows")
def lexical_search_rows(
    query: str,
    category: str | None = None,
    intent: str | None = None,
    n: int = 5,
    offset: int = 0,
) -> dict[str, Any]:
    """Search requests and responses with BM25-style lexical keyword scoring."""

    return lexical_search_rows_impl(
        query=query,
        category=category,
        intent=intent,
        n=n,
        offset=offset,
    )


@mcp.tool(name="intent_distribution")
def intent_distribution(category: str | None = None) -> dict[str, Any]:
    """Return intent counts and percentages, optionally within one category."""

    return intent_distribution_impl(category=category)


@mcp.tool(name="summarize_subset")
def summarize_subset(
    category: str | None = None,
    intent: str | None = None,
    search_text: str | None = None,
    focus: Literal["requests", "responses", "both"] = "both",
    max_examples: int = 30,
) -> dict[str, Any]:
    """Return grounded rows and statistics for summarizing a dataset subset."""

    return summarize_subset_impl(
        category=category,
        intent=intent,
        search_text=search_text,
        focus=focus,
        max_examples=max_examples,
    )


if __name__ == "__main__":
    mcp.run()
