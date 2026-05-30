"""Pydantic schemas for agent routing and dataset tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RouteResult(BaseModel):
    """Classification result produced before tool selection."""

    route: Literal["structured", "unstructured", "out_of_scope"]
    reason: str


class ListCategoriesInput(BaseModel):
    """Input for the category listing tool."""

    include_counts: bool = Field(
        default=True, description="Whether to include row counts per category."
    )


class ListIntentsInput(BaseModel):
    """Input for the intent listing tool."""

    category: str | None = Field(
        default=None, description="Optional category filter, such as ACCOUNT."
    )
    include_counts: bool = Field(
        default=True, description="Whether to include row counts per intent."
    )


class FilterByCategoryInput(BaseModel):
    """Input for category filtering."""

    category: str = Field(description="Category to filter by, such as REFUND.")
    limit: int = Field(
        default=5, ge=0, le=20, description="Number of preview rows to return."
    )


class FilterByIntentInput(BaseModel):
    """Input for intent filtering."""

    intent: str = Field(description="Intent to filter by, such as get_refund.")
    limit: int = Field(
        default=5, ge=0, le=20, description="Number of preview rows to return."
    )


class CountRowsInput(BaseModel):
    """Input for row counting."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    search_text: str | None = Field(
        default=None,
        description="Optional free-text search over requests, responses, category, and intent.",
    )


class ShowExamplesInput(BaseModel):
    """Input for showing dataset examples."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    search_text: str | None = Field(
        default=None, description="Optional free-text search, such as 'money back'."
    )
    n: int = Field(default=3, ge=1, le=20, description="Number of examples to return.")
    offset: int = Field(
        default=0,
        ge=0,
        description="Number of matching examples to skip for follow-up requests.",
    )
    include_responses: bool = Field(
        default=True, description="Whether to include agent responses."
    )


class SearchRowsInput(BaseModel):
    """Input for free-text search."""

    search_text: str = Field(description="Text to search for, such as 'money back'.")
    n: int = Field(default=5, ge=1, le=20, description="Number of rows to return.")
    offset: int = Field(default=0, ge=0, description="Number of matching rows to skip.")


class LexicalSearchRowsInput(BaseModel):
    """Input for lexical search over dataset text."""

    query: str = Field(
        description="Keyword-style query for lexical search over requests and responses."
    )
    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    n: int = Field(default=5, ge=1, le=20, description="Number of rows to return.")
    offset: int = Field(default=0, ge=0, description="Number of matching rows to skip.")


class IntentDistributionInput(BaseModel):
    """Input for intent distribution."""

    category: str | None = Field(default=None, description="Optional category filter.")


class SummarizeSubsetInput(BaseModel):
    """Input for collecting rows for grounded summarization."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    search_text: str | None = Field(default=None, description="Optional search phrase.")
    focus: Literal["requests", "responses", "both"] = Field(
        default="both", description="Summarize requests, responses, or both."
    )
    max_examples: int = Field(
        default=30, ge=5, le=100, description="Maximum rows to include."
    )


class ReasoningStep(BaseModel):
    """Reasoning step displayed by the CLI."""

    kind: str
    title: str
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)
