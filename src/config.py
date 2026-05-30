"""Configuration helpers for the customer service analyst agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration is missing."""


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from `.env` and environment variables."""

    nebius_api_key: str | None
    nebius_base_url: str
    nebius_model: str
    router_model: str
    max_agent_iterations: int
    checkpoint_db_path: Path
    profiles_dir: Path
    trace_log_path: Path


def get_settings() -> Settings:
    """Load application settings."""

    load_dotenv(PROJECT_ROOT / ".env")

    max_iterations_raw = os.getenv("MAX_AGENT_ITERATIONS", "12")
    try:
        max_agent_iterations = int(max_iterations_raw)
    except ValueError:
        max_agent_iterations = 12

    return Settings(
        nebius_api_key=os.getenv("NEBIUS_API_KEY"),
        nebius_base_url=os.getenv(
            "NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1"
        ),
        nebius_model=os.getenv(
            "NEBIUS_MODEL", "meta-llama/Llama-3.3-70B-Instruct"
        ),
        router_model=os.getenv(
            "ROUTER_MODEL",
            os.getenv("NEBIUS_MODEL", "meta-llama/Llama-3.3-70B-Instruct"),
        ),
        max_agent_iterations=min(max(max_agent_iterations, 10), 15),
        checkpoint_db_path=PROJECT_ROOT
        / os.getenv("CHECKPOINT_DB_PATH", "storage/checkpoints/langgraph.sqlite"),
        profiles_dir=PROJECT_ROOT / os.getenv("PROFILES_DIR", "storage/profiles"),
        trace_log_path=PROJECT_ROOT
        / os.getenv("TRACE_LOG_PATH", "storage/traces/agent_traces.jsonl"),
    )


def create_chat_model(*, model_name: str | None = None, temperature: float = 0.0):
    """Create an OpenAI-compatible ChatOpenAI client for Nebius Token Factory."""

    settings = get_settings()
    if not settings.nebius_api_key:
        raise ConfigurationError(
            "NEBIUS_API_KEY is missing. Copy .env.example to .env and set the key."
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        api_key=settings.nebius_api_key,
        base_url=settings.nebius_base_url,
        model=model_name or settings.nebius_model,
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )
