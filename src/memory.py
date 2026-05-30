"""Persistent LangGraph checkpoint helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


def create_sqlite_checkpointer(db_path: Path) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Create a persistent SQLite checkpointer and keep its connection open."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path), check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    return SqliteSaver(connection), connection
