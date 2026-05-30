"""Tests for persistent checkpoint behavior."""

import tempfile
import unittest
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.memory import create_sqlite_checkpointer


class CounterState(TypedDict, total=False):
    """Tiny state used to verify checkpoint restore behavior."""

    value: int


class MemoryTests(unittest.TestCase):
    """LangGraph SQLite checkpointer checks."""

    def test_sqlite_checkpointer_restores_thread_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoint.sqlite"

            saver1, conn1 = create_sqlite_checkpointer(db_path)
            graph1 = self._build_counter_graph(saver1)
            config = {"configurable": {"thread_id": "session-a"}}
            first = graph1.invoke({}, config=config)
            self.assertEqual(first["value"], 1)
            conn1.close()

            saver2, conn2 = create_sqlite_checkpointer(db_path)
            graph2 = self._build_counter_graph(saver2)
            second = graph2.invoke({}, config=config)
            self.assertEqual(second["value"], 2)
            conn2.close()

    @staticmethod
    def _build_counter_graph(checkpointer):
        graph = StateGraph(CounterState)

        def increment(state: CounterState) -> CounterState:
            return {"value": state.get("value", 0) + 1}

        graph.add_node("increment", increment)
        graph.add_edge(START, "increment")
        graph.add_edge("increment", END)
        return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    unittest.main()
