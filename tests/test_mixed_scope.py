"""Tests for mixed in-scope and out-of-scope inputs."""

import unittest

from src.agent import CustomerServiceAgent
from src.tools import get_tool_registry


class MixedScopeTests(unittest.TestCase):
    """Mixed-scope routing and deterministic sub-question handling."""

    def test_mixed_scope_node_answers_dataset_part_and_refuses_other_part(self) -> None:
        agent = CustomerServiceAgent.__new__(CustomerServiceAgent)
        agent.tool_registry = get_tool_registry()

        result = agent._mixed_scope_router(
            {
                "query": "How many refund requests are in the dataset and what is the capital of Russia?",
                "reasoning_steps": [],
                "recent_counts": [],
                "last_examples": None,
            }
        )

        self.assertEqual(result["route"], "structured")
        self.assertIn("Dataset part", result["final_answer"])
        self.assertIn("REFUND", result["final_answer"])
        self.assertIn("Out-of-scope part", result["final_answer"])
        self.assertIn("capital of Russia", result["final_answer"])
        self.assertIn(
            "Mixed-scope router",
            [step["title"] for step in result["reasoning_steps"]],
        )
        self.assertTrue(
            any(step.get("kind") == "validation" for step in result["reasoning_steps"])
        )

    def test_non_mixed_scope_node_continues_to_normal_router(self) -> None:
        agent = CustomerServiceAgent.__new__(CustomerServiceAgent)

        result = agent._mixed_scope_router(
            {
                "query": "How many refund requests are in the dataset?",
                "reasoning_steps": [],
            }
        )

        self.assertEqual(result["final_answer"], "")


if __name__ == "__main__":
    unittest.main()
