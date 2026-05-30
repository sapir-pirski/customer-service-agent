"""Tests for the interactive query recommender."""

import unittest

from src.agent import CustomerServiceAgent
from src.recommender import (
    build_recommendation,
    is_confirmation,
    is_refinement,
    make_recommendation,
    refine_recommendation,
)
from src.tools import get_tool_registry


class RecommenderTests(unittest.TestCase):
    """Recommendation selection, refinement, and execution checks."""

    def test_recommendation_uses_user_profile_topic(self) -> None:
        recommendation = build_recommendation(
            profile={"frequent_topics": {"refund": 3}},
            recent_counts=[],
            last_examples=None,
            messages=[],
        )

        self.assertEqual(recommendation["category"], "REFUND")
        self.assertEqual(recommendation["action"], "distribution")
        self.assertIn("REFUND", recommendation["query"])

    def test_refinement_changes_action_and_category(self) -> None:
        pending = make_recommendation(
            category="REFUND",
            action="distribution",
            source="test",
        )

        refined = refine_recommendation(
            pending,
            "I'd rather see 4 shipping examples instead.",
        )

        self.assertTrue(is_refinement("make it about shipping"))
        self.assertEqual(refined["category"], "SHIPPING")
        self.assertEqual(refined["action"], "examples")
        self.assertEqual(refined["n"], 4)

    def test_confirmation_accepts_example_phrase(self) -> None:
        self.assertTrue(is_confirmation("Yes, do it."))

    def test_recommendation_execution_updates_count_memory(self) -> None:
        agent = CustomerServiceAgent.__new__(CustomerServiceAgent)
        agent.tool_registry = get_tool_registry()

        result = agent._execute_recommendation(
            {
                "query": "Yes, do it.",
                "reasoning_steps": [],
                "recent_counts": [],
                "last_examples": None,
            },
            make_recommendation(
                category="REFUND",
                action="count",
                source="test",
            ),
        )

        self.assertEqual(result["route"], "recommendation")
        self.assertIsNone(result["pending_recommendation"])
        self.assertIn("REFUND", result["final_answer"])
        self.assertEqual(
            result["recent_counts"][-1]["filters"]["category"],
            "REFUND",
        )


if __name__ == "__main__":
    unittest.main()
