"""Tests for dataset tools."""

import unittest

from src.tools import (
    count_rows,
    intent_distribution,
    lexical_search_rows,
    list_categories,
    search_rows,
    show_examples,
)


class ToolTests(unittest.TestCase):
    """Dataset tool behavior checks."""

    def test_list_categories_contains_refund(self) -> None:
        result = list_categories()
        categories = {item["category"] for item in result["categories"]}
        self.assertIn("REFUND", categories)

    def test_count_refunds(self) -> None:
        result = count_rows(category="REFUND")
        self.assertGreater(result["row_count"], 0)
        self.assertIn("REFUND", result["matched_categories"])

    def test_show_shipping_examples(self) -> None:
        result = show_examples(category="SHIPPING", n=2)
        self.assertEqual(result["returned"], 2)
        self.assertEqual(result["examples"][0]["category"], "SHIPPING")

    def test_account_intent_distribution(self) -> None:
        result = intent_distribution(category="ACCOUNT")
        self.assertGreater(result["total_rows"], 0)
        self.assertGreater(result["total_intents"], 0)

    def test_empty_exact_search_returns_next_step_hint(self) -> None:
        result = count_rows(search_text="zzzxxyy qqqq")
        self.assertEqual(result["row_count"], 0)
        self.assertIn("Try lexical_search_rows", result["next_step_hint"])

    def test_lexical_search_finds_vague_phrase(self) -> None:
        result = lexical_search_rows("human representative escalation", n=2)
        self.assertGreater(result["total_matches"], 0)
        self.assertEqual(result["search_strategy"], "lexical_bm25_style")
        self.assertLessEqual(result["returned"], 2)
        self.assertIn("retrieval_diagnostics", result)
        self.assertIn("expanded_terms", result)
        self.assertIn("row_id", result["examples"][0])

    def test_search_rows_uses_lexical_fallback(self) -> None:
        result = search_rows("human representative escalation", n=2)
        self.assertIn(
            result["search_strategy"],
            {"exact_or_inferred_filter", "lexical_fallback"},
        )
        self.assertGreater(result["total_matches"], 0)

    def test_lexical_search_uses_inferred_refund_filter(self) -> None:
        result = lexical_search_rows("people wanting their money back", n=3)
        categories = {example["category"] for example in result["examples"]}
        self.assertEqual(categories, {"REFUND"})
        self.assertEqual(
            result["retrieval_diagnostics"]["filters"]["inferred"]["category"],
            "REFUND",
        )


if __name__ == "__main__":
    unittest.main()
