"""Tests for the query router."""

import unittest

from src.router import classify_query, classify_query_parts, is_mixed_scope_query


class RouterTests(unittest.TestCase):
    """Router behavior checks."""

    def test_structured_query(self) -> None:
        result = classify_query("What categories exist in the dataset?")
        self.assertEqual(result.route, "structured")

    def test_unstructured_query(self) -> None:
        result = classify_query("Summarize how agents respond to complaint intents.")
        self.assertEqual(result.route, "unstructured")

    def test_out_of_scope_query(self) -> None:
        result = classify_query("Who is the president of France?")
        self.assertEqual(result.route, "out_of_scope")

    def test_crm_query_is_out_of_scope(self) -> None:
        result = classify_query("What's the best CRM software for handling complaints?")
        self.assertEqual(result.route, "out_of_scope")

    def test_mixed_scope_query_is_split_and_classified(self) -> None:
        parts = classify_query_parts(
            "How many refund requests are in the dataset and what is the capital of Russia?"
        )

        self.assertTrue(is_mixed_scope_query("How many refunds and what is the capital of Russia?"))
        self.assertEqual([part.route for part in parts], ["structured", "out_of_scope"])
        self.assertIn("refund", parts[0].text.lower())


if __name__ == "__main__":
    unittest.main()
