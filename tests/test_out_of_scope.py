"""Out-of-scope behavior tests."""

import unittest

from src.router import classify_query


class OutOfScopeTests(unittest.TestCase):
    """Out-of-scope behavior checks."""

    def test_poem_is_out_of_scope(self) -> None:
        result = classify_query("Write me a poem about customer service.")
        self.assertEqual(result.route, "out_of_scope")


if __name__ == "__main__":
    unittest.main()
