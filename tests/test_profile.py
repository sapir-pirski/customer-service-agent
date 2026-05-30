"""Tests for persistent user profile memory."""

import tempfile
import unittest
from pathlib import Path

from src.profile import (
    is_profile_question,
    load_user_profile,
    render_profile,
    save_user_profile,
    update_profile_from_query,
)


class ProfileTests(unittest.TestCase):
    """Profile persistence and rendering checks."""

    def test_profile_persists_distilled_facts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            profiles_dir = Path(tmpdir)
            profile = load_user_profile(profiles_dir, "user-a")
            profile, changes = update_profile_from_query(
                profile,
                "My name is Sapir. I prefer concise answers about refund data.",
            )
            self.assertIn("name: Sapir", changes)
            save_user_profile(profiles_dir, profile)

            restored = load_user_profile(profiles_dir, "user-a")
            self.assertEqual(restored["name"], "Sapir")
            self.assertTrue(restored["preferences"])
            self.assertIn("refund", restored["frequent_topics"])

    def test_profile_question_renders_profile(self) -> None:
        profile = {
            "user_id": "user-b",
            "name": "Dana",
            "preferences": ["short summaries"],
            "facts": [],
            "frequent_topics": {"shipping": 2},
        }
        self.assertTrue(is_profile_question("What do you remember about me?"))
        rendered = render_profile(profile)
        self.assertIn("Dana", rendered)
        self.assertIn("short summaries", rendered)
        self.assertIn("shipping", rendered)


if __name__ == "__main__":
    unittest.main()
