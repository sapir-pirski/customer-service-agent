"""Tests for model-specific prompt selection."""

import unittest
from datetime import date

from src.prompts import build_agent_system_prompt, format_llama3_native_chat_prompt


class PromptTests(unittest.TestCase):
    """Prompt formatting and model-selection checks."""

    def test_llama_33_prompt_uses_llama_style_sections(self) -> None:
        prompt = build_agent_system_prompt(
            "meta-llama/Llama-3.3-70B-Instruct",
            today=date(2026, 5, 30),
        )

        self.assertIn("Cutting Knowledge Date: December 2023", prompt)
        self.assertIn("Today Date: 2026-05-30", prompt)
        self.assertIn("Role:", prompt)
        self.assertIn("Tool-use policy:", prompt)
        self.assertIn("Answer policy:", prompt)
        self.assertIn("chat API tool-calling interface", prompt)

    def test_generic_prompt_for_non_llama_models(self) -> None:
        prompt = build_agent_system_prompt("some-other-model")

        self.assertIn("customer service data analyst agent", prompt)
        self.assertNotIn("Cutting Knowledge Date", prompt)

    def test_native_llama_chat_prompt_helper_uses_required_tokens(self) -> None:
        prompt = format_llama3_native_chat_prompt("system text", "user text")

        self.assertTrue(prompt.startswith("<|begin_of_text|>"))
        self.assertIn("<|start_header_id|>system<|end_header_id|>", prompt)
        self.assertIn("<|start_header_id|>user<|end_header_id|>", prompt)
        self.assertTrue(prompt.endswith("<|start_header_id|>assistant<|end_header_id|>"))


if __name__ == "__main__":
    unittest.main()
