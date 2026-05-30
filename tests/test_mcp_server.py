"""Tests for the FastMCP server."""

import unittest

from fastmcp import Client

from mcp_server import mcp


class MCPServerTests(unittest.IsolatedAsyncioTestCase):
    """MCP tool registration and call checks."""

    async def test_mcp_exposes_required_tools(self) -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            tool_names = {tool.name for tool in tools}

        self.assertIn("list_categories", tool_names)
        self.assertIn("show_examples", tool_names)
        self.assertIn("intent_distribution", tool_names)
        self.assertIn("lexical_search_rows", tool_names)

    async def test_mcp_list_categories_call(self) -> None:
        async with Client(mcp) as client:
            result = await client.call_tool(
                "list_categories", {"include_counts": False}
            )

        self.assertFalse(result.is_error)
        self.assertEqual(result.data["total_categories"], 11)
        self.assertIn("REFUND", result.data["categories"])


if __name__ == "__main__":
    unittest.main()
