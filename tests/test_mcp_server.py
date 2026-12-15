"""End-to-end test of the MCP server over stdio.

This one starts the real server as a subprocess and talks to it with the MCP
client, so it checks the parts the unit tests cannot: that `python -m
mcp_server.server` starts, publishes its three tools, and answers a call.

It needs the MCP SDK, which the app itself does not use, so it skips cleanly
when that is not installed:

    pip install -r mcp_server/requirements-mcp.txt
    python -m pytest tests/test_mcp_server.py -q
"""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="MCP SDK not installed (see mcp_server/requirements-mcp.txt)")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


async def _round_trip():
    params = StdioServerParameters(
        command=__import__("sys").executable,
        args=["-m", "mcp_server.server"],
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(tool.name for tool in tools.tools)

            ok = await session.call_tool(
                "get_employee_policy", {"employee_id": "EMP-1002", "topic": "leave"}
            )
            blocked = await session.call_tool(
                "run_select", {"sql": "DELETE FROM leave_balances"}
            )
            return names, ok.content[0].text, blocked.content[0].text


def test_server_starts_and_serves_its_three_tools():
    names, lookup, blocked = asyncio.run(_round_trip())

    assert names == ["get_employee_policy", "list_tables", "run_select"]
    assert '"found": true' in lookup
    assert "Arjun Reddy" in lookup
    # The write never runs: the SQL allowlist refuses it inside the server.
    assert "only SELECT queries are allowed" in blocked
