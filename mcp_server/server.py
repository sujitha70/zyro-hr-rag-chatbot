"""MCP server: exposes the HR Postgres database as tools for an agent.

Model Context Protocol (MCP) is a small standard for handing tools to an
agent. This file is the server side: it publishes three tools and returns
JSON strings. All the real work is in pg_tools.py, so this file stays short.

Run it (from the repo root):

    pip install -r mcp_server/requirements-mcp.txt
    python -m mcp_server.server

By default it uses the bundled SQLite demo database, so it works with no
setup at all. Set DATABASE_URL to point it at a real PostgreSQL database:

    export DATABASE_URL="postgresql://zyro:zyro@localhost:5432/zyro_hr"
    python -m mcp_server.server
"""

from __future__ import annotations

import json

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer

from guardrails import audit
from guardrails.tool_policy import ToolCallRejected, validate_tool_call
from mcp_server import pg_tools

mcp = _MCPServer("zyro-hr-postgres")


def _guarded(tool_name: str, arguments: dict, runner):
    """Validate the call, run it, and turn every failure into readable text.

    The same two checks the app uses: is this tool allowed in this session,
    and do the arguments match the JSON schema? A rejected call is logged and
    comes back as an error message, never as an exception that kills the
    server.
    """
    try:
        validate_tool_call(tool_name, arguments)
        result = runner(**arguments)
        return json.dumps(result, indent=2, default=str)
    except ToolCallRejected as rejected:
        audit.log_rejected_tool_call(tool_name, rejected.reason, arguments)
        return json.dumps({"error": f"rejected: {rejected.reason}"})
    except pg_tools.SqlRejected as rejected:
        audit.log_rejected_tool_call(tool_name, str(rejected), arguments)
        return json.dumps({"error": f"rejected: {rejected}"})
    except Exception as exc:  # database down, bad connection string, ...
        return json.dumps({"error": f"tool failed: {exc}"})


@mcp.tool()
def list_tables() -> str:
    """List the tables and columns this server will let you read."""
    return _guarded("list_tables", {}, pg_tools.list_tables)


@mcp.tool()
def run_select(sql: str) -> str:
    """Run one read-only SELECT against the allowlisted HR tables.

    Only SELECT is accepted. One statement per call, no comments, and only
    the tables/columns on the allowlist. Results are capped at 50 rows.
    """
    return _guarded("run_select", {"sql": sql}, pg_tools.run_select)


@mcp.tool()
def get_employee_policy(employee_id: str, topic: str = "") -> str:
    """Look up one employee's record, matching policies and leave balances.

    employee_id looks like "EMP-1002". topic narrows the policies, for
    example "leave", "travel" or "wfh".
    """
    return _guarded(
        "get_employee_policy",
        {"employee_id": employee_id, "topic": topic},
        pg_tools.get_employee_policy,
    )


if __name__ == "__main__":
    mcp.run()  # stdio transport, the default for desktop MCP hosts
