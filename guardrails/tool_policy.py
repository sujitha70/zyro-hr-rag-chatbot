"""Per-session tool allowlist + JSON-schema validation of tool arguments.

Two separate checks, because they stop two different mistakes:

1. Allowlist - "may this session use this tool at all?"
   The chat session only ever needs three read-only tools. Anything else
   (a delete tool, a shell tool) is refused before we look at the arguments.

2. Schema - "are the arguments the right shape?"
   Every tool has a JSON schema. A call is validated against it before the
   tool runs, so a wrong type, a missing field or an unexpected extra field
   never reaches the database.

Both raise ToolCallRejected with a short reason, which the UI and the audit
log show as-is.
"""

from __future__ import annotations

from jsonschema import Draft7Validator

# --------------------------------------------------------------------------
# The tools the assistant is allowed to call, and the exact shape of each
# call. This is the contract: the model proposes arguments, we check them.
# --------------------------------------------------------------------------
TOOL_SCHEMAS = {
    "list_tables": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "run_select": {
        "type": "object",
        "properties": {
            "sql": {"type": "string", "minLength": 1, "maxLength": 2000},
        },
        "required": ["sql"],
        "additionalProperties": False,
    },
    "get_employee_policy": {
        "type": "object",
        "properties": {
            "employee_id": {"type": "string", "minLength": 1, "maxLength": 40},
            "topic": {"type": "string", "maxLength": 60},
        },
        "required": ["employee_id"],
        "additionalProperties": False,
    },
}

# What one chat session may use. Read-only tools only.
DEFAULT_SESSION_TOOLS = ("list_tables", "run_select", "get_employee_policy")


class ToolCallRejected(Exception):
    """Raised when a tool call is not allowed or its arguments are invalid."""

    def __init__(self, tool_name: str, reason: str):
        self.tool_name = tool_name
        self.reason = reason
        super().__init__(f"{tool_name}: {reason}")


def validate_tool_call(tool_name, arguments, allowed_tools=DEFAULT_SESSION_TOOLS):
    """Raise ToolCallRejected unless this call is allowed and well shaped.

    Returns True when the call is fine, so callers can write:
        if validate_tool_call(name, args): ...run it...
    """
    # 1. allowlist
    if tool_name not in allowed_tools:
        raise ToolCallRejected(
            str(tool_name), f"tool '{tool_name}' is not in this session's allowlist"
        )

    # 2. arguments must be a dict, not a JSON string or a list
    if not isinstance(arguments, dict):
        raise ToolCallRejected(
            tool_name, f"arguments must be an object, got {type(arguments).__name__}"
        )

    # 3. JSON schema
    schema = TOOL_SCHEMAS[tool_name]
    errors = sorted(Draft7Validator(schema).iter_errors(arguments), key=lambda e: e.path)
    if errors:
        first = errors[0]
        where = ".".join(str(p) for p in first.path) or "arguments"
        raise ToolCallRejected(tool_name, f"{where}: {first.message}")

    return True


def describe_tools(allowed_tools=DEFAULT_SESSION_TOOLS):
    """Small table for the demo panel: tool name -> short description."""
    return [
        {
            "tool": name,
            "allowed this session": name in allowed_tools,
            "arguments": ", ".join(TOOL_SCHEMAS[name]["properties"]) or "(none)",
        }
        for name in TOOL_SCHEMAS
    ]
