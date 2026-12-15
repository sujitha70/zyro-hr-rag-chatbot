"""Tool-call validation: the allowlist and the JSON schema."""

import pytest

from guardrails.tool_policy import (
    DEFAULT_SESSION_TOOLS,
    ToolCallRejected,
    validate_tool_call,
)


def test_valid_call_passes():
    assert validate_tool_call("get_employee_policy", {"employee_id": "EMP-1002"}) is True


def test_optional_argument_is_fine():
    assert validate_tool_call(
        "get_employee_policy", {"employee_id": "EMP-1002", "topic": "leave"}
    ) is True


def test_tool_outside_the_session_allowlist_is_rejected():
    with pytest.raises(ToolCallRejected) as err:
        validate_tool_call("delete_employee", {"employee_id": "EMP-1002"})
    assert "allowlist" in str(err.value)


def test_missing_required_argument_is_rejected():
    with pytest.raises(ToolCallRejected) as err:
        validate_tool_call("run_select", {})
    assert "required property" in str(err.value)


def test_wrong_argument_type_is_rejected():
    with pytest.raises(ToolCallRejected) as err:
        validate_tool_call("get_employee_policy", {"employee_id": 1002})
    assert "not of type 'string'" in str(err.value)


def test_unexpected_argument_is_rejected():
    with pytest.raises(ToolCallRejected) as err:
        validate_tool_call("run_select", {"sql": "SELECT 1", "drop_tables": True})
    assert "Additional properties" in str(err.value)


def test_arguments_must_be_an_object():
    with pytest.raises(ToolCallRejected):
        validate_tool_call("run_select", "SELECT * FROM employees")


def test_the_session_allowlist_is_read_only_tools_only():
    assert set(DEFAULT_SESSION_TOOLS) == {"list_tables", "run_select", "get_employee_policy"}
