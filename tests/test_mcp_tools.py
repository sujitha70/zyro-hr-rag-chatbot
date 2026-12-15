"""The Postgres tools: the read-only allowlist, the row cap, and the
employee-policy lookup, all against the bundled sample database."""

import pytest

from mcp_server import pg_tools


@pytest.fixture(autouse=True)
def fresh_backend():
    pg_tools.reset_backend()
    yield
    pg_tools.reset_backend()


def test_list_tables_returns_the_allowlist():
    result = pg_tools.list_tables()
    names = {table["table"] for table in result["tables"]}
    assert names == {"employees", "policies", "leave_balances"}
    assert "email" in dict(
        (t["table"], t["columns"]) for t in result["tables"]
    )["employees"]


def test_read_only_select_returns_rows():
    result = pg_tools.run_select(
        "SELECT employee_id, leave_type, entitled_days FROM leave_balances"
    )
    assert result["columns"] == ["employee_id", "leave_type", "entitled_days"]
    assert result["row_count"] == 10


def test_select_star_is_expanded_to_allowlisted_columns():
    result = pg_tools.run_select("SELECT * FROM policies")
    assert "summary" in result["columns"]
    assert "SELECT policy_id" in result["executed_sql"]


def test_row_limit_is_added_when_missing():
    result = pg_tools.run_select("SELECT employee_id FROM employees")
    assert result["executed_sql"].endswith(f"LIMIT {pg_tools.MAX_ROWS}")


def test_limit_above_the_cap_is_rejected():
    with pytest.raises(pg_tools.SqlRejected):
        pg_tools.run_select("SELECT employee_id FROM employees LIMIT 5000")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM leave_balances",
        "UPDATE employees SET grade = 'G5'",
        "INSERT INTO employees VALUES ('EMP-9','x','x','x','x','x','x','2026-01-01',NULL)",
        "DROP TABLE employees",
        "SELECT * FROM employees; DROP TABLE employees",
        "SELECT * FROM employees -- trailing comment",
    ],
)
def test_writes_and_multi_statement_queries_are_rejected(sql):
    with pytest.raises(pg_tools.SqlRejected):
        pg_tools.run_select(sql)


def test_table_outside_the_allowlist_is_rejected():
    with pytest.raises(pg_tools.SqlRejected) as err:
        pg_tools.run_select("SELECT * FROM salary_secrets")
    assert "not on the allowlist" in str(err.value)


def test_column_outside_the_allowlist_is_rejected():
    with pytest.raises(pg_tools.SqlRejected) as err:
        pg_tools.run_select("SELECT aadhaar_number FROM employees")
    assert "column 'aadhaar_number'" in str(err.value)


def test_employee_policy_lookup_returns_record_and_policies():
    result = pg_tools.get_employee_policy("EMP-1002", "leave")
    assert result["found"] is True
    assert result["employee"]["full_name"] == "Arjun Reddy"
    assert result["employee"]["grade"] == "G4"
    assert {p["topic"] for p in result["policies"]} == {"leave"}
    assert result["leave_balances"][0]["entitled_days"] == 18


def test_employee_policy_lookup_without_topic_returns_all_policies():
    result = pg_tools.get_employee_policy("EMP-1001")
    assert result["found"] is True
    assert len(result["policies"]) == 8


def test_unknown_employee_is_reported_not_raised():
    result = pg_tools.get_employee_policy("EMP-9999")
    assert result["found"] is False
    assert "no employee" in result["message"]
