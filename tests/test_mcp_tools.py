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
    balances = {row["leave_type"]: row["entitled_days"] for row in result["leave_balances"]}
    assert balances == {"earned": 18, "casual": 12, "sick": 10}


def test_employee_policy_lookup_without_topic_returns_all_policies():
    result = pg_tools.get_employee_policy("EMP-1001")
    assert result["found"] is True
    assert len(result["policies"]) == 8


def test_unknown_employee_is_reported_not_raised():
    result = pg_tools.get_employee_policy("EMP-9999")
    assert result["found"] is False
    assert "no employee" in result["message"]


# --------------------------------------------------------------------------
# The backend caption and the PostgreSQL preparation step
# --------------------------------------------------------------------------
def test_sqlite_caption_does_not_claim_postgres():
    info = pg_tools.describe_backend()
    assert info["backend"] == "sqlite"
    assert info["live"] is False
    assert "SQLite sample" in info["caption"]


def test_postgres_statements_are_safe_to_run_twice():
    schema = pg_tools._statements_for_postgres(pg_tools.SQL_DIR / "schema.sql")
    seed = pg_tools._statements_for_postgres(pg_tools.SQL_DIR / "seed.sql")
    assert schema and seed
    for statement in schema:
        assert statement.lower().startswith("create table if not exists")
    for statement in seed:
        assert statement.lower().startswith("insert into")
        assert statement.lower().endswith("on conflict do nothing")
    assert all("--" not in statement for statement in schema + seed)


def test_database_url_can_come_from_streamlit_secrets(monkeypatch):
    import sys
    import types

    monkeypatch.delenv("DATABASE_URL", raising=False)
    fake = types.SimpleNamespace(secrets={"DATABASE_URL": "postgresql://u:p@db.example:5432/hr"})
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    assert pg_tools._database_url() == "postgresql://u:p@db.example:5432/hr"

    fake.secrets = {}
    assert pg_tools._database_url() is None

    fake.secrets = {"DATABASE_URL": "postgresql://u:p@db.example:5432/hr"}
    monkeypatch.setenv("DATABASE_URL", "postgresql://env:p@env.example:5432/hr")
    assert pg_tools._database_url() == "postgresql://env:p@env.example:5432/hr"


def test_database_url_is_none_without_env_or_streamlit(monkeypatch):
    import sys

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setitem(sys.modules, "streamlit", None)  # import streamlit fails
    assert pg_tools._database_url() is None


def test_dsn_target_hides_the_password():
    target = pg_tools._dsn_target("postgresql://zyro:secret@db.example.com:5432/zyro_hr")
    assert target == "db.example.com:5432/zyro_hr"
    assert "secret" not in target
