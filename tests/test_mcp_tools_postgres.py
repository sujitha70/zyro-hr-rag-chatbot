"""The Postgres backend, against a real PostgreSQL server.

Skipped unless TEST_DATABASE_URL points at a throwaway database:

    docker compose up -d
    export TEST_DATABASE_URL="postgresql://zyro:zyro@localhost:5432/zyro_hr"
    pytest tests/test_mcp_tools_postgres.py

The tests check the things the app promises on Postgres: the schema and the
seed rows appear on their own and only once, the allowlist and the read-only
guard still reject the same calls, and the caption says Postgres.
"""

import os

import pytest

from mcp_server import pg_tools

DSN = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not DSN, reason="set TEST_DATABASE_URL to run the PostgreSQL tests"
)


@pytest.fixture
def postgres(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    pg_tools.reset_backend()
    backend = pg_tools.get_backend()
    backend.ensure_schema()
    yield backend
    pg_tools.reset_backend()


def _counts(backend):
    """(employees, policies, leave_balances) straight from the database."""
    result = {}
    for table in ("employees", "policies", "leave_balances"):
        _, rows = backend.fetch(f"SELECT count(*) FROM {table}")
        result[table] = rows[0][0]
    return result


def test_database_url_selects_postgres(postgres):
    assert postgres.name == "postgresql"


def test_schema_and_seed_appear_and_do_not_duplicate(postgres):
    first = _counts(postgres)
    assert first == {"employees": 5, "policies": 8, "leave_balances": 10}

    # A second backend, as after a restart: same rows, nothing inserted twice.
    second = pg_tools.PostgresBackend(DSN)
    second.ensure_schema()
    assert _counts(second) == first


def test_caption_says_live_postgres(postgres):
    caption = pg_tools.describe_backend()["caption"]
    assert "PostgreSQL" in caption
    assert "SQLite sample is not used" in caption or "not the bundled SQLite sample" in caption


def test_leave_lookup_for_emp_1002_returns_the_seeded_balances(postgres):
    result = pg_tools.get_employee_policy("EMP-1002", "leave")
    assert result["found"] is True
    assert result["employee"]["full_name"] == "Arjun Reddy"
    balances = {
        row["leave_type"]: (row["entitled_days"], row["used_days"])
        for row in result["leave_balances"]
    }
    assert balances == {"earned": (18, 9), "casual": (12, 7), "sick": (10, 2)}
    assert {policy["topic"] for policy in result["policies"]} == {"leave"}


def test_bad_employee_id_is_reported_not_raised(postgres):
    result = pg_tools.get_employee_policy("EMP-9999")
    assert result["found"] is False
    assert "no employee" in result["message"]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM leave_balances",
        "UPDATE employees SET grade = 'G5'",
        "SELECT * FROM employees; DROP TABLE employees",
    ],
)
def test_write_queries_are_still_rejected_on_postgres(postgres, sql):
    with pytest.raises(pg_tools.SqlRejected):
        pg_tools.run_select(sql)
