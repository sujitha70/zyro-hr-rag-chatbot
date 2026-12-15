"""The tools that sit between the assistant and the HR database.

This module holds the actual logic. It has no dependency on the MCP library,
which means the Streamlit demo panel and the pytest suite can call exactly the
same code without running an MCP server. ``server.py`` only wraps these
functions so an MCP client (Claude Desktop, any MCP host) can call them.

Two backends, same code:
  * PostgreSQL, when DATABASE_URL is set  -> the real setup
  * SQLite, when it is not                -> a local demo database built from
                                             sql/schema.sql + sql/seed.sql,
                                             so everything works with zero setup

Every query goes through check_sql(), which is the read-only guard:
one SELECT statement, allowlisted tables only, allowlisted columns only,
no comments, no write keywords, a hard row limit.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parent / "sql"
DEFAULT_SQLITE_PATH = SQL_DIR / "sample_hr.db"
MAX_ROWS = 50

# --------------------------------------------------------------------------
# The allowlist. These are the only tables and columns the assistant may read.
# --------------------------------------------------------------------------
ALLOWED_TABLES = {
    "employees": [
        "employee_id", "full_name", "email", "phone", "department",
        "grade", "location", "date_of_joining", "manager_id",
    ],
    "policies": [
        "policy_id", "topic", "title", "summary", "applies_to_grades",
        "source_document",
    ],
    "leave_balances": [
        "employee_id", "leave_type", "entitled_days", "used_days", "year",
    ],
}
ALLOWED_COLUMNS = {column for columns in ALLOWED_TABLES.values() for column in columns}

# Words a SELECT statement needs. Anything else that looks like a column must
# be on the allowlist above.
KEYWORDS = {
    "select", "from", "where", "and", "or", "not", "in", "like", "between",
    "is", "null", "order", "by", "asc", "desc", "limit", "offset", "group",
    "having", "as", "on", "join", "inner", "left", "right", "distinct",
    "case", "when", "then", "else", "end", "ilike",
}
FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "lower", "upper", "coalesce",
    "round", "abs", "length", "trim", "substr", "nullif", "cast",
}
# Any of these anywhere in the statement means it is not a plain read.
FORBIDDEN = [
    "insert", "update", "delete", "drop", "alter", "create", "truncate",
    "grant", "revoke", "merge", "copy", "vacuum", "analyze", "reindex",
    "call", "execute", "prepare", "deallocate", "begin", "commit", "rollback",
    "savepoint", "set", "reset", "into", "union", "do", "attach", "detach",
    "pragma", "load_extension", "pg_read_file", "pg_sleep", "pg_catalog",
    "information_schema", "pg_user", "current_user", "dblink",
]


class SqlRejected(Exception):
    """Raised when a query breaks the read-only allowlist rules."""


def _strip_literals(sql: str) -> str:
    """Remove quoted strings so their contents are not read as SQL."""
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"(?:[^"]|"")*"', '""', sql)


def check_sql(sql: str) -> str:
    """Validate a SELECT statement and return the version we will execute.

    Raises SqlRejected with a short, showable reason. The returned SQL has a
    row limit added, and ``select *`` expanded to explicit allowlisted columns.
    """
    if not sql or not sql.strip():
        raise SqlRejected("query is empty")

    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise SqlRejected("query is empty")
    if ";" in cleaned:
        raise SqlRejected("only one statement per call is allowed")
    if "--" in cleaned or "/*" in cleaned:
        raise SqlRejected("SQL comments are not allowed")

    bare = _strip_literals(cleaned)
    low = bare.lower()

    if not low.startswith("select"):
        raise SqlRejected("only SELECT queries are allowed")

    for word in FORBIDDEN:
        if re.search(rf"\b{word}\b", low):
            raise SqlRejected(f"'{word}' is not allowed in a read-only query")

    tables = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", low)
    if not tables:
        raise SqlRejected("query must read from a table")
    for table in tables:
        if table not in ALLOWED_TABLES:
            raise SqlRejected(
                f"table '{table}' is not on the allowlist "
                f"(allowed: {', '.join(sorted(ALLOWED_TABLES))})"
            )

    # select * -> explicit columns, only when there is a single table
    if re.search(r"\bselect\s+\*", low):
        if len(set(tables)) != 1:
            raise SqlRejected("select * is only allowed with a single table")
        columns = ", ".join(ALLOWED_TABLES[tables[0]])
        cleaned = re.sub(r"(?i)\bselect\s+\*", f"SELECT {columns}", cleaned, count=1)
        bare = _strip_literals(cleaned)
        low = bare.lower()

    # Every identifier must be a keyword, a function, a table, an alias or an
    # allowlisted column.
    aliases = set(re.findall(r"\bas\s+([a-z_][a-z0-9_]*)", low))
    aliases |= set(
        re.findall(
            r"\b(?:from|join)\s+[a-z_][a-z0-9_]*(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?",
            low,
        )
    )
    allowed = ALLOWED_COLUMNS | KEYWORDS | FUNCTIONS | set(ALLOWED_TABLES) | aliases
    for token in set(re.findall(r"[a-z_][a-z0-9_]*", low)):
        if token not in allowed:
            raise SqlRejected(
                f"column '{token}' is not on the allowlist"
            )

    # Row limit
    limit = re.search(r"\blimit\s+(\d+)", low)
    if limit:
        if int(limit.group(1)) > MAX_ROWS:
            raise SqlRejected(f"limit above {MAX_ROWS} rows is not allowed")
    else:
        cleaned = f"{cleaned} LIMIT {MAX_ROWS}"

    return cleaned


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class SQLiteBackend:
    """Local demo database. Built from the same SQL files as Postgres."""

    placeholder = "?"

    def __init__(self, path=None):
        self.path = Path(path or os.getenv("SAMPLE_DB_PATH") or DEFAULT_SQLITE_PATH)
        if not self.path.exists():
            self._build()

    def _build(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        try:
            conn.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
            conn.executescript((SQL_DIR / "seed.sql").read_text(encoding="utf-8"))
            conn.commit()
        finally:
            conn.close()

    def fetch(self, sql, params=()):
        conn = sqlite3.connect(self.path)
        try:
            cur = conn.execute(sql, params)
            columns = [d[0] for d in cur.description]
            return columns, [list(row) for row in cur.fetchall()]
        finally:
            conn.close()


class PostgresBackend:
    """Real PostgreSQL, using the official psycopg 3 driver."""

    placeholder = "%s"

    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        try:
            import psycopg  # pip install "psycopg[binary]"
        except ImportError as exc:  # pragma: no cover - setup error path
            raise RuntimeError(
                'PostgreSQL backend needs psycopg: pip install "psycopg[binary]"'
            ) from exc
        conn = psycopg.connect(self.dsn)
        # Belt and braces: the database itself refuses writes on this session.
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        return conn

    def fetch(self, sql, params=()):
        conn = self._connect()
        try:
            cur = conn.execute(sql, params)
            columns = [d.name for d in cur.description]
            return columns, [list(row) for row in cur.fetchall()]
        finally:
            conn.close()


_BACKEND = None


def get_backend():
    """Postgres if DATABASE_URL is set, otherwise the local SQLite demo copy."""
    global _BACKEND
    if _BACKEND is None:
        dsn = os.getenv("DATABASE_URL")
        _BACKEND = PostgresBackend(dsn) if dsn else SQLiteBackend()
    return _BACKEND


def reset_backend():
    """Forget the cached backend (tests use this)."""
    global _BACKEND
    _BACKEND = None


# --------------------------------------------------------------------------
# The three tools
# --------------------------------------------------------------------------
def list_tables() -> dict:
    """Which tables and columns may be read, for the model to plan a query."""
    return {
        "tables": [
            {"table": name, "columns": columns}
            for name, columns in ALLOWED_TABLES.items()
        ]
    }


def run_select(sql: str) -> dict:
    """Run one read-only SELECT after the allowlist check."""
    checked = check_sql(sql)
    backend = get_backend()
    columns, rows = backend.fetch(checked)
    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "executed_sql": checked,
    }


def get_employee_policy(employee_id: str, topic: str = "") -> dict:
    """Look up one employee's record plus the policies that match a topic."""
    backend = get_backend()
    p = backend.placeholder

    columns, rows = backend.fetch(
        f"SELECT {', '.join(ALLOWED_TABLES['employees'])} FROM employees "
        f"WHERE employee_id = {p} LIMIT 1",
        (employee_id,),
    )
    if not rows:
        return {
            "found": False,
            "employee_id": employee_id,
            "message": "no employee with that id",
        }
    employee = dict(zip(columns, rows[0]))

    like = f"%{(topic or '').strip().lower()}%"
    if (topic or "").strip():
        sql = (
            f"SELECT {', '.join(ALLOWED_TABLES['policies'])} FROM policies "
            f"WHERE lower(topic) LIKE {p} OR lower(title) LIKE {p} LIMIT 10"
        )
        params = (like, like)
    else:
        sql = (
            f"SELECT {', '.join(ALLOWED_TABLES['policies'])} FROM policies "
            f"LIMIT 10"
        )
        params = ()
    policy_columns, policy_rows = backend.fetch(sql, params)
    policies = [dict(zip(policy_columns, row)) for row in policy_rows]

    balance_columns, balance_rows = backend.fetch(
        f"SELECT {', '.join(ALLOWED_TABLES['leave_balances'])} FROM leave_balances "
        f"WHERE employee_id = {p} ORDER BY year DESC LIMIT 10",
        (employee_id,),
    )
    leave = [dict(zip(balance_columns, row)) for row in balance_rows]

    return {
        "found": True,
        "employee": employee,
        "policies": policies,
        "leave_balances": leave,
    }
