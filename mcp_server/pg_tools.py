"""The tools that sit between the assistant and the HR database.

This module holds the actual logic. It has no dependency on the MCP library,
which means the Streamlit demo panel and the pytest suite can call exactly the
same code without running an MCP server. ``server.py`` only wraps these
functions so an MCP client (Claude Desktop, any MCP host) can call them.

Two backends, same code:
  * PostgreSQL, when a connection string is set -> the real setup. Locally that
                                             is DATABASE_URL, and the tables are
                                             created on the first query only if
                                             they are missing, so a fresh
                                             database works with no manual psql
                                             step. In the public demo it is
                                             ZYRO_DATABASE_URL: a read-only
                                             login that can only see the three
                                             demo tables in the zyro_demo
                                             schema, so the app creates nothing
                                             and cannot reach the rest of the
                                             database.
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
from urllib.parse import parse_qs, urlsplit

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
# Preparing the SQL files for PostgreSQL
# --------------------------------------------------------------------------
def _split_statements(text: str) -> list:
    """Split a SQL file on the semicolons that end a statement.

    A plain ``text.split(";")`` is wrong here: the seed data has a semicolon
    inside a value ("Economy class flights; hotel limit ..."), so the split
    has to know when it is inside a quoted string. '' is an escaped quote.
    """
    statements = []
    current = []
    in_string = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "'":
            if in_string and text[index + 1 : index + 2] == "'":
                current.append("''")
                index += 2
                continue
            in_string = not in_string
        if char == ";" and not in_string:
            statements.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    statements.append("".join(current))
    return [statement.strip() for statement in statements if statement.strip()]


def _statements_for_postgres(path: Path) -> list:
    """Read one of the shared SQL files as statements that are safe to re-run.

    The files are plain SQL so that both databases can read them, which means
    they say ``CREATE TABLE`` and ``INSERT INTO``. PostgreSQL needs the
    re-runnable form:

      * ``CREATE TABLE``    -> ``CREATE TABLE IF NOT EXISTS``
      * ``INSERT INTO ...`` -> ``... ON CONFLICT DO NOTHING``

    Running the same file twice therefore leaves exactly the same rows behind.
    """
    text = path.read_text(encoding="utf-8")
    # Drop the "--" comment lines so they cannot be glued onto a statement.
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("--")]
    statements = []
    for raw in _split_statements("\n".join(lines)):
        statement = raw.strip()
        if not statement:
            continue
        lowered = statement.lower()
        if lowered.startswith("create table"):
            statement = re.sub(
                r"(?i)^create\s+table\s+", "CREATE TABLE IF NOT EXISTS ", statement, count=1
            )
        elif lowered.startswith("insert into"):
            statement = f"{statement} ON CONFLICT DO NOTHING"
        statements.append(statement)
    return statements


def _env_or_secret(name: str) -> str:
    """A setting from the environment, else from the Streamlit app's secrets.

    On Streamlit Community Cloud a secret pasted into the app's settings is not
    guaranteed to be visible as an environment variable, so the app reads
    ``st.secrets`` too. The MCP server has no Streamlit runtime: there the
    import or the lookup simply fails and the environment variable is the only
    source. An environment variable wins when both are set.
    """
    value = (os.getenv(name) or "").strip()
    if value:
        return value
    try:
        import streamlit as st

        return str(st.secrets[name]).strip()
    except Exception:
        return ""


def _database_url():
    """The PostgreSQL connection string, or None for the SQLite sample.

    ``ZYRO_DATABASE_URL`` (environment or Streamlit secret) is the read-only
    login this demo is meant to run on. ``DATABASE_URL`` in the environment is
    still honoured for local work, where docker-compose.yml sets it.

    A ``DATABASE_URL`` pasted into the Streamlit secrets is deliberately
    ignored: the public app must not be able to fall back to the shared
    application login it used to run on.
    """
    demo = _env_or_secret("ZYRO_DATABASE_URL")
    if demo:
        return demo
    return (os.getenv("DATABASE_URL") or "").strip() or None


def _demo_schema() -> str:
    """The schema the demo tables live in, when one is configured.

    Only a plain identifier is accepted, because the value is used in a SET
    statement on the connection.
    """
    name = _env_or_secret("ZYRO_DB_SCHEMA")
    return name if re.fullmatch(r"[a-z_][a-z0-9_]*", name or "") else ""


def _dsn_target(dsn: str) -> str:
    """Host and database from a connection string, never the password."""
    try:
        parts = urlsplit(dsn)
    except ValueError:
        return "the database in DATABASE_URL"
    if not parts.scheme:
        return "the database in DATABASE_URL"
    query = parse_qs(parts.query)
    host = parts.hostname or (query.get("host", [""])[0]) or "the local socket"
    if parts.port:
        host = f"{host}:{parts.port}"
    database = (parts.path or "/").lstrip("/") or "the default database"
    return f"{host}/{database}"


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class SQLiteBackend:
    """Local demo database. Built from the same SQL files as Postgres."""

    name = "sqlite"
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

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "live": False,
            "verified": True,
            "target": str(self.path),
            "caption": (
                "The database behind this panel is the bundled SQLite sample "
                "(mcp_server/sql/), so it works without a real Postgres server."
            ),
        }


class PostgresBackend:
    """Real PostgreSQL, using the official psycopg 3 driver."""

    name = "postgresql"
    placeholder = "%s"

    def __init__(self, dsn: str, schema: str = ""):
        self.dsn = dsn
        self.schema = schema
        self._schema_ready = False
        self._verified = False
        self._init_error = ""

    def _connect(self, autocommit: bool = False):
        try:
            import psycopg  # pip install "psycopg[binary]"
        except ImportError as exc:  # pragma: no cover - setup error path
            raise RuntimeError(
                'PostgreSQL backend needs psycopg: pip install "psycopg[binary]"'
            ) from exc
        conn = psycopg.connect(self.dsn, autocommit=autocommit)
        if self.schema:
            # Read the demo tables by their plain names even if the login's own
            # search_path is ever changed.
            conn.execute(f'SET search_path TO "{self.schema}"')
        if not autocommit:
            # Belt and braces: the database itself refuses writes on this session.
            conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        return conn

    def ensure_schema(self):
        """Create the tables and the seed rows, only the parts that are missing.

        Runs once per process, on the first query, and is safe against a
        database that is already set up: the statements are re-runnable, so a
        second run inserts nothing and creates nothing.
        """
        if self._schema_ready:
            return
        if self.schema:
            # A dedicated demo schema with a read-only login: the tables are
            # created and seeded outside the app, and this login may not create
            # anything. There is nothing to set up.
            self._schema_ready = True
            return
        try:
            conn = self._connect(autocommit=True)
            try:
                for statement in _statements_for_postgres(SQL_DIR / "schema.sql"):
                    conn.execute(statement)
                for statement in _statements_for_postgres(SQL_DIR / "seed.sql"):
                    conn.execute(statement)
            finally:
                conn.close()
        except Exception as exc:
            # A managed database is sometimes set up by someone else and the
            # app's own user is not allowed to create tables. If the tables are
            # already there and readable, reads still work, so carry on and
            # remember why we could not do the setup ourselves.
            if not self._tables_readable():
                raise
            self._init_error = str(exc)
        self._schema_ready = True

    def _tables_readable(self) -> bool:
        try:
            conn = self._connect()
            try:
                conn.execute("SELECT 1 FROM employees LIMIT 1")
                return True
            finally:
                conn.close()
        except Exception:
            return False

    def fetch(self, sql, params=()):
        self.ensure_schema()
        conn = self._connect()
        try:
            cur = conn.execute(sql, params)
            columns = [d.name for d in cur.description]
            rows = [list(row) for row in cur.fetchall()]
        finally:
            conn.close()
        self._verified = True
        return columns, rows

    def describe(self) -> dict:
        target = _dsn_target(self.dsn)
        where = f"{target}, schema {self.schema}" if self.schema else target
        login = ", through a read-only login" if self.schema else ""
        if self._verified:
            caption = (
                f"This panel is reading live PostgreSQL at {where}{login}, and "
                "the last tool call queried that database. The bundled SQLite "
                "sample is not used."
            )
        elif self._init_error:
            caption = (
                f"This panel reads PostgreSQL at {where}{login}, not the bundled "
                "SQLite sample. The tables were already there; this database did "
                "not let the app create them."
            )
        elif self.schema:
            caption = (
                f"This panel reads PostgreSQL at {where}{login}, not the bundled "
                "SQLite sample. The demo tables are created and seeded outside "
                "the app."
            )
        else:
            caption = (
                f"This panel reads PostgreSQL at {where}, not the bundled "
                "SQLite sample. The first tool call creates the schema "
                "and the seed rows only if they are missing."
            )
        return {
            "backend": self.name,
            "live": True,
            "verified": self._verified,
            "target": target,
            "caption": caption,
        }


_BACKEND = None


def get_backend():
    """Postgres if DATABASE_URL is set (env or Streamlit secret), else SQLite."""
    global _BACKEND
    if _BACKEND is None:
        dsn = _database_url()
        _BACKEND = PostgresBackend(dsn, _demo_schema()) if dsn else SQLiteBackend()
    return _BACKEND


def reset_backend():
    """Forget the cached backend (tests use this)."""
    global _BACKEND
    _BACKEND = None


def describe_backend() -> dict:
    """Which database is in use, for the caption on the page.

    This does not open a connection, so the page can say what it is talking to
    before anything has been queried.
    """
    return get_backend().describe()


def is_postgres() -> bool:
    """True when DATABASE_URL is set and the real PostgreSQL backend is used."""
    return get_backend().name == "postgresql"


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
        f"WHERE employee_id = {p} ORDER BY year DESC, leave_type LIMIT 10",
        (employee_id,),
    )
    leave = [dict(zip(balance_columns, row)) for row in balance_rows]

    return {
        "found": True,
        "employee": employee,
        "policies": policies,
        "leave_balances": leave,
    }
