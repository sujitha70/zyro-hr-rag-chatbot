# Postgres over MCP

A small MCP (Model Context Protocol) server that gives an agent read-only
access to the Zyro HR database. It publishes three tools:

| Tool | What it does |
| --- | --- |
| `list_tables` | Lists the tables and columns that may be read. |
| `run_select(sql)` | Runs **one** read-only `SELECT`, after the allowlist check. |
| `get_employee_policy(employee_id, topic)` | Returns one employee's record, the matching policies and their leave balances. |

## Why the guard exists

An agent that can run SQL can also drop a table. So `run_select` refuses:

* anything that is not a `SELECT` (`UPDATE`, `DELETE`, `DROP`, `INSERT`, ...),
* more than one statement per call (`SELECT 1; DROP TABLE ...`),
* SQL comments, which are a common way to hide a second statement,
* tables that are not on the allowlist (`ALLOWED_TABLES` in `pg_tools.py`),
* columns that are not on the allowlist,
* `LIMIT` above 50 rows, and it adds `LIMIT 50` when the query has none.

The allowlist lives in `pg_tools.py` and is short enough to read in one go.
When a real database is used, the Postgres session is also opened read-only,
so the database refuses writes even if the Python check were bypassed.

## Run it

### 1. With no database at all (fastest)

```bash
pip install -r mcp_server/requirements-mcp.txt
python -m mcp_server.server
```

With no `DATABASE_URL` set, the server builds a local SQLite database from
`sql/schema.sql` + `sql/seed.sql` on first use (`sql/sample_hr.db`, gitignored).
Same tables, same seed data, zero setup. Good for a demo or a first look.

### 2. With real PostgreSQL

```bash
docker compose up -d
export DATABASE_URL="postgresql://zyro:zyro@localhost:5432/zyro_hr"
python -m mcp_server.server
```

Nothing else to load: on the first query the server creates the tables with
`CREATE TABLE IF NOT EXISTS` and inserts the seed rows with
`ON CONFLICT DO NOTHING`, so an empty database is ready after one call and a
second run changes nothing. The same two SQL files serve the SQLite sample.

To load the data by hand instead, the files still run as-is:

```bash
psql "$DATABASE_URL" -f mcp_server/sql/schema.sql
psql "$DATABASE_URL" -f mcp_server/sql/seed.sql
```

### 3. The read-only demo login

The public Streamlit demo does not use `DATABASE_URL`. It uses
`ZYRO_DATABASE_URL`, a login that may only `SELECT` from the three demo tables
in the `zyro_demo` schema:

```bash
export ZYRO_DATABASE_URL="postgresql://zyro_demo_reader.<project>:<password>@<pooler-host>:5432/postgres"
export ZYRO_DB_SCHEMA="zyro_demo"
```

The tables in that schema are created and seeded outside the app, so with this
login the app never runs `CREATE TABLE` and never reads anything else in the
database. Every other schema, including `public` and `app_private`, answers
"permission denied".

Credentials come from the environment only. Nothing secret is in the repo;
`docker-compose.yml` uses local demo values.

### 3. Connect an MCP host

Add this to the host's config (Claude Desktop example, `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "zyro-hr-postgres": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/zyro-hr-rag-chatbot",
      "env": { "DATABASE_URL": "postgresql://zyro:zyro@localhost:5432/zyro_hr" }
    }
  }
}
```

Drop the `env` block to use the bundled SQLite sample.

## MCP SDK versions

The SDK renamed `FastMCP` to `MCPServer` in version 2. `server.py` imports
either name, so it runs on both 1.x and 2.x. Nothing is pinned beyond
`mcp>=1.2.0`.

## Files

| File | Purpose |
| --- | --- |
| `server.py` | The MCP wrapper: three tools, each call validated then run. |
| `pg_tools.py` | The real logic: allowlist, SQL check, backends, lookups. |
| `sql/schema.sql` | Tables. Portable SQL, runs on Postgres and SQLite. |
| `sql/seed.sql` | Five employees, eight policies, ten leave balances. |
| `requirements-mcp.txt` | `mcp` and `psycopg` (server only). |
| `tests/test_mcp_server.py` | Starts the server and calls it over stdio. |

The Streamlit app imports `pg_tools.py` directly, so the demo panel and the
tests use exactly the same checks the MCP server uses, without needing the
MCP library installed.
