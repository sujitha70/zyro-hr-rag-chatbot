-- Zyro Dynamics HR sample schema.
-- Plain SQL that runs on both PostgreSQL and SQLite, so the same files build
-- a real Postgres database (docker compose) or the local demo database.

CREATE TABLE employees (
    employee_id     TEXT PRIMARY KEY,
    full_name       TEXT NOT NULL,
    email           TEXT NOT NULL,
    phone           TEXT,
    department      TEXT NOT NULL,
    grade           TEXT NOT NULL,
    location        TEXT NOT NULL,
    date_of_joining TEXT NOT NULL,
    manager_id      TEXT
);

CREATE TABLE policies (
    policy_id         TEXT PRIMARY KEY,
    topic             TEXT NOT NULL,
    title             TEXT NOT NULL,
    summary           TEXT NOT NULL,
    applies_to_grades TEXT NOT NULL,
    source_document   TEXT NOT NULL
);

CREATE TABLE leave_balances (
    employee_id   TEXT NOT NULL,
    leave_type    TEXT NOT NULL,
    entitled_days INTEGER NOT NULL,
    used_days     INTEGER NOT NULL,
    year          INTEGER NOT NULL,
    -- One balance row per employee, leave type and year. The key is also what
    -- makes the seed re-runnable on PostgreSQL (ON CONFLICT DO NOTHING).
    UNIQUE (employee_id, leave_type, year)
);
