"""SQLite schema of the gallery database and its migrations.

Every schema change is a new entry appended to ``MIGRATIONS`` (never edit an applied
one). ``migrate`` applies the missing ones in order, each in its own transaction, and
records them in ``schema_migrations``.
"""

from __future__ import annotations

import sqlite3
import time

MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        """
        CREATE TABLE meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE identities (
            gid        TEXT PRIMARY KEY,
            domain     TEXT NOT NULL,
            created_at REAL NOT NULL,
            last_seen  REAL NOT NULL,
            label      TEXT,
            enrolled   INTEGER NOT NULL DEFAULT 0,
            metadata   TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX identities_domain ON identities(domain);
        CREATE TABLE prototypes (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            gid       TEXT NOT NULL REFERENCES identities(gid) ON DELETE CASCADE,
            model     TEXT NOT NULL,
            modality  TEXT NOT NULL,
            dim       INTEGER NOT NULL,
            quality   REAL NOT NULL,
            timestamp REAL NOT NULL,
            vector    BLOB NOT NULL,
            nonce     BLOB
        );
        CREATE INDEX prototypes_gid_model ON prototypes(gid, model);
        CREATE INDEX prototypes_model ON prototypes(model);
        """,
    ),
)

SCHEMA_VERSION = MIGRATIONS[-1][0]


def current_version(conn: sqlite3.Connection) -> int:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
    )
    row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def migrate(conn: sqlite3.Connection) -> int:
    """Bring the database to ``SCHEMA_VERSION``; returns the resulting version."""
    version = current_version(conn)
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"gallery database has schema v{version}, newer than this code (v{SCHEMA_VERSION})"
        )
    for target, sql in MIGRATIONS:
        if target <= version:
            continue
        # executescript() commits any pending transaction; wrap explicitly so a failing
        # migration leaves the database at the previous version.
        script = (
            "BEGIN;\n"
            + sql
            + "\nINSERT INTO schema_migrations(version, applied_at)"
            + f" VALUES ({target}, {time.time()});\nCOMMIT;"
        )
        try:
            conn.executescript(script)
        except sqlite3.Error:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = target
    return version
