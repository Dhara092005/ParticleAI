"""Transactional local control state; scientific artifacts remain separate."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from src.utils import ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def transaction(root=ROOT):
    directory = root / ".state"
    directory.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(directory / "control.sqlite3", timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS models(run_id TEXT PRIMARY KEY, model_hash TEXT NOT NULL,
          report_hash TEXT NOT NULL, card TEXT NOT NULL, status TEXT NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pointers(name TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES models(run_id));
        CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL,
          actor TEXT NOT NULL, action TEXT NOT NULL, details TEXT NOT NULL, previous_hash TEXT NOT NULL, digest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS protocols(id TEXT PRIMARY KEY, document TEXT NOT NULL, status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS external_evaluations(id TEXT PRIMARY KEY, document TEXT NOT NULL, status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT NOT NULL, config TEXT NOT NULL,
          actor TEXT NOT NULL, status TEXT NOT NULL, progress TEXT NOT NULL, cancel INTEGER NOT NULL DEFAULT 0,
          created TEXT NOT NULL, updated TEXT NOT NULL, result TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS leases(name TEXT PRIMARY KEY, owner TEXT NOT NULL, pid INTEGER NOT NULL, updated REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL,
          role TEXT NOT NULL, failures INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0, enabled INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE IF NOT EXISTS tokens(id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, owner TEXT NOT NULL REFERENCES users(name),
          created TEXT NOT NULL, expires REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
    """)
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def audit(connection, actor, action, details):
    """Append a hash-linked event; detects edits, not tamper-proof against local administrators."""
    previous = connection.execute("SELECT digest FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
    previous = previous["digest"] if previous else ""
    created = now()
    encoded = json.dumps(details, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(
        json.dumps([created, actor, action, encoded, previous]).encode()
    ).hexdigest()
    connection.execute(
        "INSERT INTO audit(created,actor,action,details,previous_hash,digest) VALUES(?,?,?,?,?,?)",
        (created, actor, action, encoded, previous, digest),
    )


def audit_log(root=ROOT):
    with transaction(root) as connection:
        rows = [dict(row) for row in connection.execute("SELECT * FROM audit ORDER BY seq")]
    previous = ""
    for row in rows:
        digest = hashlib.sha256(
            json.dumps(
                [row["created"], row["actor"], row["action"], row["details"], previous]
            ).encode()
        ).hexdigest()
        if row["previous_hash"] != previous or row["digest"] != digest:
            raise ValueError("Audit chain integrity check failed.")
        previous = digest
    return rows
