"""SQLite data model. Privacy by design: only pseudonymous IDs and 128-d
embeddings are stored. Raw photos are never written to the database."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS person (
    id          TEXT PRIMARY KEY,               -- pseudonym, e.g. P01
    role        TEXT NOT NULL CHECK (role IN ('student','professor')),
    consent     INTEGER NOT NULL DEFAULT 0,     -- 1 = signed consent on file
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embedding (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   TEXT NOT NULL REFERENCES person(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,                  -- 128 x float32
    model       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    course      TEXT NOT NULL,
    opened_by   TEXT NOT NULL REFERENCES person(id),
    opened_at   TEXT NOT NULL,
    closes_at   TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('open','closed'))
);
CREATE TABLE IF NOT EXISTS session_liveness (
    session_id  INTEGER PRIMARY KEY REFERENCES session(id) ON DELETE CASCADE
);                                              -- sessions that require the head-turn check
CREATE TABLE IF NOT EXISTS attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   TEXT NOT NULL REFERENCES person(id),
    session_id  INTEGER NOT NULL REFERENCES session(id),
    method      TEXT NOT NULL CHECK (method IN ('face','review','manual')),
    score       REAL,
    created_at  TEXT NOT NULL,
    UNIQUE (person_id, session_id)                -- one record per student per session
);
CREATE TABLE IF NOT EXISTS review_item (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES session(id),
    candidate   TEXT,                           -- best match, may be wrong
    score       REAL NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('pending','approved','rejected')),
    decided_by  TEXT,
    reason      TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    detail      TEXT,
    created_at  TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def audit(con: sqlite3.Connection, actor: str, action: str, detail: str = "") -> None:
    con.execute("INSERT INTO audit_log(actor, action, detail, created_at) VALUES (?,?,?,?)",
                (actor, action, detail, now()))


def add_person(con, pid: str, role: str = "student", consent: bool = True) -> None:
    con.execute("INSERT INTO person(id, role, consent, created_at) VALUES (?,?,?,?)",
                (pid, role, int(consent), now()))
    audit(con, "system", "add_person", f"{pid} role={role} consent={int(consent)}")
    con.commit()


def add_embedding(con, pid: str, vec: np.ndarray, model: str) -> None:
    con.execute("INSERT INTO embedding(person_id, vector, model, created_at) VALUES (?,?,?,?)",
                (pid, np.asarray(vec, dtype=np.float32).tobytes(), model, now()))
    con.commit()


def load_embeddings(con, exclude_model: str | None = None) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for r in con.execute("""SELECT e.person_id, e.vector FROM embedding e
                            JOIN person p ON p.id = e.person_id
                            WHERE p.role='student' AND p.consent=1 AND e.model IS NOT ?""", (exclude_model,)):
        out.setdefault(r["person_id"], []).append(np.frombuffer(r["vector"], dtype=np.float32))
    return out


def delete_person(con, pid: str, actor: str) -> None:
    """Right to withdraw: removes the person and all their embeddings."""
    con.execute("DELETE FROM attendance WHERE person_id=?", (pid,))
    con.execute("DELETE FROM person WHERE id=?", (pid,))
    audit(con, actor, "delete_person", pid)
    con.commit()
