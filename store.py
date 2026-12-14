"""
Chat history — SQLite me. App band karne ke baad bhi baatein bachi rehti hain.

Ek file: data/chat.db
  conversations(id, title, created, updated)
  messages(id, conv_id, role, content, created)
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id      TEXT PRIMARY KEY,
    title   TEXT NOT NULL,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role    TEXT NOT NULL,
    content TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conv_id, id);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    con.commit()
    return con


def new_conversation(con: sqlite3.Connection, title: str = "Naya chat") -> str:
    conv_id = uuid.uuid4().hex[:12]
    now = time.time()
    con.execute("INSERT INTO conversations (id, title, created, updated) VALUES (?,?,?,?)",
                (conv_id, title.strip() or "Naya chat", now, now))
    con.commit()
    return conv_id


def add_message(con: sqlite3.Connection, conv_id: str, role: str, content: str) -> None:
    now = time.time()
    con.execute("INSERT INTO messages (conv_id, role, content, created) VALUES (?,?,?,?)",
                (conv_id, role, content, now))
    # pehle user message se chat ka title banao
    row = con.execute("SELECT title FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if row and row["title"] == "Naya chat" and role == "user":
        title = " ".join(content.split())[:48]
        con.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conv_id))
    con.execute("UPDATE conversations SET updated = ? WHERE id = ?", (now, conv_id))
    con.commit()


def messages(con: sqlite3.Connection, conv_id: str) -> list[dict]:
    rows = con.execute(
        "SELECT role, content FROM messages WHERE conv_id = ? ORDER BY id", (conv_id,)
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def list_conversations(con: sqlite3.Connection, limit: int = 50) -> list[dict]:
    rows = con.execute(
        "SELECT id, title, updated FROM conversations ORDER BY updated DESC LIMIT ?", (limit,)
    ).fetchall()
    return [{"id": r["id"], "title": r["title"], "updated": r["updated"]} for r in rows]


def delete_conversation(con: sqlite3.Connection, conv_id: str) -> None:
    con.execute("DELETE FROM messages WHERE conv_id = ?", (conv_id,))
    con.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    con.commit()


def rename_conversation(con: sqlite3.Connection, conv_id: str, title: str) -> None:
    con.execute("UPDATE conversations SET title = ? WHERE id = ?", (title.strip()[:80], conv_id))
    con.commit()
