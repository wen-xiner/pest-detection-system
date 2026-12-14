"""SQLite database for pest recognition history and user accounts."""
import csv
import hashlib
import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pest_history.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                top1_name TEXT NOT NULL,
                top1_conf REAL NOT NULL,
                top3_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp ON history(timestamp DESC)
        """)
        # User accounts table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_username ON users(username)
        """)


def insert(image_path: str, top3: list, source: str):
    """Insert a recognition record. top3 is [(name, conf), ...]."""
    top1_name, top1_conf = top3[0]
    top3_json = json.dumps(top3, ensure_ascii=False)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        conn.execute(
            "INSERT INTO history (image_path, top1_name, top1_conf, top3_json, timestamp, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (image_path, top1_name, top1_conf, top3_json, ts, source),
        )


def query(date_from: Optional[str] = None, date_to: Optional[str] = None,
          pest_name: Optional[str] = None, limit: int = 500) -> list:
    """Query records with optional filters. Returns list of sqlite3.Row."""
    sql = "SELECT * FROM history WHERE 1=1"
    params = []
    if date_from:
        sql += " AND timestamp >= ?"
        params.append(date_from)
    if date_to:
        sql += " AND timestamp <= ?"
        params.append(date_to + " 23:59:59")
    if pest_name:
        sql += " AND top1_name LIKE ?"
        params.append(f"%{pest_name}%")
    sql += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    with _connect() as conn:
        return conn.execute(sql, params).fetchall()


def delete(record_id: int):
    with _connect() as conn:
        conn.execute("DELETE FROM history WHERE id = ?", (record_id,))


def delete_all():
    with _connect() as conn:
        conn.execute("DELETE FROM history")


def export_csv(filepath: str, records: list):
    """Export given records to CSV."""
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ID", "图片路径", "Top-1名称", "Top-1置信度", "Top-3详情", "时间", "来源"])
        for r in records:
            w.writerow([r["id"], r["image_path"], r["top1_name"],
                        f"{r['top1_conf']:.4f}", r["top3_json"], r["timestamp"], r["source"]])


# ── User account management ────────────────────────────────────────────

def hash_password(password: str) -> str:
    """Return SHA-256 hex digest of password."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_user(username: str, password: str) -> bool:
    """Create a new user. Returns True on success, False if username exists."""
    pw_hash = hash_password(password)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, pw_hash, ts),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def get_user(username: str) -> Optional[sqlite3.Row]:
    """Retrieve user by username. Returns None if not found."""
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()


def verify_user(username: str, password: str) -> Optional[sqlite3.Row]:
    """Verify login credentials. Returns user row on success, None on failure."""
    user = get_user(username)
    if user is None:
        return None
    if user["password_hash"] != hash_password(password):
        return None
    return user
