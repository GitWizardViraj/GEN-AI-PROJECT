"""
db.py
-----
Centralized Database System (Historical Data Storage) block from the
block diagram. Backed by SQLite so the whole prototype runs with zero
external services — swap the connection string for Postgres/MySQL in
production without changing the calling code.
"""
import json
import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "inspections.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    part_type TEXT NOT NULL,
    defect_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    severity REAL NOT NULL,
    bbox TEXT NOT NULL,
    root_cause TEXT,
    corrective_action TEXT,
    synopsis TEXT,
    image_path TEXT
);
"""


def get_connection(db_path: str = DB_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def log_inspection(conn, record: dict) -> int:
    cur = conn.execute(
        """INSERT INTO inspections
           (timestamp, part_type, defect_type, confidence, severity, bbox,
            root_cause, corrective_action, synopsis, image_path)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            record.get("timestamp", datetime.utcnow().isoformat()),
            record["part_type"],
            record["defect_type"],
            float(record.get("confidence", 0.0)),
            float(record.get("severity", 0.0)),
            json.dumps(record.get("bbox", [0, 0, 0, 0])),
            record.get("root_cause", ""),
            record.get("corrective_action", ""),
            record.get("synopsis", ""),
            record.get("image_path", ""),
        ),
    )
    conn.commit()
    return cur.lastrowid


def fetch_recent(conn, limit: int = 20):
    rows = conn.execute(
        "SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_stats(conn):
    total = conn.execute("SELECT COUNT(*) AS c FROM inspections").fetchone()["c"]
    defective = conn.execute(
        "SELECT COUNT(*) AS c FROM inspections WHERE defect_type != 'normal'"
    ).fetchone()["c"]
    by_type = conn.execute(
        "SELECT defect_type, COUNT(*) AS c FROM inspections GROUP BY defect_type"
    ).fetchall()
    return {
        "total": total,
        "defective": defective,
        "defect_rate": (defective / total) if total else 0.0,
        "by_type": {r["defect_type"]: r["c"] for r in by_type},
    }
