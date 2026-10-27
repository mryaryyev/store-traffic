"""SQLite storage. Only anonymous events are stored: time, camera, direction.
No images, no face data, no identities.
"""
import sqlite3
from datetime import datetime

import pandas as pd

from counter import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,              -- ISO timestamp, local time
    camera_id  TEXT NOT NULL,              -- e.g. 'door1'
    direction  TEXT NOT NULL CHECK (direction IN ('in', 'out'))
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
"""


def connect(db_path=config.DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def add_event(conn, camera_id, direction, ts=None):
    ts = ts or datetime.now()
    conn.execute(
        "INSERT INTO events (ts, camera_id, direction) VALUES (?, ?, ?)",
        (ts.isoformat(timespec="seconds"), camera_id, direction),
    )
    conn.commit()


def count_today(conn, direction="in"):
    today = datetime.now().date().isoformat()
    row = conn.execute(
        "SELECT COUNT(*) FROM events WHERE direction = ? AND ts >= ?",
        (direction, today),
    ).fetchone()
    return row[0]


def load_events(db_path):
    """All events as a DataFrame with a parsed timestamp column."""
    with connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT ts, camera_id, direction FROM events", conn)
    df["ts"] = pd.to_datetime(df["ts"])
    return df
