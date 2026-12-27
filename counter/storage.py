"""SQLite storage. Only anonymous events are stored: time, camera, direction,
and for each camera when it last worked.
No images, no face data, no identities.
"""

import sqlite3
from datetime import datetime, timedelta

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
CREATE TABLE IF NOT EXISTS camera_status (
    camera_id  TEXT PRIMARY KEY,
    running_at TEXT NOT NULL,              -- the camera program last reported
    picture_at TEXT                        -- the last picture arrived
);
"""


def connect(db_path=config.DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def add_event(conn, camera_id, direction, ts):
    conn.execute(
        "INSERT INTO events (ts, camera_id, direction) VALUES (?, ?, ?)",
        (ts.isoformat(timespec="seconds"), camera_id, direction),
    )
    conn.commit()


def count_day(conn, direction, day):
    row = conn.execute(
        "SELECT COUNT(*) FROM events WHERE direction = ? AND ts >= ? AND ts < ?",
        (direction, day.isoformat(), (day + timedelta(days=1)).isoformat()),
    ).fetchone()
    return row[0]


def save_status(conn, camera_id, running_at, picture_at):
    """One row per camera. Without a new picture the time of the last one is kept."""
    conn.execute(
        """INSERT INTO camera_status (camera_id, running_at, picture_at) VALUES (?, ?, ?)
        ON CONFLICT (camera_id) DO UPDATE SET
            running_at = excluded.running_at,
            picture_at = COALESCE(excluded.picture_at, picture_at)""",
        (camera_id, running_at.isoformat(), picture_at.isoformat() if picture_at else None),
    )
    conn.commit()


def load_statuses(db_path):
    """(camera_id, running_at, picture_at) of every camera that has ever run."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT camera_id, running_at, picture_at FROM camera_status ORDER BY camera_id"
        ).fetchall()
    return [
        (camera, datetime.fromisoformat(running), picture and datetime.fromisoformat(picture))
        for camera, running, picture in rows
    ]


def load_events(db_path):
    """All events as a DataFrame with a parsed timestamp column."""
    with connect(db_path) as conn:
        df = pd.read_sql_query("SELECT ts, camera_id, direction FROM events", conn)
    df["ts"] = pd.to_datetime(df["ts"])
    return df
