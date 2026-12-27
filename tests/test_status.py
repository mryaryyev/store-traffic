from datetime import datetime, timedelta

import pytest

from counter import storage
from counter.status import describe

NOW = datetime(2026, 12, 24, 14, 0, 0)


def ago(seconds):
    return NOW - timedelta(seconds=seconds)


@pytest.mark.parametrize(
    "running, picture, state, text",
    [
        (ago(3), ago(3), "ok", "connected"),
        (ago(3), ago(90), "lost", "no picture since 13:58"),
        (ago(3), None, "lost", "no picture yet"),
        # a stopped program can not report a lost camera, so its silence is what counts
        (ago(600), ago(600), "stopped", "not running since 13:50"),
        (ago(172800), ago(172800), "stopped", "not running since 22 Dec 14:00"),
    ],
)
def test_describe(running, picture, state, text):
    assert describe(running, picture, NOW) == (state, text)


def test_status_keeps_the_last_picture_time(tmp_path):
    db = tmp_path / "traffic.db"
    conn = storage.connect(db)
    storage.save_status(conn, "door1", ago(60), ago(60))
    storage.save_status(conn, "door1", ago(5), None)  # restarted, no picture so far
    storage.save_status(conn, "door2", ago(5), ago(5))
    conn.close()
    assert storage.load_statuses(db) == [
        ("door1", ago(5), ago(60)),
        ("door2", ago(5), ago(5)),
    ]


def test_database_from_an_older_version_gets_the_table(tmp_path):
    db = tmp_path / "traffic.db"
    conn = storage.connect(db)
    conn.execute("DROP TABLE camera_status")
    conn.close()
    assert storage.load_statuses(db) == []
