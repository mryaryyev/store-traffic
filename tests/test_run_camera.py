import sys
from datetime import date, datetime, timedelta

import cv2
import numpy as np
import pytest

import run_camera
from counter import storage
from counter.source import Frame


@pytest.mark.parametrize("key", ["s", "x"])
def test_no_frame_is_written_to_disk(monkeypatch, tmp_path, key):
    class Source:
        def __iter__(self):
            yield from (Frame(np.zeros((480, 640, 3), np.uint8), t / 30) for t in range(30))

        def close(self):
            pass

    class Detector:
        def detect(self, _):
            return [(100, 100, 60, 60, 0.9)]

    db = tmp_path / "data" / "traffic.db"
    connect = storage.connect
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_camera, "open_source", lambda _: Source())
    monkeypatch.setattr(run_camera, "FaceDetector", Detector)
    monkeypatch.setattr(run_camera.storage, "connect", lambda path=db: connect(path))
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: ord(key))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run_camera.py"])
    run_camera.main()

    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [db]
    assert len(storage.load_events(db)) == 1


FACE = [(100, 100, 60, 60, 0.9)]


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Runs the program on scripted (time, face visible) frames and returns the visit times.

    None instead of True or False: no picture arrived.
    """
    db = tmp_path / "traffic.db"
    connect = storage.connect
    titles = []

    def start(frames, *args, before=()):
        image = np.zeros((480, 640, 3), np.uint8)
        visible = iter([seen for _, seen in frames if seen is not None])

        class Source:
            def __iter__(self):
                yield from (Frame(None if seen is None else image.copy(), t) for t, seen in frames)

            def close(self):
                pass

        class Detector:
            def detect(self, _):
                return FACE if next(visible) else []

        conn = connect(db)
        for moment in before:
            storage.add_event(conn, "door1", "in", moment)
        conn.close()
        monkeypatch.setattr(run_camera, "open_source", lambda _: Source())
        monkeypatch.setattr(run_camera, "FaceDetector", Detector)
        monkeypatch.setattr(run_camera.storage, "connect", lambda path=db: connect(path))
        monkeypatch.setattr(run_camera, "draw", lambda *a: titles.append(a[2]))
        monkeypatch.setattr(cv2, "imshow", lambda *_: None)
        monkeypatch.setattr(cv2, "waitKey", lambda _: 0)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
        monkeypatch.setattr(sys, "argv", ["run_camera.py", *args])
        run_camera.main()
        return [t.to_pydatetime() for t in storage.load_events(db)["ts"]][len(before) :], titles

    return start


def two_visits(first, second):
    """A face for one second at each moment, nobody in between."""
    return (
        [(first + i / 10, True) for i in range(10)]
        + [(second - 0.1, False)]
        + [(second + i / 10, True) for i in range(10)]
    )


def test_recorded_video_uses_its_own_time(run):
    visits, titles = run(two_visits(0, 3600), "--source", "v.mp4", "--start", "2026-12-24 09:00")
    assert [v.replace(second=0) for v in visits] == [
        datetime(2026, 12, 24, 9),
        datetime(2026, 12, 24, 10),
    ]
    assert titles[-1] == "Entries 2026-12-24: 2"


def test_live_total_starts_again_at_midnight(run):
    evening = datetime(2026, 12, 24, 23, 59).timestamp()
    visits, titles = run(two_visits(evening, evening + 120), before=[datetime(2026, 12, 24, 12)])
    assert [v.date() for v in visits] == [date(2026, 12, 24), date(2026, 12, 25)]
    assert titles[9] == "Entries today: 2"  # one from noon, one new
    assert titles[-1] == "Entries today: 1"


@pytest.mark.parametrize(
    "args, message",
    [
        (["--source", "v.mp4"], "needs --start"),
        (["--source", "0", "--start", "2026-12-24 09:00"], "only for a recorded video"),
        (["--source", "v.mp4", "--start", "yesterday"], 'like "2026-12-24 09:00"'),
        (["--source", "v.mp4", "--start", "2026-12-24T09:00+09:00"], "without a time zone"),
    ],
)
def test_wrong_start_is_refused(monkeypatch, capsys, args, message):
    monkeypatch.setattr(sys, "argv", ["run_camera.py", *args])
    with pytest.raises(SystemExit):
        run_camera.parse_args()
    assert message in capsys.readouterr().err


@pytest.fixture
def reports(run, monkeypatch):
    saved = []
    monkeypatch.setattr(storage, "save_status", lambda conn, *report: saved.append(report))
    return saved


def test_live_camera_reports_every_few_seconds(run, reports):
    noon = datetime(2026, 12, 24, 12)
    run([(noon.timestamp() + second, False) for second in range(12)])
    assert reports == [
        ("door1", at, at) for at in (noon + timedelta(seconds=s) for s in (0, 5, 10))
    ]


def test_lost_camera_keeps_reporting_the_last_picture_time(run, reports):
    noon = datetime(2026, 12, 24, 12)
    run([(noon.timestamp(), False)] + [(noon.timestamp() + second, None) for second in range(1, 7)])
    assert reports == [("door1", noon, noon), ("door1", noon + timedelta(seconds=5), noon)]


def test_recorded_video_does_not_report(run, reports):
    run(two_visits(0, 60), "--source", "v.mp4", "--start", "2026-12-24 09:00")
    assert reports == []
