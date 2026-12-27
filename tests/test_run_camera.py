import sys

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
