import itertools
import sys
import threading
import time

import cv2
import numpy as np
import pytest

import run_camera
from counter import config, source, storage
from counter.source import Frame, LiveCamera, VideoFile, hide_password, reconnect_delays


class FakeCapture:
    """Stands in for cv2.VideoCapture: gives the images, then fails or stays silent."""

    def __init__(self, images=(), opened=True, then_block=None):
        self.images = list(images)
        self.opened = opened
        self.then_block = then_block  # an Event: read() waits for it before failing
        self.drained = threading.Event()
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.images:
            return True, self.images.pop(0)
        self.drained.set()
        if self.then_block:
            self.then_block.wait(5)
        return False, None

    def release(self):
        self.released = True


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(config, "RECONNECT_FIRST_SECONDS", 0.01)
    monkeypatch.setattr(config, "RECONNECT_MAX_SECONDS", 0.04)
    monkeypatch.setattr(config, "FRAME_WAIT_SECONDS", 0.05)


@pytest.fixture
def unblock():
    event = threading.Event()
    yield event
    event.set()


def camera(captures):
    captures = iter(captures)
    return LiveCamera("rtsp://camera/video", open_capture=lambda _: next(captures))


def next_image(frames, limit=100):
    return next(f.image for f in itertools.islice(frames, limit) if f.image is not None)


def test_password_is_hidden():
    assert hide_password("rtsp://admin:p@ss/w@10.0.0.5:554/live") == "rtsp://***@10.0.0.5:554/live"
    assert hide_password("rtsp://10.0.0.5/live") == "rtsp://10.0.0.5/live"


def test_delays_double_up_to_the_maximum(monkeypatch):
    monkeypatch.setattr(config, "RECONNECT_FIRST_SECONDS", 1)
    monkeypatch.setattr(config, "RECONNECT_MAX_SECONDS", 30)
    assert list(itertools.islice(reconnect_delays(), 7)) == [1, 2, 4, 8, 16, 30, 30]


def test_slow_consumer_gets_the_newest_frame(unblock):
    capture = FakeCapture(["old", "older", "newest"], then_block=unblock)
    live = camera([capture])
    capture.drained.wait(2)
    assert next_image(iter(live)) == "newest"
    unblock.set()
    live.close()


def test_silent_camera_yields_empty_frames_and_does_not_end(unblock):
    live = camera([FakeCapture(then_block=unblock)])
    frames = list(itertools.islice(live, 3))
    assert [f.image for f in frames] == [None, None, None]
    assert frames[0].time < frames[2].time
    unblock.set()
    live.close()


def test_reconnects_after_the_stream_drops(unblock):
    first = FakeCapture(["before"])
    refused = FakeCapture(opened=False)
    second = FakeCapture(["after"], then_block=unblock)
    live = camera([first, refused, second])
    second.drained.wait(2)
    assert next_image(iter(live)) == "after"
    assert first.released and refused.released
    unblock.set()
    live.close()


def test_old_frame_after_a_freeze_is_dropped(monkeypatch, unblock):
    monkeypatch.setattr(config, "STREAM_TIMEOUT_SECONDS", 0.1)

    class Freezing(FakeCapture):
        def read(self):
            if self.images == ["buffered"]:
                time.sleep(0.15)
            return super().read()

    frozen = Freezing(["live", "buffered"])
    second = FakeCapture(then_block=unblock)
    live = camera([frozen, second])
    second.drained.wait(2)
    assert next_image(iter(live)) == "live"
    assert next(iter(live)).image is None
    unblock.set()
    live.close()


def test_delay_starts_again_after_a_working_connection(monkeypatch, unblock):
    waits = []
    last = FakeCapture(then_block=unblock)
    captures = [FakeCapture(opened=False), FakeCapture(opened=False), FakeCapture(["ok"]), last]
    real_wait = threading.Event.wait

    def record(event, timeout=None):
        if threading.current_thread().daemon and timeout in (0.01, 0.02, 0.04):
            waits.append(timeout)
        return real_wait(event, timeout)

    monkeypatch.setattr(threading.Event, "wait", record)
    live = camera(captures)
    last.drained.wait(2)
    assert waits == [0.01, 0.02, 0.01]
    unblock.set()
    live.close()


def test_stream_that_is_down_at_start_is_retried(unblock):
    second = FakeCapture(["ok"], then_block=unblock)
    live = camera([FakeCapture(opened=False), second])
    second.drained.wait(2)
    assert next_image(iter(live)) == "ok"
    unblock.set()
    live.close()


def test_missing_webcam_is_an_error():
    with pytest.raises(RuntimeError, match="webcam 7"):
        LiveCamera("7", open_capture=lambda _: FakeCapture(opened=False))


def test_close_does_not_wait_for_the_next_attempt(monkeypatch):
    monkeypatch.setattr(config, "RECONNECT_FIRST_SECONDS", 30)
    live = camera([FakeCapture()])
    start = time.time()
    live.close()
    assert time.time() - start < 1
    assert not live._thread.is_alive()


def test_video_file_gives_every_frame_then_ends(tmp_path):
    path = str(tmp_path / "video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    video = VideoFile(path)
    frames = list(video)
    video.close()
    assert len(frames) == 20
    assert frames[-1].time - frames[0].time == pytest.approx(1.9, abs=0.01)


def test_missing_video_file_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="video file"):
        VideoFile(str(tmp_path / "none.mp4"))


@pytest.mark.parametrize("gap, visits", [(5, 1), (60, 2)])
def test_visits_across_a_lost_connection(monkeypatch, tmp_path, gap, visits):
    """A face at the same spot is the same person after a short gap, someone new after a long one."""
    image = np.zeros((480, 640, 3), np.uint8)

    class Scripted:
        def __iter__(self):
            yield from (Frame(image, t / 30) for t in range(60))
            yield from (Frame(None, 2 + t / 2) for t in range(gap * 2))
            yield from (Frame(image, 2 + gap + t / 30) for t in range(60))

        def close(self):
            pass

    class Detector:
        def detect(self, _):
            return [(100, 100, 60, 60, 0.9)]

    db = tmp_path / "traffic.db"
    connect = storage.connect
    monkeypatch.setattr(run_camera, "open_source", lambda _: Scripted())
    monkeypatch.setattr(run_camera, "FaceDetector", Detector)
    monkeypatch.setattr(run_camera.storage, "connect", lambda path=db: connect(path))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run_camera.py", "--no-window"])
    run_camera.main()
    assert len(storage.load_events(db)) == visits


def test_open_source_picks_the_right_class(monkeypatch):
    monkeypatch.setattr(source, "LiveCamera", lambda s: ("live", s))
    monkeypatch.setattr(source, "VideoFile", lambda s: ("file", s))
    assert source.open_source("0") == ("live", "0")
    assert source.open_source("rtsp://camera/video") == ("live", "rtsp://camera/video")
    assert source.open_source("video.mp4") == ("file", "video.mp4")
