"""Video input: a recorded file or a live camera behind one interface.

Both classes are iterated the same way and yield Frame(image, time):

- VideoFile gives every frame in order with the video's own time, then ends.
- LiveCamera gives only the newest frame and never ends. When the camera is
  silent it yields Frame(None, time), so the caller can keep time moving, and
  it reconnects in the background.
"""

import logging
import re
import threading
import time
from typing import NamedTuple

import cv2
import numpy as np

from counter import config

log = logging.getLogger(__name__)


class Frame(NamedTuple):
    image: np.ndarray | None  # None: no new image, the camera is silent
    time: float  # seconds


def hide_password(source):
    """rtsp://user:secret@host/path -> rtsp://***@host/path, safe to log."""
    return re.sub(r"//.*@", "//***@", source)


def reconnect_delays():
    """Seconds to wait before each new attempt: 1, 2, 4 ... up to the maximum."""
    delay = config.RECONNECT_FIRST_SECONDS
    while True:
        yield delay
        delay = min(delay * 2, config.RECONNECT_MAX_SECONDS)


def open_capture(source):
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    # without these limits a dead stream blocks for 30 seconds
    return cv2.VideoCapture(
        source,
        cv2.CAP_FFMPEG,
        [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            int(config.STREAM_TIMEOUT_SECONDS * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            int(config.STREAM_TIMEOUT_SECONDS * 1000),
        ],
    )


class VideoFile:
    def __init__(self, path):
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")

    def __iter__(self):
        while True:
            success, image = self._capture.read()
            if not success:
                return
            yield Frame(image, self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)

    def close(self):
        self._capture.release()


class LiveCamera:
    """Reads a webcam or stream on its own thread and keeps only the newest frame.

    Reading and detecting on one thread would let frames queue up whenever
    detection is slower than the camera, and the picture would fall behind.
    """

    def __init__(self, source, open_capture=open_capture):
        self._source = source
        self._name = hide_password(source)
        self._open_capture = open_capture
        self._latest = None
        self._new_frame = threading.Condition()
        self._stop = threading.Event()

        # The first attempt runs on the caller's thread: macOS only shows the
        # camera permission dialog there.
        capture = open_capture(source)
        if not capture.isOpened() and source.isdigit():
            # a missing webcam is a wrong setting; a silent stream may come back
            raise RuntimeError(f"Could not open webcam {source}")
        self._thread = threading.Thread(target=self._run, args=(capture,), daemon=True)
        self._thread.start()

    def __iter__(self):
        while not self._stop.is_set():
            with self._new_frame:
                self._new_frame.wait_for(
                    lambda: self._latest is not None, config.FRAME_WAIT_SECONDS
                )
                frame, self._latest = self._latest, None
            yield frame or Frame(None, time.time())

    def close(self):
        self._stop.set()
        # a read in progress ends by itself within the stream timeout
        self._thread.join(timeout=config.STREAM_TIMEOUT_SECONDS + 1)

    def _run(self, capture):
        delays = reconnect_delays()
        while True:
            if self._read_until_lost(capture):
                delays = reconnect_delays()  # it worked: start from 1 second again
            capture.release()
            if self._stop.is_set():
                return
            delay = next(delays)
            log.warning("No picture from %s, next attempt in %s s", self._name, delay)
            if self._stop.wait(delay):
                return
            capture = self._open_capture(self._source)

    def _read_until_lost(self, capture):
        """Publish frames until the camera fails. Returns whether any arrived."""
        connected = False
        while not self._stop.is_set():
            started = time.monotonic()
            success, image = capture.read()
            # when a stream freezes, OpenCV still hands out its last buffered
            # frames, one per timeout: they are old, so treat them as lost too
            froze = connected and time.monotonic() - started >= config.STREAM_TIMEOUT_SECONDS
            if not success or froze:
                break
            if not connected:
                connected = True
                log.info("Receiving pictures from %s", self._name)
            with self._new_frame:
                self._latest = Frame(image, time.time())
                self._new_frame.notify()
        return connected


def is_live(source):
    """A webcam index ("0") or a URL is live; anything else is a file path."""
    return source.isdigit() or "://" in source


def open_source(source):
    return LiveCamera(source) if is_live(source) else VideoFile(source)
