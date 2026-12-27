"""Run one camera: detect faces, track them, and log each new visit.

Examples:
    python run_camera.py                          # webcam, entrance camera
    python run_camera.py --source video.mp4 --start "2026-12-24 09:00"
    python run_camera.py --source rtsp://192.168.1.164:8001/video
    python run_camera.py --camera-id door1-out --direction out   # exit camera
    python run_camera.py --blur                   # privacy mode
"""

import argparse
import logging
import time
from datetime import datetime, timedelta

import cv2

from counter import config, storage
from counter.detector import FaceDetector, blur_faces
from counter.source import is_live, open_source
from counter.tracker import CentroidTracker

GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)


def start_time(text):
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f'use a date and time like "2026-12-24 09:00", not "{text}"'
        ) from error
    if moment.tzinfo:
        raise argparse.ArgumentTypeError("use local time, without a time zone")
    return moment


def parse_args():
    parser = argparse.ArgumentParser(description="Store footfall counter")
    parser.add_argument("--source", default="0", help="webcam index, video file or RTSP URL")
    parser.add_argument(
        "--start", type=start_time, help='when a recorded video begins, e.g. "2026-12-24 09:00"'
    )
    parser.add_argument("--camera-id", default="door1")
    parser.add_argument("--direction", choices=["in", "out"], default="in")
    parser.add_argument("--blur", action="store_true", help="blur faces in the preview")
    parser.add_argument("--no-window", action="store_true", help="run without a preview window")
    args = parser.parse_args()
    # a file does not say when it was recorded; guessing would store wrong visit times
    if not is_live(args.source) and args.start is None:
        parser.error("a recorded video needs --start, the time it begins")
    if is_live(args.source) and args.start is not None:
        parser.error("--start is only for a recorded video")
    return args


def draw(frame, tracks, title, fps):
    for track in tracks:
        x, y, w, h, score = track.box
        # yellow = being tracked, green = counted as a visit
        color = GREEN if track.counted else YELLOW
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            f"ID {track.track_id} {score:.2f}",
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    cv2.rectangle(frame, (0, 0), (380, 70), (0, 0, 0), -1)
    cv2.putText(frame, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    cv2.putText(
        frame,
        f"In view: {len(tracks)}  FPS: {fps:.1f}",
        (10, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        WHITE,
        1,
    )


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    detector = FaceDetector()
    tracker = CentroidTracker()
    conn = storage.connect()
    source = open_source(args.source)

    label = "Entries" if args.direction == "in" else "Exits"
    title, day, total = f"{label}: 0", None, 0
    prev = time.time()
    picture_at, next_report = None, 0
    for image, frame_time in source:
        # live frames carry the clock time, video frames the seconds since its start
        moment = (
            args.start + timedelta(seconds=frame_time)
            if args.start
            else datetime.fromtimestamp(frame_time)
        )
        if moment.date() != day:  # first frame, or midnight has passed
            day = moment.date()
            total = storage.count_day(conn, args.direction, day)

        if image is not None:
            picture_at = moment
        # a recorded video is not a camera that can be connected or lost
        if not args.start and frame_time >= next_report:
            storage.save_status(conn, args.camera_id, moment, picture_at)
            next_report = frame_time + config.STATUS_SECONDS

        # no picture (camera lost): the tracker still runs, with no faces, so
        # people from before the gap expire instead of matching someone new
        boxes = detector.detect(image) if image is not None else []
        for _ in tracker.update(boxes, frame_time):
            storage.add_event(conn, args.camera_id, args.direction, moment)
            total += 1
        title = f"{label} {day if args.start else 'today'}: {total}"

        if image is None:
            # keep the window responsive while the camera reconnects
            if not args.no_window and cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now

        if args.no_window:
            continue

        if args.blur:
            blur_faces(image, boxes)
        draw(image, tracker.visible_tracks(frame_time), title, fps)
        cv2.imshow("Store Traffic Counter", image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    source.close()
    cv2.destroyAllWindows()
    conn.close()
    print(f"Done. {title} (re-entries not counted again: {tracker.reentries})")


if __name__ == "__main__":
    main()
