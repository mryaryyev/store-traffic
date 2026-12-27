"""Run one camera: detect faces, track them, and log each new visit.

Examples:
    python run_camera.py                          # webcam, entrance camera
    python run_camera.py --source video.mp4
    python run_camera.py --source rtsp://192.168.1.164:8001/video
    python run_camera.py --camera-id door1-out --direction out   # exit camera
    python run_camera.py --blur                   # privacy mode
"""
import argparse
import logging
import time

import cv2

from counter import storage
from counter.detector import FaceDetector, blur_faces
from counter.source import open_source
from counter.tracker import CentroidTracker

GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="Store footfall counter")
    parser.add_argument("--source", default="0",
                        help="webcam index, video file or RTSP URL")
    parser.add_argument("--camera-id", default="door1")
    parser.add_argument("--direction", choices=["in", "out"], default="in")
    parser.add_argument("--blur", action="store_true",
                        help="blur faces in the preview")
    parser.add_argument("--no-window", action="store_true",
                        help="run without a preview window")
    return parser.parse_args()


def draw(frame, tracks, total, fps, direction):
    for track in tracks:
        x, y, w, h, score = track.box
        # yellow = being tracked, green = counted as a visit
        color = GREEN if track.counted else YELLOW
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"ID {track.track_id} {score:.2f}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    label = "Entries" if direction == "in" else "Exits"
    cv2.rectangle(frame, (0, 0), (300, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"{label} today: {total}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    cv2.putText(frame, f"In view: {len(tracks)}  FPS: {fps:.1f}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    detector = FaceDetector()
    tracker = CentroidTracker()
    conn = storage.connect()
    total = storage.count_today(conn, args.direction)
    source = open_source(args.source)

    prev = time.time()
    for image, frame_time in source:
        # no picture (camera lost): the tracker still runs, with no faces, so
        # people from before the gap expire instead of matching someone new
        boxes = detector.detect(image) if image is not None else []
        for _ in tracker.update(boxes, frame_time):
            storage.add_event(conn, args.camera_id, args.direction)
            total += 1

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
        draw(image, tracker.visible_tracks(
            frame_time), total, fps, args.direction)
        cv2.imshow("Store Traffic Counter", image)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cv2.imwrite(f"snapshot_{int(now)}.jpg", image)

    source.close()
    cv2.destroyAllWindows()
    conn.close()
    print(f"Done. {args.direction} events today: {total} "
          f"(re-entries not counted again: {tracker.reentries})")


if __name__ == "__main__":
    main()
