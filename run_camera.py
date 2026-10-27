"""Run the entrance camera: detect faces, track them and count visits."""
import time

import cv2

from counter.detector import FaceDetector
from counter.tracker import CentroidTracker

GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)


def draw(frame, tracks, total, fps):
    for track in tracks:
        x, y, w, h, score = track.box
        # yellow = being tracked, green = counted as a visit
        color = GREEN if track.counted else YELLOW
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"ID {track.track_id} {score:.2f}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.rectangle(frame, (0, 0), (300, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"Visitors: {total}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    cv2.putText(frame, f"In view: {len(tracks)}  FPS: {fps:.1f}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)


def main():
    detector = FaceDetector()
    tracker = CentroidTracker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam")

    total = 0
    prev = time.time()
    while True:
        success, frame = cap.read()
        if not success:
            break

        now = time.time()
        boxes = detector.detect(frame)
        total += len(tracker.update(boxes, now))

        fps = 1 / max(now - prev, 1e-6)
        prev = now

        draw(frame, tracker.visible_tracks(now), total, fps)
        cv2.imshow("Store Traffic", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Visitors: {total} (re-entries not counted again: {tracker.reentries})")


if __name__ == "__main__":
    main()