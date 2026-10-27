"""Run the entrance camera: detect faces and draw them."""
import cv2

from counter.detector import FaceDetector

GREEN = (0, 200, 0)


def main():
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam")

    while True:
        success, frame = cap.read()
        if not success:
            break

        for x, y, w, h, score in detector.detect(frame):
            cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
            cv2.putText(frame, f"{score:.2f}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

        cv2.imshow("Store Traffic", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
