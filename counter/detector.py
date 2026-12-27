"""Face detection with OpenCV's YuNet DNN model."""

import cv2

from counter import config


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN.

    detect() returns a list of (x, y, w, h, score) boxes in frame pixels.
    """

    def __init__(self, model_path=config.MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run: python download_models.py"
            )
        self.model = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            config.SCORE_THRESHOLD,
            config.NMS_THRESHOLD,
        )
        self._input_size = None

    def detect(self, frame):
        h, w = frame.shape[:2]
        # YuNet needs to know the input size; update only when it changes
        if self._input_size != (w, h):
            self.model.setInputSize((w, h))
            self._input_size = (w, h)

        _, faces = self.model.detect(frame)
        if faces is None:
            return []

        boxes = []
        for face in faces:
            x, y, bw, bh = face[:4].astype(int)
            score = float(face[14])
            if min(bw, bh) < config.MIN_FACE_SIZE:
                continue
            x, y = max(x, 0), max(y, 0)
            boxes.append((x, y, int(bw), int(bh), score))
        return boxes


def blur_faces(frame, boxes):
    """Privacy mode: blur every detected face in place."""
    for x, y, w, h, _ in boxes:
        roi = frame[y : y + h, x : x + w]
        if roi.size:
            frame[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (51, 51), 30)
    return frame
