"""Central configuration: paths and tuning thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Model
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MODEL_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"

# Detection
SCORE_THRESHOLD = 0.8   # minimum face confidence
NMS_THRESHOLD = 0.3     # overlap threshold for removing duplicate boxes
MIN_FACE_SIZE = 40      # px; ignore tiny faces far away (outside the store)
