"""Central configuration: paths and tuning thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Model
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MODEL_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"

# Database
DB_PATH = ROOT / "data" / "traffic.db"
DEMO_DB_PATH = ROOT / "data" / "demo.db"


# Store opening hours (24h clock): charts show OPEN_HOUR up to CLOSE_HOUR
OPEN_HOUR = 9
CLOSE_HOUR = 21

# Detection
SCORE_THRESHOLD = 0.8   # minimum face confidence
NMS_THRESHOLD = 0.3     # overlap threshold for removing duplicate boxes
MIN_FACE_SIZE = 40      # px; ignore tiny faces far away (outside the store)

# Tracking (times in seconds, so behaviour does not depend on camera FPS)
MAX_MISSING_SECONDS = 1.5   # a track survives this long without being detected
MAX_DISTANCE = 120          # px; max centroid jump to be the same person
MIN_SECONDS_TO_COUNT = 0.3  # a face must be tracked this long to count as a visit
MIN_FRAMES_TO_COUNT = 3     # ...and seen in at least this many frames

# Re-entry memory: a new face close to where a counted person was lost a moment
# ago is treated as the same person (looked away, turned, briefly blocked)
REENTRY_SECONDS = 8
REENTRY_DISTANCE = 200      # px
REENTRY_SIZE_RATIO = 1.6    # face size may differ at most this factor
