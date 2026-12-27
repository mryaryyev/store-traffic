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

# Live camera connection
STREAM_TIMEOUT_SECONDS = 5  # a stream silent for this long counts as lost
RECONNECT_FIRST_SECONDS = 1  # wait before the first new attempt, doubled each time
RECONNECT_MAX_SECONDS = 30  # ...up to this
FRAME_WAIT_SECONDS = 0.5  # with no new frame, report "no picture" this often

# Camera status on the dashboard
STATUS_SECONDS = 5  # a running camera program reports this often
STATUS_STALE_SECONDS = 15  # older than this: the camera, or the program, has stopped

# Detection
SCORE_THRESHOLD = 0.8  # minimum face confidence
NMS_THRESHOLD = 0.3  # overlap threshold for removing duplicate boxes
MIN_FACE_SIZE = 40  # px; ignore tiny faces far away (outside the store)

# Tracking: times in seconds, so behaviour does not depend on camera FPS;
# distances in face sizes, so it does not depend on resolution or how close people stand
MAX_MISSING_SECONDS = 1.5  # a track survives this long without being detected
MAX_DISTANCE_FACES = 2  # max jump between two frames to be the same person
MIN_SECONDS_TO_COUNT = 0.3  # a face must be tracked this long to count as a visit
MIN_FRAMES_TO_COUNT = 3  # ...and seen in at least this many frames

# Re-entry memory: a new face close to where a person was lost a moment ago
# is treated as the same person (looked away, turned, briefly blocked)
REENTRY_SECONDS = 8
REENTRY_DISTANCE_FACES = 3  # roughly half a metre
REENTRY_SIZE_RATIO = 1.6  # face size may differ at most this factor
