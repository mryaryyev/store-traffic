# Store Traffic

Counts store visitors with a webcam at the entrance and shows, hour by hour,
how many customers came in, on a dashboard the store owner can read at a glance.

![Dashboard](docs/dashboard.png)

## Why

Small shops (cafés, boutiques, markets) plan staff, opening hours and promotions by
gut feeling. Commercial footfall counters are expensive. This project gives the same
basic numbers with one webcam and a laptop, runs fully offline and stores no personal data.

## How it works

```
Camera (webcam / video file / RTSP)
   │  frames
   ▼
FaceDetector   OpenCV YuNet DNN  → face boxes
   ▼
CentroidTracker  one ID per person, each person counted once
   ▼
SQLite         events(ts, camera_id, direction)
   ▼
Streamlit + Plotly dashboard
```

| File                   | Role                                                            |
| ---------------------- | --------------------------------------------------------------- |
| `counter/source.py`    | Video file or live camera, reconnects when the camera drops     |
| `counter/detector.py`  | YuNet face detection, privacy blur                              |
| `counter/tracker.py`   | Centroid tracker with re-entry memory, prevents double counting |
| `counter/storage.py`   | SQLite schema and queries                                       |
| `counter/status.py`    | Is a camera connected, lost or stopped                          |
| `counter/analytics.py` | Hourly / daily counts, weekday × hour heatmap, insights         |
| `counter/config.py`    | Paths, opening hours and tuning thresholds                      |
| `run_camera.py`        | Runs one camera and logs every new visit                        |
| `dashboard.py`         | Business dashboard                                              |
| `seed_demo_data.py`    | One week of realistic demo data (`data/demo.db`)                |

## Setup

Needs [uv](https://docs.astral.sh/uv/), which also installs the right Python version.

```bash
uv sync
uv run python download_models.py
```

## Usage

```bash
uv run python run_camera.py                                   # webcam at the entrance
uv run python run_camera.py --source video.mp4 --start "2026-12-24 09:00"   # recorded video, and when it begins
uv run python run_camera.py --source rtsp://IP:PORT/video     # IP camera
uv run python run_camera.py --camera-id door1-out --direction out   # optional exit camera
uv run python run_camera.py --blur                            # privacy mode
uv run streamlit run dashboard.py                             # dashboard
uv run python seed_demo_data.py                               # demo data, then pick "Demo" in the sidebar
uv run pytest                                                 # tests
```

A live camera that drops is reconnected automatically: after 1 second, then 2, 4 and so on up to 30.

Visits in a recorded video are stored with the time in the video, so `--start` is required. Running the
same video twice counts its visits twice.

Press `q` in the camera window to quit.

## Dashboard

- **Camera status:** connected, no picture since 14:32, or not running; checked from a report every 5 seconds
- **Cards:** customers today (vs previous day), last hour, peak hour, people inside now
- **Insights:** busiest weekday, peak hour, weekend vs weekday
- **Customers per hour** with a 7-day average line
- **Heatmap:** average customers per weekday and hour
- **Customers per day** and CSV export

## Privacy

No images, face data or identities are stored. The database only keeps
`time, camera, direction` and when each camera last worked, and everything runs locally.

## Limitations

- Only faces turned towards the camera are detected, so the camera faces the entrance from inside
  and the main metric is **entries**. Live occupancy needs a second, outward-facing camera.
- The tracker matches people by position, face size and time, not by identity. If someone leaves
  and a different person appears at the same spot, at the same distance from the camera, within
  8 seconds, they are counted as one visit, and so is a line of people doing this. Appearance-based re-identification (e.g. OpenCV SFace embeddings) would fix this.
- Face-like objects (posters, pets) can cause false detections; `SCORE_THRESHOLD` and
  `MIN_FACE_SIZE` in `counter/config.py` control this.

## Future work

- Person detection (YOLO) with a top-down camera and line crossing for in/out on one camera
- Stronger tracking (SORT / ByteTrack)
- Multi-store setup: cameras send events to an API, central PostgreSQL, hosted dashboard with login
