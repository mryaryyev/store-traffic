"""Centroid tracker: gives each face a stable ID across frames.

Idea: a face in the current frame is the same person as the closest face
(by centroid distance) in the previous frame, if the distance is small.
A track is counted as one visit once it has been seen long enough, so short
false detections are not counted and the same person is never counted twice
while they stay in view.

Faces disappear all the time in a real camera: the person turns their head,
looks at their phone, or someone walks in front of them. Two mechanisms stop
these gaps from creating extra visits:

1. A track survives MAX_MISSING_SECONDS without detections before it is dropped.
2. When a counted track is dropped it is kept for REENTRY_SECONDS in a
   "recently lost" memory. A new face that appears close to that position,
   with a similar face size, takes over the lost track and is not counted again.

All timing is in seconds (not frames), so behaviour is the same at 10 or 30 FPS.
All distances are in face sizes (not pixels), so it is the same at any resolution
and for people close to the camera or far from it.
"""

import time
from dataclasses import dataclass

import numpy as np

from counter import config


def face_size(box):
    return max(box[2], box[3])


@dataclass
class Track:
    track_id: int
    centroid: tuple
    box: tuple
    first_seen: float
    last_seen: float
    seen_frames: int = 1
    counted: bool = False

    @property
    def size(self):
        return face_size(self.box)


class CentroidTracker:
    def __init__(
        self,
        max_missing_seconds: float = config.MAX_MISSING_SECONDS,
        max_distance: float = config.MAX_DISTANCE_FACES,
        min_seconds_to_count: float = config.MIN_SECONDS_TO_COUNT,
        min_frames_to_count: float = config.MIN_FRAMES_TO_COUNT,
        reentry_seconds: float = config.REENTRY_SECONDS,
        reentry_distance: float = config.REENTRY_DISTANCE_FACES,
        reentry_size_ratio: float = config.REENTRY_SIZE_RATIO,
    ):
        self.max_missing_seconds = max_missing_seconds
        self.max_distance = max_distance
        self.min_seconds_to_count = min_seconds_to_count
        self.min_frames_to_count = min_frames_to_count
        self.reentry_seconds = reentry_seconds
        self.reentry_distance = reentry_distance
        self.reentry_size_ratio = reentry_size_ratio
        self.tracks = {}
        self.lost = []  # recently dropped counted tracks: list of (Track, lost_at)
        self.last_update = None
        self.next_id = 1
        self.reentries = 0  # how many re-counts were prevented (for monitoring)

    def update(self, boxes, now=None):
        """Match new boxes to existing tracks.

        boxes: list of (x, y, w, h, ...) from the detector.
        now: timestamp in seconds (video time for files, wall clock for cameras).
        Returns the list of tracks that became a new visit in this frame.
        """
        now = time.time() if now is None else now
        centroids = [(x + w / 2, y + h / 2) for x, y, w, h, *_ in boxes]
        unmatched = set(range(len(boxes)))

        track_ids = list(self.tracks)
        if track_ids and centroids:
            # distance matrix: rows = existing tracks, cols = new detections
            dist = np.array(
                [
                    [
                        self._distance(self.tracks[t], centroid, face_size(box))
                        for centroid, box in zip(centroids, boxes, strict=True)
                    ]
                    for t in track_ids
                ]
            )
            # a face lost since an earlier frame may come back further away
            limits = [
                self.max_distance
                if self.tracks[t].last_seen == self.last_update
                else self.reentry_distance
                for t in track_ids
            ]

            used_rows = set()
            # greedy matching: closest pairs first
            for row, col in sorted(np.ndindex(dist.shape), key=lambda rc: dist[rc]):
                if dist[row, col] > limits[row]:
                    continue
                if row in used_rows or col not in unmatched:
                    continue
                self._observe(self.tracks[track_ids[row]], centroids[col], boxes[col], now)
                used_rows.add(row)
                unmatched.discard(col)

        for col in sorted(unmatched):
            self._register(centroids[col], boxes[col], now)

        self._drop_stale(now)
        self.last_update = now
        return self._new_visits()

    def _distance(self, track, centroid, size):
        """Distance in face sizes; infinite when the sizes are too different."""
        smaller, larger = sorted((max(track.size, 1), max(size, 1)))
        if larger / smaller > self.reentry_size_ratio:
            return np.inf
        return np.hypot(track.centroid[0] - centroid[0], track.centroid[1] - centroid[1]) / smaller

    def _observe(self, track, centroid, box, now):
        track.centroid = centroid
        track.box = box
        track.last_seen = now
        track.seen_frames += 1

    def _register(self, centroid, box, now):
        track = Track(self.next_id, centroid, box, first_seen=now, last_seen=now)
        self.next_id += 1
        previous = self._match_lost(track, now)
        if previous is not None:
            # same person coming back: keep the old ID and do not count again
            track.track_id = previous.track_id
            track.first_seen = previous.first_seen
            track.seen_frames += previous.seen_frames
            track.counted = True
            self.reentries += 1
        self.tracks[track.track_id] = track

    def _match_lost(self, track, now):
        self.lost = [(t, at) for t, at in self.lost if now - at <= self.reentry_seconds]
        best, best_dist = None, self.reentry_distance
        for lost_track, _ in self.lost:
            dist = self._distance(lost_track, track.centroid, track.size)
            if dist <= best_dist:
                best, best_dist = lost_track, dist
        if best is not None:
            self.lost = [(t, at) for t, at in self.lost if t is not best]
        return best

    def _drop_stale(self, now):
        for track_id in list(self.tracks):
            track = self.tracks[track_id]
            if now - track.last_seen > self.max_missing_seconds:
                del self.tracks[track_id]
                if track.counted:
                    self.lost.append((track, track.last_seen))

    def _new_visits(self):
        visits = []
        for track in self.tracks.values():
            if (
                not track.counted
                and track.seen_frames >= self.min_frames_to_count
                and track.last_seen - track.first_seen >= self.min_seconds_to_count
            ):
                track.counted = True
                visits.append(track)
        return visits

    def visible_tracks(self, now):
        """Tracks detected in the frame at time `now` (for drawing)."""
        return [t for t in self.tracks.values() if t.last_seen == now]
