import pytest

from counter.tracker import CentroidTracker

FPS = 30


def box(x, y, size=60):
    return (x, y, size, size, 0.9)


def make_tracker(**overrides):
    params = dict(
        max_missing_seconds=1.5,
        min_seconds_to_count=0.3,
        min_frames_to_count=3,
        reentry_seconds=8,
        reentry_distance=3,
        reentry_size_ratio=1.6,
    )
    params.update(overrides)
    return CentroidTracker(**params)


class Clock:
    """Feeds frames to the tracker at a fixed FPS and collects visits."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.t = 0.0
        self.visits = []

    def frames(self, seconds, boxes):
        for _ in range(int(seconds * FPS)):
            self.visits += self.tracker.update(boxes, self.t)
            self.t += 1 / FPS


def test_person_counted_once_while_in_view():
    clock = Clock(make_tracker())
    clock.frames(5, [box(100, 100)])
    assert len(clock.visits) == 1


def test_short_false_detection_not_counted():
    clock = Clock(make_tracker())
    clock.frames(0.1, [box(100, 100)])  # 3 frames, but only 0.1 s
    clock.frames(3, [])
    assert clock.visits == []


def test_two_people_get_two_ids():
    clock = Clock(make_tracker())
    clock.frames(1, [box(50, 50), box(400, 50)])
    assert len(clock.visits) == 2
    assert {t.track_id for t in clock.visits} == {1, 2}


def test_looking_away_briefly_is_not_a_new_visit():
    clock = Clock(make_tracker())
    clock.frames(2, [box(100, 100)])
    clock.frames(1, [])  # within max_missing_seconds
    clock.frames(2, [box(110, 100)])
    assert len(clock.visits) == 1


def test_reentry_after_track_dropped_is_not_counted_again():
    tracker = make_tracker()
    clock = Clock(tracker)
    clock.frames(2, [box(100, 100)])
    # track dropped, but kept in re-entry memory
    clock.frames(4, [])
    clock.frames(2, [box(150, 110)])  # comes back near the same place
    assert len(clock.visits) == 1
    assert tracker.reentries == 1


def test_new_person_after_reentry_window_is_counted():
    clock = Clock(make_tracker())
    clock.frames(2, [box(100, 100)])
    clock.frames(10, [])  # longer than reentry_seconds
    clock.frames(2, [box(100, 100)])
    assert len(clock.visits) == 2


def test_different_face_size_is_a_new_person():
    clock = Clock(make_tracker())
    clock.frames(2, [box(100, 100, size=60)])
    clock.frames(4, [])
    # much bigger face: someone else
    clock.frames(2, [box(100, 100, size=150)])
    assert len(clock.visits) == 2


def test_far_away_face_is_a_new_person():
    clock = Clock(make_tracker())
    clock.frames(2, [box(50, 100)])
    clock.frames(4, [])
    clock.frames(2, [box(500, 100)])
    assert len(clock.visits) == 2


def test_one_lost_track_absorbs_only_one_reentry():
    clock = Clock(make_tracker())
    clock.frames(2, [box(100, 100)])
    clock.frames(4, [])
    clock.frames(2, [box(100, 100), box(200, 100)])  # two faces come back
    assert len(clock.visits) == 2  # the second one is new


@pytest.mark.parametrize("scale", [1, 3], ids=["640px", "1920px"])
@pytest.mark.parametrize("gap", [0.5, 1, 3])
@pytest.mark.parametrize("shift", [0.4, 1, 2.5])
def test_turning_the_head_is_not_a_new_visit(scale, gap, shift):
    """The face is lost for a moment and found again a little to the side."""
    size = 110 * scale
    clock = Clock(CentroidTracker())
    clock.frames(2, [box(100 * scale, 100 * scale, size)])
    clock.frames(gap, [])
    clock.frames(2, [box(100 * scale + shift * size, 100 * scale, size)])
    assert len(clock.visits) == 1


@pytest.mark.parametrize("scale", [1, 3], ids=["640px", "1920px"])
@pytest.mark.parametrize("gap", [0.5, 3])
def test_face_far_to_the_side_is_a_new_person(scale, gap):
    size = 110 * scale
    clock = Clock(CentroidTracker())
    clock.frames(2, [box(50 * scale, 100 * scale, size)])
    clock.frames(gap, [])
    clock.frames(2, [box(50 * scale + 3.5 * size, 100 * scale, size)])
    assert len(clock.visits) == 2


def test_small_face_does_not_take_over_a_big_one():
    """Someone far away becomes visible when the person in front turns away."""
    clock = Clock(CentroidTracker())
    clock.frames(2, [box(500, 200, size=350)])
    clock.frames(2, [box(700, 250, size=80)])
    assert len(clock.visits) == 2


def test_two_people_side_by_side_keep_their_ids():
    clock = Clock(CentroidTracker())
    for step in range(60):  # both walk to the right, one face width apart
        clock.frames(1 / FPS, [box(100 + step * 5, 100, 100), box(250 + step * 5, 100, 100)])
    assert len(clock.visits) == 2
    assert clock.tracker.next_id == 3


@pytest.mark.parametrize("scale", [1, 3], ids=["640px", "1920px"])
def test_people_walking_in_one_after_another_are_all_counted(scale):
    """Each face grows as the person comes closer; the next one starts small again."""
    clock = Clock(CentroidTracker())
    for _ in range(5):
        for step in range(2 * FPS):
            seconds = step / FPS
            clock.frames(
                1 / FPS,
                [box((250 + 30 * seconds) * scale, 150 * scale, (60 + 50 * seconds) * scale)],
            )
        clock.frames(1, [])
    assert len(clock.visits) == 5
