import cv2
import numpy as np
import pytest

from detector.ball_tracker_cloud import CloudTrackResult
from detector.centroid import BallPosition
from detector.frame_reader import read_frame_batches
from detector.frame_timing import (
    UnsupportedFrameRateError, probe_capture_fps, require_capture_fps,
)
from physics.pipeline import compute_ball_physics
from physics.velocity import calculate_exit_velocity_side_view

FPS = 240.0
HP_BBOX = (0.0, 0.0, 431.4, 100.0)
TRUE_KMH = 86.4
PX_PER_SECOND = 24000.0
STEPS = [1, 1, 1, 3, 1, 1, 3, 1, 1]


class _FakeCapture:
    def __init__(self, times):
        self._times = times
        self._next = 0

    def grab(self):
        if self._next >= len(self._times):
            return False
        self._next += 1
        return True

    def read(self):
        if not self.grab():
            return False, None
        return True, np.zeros((2, 2, 3), dtype=np.uint8)

    def get(self, prop):
        assert prop == cv2.CAP_PROP_POS_MSEC
        return self._times[self._next - 1] * 1000.0

    def set(self, prop, value):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self._next = int(value)


def _times(steps, fps=FPS):
    return [float(t) / fps for t in np.cumsum([0] + steps)]


def _positions(times):
    return [
        BallPosition(x=PX_PER_SECOND * t, y=50.0, frame_index=i, confidence=0.9)
        for i, t in enumerate(times)
    ]


def test_exit_velocity_uses_real_frame_times_across_dropped_frames():
    times = _times(STEPS)

    speed = calculate_exit_velocity_side_view(
        _positions(times), HP_BBOX, FPS, times,
    )

    assert speed == pytest.approx(TRUE_KMH)


def test_exit_velocity_without_frame_times_assumes_even_spacing():
    times = _times([1] * 9)

    speed = calculate_exit_velocity_side_view(_positions(times), HP_BBOX, FPS)

    assert speed == pytest.approx(TRUE_KMH)


def test_ball_physics_forwards_frame_times_to_exit_velocity():
    times = _times([3] * 6)
    ball_result = CloudTrackResult(
        positions=_positions(times),
        static_blacklist=[],
        tstand_cluster=None,
        contact_frame=0,
        scenario="tstand",
    )

    result = compute_ball_physics(
        ball_result, {}, [], HP_BBOX, fps=FPS, frame_times=times,
    )

    assert result.exit_velocity == pytest.approx(TRUE_KMH)


def test_probe_ignores_dropped_frames_and_rewinds():
    cap = _FakeCapture(_times(STEPS))

    assert probe_capture_fps(cap, 30) == pytest.approx(FPS)
    assert cap.grab()
    assert cap.get(cv2.CAP_PROP_POS_MSEC) == 0.0


def test_probe_reports_30fps_clip():
    cap = _FakeCapture(_times([1] * 9, fps=30.0))

    assert probe_capture_fps(cap, 30) == pytest.approx(30.0)


def test_probe_rejects_clip_too_short_to_measure():
    with pytest.raises(UnsupportedFrameRateError):
        probe_capture_fps(_FakeCapture([0.0]), 30)


@pytest.mark.parametrize("fps", [30.0, 59.9, 120.0])
def test_non_240fps_is_out_of_scope(fps):
    with pytest.raises(UnsupportedFrameRateError):
        require_capture_fps(fps)


def test_240fps_is_accepted():
    require_capture_fps(239.99)


def test_frame_reader_records_one_time_per_frame():
    times = _times(STEPS)
    recorded = []

    frames = [
        frame
        for batch in read_frame_batches(_FakeCapture(times), 4, recorded)
        for frame in batch
    ]

    assert len(frames) == len(times)
    assert recorded == pytest.approx(times)
