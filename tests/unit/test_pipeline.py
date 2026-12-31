import pytest

from detector.ball_tracker_cloud import CloudTrackResult
from detector.centroid import BallPosition
from physics.pipeline import BallPhysicsResult, compute_ball_physics


def _pos(frame_index: int, x: float, y: float, confidence: float = 0.9) -> BallPosition:
    return BallPosition(x=x, y=y, frame_index=frame_index, confidence=confidence)


def _cloud_result(positions, contact_frame) -> CloudTrackResult:
    return CloudTrackResult(
        positions=positions,
        static_blacklist=[],
        tstand_cluster=None,
        contact_frame=contact_frame,
        scenario="tstand",
    )


def test_uses_cloud_contact_frame_when_available():
    positions = [_pos(10, 100.0, 50.0), _pos(11, 110.0, 50.5), _pos(12, 120.0, 51.0)]
    ball_result = _cloud_result(positions, contact_frame=10)

    result = compute_ball_physics(ball_result, {}, [], None, fps=240.0)

    assert result.contact == 10
    assert [p.frame_index for p in result.velocity_post] == [10, 11, 12]


def test_falls_back_to_find_contact_frame_when_cloud_contact_missing(monkeypatch):
    positions = [_pos(5, 0.0, 0.0), _pos(6, 10.0, 0.0)]
    ball_result = _cloud_result(positions, contact_frame=None)

    monkeypatch.setattr(
        "physics.pipeline.find_contact_frame", lambda *a, **kw: 6,
    )

    result = compute_ball_physics(ball_result, {}, [], None, fps=240.0)

    assert result.contact == 6
    assert [p.frame_index for p in result.velocity_post] == [6]


def test_forwards_barrel_positions_to_find_contact_frame(monkeypatch):
    positions = [_pos(1, 0.0, 0.0)]
    ball_result = _cloud_result(positions, contact_frame=None)
    sentinel_barrel_positions = ["sentinel"]

    captured = {}

    def fake_find_contact_frame(ball_positions, bat_head_dets, ball_dets, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(
        "physics.pipeline.find_contact_frame", fake_find_contact_frame,
    )

    compute_ball_physics(
        ball_result, {}, sentinel_barrel_positions, None, fps=240.0,
    )

    assert captured.get("barrel_positions") is sentinel_barrel_positions


def test_returns_empty_result_when_no_contact_found(monkeypatch):
    ball_result = _cloud_result([_pos(1, 0.0, 0.0)], contact_frame=None)
    monkeypatch.setattr(
        "physics.pipeline.find_contact_frame", lambda *a, **kw: None,
    )

    result = compute_ball_physics(ball_result, {}, [], None, fps=240.0)

    assert result == BallPhysicsResult()


def test_computes_launch_angle_and_exit_velocity_for_valid_window():
    positions = [
        _pos(100, 1000.0, 500.0),
        _pos(101, 970.0, 500.5),
        _pos(102, 940.0, 501.0),
        _pos(103, 910.0, 501.2),
        _pos(104, 880.0, 501.5),
    ]
    ball_result = _cloud_result(positions, contact_frame=100)
    hp_bbox = (100.0, 0.0, 300.0, 50.0)

    result = compute_ball_physics(ball_result, {}, [], hp_bbox, fps=240.0)

    assert result.contact == 100
    assert result.launch_angle is not None
    assert abs(result.launch_angle) < 5.0
    assert result.exit_velocity is not None
    assert result.exit_velocity > 0


def test_exit_velocity_none_without_hp_bbox():
    positions = [
        _pos(100, 1000.0, 500.0), _pos(101, 970.0, 500.0),
        _pos(102, 940.0, 500.0), _pos(103, 910.0, 500.0),
    ]
    ball_result = _cloud_result(positions, contact_frame=100)

    result = compute_ball_physics(ball_result, {}, [], None, fps=240.0)

    assert result.exit_velocity is None
    assert result.launch_angle is not None
