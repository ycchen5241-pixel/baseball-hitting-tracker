from dataclasses import dataclass, field

from detector.ball_tracker_cloud import CloudTrackResult
from detector.centroid import BallPosition
from detector.yolo_tracker import Detection
from physics.angle import calculate_launch_angle
from physics.contact import find_contact_frame
from physics.velocity import calculate_exit_velocity_side_view


@dataclass
class BallPhysicsResult:
    contact: int | None = None
    velocity_post: list = field(default_factory=list)
    launch_angle: float | None = None
    exit_velocity: float | None = None


def compute_ball_physics(
    ball_result: CloudTrackResult,
    bat_head_dets: dict[int, Detection],
    barrel_positions: list,
    hp_locked_bbox: tuple[float, float, float, float] | None,
    fps: float,
    frame_times: list[float] | None = None,
) -> BallPhysicsResult:
    contact = ball_result.contact_frame
    if contact is None:
        contact = find_contact_frame(
            ball_result.positions, bat_head_dets, {},
            barrel_positions=barrel_positions,
        )
    if contact is None:
        return BallPhysicsResult()

    velocity_post: list[BallPosition] = [
        p for p in ball_result.positions if p.frame_index >= contact
    ]

    launch_angle = None
    try:
        launch_angle = calculate_launch_angle(velocity_post, contact, fps)
    except ValueError:
        pass

    exit_velocity = None
    if hp_locked_bbox is not None:
        try:
            exit_velocity = calculate_exit_velocity_side_view(
                velocity_post, hp_locked_bbox, fps, frame_times,
            )
        except ValueError:
            pass

    return BallPhysicsResult(
        contact=contact,
        velocity_post=velocity_post,
        launch_angle=launch_angle,
        exit_velocity=exit_velocity,
    )
