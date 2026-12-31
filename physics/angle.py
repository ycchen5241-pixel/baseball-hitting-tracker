import math

import numpy as np

from detector.centroid import BallPosition
from config import constants


def _correct_for_camera_elevation(
    raw_angle_deg: float,
    elevation_deg: float,
) -> float:
    if abs(elevation_deg) < 5.0:
        return raw_angle_deg
    cos_elev = math.cos(math.radians(elevation_deg))
    if cos_elev < 0.1:
        return raw_angle_deg
    tan_corrected = math.tan(math.radians(raw_angle_deg)) / cos_elev
    return math.degrees(math.atan(tan_corrected))


# https://www.mlb.com/glossary/statcast/launch-angle
def calculate_launch_angle(
    positions: list[BallPosition],
    contact_frame_index: int,
    fps: float = constants.VIDEO_FPS,
    camera_elevation_deg: float = 0.0,
) -> float:
    post = [p for p in positions if p.frame_index >= contact_frame_index]
    n_frames = max(
        constants.ANGLE_SAMPLE_MIN_FRAMES,
        min(len(post), round(fps * constants.ANGLE_SAMPLE_WINDOW_MS / 1000.0)),
    )
    sample = post[:n_frames]

    if len(sample) < constants.ANGLE_SAMPLE_MIN_FRAMES:
        raise ValueError(
            f"Need at least {constants.ANGLE_SAMPLE_MIN_FRAMES} positions "
            f"for launch angle, got {len(sample)}"
        )

    deg = constants.ANGLE_REGRESSION_DEGREE
    frame_offsets = np.array(
        [p.frame_index - contact_frame_index for p in sample],
        dtype=np.float64,
    )
    x_coords_px = np.array([p.x for p in sample], dtype=np.float64)
    y_coords_px = np.array([p.y for p in sample], dtype=np.float64)

    vx_px_frame = np.polyfit(frame_offsets, x_coords_px, deg)[0]
    vy_img_px_frame = np.polyfit(frame_offsets, y_coords_px, deg)[0]

    raw_angle = math.degrees(math.atan2(-vy_img_px_frame, abs(vx_px_frame)))
    return _correct_for_camera_elevation(raw_angle, camera_elevation_deg)
