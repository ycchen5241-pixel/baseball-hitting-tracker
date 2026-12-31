import math
import statistics

import numpy as np

from detector.centroid import BallPosition
from config import constants


# https://en.wikipedia.org/wiki/Theil%E2%80%93Sen_estimator
def _theil_sen_slope(t_vals: np.ndarray, vals: np.ndarray) -> float:
    slopes = []
    n = len(t_vals)
    for i in range(n):
        for j in range(i + 1, n):
            dt = t_vals[j] - t_vals[i]
            if abs(dt) < 1e-9:
                continue
            slopes.append((vals[j] - vals[i]) / dt)
    return statistics.median(slopes) if slopes else 0.0


def _sample_positions_pixel(
    positions: list[BallPosition],
    fps: float,
    frame_times: list[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n_target = max(
        constants.VELOCITY_SAMPLE_MIN_FRAMES,
        round(fps * constants.VELOCITY_SAMPLE_WINDOW_MS / 1000.0),
    )
    sample = positions[:n_target]
    if frame_times is None:
        ticks = [p.frame_index for p in sample]
    else:
        ticks = [frame_times[p.frame_index] * fps for p in sample]
    t_vals = np.array(ticks, dtype=np.float64)
    x_px = np.array([p.x for p in sample], dtype=np.float64)
    y_px = np.array([p.y for p in sample], dtype=np.float64)
    return t_vals, x_px, y_px, n_target


# https://www.mlb.com/glossary/statcast/exit-velocity
def calculate_exit_velocity_side_view(
    positions: list[BallPosition],
    hp_bbox: tuple[float, float, float, float],
    fps: float,
    frame_times: list[float] | None = None,
) -> float | None:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if len(positions) < constants.VELOCITY_SAMPLE_MIN_FRAMES:
        raise ValueError(
            f"Need at least {constants.VELOCITY_SAMPLE_MIN_FRAMES} "
            f"positions, got {len(positions)}"
        )

    px_per_cm = (hp_bbox[2] - hp_bbox[0]) / constants.HOME_PLATE_SIDE_VIEW_FULL_LENGTH_CM
    if px_per_cm <= 0:
        print("[velocity_sv] no home plate detected (invalid bbox width)")
        return None

    t_vals, x_px, y_px, _ = _sample_positions_pixel(
        positions, fps, frame_times,
    )

    vx_px = _theil_sen_slope(t_vals, x_px)
    vy_px = _theil_sen_slope(t_vals, y_px)

    v_forward_cm_s = math.hypot(vx_px, vy_px) * fps / px_per_cm
    speed_km_h = v_forward_cm_s * 0.01 * constants.MS_TO_KMH

    return speed_km_h
