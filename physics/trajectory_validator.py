import math
from dataclasses import dataclass

import numpy as np

from config import constants
from detector.centroid import BallPosition


@dataclass
class PreContactMode:
    mode: str
    confidence: float
    reason: str


@dataclass
class TrajectoryValidation:  # pylint: disable=too-many-instance-attributes
    pre_mode: PreContactMode
    post_valid: bool
    post_reason: str
    bat_valid: bool | None
    bat_reason: str
    overall_valid: bool
    confidence: float
    spike_frames: list[int]
    detection_coverage: float
    suppress_trajectory: bool
    suppress_bat: bool

    def log(self) -> None:
        status = "VALID" if self.overall_valid else "INVALID"
        print(
            f"[validator] Trajectory: {status}"
            f"  confidence={self.confidence:.2f}"
            f"  coverage={self.detection_coverage:.0%}"
        )
        print(
            f"[validator]   pre-contact mode : {self.pre_mode.mode}"
            f"  ({self.pre_mode.reason})"
        )
        post_status = "OK" if self.post_valid else "FAIL"
        print(
            f"[validator]   post-contact     : {post_status}"
            f"  {self.post_reason}"
        )
        if self.spike_frames:
            print(
                f"[validator]   spike frames     :"
                f" {self.spike_frames} → will be removed"
            )
        if self.suppress_trajectory:
            print("[validator]   → trajectory suppressed (low coverage)")
        if self.suppress_bat:
            print("[validator]   → bat trajectory suppressed (arc invalid)")
        if self.bat_valid is not None:
            bat_status = "OK" if self.bat_valid else "FAIL"
            print(
                f"[validator]   bat swing        : {bat_status}"
                f"  {self.bat_reason}"
            )


def _per_frame_speeds(positions: list[BallPosition]) -> list[float]:
    speeds = []
    for i in range(1, len(positions)):
        dx = positions[i].x - positions[i - 1].x
        dy = positions[i].y - positions[i - 1].y
        dt = max(1, positions[i].frame_index - positions[i - 1].frame_index)
        speeds.append(math.sqrt(dx ** 2 + dy ** 2) / dt)
    return speeds


def _direction_circular_std(positions: list[BallPosition]) -> float | None:
    angles = []
    for i in range(1, len(positions)):
        dx = positions[i].x - positions[i - 1].x
        dy = positions[i].y - positions[i - 1].y
        dt = max(1, positions[i].frame_index - positions[i - 1].frame_index)
        speed = math.sqrt(dx ** 2 + dy ** 2) / dt
        if speed < 1e-3:
            continue
        angles.append(math.atan2(dy, dx))

    if len(angles) < 2:
        return None

    sin_m = float(np.mean(np.sin(angles)))
    cos_m = float(np.mean(np.cos(angles)))
    r_val = math.sqrt(sin_m ** 2 + cos_m ** 2)
    if r_val < 1e-9:
        return 180.0
    return math.degrees(math.sqrt(-2.0 * math.log(r_val)))


def _classify_pre_contact(positions: list[BallPosition]) -> PreContactMode:
    if len(positions) < 2:
        return PreContactMode("UNKNOWN", 0.0, "insufficient points")

    speeds = _per_frame_speeds(positions)
    median_s = float(np.median(speeds)) if speeds else 0.0

    if median_s < constants.VALIDATOR_TEE_MAX_SPEED_PX:
        return PreContactMode(
            "TEE", 0.9,
            f"median speed {median_s:.1f} px/f (near static)",
        )

    if median_s >= constants.VALIDATOR_PITCH_MIN_SPEED_PX:
        dir_std = _direction_circular_std(positions)
        max_std = constants.VALIDATOR_PITCH_DIRECTION_STD_MAX_DEG
        if dir_std is None or dir_std <= max_std:
            conf = min(1.0, median_s / 80.0)
            std_info = f"{dir_std:.1f}°" if dir_std is not None else "N/A"
            return PreContactMode(
                "PITCH", conf,
                f"speed {median_s:.1f} px/f, dir_std {std_info}",
            )
        return PreContactMode(
            "UNKNOWN", 0.1,
            f"speed ok but direction scattered"
            f" (std {dir_std:.1f}° > {max_std}°)",
        )

    return PreContactMode(
        "TOSS", 0.7,
        f"median speed {median_s:.1f} px/f (slow but moving)",
    )


def _check_speed_spike(
    positions: list[BallPosition],
    contact_fi: int | None = None,
) -> tuple[bool, str, list[int]]:
    if len(positions) < 3:
        return True, "skip (< 3 points)", []

    speeds = _per_frame_speeds(positions)
    if not speeds:
        return True, "skip (no speed data)", []

    exempt: set[int] = set()
    if contact_fi is not None:
        k = constants.VALIDATOR_CONTACT_EXEMPT_FRAMES
        exempt = {
            positions[i + 1].frame_index
            for i, _ in enumerate(speeds)
            if positions[i + 1].frame_index <= contact_fi + k
        }

    non_exempt_speeds = [
        s for i, s in enumerate(speeds)
        if positions[i + 1].frame_index not in exempt
    ]
    if not non_exempt_speeds:
        return True, "skip (all frames in exempt window)", []

    median_s = float(np.median(non_exempt_speeds))
    if median_s < 1e-3:
        return True, "skip (near-zero speed)", []

    ratio = constants.VALIDATOR_SPEED_SPIKE_RATIO
    spike_frames = [
        positions[i + 1].frame_index
        for i, s in enumerate(speeds)
        if s > median_s * ratio
        and positions[i + 1].frame_index not in exempt
    ]
    if spike_frames:
        first_idx = next(
            i for i, s in enumerate(speeds)
            if s > median_s * ratio
            and positions[i + 1].frame_index not in exempt
        )
        first_s = speeds[first_idx]
        return (
            False,
            f"speed spike at f{spike_frames[0]}: {first_s:.1f} px/f"
            f" > median {median_s:.1f} × {ratio}",
            spike_frames,
        )
    exempt_note = (
        f" (exempt: {len(exempt)} contact-adj frames)" if exempt else ""
    )
    return True, f"ok (median {median_s:.1f} px/f{exempt_note})", []


def _detection_coverage(positions: list[BallPosition]) -> float:
    if not positions:
        return 0.0
    real = sum(1 for p in positions if p.confidence > 0)
    return real / len(positions)


def _check_post_direction(
    positions: list[BallPosition],
) -> tuple[bool, str]:
    min_pts = constants.VALIDATOR_POST_MIN_POINTS
    if len(positions) < min_pts:
        return True, f"skip (only {len(positions)} pts, need {min_pts})"

    dir_std = _direction_circular_std(positions)
    if dir_std is None:
        return True, "skip (insufficient movement)"

    max_std = constants.VALIDATOR_POST_DIRECTION_STD_MAX_DEG
    if dir_std > max_std:
        return (
            False,
            f"direction scattered: std {dir_std:.1f}° > {max_std:.1f}°"
            " (ball flying in random directions)",
        )
    return True, f"direction std {dir_std:.1f}°"


def _validate_post_contact(
    positions: list[BallPosition],
    contact_fi: int | None = None,
) -> tuple[bool, str, list[int]]:
    spike_ok, spike_msg, spike_frames = _check_speed_spike(
        positions, contact_fi,
    )
    if not spike_ok:
        return False, spike_msg, spike_frames

    dir_ok, dir_msg = _check_post_direction(positions)
    if not dir_ok:
        return False, dir_msg, []

    return True, dir_msg, []


def _fit_circle_lsq(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float] | None:
    mat = np.column_stack([x, y, np.ones(len(x))])
    b_vec = x ** 2 + y ** 2
    coeffs, _, _, _ = np.linalg.lstsq(mat, b_vec, rcond=None)
    cx = coeffs[0] / 2.0
    cy = coeffs[1] / 2.0
    r_sq = coeffs[2] + cx ** 2 + cy ** 2
    if r_sq <= 0:
        return None
    return cx, cy, math.sqrt(r_sq)


def _validate_bat_arc(
    bat_positions: list[BallPosition],
) -> tuple[bool, str]:
    min_pts = constants.VALIDATOR_BAT_MIN_POINTS
    if len(bat_positions) < min_pts:
        return True, f"skip (only {len(bat_positions)} pts, need {min_pts})"

    head_pts = [p for p in bat_positions if p.confidence > 0]
    fit_pts = head_pts if len(head_pts) >= min_pts else bat_positions
    x_fit = np.array([p.x for p in fit_pts], dtype=np.float64)
    y_fit = np.array([p.y for p in fit_pts], dtype=np.float64)

    circle = _fit_circle_lsq(x_fit, y_fit)
    if circle is None:
        return False, "degenerate circle fit (r² ≤ 0)"
    cx, cy, r = circle

    radii = np.sqrt((x_fit - cx) ** 2 + (y_fit - cy) ** 2)
    rmse = float(np.sqrt(np.mean((radii - r) ** 2)))
    max_rmse = constants.VALIDATOR_BAT_ARC_RMSE_MAX_PX
    if rmse > max_rmse:
        return False, f"arc RMSE {rmse:.1f}px > {max_rmse:.1f}px"

    x_all = np.array([p.x for p in bat_positions], dtype=np.float64)
    y_all = np.array([p.y for p in bat_positions], dtype=np.float64)
    raw_angles = np.arctan2(y_all - cy, x_all - cx)
    unwrapped = np.unwrap(raw_angles)
    diffs = np.diff(unwrapped)

    dominant = 1 if np.sum(diffs > 0) >= np.sum(diffs < 0) else -1
    monotone_count = int(np.sum(diffs * dominant > 0))
    monotone_ratio = monotone_count / len(diffs)

    min_ratio = constants.VALIDATOR_BAT_MONOTONE_MIN_RATIO
    if monotone_ratio < min_ratio:
        n_body = len(bat_positions) - len(head_pts)
        return (
            False,
            f"arc traversal non-monotone: {monotone_ratio:.0%}"
            f" < {min_ratio:.0%}"
            f" (head={len(head_pts)}, body_supplement={n_body})",
        )

    direction = "CW" if dominant < 0 else "CCW"
    n_body = len(bat_positions) - len(head_pts)
    supplement_info = f" +{n_body}body" if n_body else ""
    return (
        True,
        f"arc RMSE {rmse:.1f}px, r={r:.0f}px,"
        f" monotone {monotone_ratio:.0%} ({direction})"
        f" [{len(head_pts)}head{supplement_info}]",
    )


def validate_trajectory(
    pre_positions: list[BallPosition],
    post_positions: list[BallPosition],
    bat_positions: list[BallPosition] | None = None,
    contact_fi: int | None = None,
) -> TrajectoryValidation:
    pre_mode = _classify_pre_contact(pre_positions)
    post_valid, post_reason, spike_frames = _validate_post_contact(
        post_positions, contact_fi,
    )
    coverage = _detection_coverage(post_positions)

    bat_valid: bool | None = None
    bat_reason = "no bat data"
    if bat_positions:
        bat_valid, bat_reason = _validate_bat_arc(bat_positions)

    overall_valid = post_valid and (bat_valid is None or bat_valid)

    conf = pre_mode.confidence
    if not post_valid:
        conf *= 0.2
    if bat_valid is False:
        conf *= 0.5

    suppress_traj = (
        not post_valid
        or coverage < constants.VALIDATOR_COVERAGE_MIN
    )
    suppress_bat = bat_valid is False

    return TrajectoryValidation(
        pre_mode=pre_mode,
        post_valid=post_valid,
        post_reason=post_reason,
        bat_valid=bat_valid,
        bat_reason=bat_reason,
        overall_valid=overall_valid,
        confidence=conf,
        spike_frames=spike_frames,
        detection_coverage=coverage,
        suppress_trajectory=suppress_traj,
        suppress_bat=suppress_bat,
    )
