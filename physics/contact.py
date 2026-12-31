import math

from detector.centroid import BallPosition
from detector.yolo_tracker import Detection
from config import constants


def _bbox_edge_distance(
    point: tuple[float, float],
    bbox: tuple[float, float, float, float],
) -> float:
    px, py = point
    x1, y1, x2, y2 = bbox
    nx = max(x1, min(px, x2))
    ny = max(y1, min(py, y2))
    return math.sqrt((px - nx) ** 2 + (py - ny) ** 2)


def _vector_angle_deg(
    v_before: tuple[float, float],
    v_after: tuple[float, float],
) -> float:
    dot = v_before[0] * v_after[0] + v_before[1] * v_after[1]
    mag_before = math.sqrt(v_before[0] ** 2 + v_before[1] ** 2)
    mag_after = math.sqrt(v_after[0] ** 2 + v_after[1] ** 2)
    if mag_before == 0 or mag_after == 0:
        return 0.0
    cos_theta = max(-1.0, min(1.0, dot / (mag_before * mag_after)))
    return math.degrees(math.acos(cos_theta))


def _direction_change_angle_at(
    ball_positions: list[BallPosition],
    i: int,
    offset: int,
) -> float:
    p_before = ball_positions[i - offset]
    p_center = ball_positions[i]
    p_after = ball_positions[i + offset]
    v_before = (p_center.x - p_before.x, p_center.y - p_before.y)
    v_after = (p_after.x - p_center.x, p_after.y - p_center.y)
    return _vector_angle_deg(v_before, v_after)


def _bat_spatially_nearby(
    ball_pos: BallPosition,
    bat_head_dets: dict[int, Detection],
) -> bool:
    radius = constants.CONTACT_BAT_PROXIMITY_FRAMES
    threshold = constants.CONTACT_PROXIMITY_THRESHOLD_PX
    frame_idx = ball_pos.frame_index
    for f in range(frame_idx - radius, frame_idx + radius + 1):
        det = bat_head_dets.get(f)
        if det is None:
            continue
        if _bbox_edge_distance((ball_pos.x, ball_pos.y), det.bbox) < threshold:
            return True
    return False


def _sustained_direction_change(
    ball_positions: list[BallPosition],
    contact_fi: int,
) -> bool:
    offset = constants.CONTACT_VECTOR_FRAME_OFFSET
    sustained = constants.CONTACT_DIRECTION_SUSTAINED_FRAMES
    threshold = constants.CONTACT_MIN_DIRECTION_CHANGE_DEG

    contact_idx = next(
        (i for i, p in enumerate(ball_positions)
         if p.frame_index == contact_fi),
        None,
    )
    if contact_idx is None or contact_idx < offset:
        return False

    count = 0
    end = min(len(ball_positions) - offset, contact_idx + sustained + offset)
    for i in range(max(offset, contact_idx), end):
        if _direction_change_angle_at(ball_positions, i, offset) >= threshold:
            count += 1

    return count >= sustained


def _find_by_distance_minimum(
    ball_positions: list[BallPosition],
    barrel_positions: list,
) -> int | None:
    barrel_by_frame = {bp.frame_index: bp for bp in barrel_positions}
    max_dist = constants.CONTACT_PROXIMITY_THRESHOLD_PX

    dist_frames = []
    for bp in ball_positions:
        barrel = barrel_by_frame.get(bp.frame_index)
        if barrel is None:
            continue
        dist = math.sqrt((bp.x - barrel.x) ** 2 + (bp.y - barrel.y) ** 2)
        if dist <= max_dist:
            dist_frames.append((bp.frame_index, dist))

    if len(dist_frames) < 3:
        return None

    for i in range(1, len(dist_frames) - 1):
        _, d_prev = dist_frames[i - 1]
        fi, d_curr = dist_frames[i]
        _, d_next = dist_frames[i + 1]

        if d_curr <= d_prev and d_curr <= d_next:
            if _sustained_direction_change(ball_positions, fi):
                return fi

    return None


def _find_tstand_in_swing(
    tstand_candidates: list[int],
    swing_windows: list[tuple[int, int]],
) -> int | None:
    margin = constants.CONTACT_WINDOW_MARGIN
    for candidate in sorted(tstand_candidates):
        for start, end in swing_windows:
            if (start - margin) <= candidate <= (end + margin):
                return candidate
    return None


def _find_contact_direction_fallback(
    ball_positions: list[BallPosition],
    bat_head_dets: dict[int, Detection],
) -> int | None:
    offset = constants.CONTACT_VECTOR_FRAME_OFFSET
    best_frame = None
    best_angle = constants.CONTACT_MIN_DIRECTION_CHANGE_DEG

    for i in range(offset, len(ball_positions) - offset):
        angle = _direction_change_angle_at(ball_positions, i, offset)
        p_center = ball_positions[i]
        nearby = _bat_spatially_nearby(p_center, bat_head_dets)
        if angle > best_angle and nearby:
            best_angle = angle
            best_frame = p_center.frame_index

    return best_frame


def find_contact_frame(
    ball_positions: list[BallPosition],
    bat_head_detections_by_frame: dict[int, Detection],
    ball_detections_by_frame: dict[int, Detection],
    barrel_positions: list | None = None,
    swing_windows: list | None = None,
    tstand_candidates: list | None = None,
) -> int | None:
    _ = ball_detections_by_frame

    if barrel_positions:
        result = _find_by_distance_minimum(ball_positions, barrel_positions)
        if result is not None:
            print(f"[contact] Path A (distance minimum): frame {result}")
            return result

    if tstand_candidates and swing_windows:
        result = _find_tstand_in_swing(tstand_candidates, swing_windows)
        if result is not None:
            print(f"[contact] Path B (T-stand): frame {result}")
            return result

    result = _find_contact_direction_fallback(
        ball_positions, bat_head_detections_by_frame,
    )
    if result is not None:
        print(f"[contact] Path C (direction fallback): frame {result}")
    return result
