import math

import numpy as np

from detector.centroid import BallPosition, ball_position_from_bbox
from detector.yolo_tracker import Detection
from config import constants


def filter_dets_by_p25(
    dets: dict,
    ratio: float | None = None,
) -> dict:
    if not dets:
        return dets

    if ratio is None:
        ratio = constants.BAT_HEAD_BBOX_P25_RATIO

    sides = [
        max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1])
        for det in dets.values()
    ]
    sorted_sides = sorted(sides)
    p25_idx = max(0, int(len(sorted_sides) * 0.25) - 1)
    p25 = sorted_sides[p25_idx]
    threshold = p25 * ratio

    result = {
        fi: det for fi, det in dets.items()
        if max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]) <= threshold
    }
    rejected = len(dets) - len(result)
    if rejected:
        print(f"[bbox-p25] P25={p25:.0f}px  threshold={threshold:.0f}px  "
              f"rejected {rejected}/{len(dets)} oversized bbox(es)")
    return result


def fill_bat_top_gaps_with_body(
    bat_head_dets: dict,
    bat_body_dets: dict,
    max_gap_frames: int | None = None,
) -> dict:
    if max_gap_frames is None:
        max_gap_frames = constants.BAT_CLOUD_GAP_FILL_MAX_FRAMES

    sorted_frames = sorted(bat_head_dets.keys())
    filled = dict(bat_head_dets)
    n_filled = 0

    for f_before, f_after in zip(sorted_frames, sorted_frames[1:]):
        gap = f_after - f_before
        if gap <= 1 or gap > max_gap_frames:
            continue

        det_before = bat_head_dets[f_before]
        det_after = bat_head_dets[f_after]
        pos_before = ball_position_from_bbox(det_before.bbox, f_before, det_before.confidence)
        pos_after = ball_position_from_bbox(det_after.bbox, f_after, det_after.confidence)
        proxy_conf = (det_before.confidence + det_after.confidence) / 2.0 * 0.5

        for fi in range(f_before + 1, f_after):
            if fi not in bat_body_dets:
                continue
            t = (fi - f_before) / gap
            px = pos_before.x + (pos_after.x - pos_before.x) * t
            py = pos_before.y + (pos_after.y - pos_before.y) * t
            half = 2.0
            filled[fi] = Detection(
                class_name=constants.CLASS_BAT_HEAD,
                bbox=(px - half, py - half, px + half, py + half),
                confidence=proxy_conf,
                frame_index=fi,
            )
            n_filled += 1

    if n_filled:
        print(f"[bat-gap-fill] filled {n_filled} Bat-top gap(s) using Bat bbox")
    return filled


def extract_bat_swing_trajectory(
    bat_head_dets: dict,
) -> list[BallPosition]:
    return sorted(
        [
            ball_position_from_bbox(det.bbox, fi, det.confidence)
            for fi, det in bat_head_dets.items()
        ],
        key=lambda p: p.frame_index,
    )


# https://en.wikipedia.org/wiki/Circumcircle
def _fit_circle_3pts(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
) -> tuple[float, float, float] | None:
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-10:
        return None
    sq_a = ax ** 2 + ay ** 2
    sq_b = bx ** 2 + by ** 2
    sq_c = cx ** 2 + cy ** 2
    ux = (sq_a * (by - cy) + sq_b * (cy - ay) + sq_c * (ay - by)) / d
    uy = (sq_a * (cx - bx) + sq_b * (ax - cx) + sq_c * (bx - ax)) / d
    r = math.sqrt((ax - ux) ** 2 + (ay - uy) ** 2)
    return ux, uy, r


# https://doi.org/10.1145/358669.358692
def _ransac_circle_fit(
    positions: list[BallPosition],
    frame_width: int,
    n_iter: int | None = None,
) -> tuple[float, float, float, float]:
    if n_iter is None:
        n_iter = constants.BAT_ARC_RANSAC_ITERATIONS
    pts = np.array([[p.x, p.y] for p in positions], dtype=np.float64)
    n = len(pts)
    if n < 3:
        return 0.0, 0.0, 1.0, 0.0
    tol = frame_width * constants.BAT_ARC_TOL_FRAME_WIDTH_RATIO
    best_inliers = 0
    best_cx, best_cy, best_r = 0.0, 0.0, 1.0
    rng = np.random.default_rng(42)
    for _ in range(n_iter):
        idx = rng.choice(n, 3, replace=False)
        res = _fit_circle_3pts(
            (pts[idx[0], 0], pts[idx[0], 1]),
            (pts[idx[1], 0], pts[idx[1], 1]),
            (pts[idx[2], 0], pts[idx[2], 1]),
        )
        if res is None:
            continue
        cx, cy, r = res
        if r < 1.0:
            continue
        dists = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        n_in = int(np.sum(np.abs(dists - r) <= tol))
        if n_in > best_inliers:
            best_inliers = n_in
            best_cx, best_cy, best_r = cx, cy, r
    return best_cx, best_cy, best_r, best_inliers / n
