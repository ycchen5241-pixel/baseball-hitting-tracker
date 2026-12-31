import math
import statistics
from dataclasses import dataclass, field

import numpy as np

from config import constants
from detector.centroid import BallPosition

# https://en.wikipedia.org/wiki/Median_absolute_deviation
_MAD_TO_SIGMA = 1.4826


@dataclass
class FittedSegment:
    points: list
    order: int
    coeffs_x: tuple
    coeffs_y: tuple
    role: str = "unclassified"

    @property
    def start_frame(self) -> int:
        return self.points[0].frame_index

    @property
    def end_frame(self) -> int:
        return self.points[-1].frame_index


@dataclass
class TrajectoryFitResult:
    segments: list = field(default_factory=list)
    discarded: list = field(default_factory=list)

    @property
    def flight_positions(self) -> list:
        for seg in self.segments:
            if seg.role == "flight":
                return seg.points
        return []

    @property
    def boundary_frames(self) -> dict:
        result: dict = {"contact": None, "impact": None}
        by_role = {seg.role: seg for seg in self.segments}
        if "incoming" in by_role and "flight" in by_role:
            incoming, flight = by_role["incoming"], by_role["flight"]
            t = solve_segment_intersection(incoming, flight)
            result["contact"] = t if t is not None else flight.start_frame
        if "flight" in by_role and "bounce" in by_role:
            result["impact"] = by_role["bounce"].start_frame
        return result


def _fit_exact(pts: list, order: int) -> tuple:
    t = np.array([p.frame_index for p in pts], dtype=np.float64)
    x = np.array([p.x for p in pts], dtype=np.float64)
    y = np.array([p.y for p in pts], dtype=np.float64)
    coeffs_x = np.polyfit(t, x, order)
    coeffs_y = np.polyfit(t, y, order)
    return coeffs_x, coeffs_y


def _horner(coeffs: list, t: float) -> float:
    value = 0.0
    for coeff in coeffs:
        value = value * t + coeff
    return value


def _residual_2d(p, coeffs_x: list, coeffs_y: list) -> float:
    pred_x = _horner(coeffs_x, p.frame_index)
    pred_y = _horner(coeffs_y, p.frame_index)
    return math.hypot(p.x - pred_x, p.y - pred_y)


# https://doi.org/10.1145/358669.358692
def _ransac_fit(candidates: list, order: int, rng: np.random.Generator):
    n = len(candidates)
    k = order + 1
    if n < max(k, constants.TRAJFIT_MIN_CONSENSUS_POINTS):
        return None

    tol = constants.TRAJFIT_RANSAC_TOL_PX
    best_idx: list = []
    for _ in range(constants.TRAJFIT_RANSAC_ITERATIONS):
        idx = rng.choice(n, k, replace=False)
        subset = [candidates[i] for i in idx]
        if len({p.frame_index for p in subset}) < k:
            continue
        coeffs_x, coeffs_y = (c.tolist() for c in _fit_exact(subset, order))
        inlier_idx = [
            i for i, p in enumerate(candidates)
            if _residual_2d(p, coeffs_x, coeffs_y) <= tol
        ]
        if len(inlier_idx) > len(best_idx):
            best_idx = inlier_idx

    if len(best_idx) < constants.TRAJFIT_MIN_CONSENSUS_POINTS:
        return None

    inlier_pts = [candidates[i] for i in best_idx]
    coeffs_x, coeffs_y = _fit_exact(inlier_pts, order)
    return inlier_pts, coeffs_x, coeffs_y


def _refine_by_mad(pts: list, order: int) -> list:
    fit_order = min(order, len(pts) - 1)
    coeffs_x, coeffs_y = (c.tolist() for c in _fit_exact(pts, fit_order))
    residuals = [_residual_2d(p, coeffs_x, coeffs_y) for p in pts]

    med = statistics.median(residuals)
    mad = statistics.median([abs(r - med) for r in residuals])
    thr = max(
        med + constants.TRAJFIT_RESIDUAL_MAD_K * _MAD_TO_SIGMA * mad,
        constants.TRAJFIT_RESIDUAL_MIN_THRESHOLD_PX,
    )

    refined = [p for p, r in zip(pts, residuals) if r <= thr]
    if len(refined) <= fit_order:
        return pts
    return refined


def solve_poly_roots_near(coeffs, lo: int, hi: int) -> int | None:
    if np.allclose(coeffs, 0):
        return None
    roots = np.roots(coeffs)
    real_roots = [r.real for r in roots if abs(r.imag) < 1e-6]
    if not real_roots:
        return None

    range_lo, range_hi = min(lo, hi), max(lo, hi)

    def _dist_to_range(t: float) -> float:
        if range_lo <= t <= range_hi:
            return 0.0
        return min(abs(t - range_lo), abs(t - range_hi))

    best = min(real_roots, key=_dist_to_range)
    return round(best)


def solve_segment_intersection(seg_a: FittedSegment, seg_b: FittedSegment) -> int | None:
    diff = np.polysub(seg_a.coeffs_x, seg_b.coeffs_x)
    t = solve_poly_roots_near(diff, seg_a.end_frame, seg_b.start_frame)
    if t is None:
        return None
    y_a = np.polyval(seg_a.coeffs_y, t)
    y_b = np.polyval(seg_b.coeffs_y, t)
    if abs(y_a - y_b) > constants.TRAJFIT_RANSAC_TOL_PX:
        return None
    return t


def _passes_segment_checks(pts: list) -> bool:
    n = len(pts)
    if n < constants.TRAJFIT_MIN_CONSENSUS_POINTS:
        return False

    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    spread = max(max(xs) - min(xs), max(ys) - min(ys))
    if spread < constants.TRAJFIT_MIN_SPATIAL_SPREAD_PX:
        return False

    span = max(1, pts[-1].frame_index - pts[0].frame_index)
    if n / span < constants.TRAJFIT_MIN_DENSITY_RATE:
        return False

    max_gap = max(
        pts[i + 1].frame_index - pts[i].frame_index for i in range(n - 1)
    )
    if max_gap > constants.CLOUD_GAP_THRESHOLD_FRAMES:
        return False

    dx_signs = set()
    for i in range(n - 1):
        dx = pts[i + 1].x - pts[i].x
        if abs(dx) > constants.TRAJFIT_MONOTONIC_MIN_DX_PX:
            dx_signs.add(1 if dx > 0 else -1)
    if len(dx_signs) > 1:
        return False

    return True


def _find_next_segment(candidates: list, rng: np.random.Generator):
    for order in (1, 2):
        result = _ransac_fit(candidates, order, rng)
        if result is None:
            continue
        inlier_pts, _, _ = result
        refined_pts = _refine_by_mad(inlier_pts, order)
        refined_keys = {(p.frame_index, p.x, p.y) for p in refined_pts}
        remaining = [
            p for p in candidates
            if (p.frame_index, p.x, p.y) not in refined_keys
        ]
        if not _passes_segment_checks(refined_pts):
            return None, remaining
        fit_order = min(order, len(refined_pts) - 1)
        coeffs_x, coeffs_y = _fit_exact(refined_pts, fit_order)
        seg = FittedSegment(
            points=sorted(refined_pts, key=lambda p: p.frame_index),
            order=order,
            coeffs_x=coeffs_x,
            coeffs_y=coeffs_y,
        )
        return seg, remaining
    return None, None


def _direction_sign(seg: FittedSegment) -> int:
    dx = seg.points[-1].x - seg.points[0].x
    return 1 if dx >= 0 else -1


def _assign_roles(segments: list, scenario: str) -> None:
    if not segments:
        return

    start_idx = 0
    if scenario == "pitch" and len(segments) >= 2:
        first, second = segments[0], segments[1]
        if first.order == 1 and _direction_sign(first) != _direction_sign(second):
            first.role = "incoming"
            start_idx = 1

    segments[start_idx].role = "flight"
    for seg in segments[start_idx + 1:]:
        seg.role = "bounce"


def fit_trajectory_segments(
    flight_pts: list, scenario: str,
) -> TrajectoryFitResult:
    candidates = sorted(flight_pts, key=lambda p: p.frame_index)
    rng = np.random.default_rng(constants.TRAJFIT_RANSAC_SEED)
    segments: list = []
    discarded: list = []

    while len(candidates) >= constants.TRAJFIT_MIN_CANDIDATES_FOR_FIT:
        seg, remaining = _find_next_segment(candidates, rng)
        if remaining is None:
            break
        removed_this_round = [
            p for p in candidates
            if p not in remaining
        ] if seg is None else []
        if seg is not None:
            segments.append(seg)
        else:
            discarded.extend(removed_this_round)
        candidates = remaining

    discarded.extend(candidates)

    segments.sort(key=lambda s: s.start_frame)
    _assign_roles(segments, scenario)
    return TrajectoryFitResult(segments=segments, discarded=discarded)
