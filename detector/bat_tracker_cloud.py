import math
from dataclasses import dataclass, field

from config import constants
from detector.ball_tracker_cloud import StaticCluster
from detector.centroid import BallPosition
from detector.clustering import dist, make_xy_clusters
from physics.trajectory import _ransac_circle_fit


@dataclass
class BatCloudTrackResult:
    positions: list        = field(default_factory=list)
    static_clusters: list  = field(default_factory=list)
    removed_static: list   = field(default_factory=list)
    removed_noise: list    = field(default_factory=list)
    removed_outlier: list  = field(default_factory=list)
    swing_windows: list    = field(default_factory=list)


def _build_static_clusters(candidates: list) -> list:
    radius = constants.BAT_CLOUD_STATIC_CLUSTER_RADIUS_PX
    raw = make_xy_clusters(candidates, radius)
    static: list[StaticCluster] = []

    for cluster in raw:
        n = len(cluster)
        if n < constants.BAT_CLOUD_STATIC_MIN_FRAMES:
            continue
        start = min(p.frame_index for p in cluster)
        end = max(p.frame_index for p in cluster)
        span = max(1, end - start)
        rate = n / span
        if rate < constants.BAT_CLOUD_STATIC_MIN_RATE:
            continue
        xs = [p.x for p in cluster]
        ys = [p.y for p in cluster]
        spread = max(max(xs) - min(xs), max(ys) - min(ys))
        if spread > constants.BAT_CLOUD_STATIC_MAX_SPREAD_PX:
            continue
        cx = sum(xs) / n
        cy = sum(ys) / n
        static.append(StaticCluster(
            cx=cx, cy=cy, start_frame=start, end_frame=end, n=n, spread=spread,
        ))
        print(f"[bat-cloud] static cluster ({cx:.0f},{cy:.0f}) "
              f"n={n} rate={rate:.2f} f{start}-f{end} spread={spread:.0f}px")

    return static


def _remove_static(candidates: list, static_clusters: list) -> tuple[list, list]:
    def _removal_r(sc: StaticCluster) -> float:
        return max(
            sc.spread / 2 * 1.2,
            constants.BAT_CLOUD_STATIC_CLUSTER_RADIUS_PX,
        )

    kept: list = []
    removed: list = []
    for p in candidates:
        hit = any(
            dist(p.x, p.y, sc.cx, sc.cy) <= _removal_r(sc)
            and sc.start_frame <= p.frame_index <= sc.end_frame
            for sc in static_clusters
        )
        (removed if hit else kept).append(p)
    return kept, removed


def _segment_by_gap(pts: list) -> list:
    if not pts:
        return []
    gap_thr = constants.BAT_CLOUD_GAP_THRESHOLD_FRAMES
    segments: list[list] = []
    current = [pts[0]]
    for i in range(1, len(pts)):
        if pts[i].frame_index - pts[i - 1].frame_index > gap_thr:
            segments.append(current)
            current = []
        current.append(pts[i])
    segments.append(current)
    return segments


def _filter_noise_segments(pts: list) -> tuple[list, list]:
    sorted_pts = sorted(pts, key=lambda p: p.frame_index)
    segments = _segment_by_gap(sorted_pts)
    min_pts = constants.BAT_CLOUD_MIN_SEGMENT_POINTS
    kept_segs = [seg for seg in segments if len(seg) >= min_pts]
    dropped_segs = [seg for seg in segments if len(seg) < min_pts]
    if dropped_segs:
        print(f"[bat-cloud] stage3: dropped {len(dropped_segs)} tiny segment(s)")
    kept = sorted((p for seg in kept_segs for p in seg), key=lambda p: p.frame_index)
    removed = [p for seg in dropped_segs for p in seg]
    return kept, removed


def _mad_thresholds(clean: list) -> tuple[float, float]:
    if len(clean) < 2:
        return (float('inf'), float('inf'))

    gap_thr = constants.BAT_CLOUD_GAP_THRESHOLD_FRAMES
    rx, ry = [], []
    for i in range(len(clean) - 1):
        df = max(1, clean[i + 1].frame_index - clean[i].frame_index)
        if df > gap_thr:
            continue
        rx.append(abs(clean[i + 1].x - clean[i].x) / df)
        ry.append(abs(clean[i + 1].y - clean[i].y) / df)

    if not rx or not ry:
        return (float('inf'), float('inf'))

    def _mad(rates: list) -> tuple[float, float]:
        s = sorted(rates)
        med = s[len(s) // 2]
        mad = sorted(abs(r - med) for r in rates)[len(rates) // 2]
        return med, mad

    k = constants.BAT_CLOUD_MAD_K
    med_x, mad_x = _mad(rx)
    med_y, mad_y = _mad(ry)
    thr_x = max(2.0, med_x + k * mad_x)
    thr_y = max(2.0, med_y + k * mad_y)
    return thr_x, thr_y


def _filter_speed_outliers(pts: list) -> tuple[list, list]:
    clean = list(pts)
    removed_all: list = []

    for iteration in range(10):
        if len(clean) < 3:
            break

        thr_x, thr_y = _mad_thresholds(clean)

        to_remove: set[int] = set()
        for i in range(1, len(clean) - 1):
            df_b = max(1, clean[i].frame_index - clean[i - 1].frame_index)
            df_a = max(1, clean[i + 1].frame_index - clean[i].frame_index)

            rx_b = abs(clean[i].x - clean[i - 1].x) / df_b
            rx_a = abs(clean[i + 1].x - clean[i].x) / df_a
            ry_b = abs(clean[i].y - clean[i - 1].y) / df_b
            ry_a = abs(clean[i + 1].y - clean[i].y) / df_a

            if (rx_b > thr_x and rx_a > thr_x) or (ry_b > thr_y and ry_a > thr_y):
                to_remove.add(i)

        if not to_remove:
            break
        removed_all.extend(clean[i] for i in to_remove)
        new_clean = [p for i, p in enumerate(clean) if i not in to_remove]
        print(f"[bat-cloud] stage5 iter{iteration+1}: "
              f"removed {len(to_remove)} outlier(s), {len(new_clean)} remain"
              f"  thr_x={thr_x:.1f} thr_y={thr_y:.1f}")
        clean = new_clean

    return clean, removed_all


def _smoothed_speeds(pts: list) -> list[tuple[int, float]]:
    gap_thr = constants.BAT_CLOUD_GAP_THRESHOLD_FRAMES
    raw: list = [None] * len(pts)
    for i in range(1, len(pts)):
        df = pts[i].frame_index - pts[i - 1].frame_index
        if df > gap_thr:
            continue
        d = dist(pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y)
        raw[i] = d / max(1, df)

    smoothed: list[tuple[int, float]] = []
    for i in range(len(pts)):
        window = [raw[j] for j in range(max(0, i - 1), min(len(pts), i + 2))
                  if raw[j] is not None]
        if window:
            smoothed.append((i, sorted(window)[len(window) // 2]))
    return smoothed


def _heading(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


def _signed_angle_diff(a: float, b: float) -> float:
    return (a - b + 180) % 360 - 180


def _turn_angles(pts: list) -> list[tuple[int, float]]:
    gap_thr = constants.BAT_CLOUD_GAP_THRESHOLD_FRAMES
    min_step = constants.BAT_CLOUD_TURN_MIN_STEP_PX
    stride = constants.BAT_CLOUD_TURN_STRIDE_FRAMES
    turns: list[tuple[int, float]] = []
    for i in range(stride, len(pts) - stride):
        p0, p1, p2 = pts[i - stride], pts[i], pts[i + stride]
        df1 = p1.frame_index - p0.frame_index
        df2 = p2.frame_index - p1.frame_index
        if df1 > gap_thr or df2 > gap_thr:
            continue
        d1 = dist(p0.x, p0.y, p1.x, p1.y)
        d2 = dist(p1.x, p1.y, p2.x, p2.y)
        if d1 < min_step * stride or d2 < min_step * stride:
            continue
        h1 = _heading(p0.x, p0.y, p1.x, p1.y)
        h2 = _heading(p1.x, p1.y, p2.x, p2.y)
        turns.append((i, _signed_angle_diff(h2, h1)))
    return turns


def _find_all_curve_runs(pts: list, min_turn_deg: float) -> list[tuple[int, int]]:
    turns = _turn_angles(pts)
    runs: list[tuple[int, int]] = []
    run: list[tuple[int, float]] = []

    def _flush() -> None:
        if len(run) >= 2:
            runs.append((run[0][0], run[-1][0]))

    for idx, turn in turns:
        if abs(turn) < min_turn_deg:
            _flush()
            run.clear()
            continue
        same_run = run and idx == run[-1][0] + 1 and (turn > 0) == (run[-1][1] > 0)
        if run and not same_run:
            _flush()
            run.clear()
        run.append((idx, turn))
    _flush()

    return runs


def _try_merge_fragments(
    seg: list, frag_a: tuple[int, int], frag_b: tuple[int, int], frame_width: int,
) -> tuple[int, int] | None:
    a_start, a_end = frag_a
    b_start, b_end = frag_b

    if seg[b_start].frame_index - seg[a_end].frame_index > constants.BAT_CLOUD_MERGE_MAX_GAP_FRAMES:
        return None
    if (a_end - a_start + 1) < constants.BAT_CLOUD_MERGE_MIN_FRAGMENT_POINTS:
        return None
    if (b_end - b_start + 1) < constants.BAT_CLOUD_MERGE_MIN_FRAGMENT_POINTS:
        return None

    combined = seg[a_start:b_end + 1]
    cx, cy, r, _ = _ransac_circle_fit(
        combined, frame_width, n_iter=constants.BAT_CLOUD_ARC_RANSAC_ITERATIONS,
    )
    tol = frame_width * constants.BAT_CLOUD_ARC_TOL_FRAME_WIDTH_RATIO

    def _inlier_ratio(lo: int, hi: int) -> float:
        pts = seg[lo:hi + 1]
        inliers = sum(1 for p in pts if abs(dist(p.x, p.y, cx, cy) - r) <= tol)
        return inliers / len(pts)

    min_inlier = constants.BAT_CLOUD_MERGE_MIN_INLIER_RATIO
    if _inlier_ratio(a_start, a_end) < min_inlier:
        return None
    if _inlier_ratio(b_start, b_end) < min_inlier:
        return None

    return a_start, b_end


def _cut_at_extremum(pts: list, start_i: int, end_i: int) -> int:
    start_pt = pts[start_i]
    best_i, best_dist = end_i, -1.0
    for i in range(start_i, end_i + 1):
        d = dist(start_pt.x, start_pt.y, pts[i].x, pts[i].y)
        if d > best_dist:
            best_dist, best_i = d, i
    return best_i


def _find_swing_in_segment(
    seg: list, min_turn_deg: float, min_total_deg: float,
    min_speed: float, span_min: float, frame_width: int,
) -> tuple[float, int, int] | None:
    runs = _find_all_curve_runs(seg, min_turn_deg)
    if not runs:
        return None

    merged: list[tuple[int, int]] = [runs[0]]
    for frag in runs[1:]:
        result = _try_merge_fragments(seg, merged[-1], frag, frame_width)
        if result is not None:
            merged[-1] = result
        else:
            merged.append(frag)

    best_result: tuple[float, int, int] | None = None
    for start_i, raw_end_i in merged:
        extremum_i = _cut_at_extremum(seg, start_i, raw_end_i)
        window_pts = seg[start_i:extremum_i + 1]
        if len(window_pts) < 3:
            continue

        total_turn = sum(abs(t) for _, t in _turn_angles(window_pts))
        if total_turn < min_total_deg:
            continue

        xs = [p.x for p in window_pts]
        ys = [p.y for p in window_pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if span < span_min:
            continue

        speeds_list = _smoothed_speeds(window_pts)
        if not speeds_list:
            continue
        peak_speed = max(s for _, s in speeds_list)
        if peak_speed < min_speed:
            continue

        if best_result is None or peak_speed > best_result[0]:
            best_result = (peak_speed, window_pts[0].frame_index, window_pts[-1].frame_index)

    return best_result


def _detect_swing_windows_shape(
    pts: list, fps: float, static_clusters: list | None = None,
    frame_width: int = 1920,
) -> list[tuple[int, int]]:
    _ = fps
    segments = _segment_by_gap(sorted(pts, key=lambda p: p.frame_index))

    if static_clusters:
        stance_end = max(sc.end_frame for sc in static_clusters)
        segments = [seg for seg in segments if seg[-1].frame_index >= stance_end]

    min_turn_deg = constants.BAT_CLOUD_TURN_MIN_ANGLE_DEG
    min_total_deg = constants.BAT_CLOUD_TURN_MIN_TOTAL_DEG
    min_speed = constants.BAT_CLOUD_TURN_MIN_SPEED_PX
    span_min = constants.BAT_CLOUD_SWING_MIN_SPAN_PX
    secondary_ratio = constants.BAT_CLOUD_SWING_SECONDARY_RATIO

    candidates: list[tuple[float, int, int]] = []
    for seg in segments:
        if len(seg) < 5:
            continue
        result = _find_swing_in_segment(
            seg, min_turn_deg, min_total_deg, min_speed, span_min, frame_width,
        )
        if result is not None:
            candidates.append(result)

    candidates.sort(key=lambda t: -t[0])

    windows: list[tuple[int, int]] = []
    primary_peak: float | None = None
    for peak_speed, lo, hi in candidates:
        if primary_peak is not None and peak_speed < primary_peak * secondary_ratio:
            break
        windows.append((lo, hi))
        if primary_peak is None:
            primary_peak = peak_speed

    windows.sort()
    return windows


class BatCloudTracker:
    def process(
        self, bat_top_positions: list, fps: float, frame_width: int,
    ) -> BatCloudTrackResult:
        candidates = sorted(bat_top_positions, key=lambda p: p.frame_index)

        static_clusters = _build_static_clusters(candidates)
        sparse, removed_static = _remove_static(candidates, static_clusters)

        flight_pts, removed_noise = _filter_noise_segments(sparse)

        swing_windows = _detect_swing_windows_shape(
            flight_pts, fps, static_clusters, frame_width,
        )

        clean_pts, removed_outlier = _filter_speed_outliers(flight_pts)

        return BatCloudTrackResult(
            positions=clean_pts,
            static_clusters=static_clusters,
            removed_static=removed_static,
            removed_noise=removed_noise,
            removed_outlier=removed_outlier,
            swing_windows=swing_windows,
        )
