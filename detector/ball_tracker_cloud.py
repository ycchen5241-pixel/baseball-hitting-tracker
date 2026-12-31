import math
from dataclasses import dataclass, field

import numpy as np

from config import constants
from detector.centroid import BallPosition, BatPositionsInput
from detector.clustering import dist, make_xy_clusters
from detector.trajectory_fitter import fit_trajectory_segments, _fit_exact
from detector.yolo_tracker import Detection


@dataclass
class StaticCluster:
    cx: float
    cy: float
    start_frame: int
    end_frame: int
    n: int
    spread: float


@dataclass
class CloudTrackResult:
    positions: list
    static_blacklist: list
    tstand_cluster: object
    contact_frame: int | None
    scenario: str
    impact_frame: int | None = None
    flight_pts: list = field(default_factory=list)
    contact_bat_confidence: str = "unknown"


def _bbox_max_side(det: Detection) -> float:
    return max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1])


def _p25_filter(dets: list) -> list:
    if not dets:
        return dets
    sides = sorted(_bbox_max_side(d) for _, d in dets)
    p25_idx = max(0, int(len(sides) * 0.25) - 1)
    threshold = sides[p25_idx] * constants.BALL_BBOX_P25_RATIO
    filtered = [(fi, d) for fi, d in dets if _bbox_max_side(d) <= threshold]
    removed = len(dets) - len(filtered)
    if removed:
        print(f"[cloud] p25 filter: removed {removed} large-bbox detections "
              f"(threshold={threshold:.1f}px)")
    return filtered


def _split_by_relative_gap(cluster: list, ratio: float, min_gap_frames: float) -> list:
    sorted_pts = sorted(cluster, key=lambda p: p.frame_index)
    if len(sorted_pts) < 3:
        return [sorted_pts]

    gaps = [
        sorted_pts[i + 1].frame_index - sorted_pts[i].frame_index
        for i in range(len(sorted_pts) - 1)
    ]
    median_gap = sorted(gaps)[len(gaps) // 2]
    threshold = max(median_gap * ratio, min_gap_frames)

    segments: list[list] = []
    current = [sorted_pts[0]]
    for i in range(1, len(sorted_pts)):
        if gaps[i - 1] > threshold:
            segments.append(current)
            current = []
        current.append(sorted_pts[i])
    segments.append(current)
    return segments


def _build_static_clusters(
    candidates: list,
    max_spread: float = constants.CLOUD_STATIC_MAX_SPREAD_PX,
) -> list:
    radius = constants.CLOUD_STATIC_CLUSTER_RADIUS_PX
    raw = make_xy_clusters(candidates, radius)
    static: list[StaticCluster] = []

    for cluster in raw:
        segments = _split_by_relative_gap(
            cluster,
            constants.CLOUD_STATIC_SEGMENT_GAP_RATIO,
            constants.CLOUD_STATIC_SEGMENT_GAP_MIN_FRAMES,
        )
        for segment in segments:
            n = len(segment)
            if n < constants.BATCH_STATIC_MIN_FRAMES:
                continue
            start = min(p.frame_index for p in segment)
            end = max(p.frame_index for p in segment)
            span = max(1, end - start)
            rate = n / span
            if rate < constants.CLOUD_STATIC_MIN_RATE:
                continue
            xs = [p.x for p in segment]
            ys = [p.y for p in segment]
            spread = max(max(xs) - min(xs), max(ys) - min(ys))
            if spread > max_spread:
                continue
            cx = sum(xs) / n
            cy = sum(ys) / n
            static.append(StaticCluster(
                cx=cx, cy=cy, start_frame=start, end_frame=end, n=n, spread=spread,
            ))
            print(f"[cloud] static cluster ({cx:.0f},{cy:.0f}) "
                  f"n={n} rate={rate:.2f} f{start}-f{end} spread={spread:.0f}px")

    return static


def _remove_static(candidates: list, static_clusters: list) -> list:
    def _removal_r(sc: StaticCluster) -> float:
        return max(
            sc.spread / 2 * 1.2,
            constants.CLOUD_STATIC_CLUSTER_RADIUS_PX,
        )

    return [
        p for p in candidates
        if not any(
            dist(p.x, p.y, sc.cx, sc.cy) <= _removal_r(sc)
            and sc.start_frame <= p.frame_index <= sc.end_frame
            for sc in static_clusters
        )
    ]


def _segment_by_gap(pts: list) -> list:
    if not pts:
        return []
    gap_thr = constants.CLOUD_GAP_THRESHOLD_FRAMES
    segments: list[list] = []
    current = [pts[0]]
    for i in range(1, len(pts)):
        if pts[i].frame_index - pts[i - 1].frame_index > gap_thr:
            segments.append(current)
            current = []
        current.append(pts[i])
    segments.append(current)
    return segments


def _filter_noise_segments(pts: list) -> list:
    sorted_pts = sorted(pts, key=lambda p: p.frame_index)
    segments = _segment_by_gap(sorted_pts)
    min_pts = constants.CLOUD_MIN_SEGMENT_POINTS
    kept = [seg for seg in segments if len(seg) >= min_pts]
    removed_segs = len(segments) - len(kept)
    if removed_segs:
        print(f"[cloud] stage3: dropped {removed_segs} tiny segment(s)")
    result = []
    for seg in kept:
        result.extend(seg)
    return sorted(result, key=lambda p: p.frame_index)


def _detect_scenario(pts: list, static_clusters: list, total_frames: int) -> str:
    for sc in static_clusters:
        if total_frames * 0.1 < sc.end_frame < total_frames * 0.9:
            return 'tstand'

    if len(pts) < 4:
        return 'unknown'

    vx_signs = []
    for i in range(len(pts) - 1):
        dframe = max(1, pts[i + 1].frame_index - pts[i].frame_index)
        vx = (pts[i + 1].x - pts[i].x) / dframe
        if abs(vx) > 2.0:
            vx_signs.append(1 if vx > 0 else -1)

    if len(vx_signs) < 2:
        return 'unknown'

    sign_changes = sum(
        1 for i in range(len(vx_signs) - 1) if vx_signs[i] != vx_signs[i + 1]
    )
    return 'pitch' if sign_changes >= 1 else 'sidetoss'


def _mad_thresholds(clean: list) -> tuple[float, float]:
    if len(clean) < 2:
        return (float('inf'), float('inf'))

    gap_thr = constants.CLOUD_GAP_THRESHOLD_FRAMES
    rx, ry = [], []
    for i in range(len(clean) - 1):
        df = max(1, clean[i + 1].frame_index - clean[i].frame_index)
        if df > gap_thr:
            continue
        rx.append(abs(clean[i + 1].x - clean[i].x) / df)
        ry.append(abs(clean[i + 1].y - clean[i].y) / df)

    def _mad(rates: list) -> tuple[float, float]:
        s = sorted(rates)
        med = s[len(s) // 2]
        mad = sorted(abs(r - med) for r in rates)[len(rates) // 2]
        return med, mad

    k = constants.CLOUD_MAD_K
    med_x, mad_x = _mad(rx)
    med_y, mad_y = _mad(ry)
    thr_x = max(2.0, med_x + k * mad_x)
    thr_y = max(2.0, med_y + k * mad_y)
    return thr_x, thr_y


def _filter_axis_outliers(pts: list, scenario: str) -> list:
    dir_ratio = constants.CLOUD_DIR_REVERSAL_MIN_RATIO
    clean = list(pts)

    for iteration in range(10):
        if len(clean) < 3:
            break

        thr_x, thr_y = _mad_thresholds(clean)

        to_remove: set[int] = set()
        for i in range(1, len(clean) - 1):
            df_b = max(1, clean[i].frame_index - clean[i - 1].frame_index)
            df_a = max(1, clean[i + 1].frame_index - clean[i].frame_index)

            vx_b = (clean[i].x - clean[i - 1].x) / df_b
            vx_a = (clean[i + 1].x - clean[i].x) / df_a
            vy_b = (clean[i].y - clean[i - 1].y) / df_b
            vy_a = (clean[i + 1].y - clean[i].y) / df_a

            rx_b, rx_a = abs(vx_b), abs(vx_a)
            ry_b, ry_a = abs(vy_b), abs(vy_a)

            mag_outlier = (
                (rx_b > thr_x and rx_a > thr_x) or
                (ry_b > thr_y and ry_a > thr_y)
            )

            dir_outlier = (
                scenario in ('tstand', 'sidetoss')
                and vx_b * vx_a < 0
                and rx_b > thr_x * dir_ratio
                and rx_a > thr_x * dir_ratio
            )

            if mag_outlier or dir_outlier:
                to_remove.add(i)

        if not to_remove:
            break
        new_clean = [p for i, p in enumerate(clean) if i not in to_remove]
        print(f"[cloud] stage5 iter{iteration+1}: "
              f"removed {len(to_remove)} outlier(s), {len(new_clean)} remain"
              f"  thr_x={thr_x:.1f} thr_y={thr_y:.1f}")
        clean = new_clean

    return clean


def _identify_tstand(
    static_clusters: list,
    bat_positions: list,
    flight_seg,
    total_frames: int,
) -> StaticCluster | None:
    terminating = [
        sc for sc in static_clusters
        if total_frames * 0.1 < sc.end_frame < total_frames * 0.9
    ]
    if not terminating:
        return None

    if flight_seg is not None:
        geo_candidates = [
            sc for sc in terminating
            if _solve_tstand_contact(flight_seg, sc) is not None
        ]
        if len(geo_candidates) == 1:
            best = geo_candidates[0]
            print(f"[cloud] tstand (trajectory-consistent): "
                  f"({best.cx:.0f},{best.cy:.0f}) end=f{best.end_frame}")
            return best
        if geo_candidates:
            terminating = geo_candidates

    time_tol = constants.CLOUD_TSTAND_TIME_TOL
    bat_r = constants.CLOUD_TSTAND_SPACE_TOL_PX

    candidates = []
    for sc in terminating:
        best_bat_d = float('inf')
        for bp in bat_positions:
            if abs(bp.frame_index - sc.end_frame) > time_tol:
                continue
            d = dist(sc.cx, sc.cy, bp.x, bp.y)
            if d < best_bat_d:
                best_bat_d = d
        if best_bat_d <= bat_r:
            candidates.append((best_bat_d, sc))

    if not candidates:
        mid = total_frames / 2
        terminating.sort(key=lambda sc: abs(sc.end_frame - mid))
        best = terminating[0]
        print(f"[cloud] tstand (fallback, no bat confirm): "
              f"({best.cx:.0f},{best.cy:.0f}) end=f{best.end_frame}")
        return best

    candidates.sort(key=lambda x: x[0])
    best = candidates[0][1]
    print(f"[cloud] tstand (bat confirmed): ({best.cx:.0f},{best.cy:.0f}) "
          f"end=f{best.end_frame} bat_dist={candidates[0][0]:.0f}px")
    return best


def _validate_curve_extension(
    flight_seg,
    candidate_points: list[BallPosition],
    angle_tol_deg: float | None = None,
) -> bool:
    if angle_tol_deg is None:
        angle_tol_deg = constants.TRAJFIT_EXTENSION_ANGLE_TOL_DEG

    merged = sorted(flight_seg.points + candidate_points, key=lambda p: p.frame_index)
    new_coeffs_x, new_coeffs_y = _fit_exact(merged, flight_seg.order)

    cand_min = min(p.frame_index for p in candidate_points)
    cand_max = max(p.frame_index for p in candidate_points)
    at_frame = (
        flight_seg.start_frame if cand_max < flight_seg.start_frame
        else flight_seg.end_frame
    )

    deriv_x_old = np.polyder(np.array(flight_seg.coeffs_x, dtype=np.float64))
    deriv_y_old = np.polyder(np.array(flight_seg.coeffs_y, dtype=np.float64))
    deriv_x_new = np.polyder(np.array(new_coeffs_x, dtype=np.float64))
    deriv_y_new = np.polyder(np.array(new_coeffs_y, dtype=np.float64))

    v_old = np.array([np.polyval(deriv_x_old, at_frame), np.polyval(deriv_y_old, at_frame)])
    v_new = np.array([np.polyval(deriv_x_new, at_frame), np.polyval(deriv_y_new, at_frame)])

    speed_old = float(np.linalg.norm(v_old))
    speed_new = float(np.linalg.norm(v_new))
    if speed_old < 1e-6 or speed_new < 1e-6:
        return False

    cos_angle = float(np.dot(v_old, v_new) / (speed_old * speed_new))
    cos_angle = max(-1.0, min(1.0, cos_angle))
    angle_deg = math.degrees(math.acos(cos_angle))

    return angle_deg <= angle_tol_deg


def _merge_flight_extension_segment(fit_result, flight_seg) -> None:
    if flight_seg is None:
        return
    idx = fit_result.segments.index(flight_seg)
    if idx + 1 >= len(fit_result.segments):
        return
    next_seg = fit_result.segments[idx + 1]

    if not _validate_curve_extension(
        flight_seg, next_seg.points,
        angle_tol_deg=constants.TRAJFIT_SEGMENT_MERGE_ANGLE_TOL_DEG,
    ):
        return

    merged_points = sorted(flight_seg.points + next_seg.points, key=lambda p: p.frame_index)
    flight_seg.coeffs_x, flight_seg.coeffs_y = _fit_exact(merged_points, flight_seg.order)
    flight_seg.points = merged_points
    fit_result.segments.remove(next_seg)
    print(
        f"[cloud] flight extension: merged f{next_seg.start_frame}-f{next_seg.end_frame} "
        f"(was {next_seg.role}) back into flight — direction-consistent, "
        f"likely same trajectory split by a single-frame anomaly"
    )


def _solve_tstand_contact(flight_seg, tstand: StaticCluster) -> int | None:
    candidate = BallPosition(
        x=tstand.cx, y=tstand.cy, frame_index=tstand.end_frame, confidence=1.0,
    )
    if not _validate_curve_extension(flight_seg, [candidate]):
        return None
    return tstand.end_frame


def _bat_confidence_tag(
    contact_frame: int | None,
    contact_xy: tuple[float, float] | None,
    bat_positions: list,
) -> str:
    if contact_frame is None or contact_xy is None:
        return "unknown"
    time_tol = constants.CLOUD_TSTAND_TIME_TOL
    space_tol = constants.CLOUD_TSTAND_SPACE_TOL_PX
    cx, cy = contact_xy
    nearby = any(
        abs(bp.frame_index - contact_frame) <= time_tol
        and dist(bp.x, bp.y, cx, cy) <= space_tol
        for bp in bat_positions
    )
    return "confirmed" if nearby else "unconfirmed"


def _truncate_at_impact(pts: list) -> tuple[list, int | None]:
    n_confirm = constants.CLOUD_IMPACT_N_CONFIRM
    angle_thr = constants.CLOUD_IMPACT_ANGLE_COS_THRESHOLD

    if len(pts) < 3 + n_confirm:
        return pts, None

    for i in range(1, len(pts) - n_confirm):
        ax = pts[i].x - pts[i - 1].x
        ay = pts[i].y - pts[i - 1].y
        bx = pts[i + 1].x - pts[i].x
        by = pts[i + 1].y - pts[i].y
        len_a = math.hypot(ax, ay)
        len_b = math.hypot(bx, by)
        if len_a < 1e-6 or len_b < 1e-6:
            continue
        cos_theta = (ax * bx + ay * by) / (len_a * len_b)

        if cos_theta >= angle_thr:
            continue

        sustained = all(
            (pts[j + 1].x - pts[j].x) * bx + (pts[j + 1].y - pts[j].y) * by > 0
            for j in range(i + 1, i + n_confirm)
            if j + 1 < len(pts)
        )
        if sustained:
            impact_frame = pts[i].frame_index
            print(f"[cloud] impact at f{impact_frame} "
                  f"(cos={cos_theta:.2f}): "
                  f"truncating {len(pts) - i} post-impact pts")
            return pts[:i], impact_frame

    return pts, None


class CloudBallTracker:
    def process(
        self,
        all_dets: list,
        bat_positions: BatPositionsInput,
        total_frames: int,
        skip_truncation: bool = False,
    ) -> CloudTrackResult:
        print(
            f"[cloud] input: {len(all_dets)} raw ball detections"
            f"  (bat_positions: {bat_positions.source})"
        )
        bat_positions = bat_positions.positions

        filtered_dets = _p25_filter(all_dets)

        candidates: list[BallPosition] = sorted([
            BallPosition(
                x=(d.bbox[0] + d.bbox[2]) / 2,
                y=(d.bbox[1] + d.bbox[3]) / 2,
                frame_index=fi,
                confidence=d.confidence,
            )
            for fi, d in filtered_dets
        ], key=lambda p: p.frame_index)

        print(f"[cloud] after p25: {len(candidates)} detections")

        if not candidates:
            return CloudTrackResult([], [], None, None, 'unknown')

        static_clusters = _build_static_clusters(candidates)
        print(f"[cloud] stage1: {len(static_clusters)} static cluster(s)")

        sparse = _remove_static(candidates, static_clusters)
        print(f"[cloud] stage2: {len(sparse)} pts remain "
              f"(removed {len(candidates) - len(sparse)})")

        if not sparse:
            return CloudTrackResult([], static_clusters, None, None, 'unknown')

        flight_pts = _filter_noise_segments(sparse)
        print(f"[cloud] stage3: {len(flight_pts)} pts after segment filter")

        scenario = _detect_scenario(flight_pts, static_clusters, total_frames)
        print(f"[cloud] stage4: scenario = {scenario}")

        round2_static = _build_static_clusters(
            flight_pts, max_spread=constants.CLOUD_STATIC_ROUND2_MAX_SPREAD_PX,
        )
        flight_pts = _remove_static(flight_pts, round2_static)
        print(f"[cloud] stage4b: {len(round2_static)} round-2 static "
              f"cluster(s), {len(flight_pts)} pts remain")

        fit_result = fit_trajectory_segments(flight_pts, scenario)
        for seg in fit_result.segments:
            print(f"[cloud] trajfit: {seg.role:12s} order={seg.order} "
                  f"n={len(seg.points)} f{seg.start_frame}-f{seg.end_frame}")
        print(f"[cloud] trajfit: discarded={len(fit_result.discarded)}")

        flight_seg = next((s for s in fit_result.segments if s.role == "flight"), None)

        _merge_flight_extension_segment(fit_result, flight_seg)

        tstand = _identify_tstand(static_clusters, bat_positions, flight_seg, total_frames)

        contact_xy: tuple[float, float] | None = None
        tstand_contact_validated = False
        if scenario == "tstand" and tstand is not None and flight_seg is not None:
            contact = _solve_tstand_contact(flight_seg, tstand)
            tstand_contact_validated = contact is not None
            if contact is None:
                contact = tstand.end_frame
            contact_xy = (tstand.cx, tstand.cy)
            print(f"[cloud] tstand contact (refit consistency): {contact}")
        else:
            contact = fit_result.boundary_frames["contact"]
            if contact is not None and flight_seg is not None:
                contact_xy = (
                    float(np.polyval(flight_seg.coeffs_x, contact)),
                    float(np.polyval(flight_seg.coeffs_y, contact)),
                )
        impact_frame = fit_result.boundary_frames["impact"]
        if impact_frame is None and contact is not None:
            post_pts = [p for p in flight_pts if p.frame_index > contact]
            _, angle_impact_frame = _truncate_at_impact(post_pts)
            if angle_impact_frame is not None:
                impact_frame = angle_impact_frame

        impact_candidate: BallPosition | None = None
        if impact_frame is not None and flight_seg is not None:
            found = next(
                (p for p in flight_pts if p.frame_index == impact_frame), None,
            )
            if found is not None and _validate_curve_extension(flight_seg, [found]):
                impact_candidate = found
            else:
                impact_frame = None

        if flight_seg is not None:
            new_points = list(flight_seg.points)
            if contact_xy is not None:
                should_inject_contact = (
                    (scenario == "tstand" and tstand_contact_validated)
                    or (scenario != "tstand" and contact != flight_seg.start_frame)
                )
                if should_inject_contact:
                    new_points.append(BallPosition(
                        x=contact_xy[0], y=contact_xy[1],
                        frame_index=contact, confidence=1.0,
                    ))
            if impact_candidate is not None:
                new_points.append(impact_candidate)
            if len(new_points) != len(flight_seg.points):
                new_points.sort(key=lambda p: p.frame_index)
                flight_seg.coeffs_x, flight_seg.coeffs_y = _fit_exact(
                    new_points, flight_seg.order,
                )
                flight_seg.points = new_points
                print(f"[cloud] contact/impact point(s) merged, flight segment "
                      f"refit ({len(flight_seg.points)} pts)")

        bat_confidence = _bat_confidence_tag(contact, contact_xy, bat_positions)
        print(f"[cloud] bat confidence (diagnostic only): {bat_confidence}")

        if skip_truncation:
            clean_pts = sorted(
                (p for seg in fit_result.segments for p in seg.points),
                key=lambda p: p.frame_index,
            )
            impact_frame = None
            print(f"[cloud] truncation: skipped (skip_truncation=True)")
        else:
            clean_pts = fit_result.flight_positions
            if impact_frame is None:
                print(f"[cloud] truncation: no impact detected")

        print(f"[cloud] final: {len(clean_pts)} clean pts  "
              f"contact={contact}  impact={impact_frame}")

        return CloudTrackResult(
            positions=clean_pts,
            static_blacklist=static_clusters,
            tstand_cluster=tstand,
            contact_frame=contact,
            scenario=scenario,
            impact_frame=impact_frame,
            flight_pts=flight_pts,
            contact_bat_confidence=bat_confidence,
        )
