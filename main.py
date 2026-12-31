import math
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import constants
from detector.barrel_tracker import BarrelTracker
from detector.bat_tracker_cloud import BatCloudTracker
from detector.ball_tracker_cloud import CloudBallTracker, CloudTrackResult
from detector.centroid import make_raw_positions, BatPositionsInput
from detector.frame_reader import read_frame_batches
from detector.frame_timing import (
    UnsupportedFrameRateError, probe_capture_fps, require_capture_fps,
)
from detector.yolo_tracker import (
    load_model, run_inference_batch, detect_content_roi,
)

from physics.pipeline import compute_ball_physics
from physics.trajectory import (
    extract_bat_swing_trajectory,
    fill_bat_top_gaps_with_body,
    filter_dets_by_p25,
)
from physics.trajectory_validator import (
    validate_trajectory, TrajectoryValidation,
)
from visualizer.overlay import (
    draw_trajectory, draw_bat_trajectory, draw_data_panel, smooth_trajectory,
)
from visualizer.video_writer import open_video_writer


MODEL_PATH = "Training/best_v7.pt"
OUTPUT_SUFFIX = "_tracked"
HP_LOCK_MIN_CONF = 0.5


@dataclass
class _PipelineData:  # pylint: disable=too-many-instance-attributes
    all_ball_dets: list
    ball_dets: dict
    bat_head_dets: dict
    bat_body_dets: dict
    hp_dets: dict
    hp_locked_bbox: tuple | None
    barrel_pos: list
    frames: list
    frame_times: list = field(default_factory=list)


@dataclass
class _PhysicsResult:
    contact: int | None
    exit_velocity: float | None
    launch_angle: float | None
    bat_trajectory: list
    velocity_post: list = field(default_factory=list)
    validation: TrajectoryValidation | None = None
    ball_result: CloudTrackResult | None = None


@dataclass
class _VideoCtx:
    fps: float
    width: int
    height: int
    output_path: str


def _collect_class_detections(
    data: _PipelineData,
    frame_detections,
    frame_index: int,
) -> None:
    thr = constants.YOLO_CONFIDENCE_THRESHOLD
    max_side = constants.BALL_MAX_BBOX_SIDE_PX
    for det in frame_detections.get_by_class(constants.CLASS_BALL):
        if det.confidence >= thr and (det.bbox[2] - det.bbox[0]) <= max_side:
            data.all_ball_dets.append((frame_index, det))

    ball = frame_detections.best_by_class(constants.CLASS_BALL)
    if (ball and ball.confidence > thr
            and (ball.bbox[2] - ball.bbox[0]) <= max_side
            and (ball.bbox[3] - ball.bbox[1]) <= max_side):
        data.ball_dets[frame_index] = ball

    bat_head = frame_detections.best_by_class(constants.CLASS_BAT_HEAD)
    if bat_head:
        data.bat_head_dets[frame_index] = bat_head

    bat_body = frame_detections.best_by_class(constants.CLASS_BAT)
    if bat_body:
        data.bat_body_dets[frame_index] = bat_body

    hp_det = frame_detections.best_by_class(constants.CLASS_HOME_PLATE)
    if hp_det:
        data.hp_dets[frame_index] = hp_det
        if data.hp_locked_bbox is None and hp_det.confidence >= HP_LOCK_MIN_CONF:
            data.hp_locked_bbox = hp_det.bbox
            print(f"[main] HP locked @ f{frame_index} conf={hp_det.confidence:.2f}")


def _collect_data(
    model,
    cap: cv2.VideoCapture,
    total_frames: int,
) -> _PipelineData:
    data = _PipelineData(
        all_ball_dets=[],
        ball_dets={},
        bat_head_dets={},
        bat_body_dets={},
        hp_dets={},
        hp_locked_bbox=None,
        barrel_pos=[],
        frames=[],
    )
    barrel = BarrelTracker()

    seed_frames = []
    for _ in range(min(10, total_frames)):
        ret, f = cap.read()
        if ret:
            seed_frames.append(f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    crop_roi = detect_content_roi(seed_frames) if seed_frames else None

    frame_index = 0
    for batch in read_frame_batches(
        cap, constants.INFERENCE_BATCH_SIZE, data.frame_times,
    ):
        detections = run_inference_batch(model, batch, frame_index, crop_roi)
        for frame, frame_detections in zip(batch, detections):
            _collect_class_detections(data, frame_detections, frame_index)

            bp = barrel.update(frame_detections, frame_index)
            if bp is not None:
                data.barrel_pos.append(bp)

            data.frames.append(frame)
            frame_index += 1
            if frame_index % 100 == 0:
                print(f"[main] {frame_index}/{total_frames} frames processed")

    return data


def _swing_window_points(result, swing_windows: list) -> list:
    if not swing_windows:
        return []
    flight_pts = sorted(
        result.positions + result.removed_outlier, key=lambda p: p.frame_index,
    )
    return [
        p for p in flight_pts
        if any(lo <= p.frame_index <= hi for lo, hi in swing_windows)
    ]


def _build_bat_trajectory(
    bat_head_dets: dict,
    bat_body_dets: dict,
    fps: float,
    bat_fps: float,
    frame_width: int,
) -> list:
    constants.apply_fps_scaling(bat_fps)
    try:
        bat_head_f = filter_dets_by_p25(bat_head_dets)
        bat_head_filled = fill_bat_top_gaps_with_body(bat_head_f, bat_body_dets)
        raw = extract_bat_swing_trajectory(bat_head_filled)
        if not raw:
            return []
        result = BatCloudTracker().process(raw, bat_fps, frame_width)
        return _swing_window_points(result, result.swing_windows)
    finally:
        constants.apply_fps_scaling(fps)


def _log_velocity_diagnostics(velocity_post: list, fps: float) -> None:
    n_target = max(
        constants.VELOCITY_SAMPLE_MIN_FRAMES,
        round(fps * constants.VELOCITY_SAMPLE_WINDOW_MS / 1000.0),
    )
    n_avail = len(velocity_post)
    print(
        f"[diag] velocity_positions after contact:"
        f" {n_avail} (need {n_target} for full window)"
    )
    for p in velocity_post[:min(n_target, n_avail)]:
        print(
            f"  f{p.frame_index:04d}"
            f" px=({p.x:.1f},{p.y:.1f})"
            f" conf={p.confidence:.2f}"
        )


def _run_physics(
    data: _PipelineData,
    fps: float,
    bat_fps: float,
    total_frames: int,
    frame_width: int,
) -> _PhysicsResult:
    bat_traj = _build_bat_trajectory(data.bat_head_dets, data.bat_body_dets, fps, bat_fps, frame_width)
    print(f"[main] Bat swing trajectory: {len(bat_traj)} frames")

    print("[main] CloudBallTracker: analyzing ball trajectory...")
    bat_positions = BatPositionsInput.raw(make_raw_positions(data.bat_head_dets))
    ball_result = CloudBallTracker().process(
        data.all_ball_dets, bat_positions, total_frames,
    )
    print(
        f"[main] Cloud scenario={ball_result.scenario}"
        f"  static={len(ball_result.static_blacklist)}"
        f"  clean={len(ball_result.positions)}"
    )

    phys = compute_ball_physics(
        ball_result, data.bat_head_dets, data.barrel_pos, data.hp_locked_bbox, fps,
        data.frame_times,
    )
    print(f"[main] Contact frame: {phys.contact}")
    if phys.contact is None:
        print("[main] No contact frame detected")
        return _PhysicsResult(None, None, None, bat_traj, [], None, ball_result)

    _log_velocity_diagnostics(phys.velocity_post, fps)
    if phys.launch_angle is not None:
        print(f"[main] Launch Angle: {phys.launch_angle:.2f} deg")
    else:
        print("[main] Launch Angle: 分析失敗（資料品質不足）")
    if phys.exit_velocity is not None:
        print(f"[main] Exit Velocity: {phys.exit_velocity:.1f} km/h")
    elif data.hp_locked_bbox is None:
        print("[main] Exit Velocity: N/A (home plate not locked)")
    else:
        print("[main] Exit Velocity: 分析失敗（資料品質不足）")

    pre_positions = [p for p in ball_result.flight_pts if p.frame_index < phys.contact]

    val = validate_trajectory(
        pre_positions, phys.velocity_post, bat_traj or None,
        contact_fi=phys.contact,
    )
    val.log()

    return _PhysicsResult(
        phys.contact, phys.exit_velocity, phys.launch_angle, bat_traj,
        phys.velocity_post, val, ball_result,
    )


class _DebugOverlay:
    def __init__(
        self,
        data: _PipelineData,
        result: _PhysicsResult,
        ball_pos_map: dict,
    ):
        self._data = data
        self._result = result
        self._ball_pos_map = ball_pos_map
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def render(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        out = frame
        self._draw_yolo_bbox(out, frame_idx)
        self._draw_tracked_ball(out, frame_idx)
        self._draw_contact_overlay(out, frame_idx)
        self._draw_hud(out, frame_idx)
        self._draw_validation_debug(out)
        return out

    def _draw_yolo_bbox(self, out: np.ndarray, frame_idx: int) -> None:
        if frame_idx not in self._data.ball_dets:
            return
        det = self._data.ball_dets[frame_idx]
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(
            out, f"YOLO {det.confidence:.2f}",
            (x1, y1 - 6), self._font, 0.5, (0, 220, 255), 1,
        )

    def _draw_tracked_ball(self, out: np.ndarray, frame_idx: int) -> None:
        if frame_idx not in self._ball_pos_map:
            return
        pos = self._ball_pos_map[frame_idx]
        center = (int(pos.x), int(pos.y))
        cv2.circle(out, center, 7, (255, 220, 0), -1)
        cv2.circle(out, center, 7, (255, 255, 255), 1)

    def _get_contact_ball_pos(
        self, frame_idx: int, w: int, h: int,
    ) -> tuple[float, float]:
        contact_pos = self._ball_pos_map.get(frame_idx)
        if contact_pos is not None:
            return contact_pos.x, contact_pos.y
        det = self._data.ball_dets.get(frame_idx)
        if det is not None:
            return (det.bbox[0] + det.bbox[2]) / 2, (det.bbox[1] + det.bbox[3]) / 2
        return w / 2, h / 2

    def _draw_contact_overlay(self, out: np.ndarray, frame_idx: int) -> None:
        result = self._result
        if result.contact is None or frame_idx != result.contact:
            return
        h, w = out.shape[:2]
        cv2.rectangle(out, (4, 4), (w - 4, h - 4), (0, 255, 80), 6)
        cv2.putText(out, "CONTACT", (20, 70), self._font, 2.0, (0, 255, 80), 3)
        if result.launch_angle is None or not result.velocity_post:
            return
        bx, by = self._get_contact_ball_pos(frame_idx, w, h)
        angle_rad = math.radians(result.launch_angle)
        arrow_len = constants.LAUNCH_ARROW_LEN_PX
        direction = (
            1 if result.velocity_post[-1].x >= result.velocity_post[0].x else -1
        )
        ex = int(bx + direction * arrow_len * math.cos(angle_rad))
        ey = int(by - arrow_len * math.sin(angle_rad))
        cv2.arrowedLine(
            out, (int(bx), int(by)), (ex, ey), (0, 255, 80), 3, tipLength=0.25,
        )
        cv2.putText(
            out, f"LA {result.launch_angle:.1f}deg",
            (ex + 8, ey), self._font, 0.7, (0, 255, 80), 2,
        )

    def _get_detection_source(
        self, frame_idx: int,
    ) -> tuple[str, tuple[int, int, int]]:
        if frame_idx in self._data.ball_dets:
            return "BALL", (0, 220, 255)
        return "----", (120, 120, 120)

    def _draw_hud(self, out: np.ndarray, frame_idx: int) -> None:
        src, src_color = self._get_detection_source(frame_idx)
        cloud_hit = "TRK" if frame_idx in self._ball_pos_map else "---"
        cv2.putText(
            out, f"F:{frame_idx:04d}  {src}  {cloud_hit}",
            (16, 36), self._font, 0.7, src_color, 1,
        )

    def _draw_validation_debug(self, out: np.ndarray) -> None:
        val = self._result.validation
        if val is None:
            return

        post_str = "OK" if val.post_valid else "FAIL"
        bat_str = (
            f"  bat={'OK' if val.bat_valid else 'FAIL'}"
            if val.bat_valid is not None else ""
        )
        lines: list[str] = [
            "-- DEV DEBUG --",
            "[僅供維護/除錯]",
            f"{'VALID' if val.overall_valid else 'INVALID'}"
            f"  conf={val.confidence:.2f}",
            f"cov={val.detection_coverage:.0%}  pre={val.pre_mode.mode}",
            f"post={post_str}{bat_str}",
        ]
        if val.spike_frames:
            lines.append(f"spikes:{val.spike_frames[:4]}")
        suppressed = (
            (["traj"] if val.suppress_trajectory else [])
            + (["bat"] if val.suppress_bat else [])
        )
        if suppressed:
            lines.append(f"suppressed:{','.join(suppressed)}")

        line_h = 16
        x = out.shape[1] - 200
        y_start = 30
        color_hdr = (200, 160, 100)
        color_txt = (150, 150, 150)

        for k, line in enumerate(lines):
            cv2.putText(
                out, line, (x, y_start + k * line_h),
                self._font, 0.4, color_hdr if k < 2 else color_txt, 1,
            )


def _write_output(
    data: _PipelineData,
    result: _PhysicsResult,
    ctx: _VideoCtx,
) -> None:
    writer = open_video_writer(
        ctx.output_path, round(ctx.fps), (ctx.width, ctx.height)
    )
    ball_positions = result.ball_result.positions if result.ball_result else []
    ball_pos_map = {p.frame_index: p for p in ball_positions}
    debug_overlay = _DebugOverlay(data, result, ball_pos_map)

    bat_traj_smoothed = smooth_trajectory(
        result.bat_trajectory, constants.BAT_TRAJECTORY_SMOOTH_WINDOW
    )
    bat_traj_map = {p.frame_index: p for p in bat_traj_smoothed}

    actual_flight = list(result.velocity_post)

    val = result.validation
    if val is not None and val.spike_frames:
        spike_set = set(val.spike_frames)
        actual_flight = [
            p for p in actual_flight if p.frame_index not in spike_set
        ]
    show_ball_traj = val is None or not val.suppress_trajectory
    show_bat_traj = val is None or not val.suppress_bat

    actual_traj_map = {p.frame_index: p for p in actual_flight}

    bat_drawn: list = []
    drawn: list = []

    for i, out in enumerate(data.frames):
        data.frames[i] = None
        if i in bat_traj_map:
            bat_drawn.append(bat_traj_map[i])
        if i in actual_traj_map:
            drawn.append(actual_traj_map[i])
        if show_bat_traj:
            draw_bat_trajectory(out, bat_drawn)
        if show_ball_traj:
            draw_trajectory(out, drawn)
        debug_overlay.render(out, i)
        if result.exit_velocity is not None or result.launch_angle is not None:
            ev = result.exit_velocity or 0.0
            la = result.launch_angle or 0.0
            draw_data_panel(out, ev, la)
        writer.write(out)

    writer.release()
    print(f"[main] Output saved: {ctx.output_path}")


def process_video(video_path: str) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    require_capture_fps(
        probe_capture_fps(cap, constants.CAPTURE_FPS_PROBE_FRAMES)
    )

    print(f"[main] Loading model: {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    fps = constants.VIDEO_FPS
    bat_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(
        f"[main] {width}x{height} @ {fps:.0f}fps (assumed, EV/LA)"
        f" / {bat_fps:.0f}fps (measured, bat trajectory)  {total} frames"
    )

    constants.apply_fps_scaling(fps)
    data = _collect_data(model, cap, total)
    cap.release()

    print(f"[main] Raw ball detections: {len(data.all_ball_dets)}")

    result = _run_physics(data, fps, bat_fps, total, width)

    out_path = video_path.rsplit(".", 1)[0] + OUTPUT_SUFFIX + ".mp4"
    ctx = _VideoCtx(
        fps=fps, width=width, height=height, output_path=out_path
    )
    _write_output(data, result, ctx)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: py -3.12 main.py <video_path>")
        print("Example: py -3.12 main.py Test_vod/videoplayback.mp4")
        sys.exit(1)

    try:
        process_video(sys.argv[1])
    except UnsupportedFrameRateError as error:
        sys.exit(f"[main] {error}")
