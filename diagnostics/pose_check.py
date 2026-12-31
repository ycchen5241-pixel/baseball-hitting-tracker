import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from detector.pose_tracker import PoseTracker, PoseFrame  # noqa: E402

COLOR_HEAD   = (0, 220, 255)
COLOR_TORSO  = (255, 220, 0)
DOT_RADIUS   = 6
TRAIL_THICKNESS = 2
TRAIL_MAX_LEN = 9999

STABLE_FRAMES_REQUIRED = 15
STABLE_MAX_JUMP_PX     = 30.0
INITIAL_SKIP_FRAMES    = 30


def _draw_trail(
    frame: np.ndarray,
    trail: list[tuple[int, int]],
    color: tuple[int, int, int],
) -> None:
    if not trail:
        return

    for i in range(1, len(trail)):
        cv2.line(frame, trail[i - 1], trail[i], color, TRAIL_THICKNESS)

    cx, cy = trail[-1]
    cv2.circle(frame, (cx, cy), DOT_RADIUS + 2, (0, 0, 0), -1)
    cv2.circle(frame, (cx, cy), DOT_RADIUS, color, -1)


def _draw_legend(frame: np.ndarray) -> None:
    items = [
        ("Head", COLOR_HEAD),
        ("Torso", COLOR_TORSO),
    ]
    x0 = frame.shape[1] - 130
    y0, lh = 20, 22

    for i, (name, color) in enumerate(items):
        y = y0 + i * lh
        cv2.circle(frame, (x0 + 6, y - 4), 6, color, -1)
        cv2.putText(frame, name, (x0 + 18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, name, (x0 + 18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def _draw_frame_info(
    frame: np.ndarray,
    frame_index: int,
    total: int,
    stable_count: int,
    tracking: bool,
) -> None:
    if tracking:
        status = "TRACKING"
    elif stable_count > 0:
        status = f"STABILIZING ({stable_count}/{STABLE_FRAMES_REQUIRED})"
    else:
        status = "NO POSE"
    text = f"Frame {frame_index}/{total}  {status}"
    cv2.putText(frame, text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)


class _StabilityGate:
    def __init__(self) -> None:
        self.count: int = 0
        self.tracking: bool = False
        self._last: tuple[float, float] | None = None

    def update(
        self,
        pt: tuple[float, float] | None,
        frame_index: int,
    ) -> bool:
        if frame_index < INITIAL_SKIP_FRAMES:
            return False

        if self.tracking:
            return pt is not None

        if pt is None:
            self.count = 0
            self._last = None
            return False

        if self._last is not None:
            dx = pt[0] - self._last[0]
            dy = pt[1] - self._last[1]
            jump = (dx * dx + dy * dy) ** 0.5
            if jump > STABLE_MAX_JUMP_PX:
                self.count = 1
                self._last = pt
                return False

        self._last = pt
        self.count += 1

        if self.count >= STABLE_FRAMES_REQUIRED:
            self.tracking = True
            print(f"[pose] Tracking stable at frame {frame_index}")

        return self.tracking


def run_pose_test(video_path: str) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        sys.exit(1)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[pose] {width}x{height} @ {fps:.0f}fps  {total} frames")

    output_path = str(Path(video_path).with_suffix("")) + "_pose.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    tracker    = PoseTracker(fps=fps)
    head_gate  = _StabilityGate()
    torso_gate = _StabilityGate()
    head_trail:  list[tuple[int, int]] = []
    torso_trail: list[tuple[int, int]] = []
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pose = tracker.update(frame, frame_index)

        head_pt  = (pose.head.x,  pose.head.y)  if pose.head  else None
        torso_pt = (pose.torso.x, pose.torso.y) if pose.torso else None

        if head_gate.update(head_pt, frame_index) and head_pt is not None:
            head_trail.append((int(head_pt[0]), int(head_pt[1])))
            if len(head_trail) > TRAIL_MAX_LEN:
                head_trail.pop(0)

        if torso_gate.update(torso_pt, frame_index) and torso_pt is not None:
            torso_trail.append((int(torso_pt[0]), int(torso_pt[1])))
            if len(torso_trail) > TRAIL_MAX_LEN:
                torso_trail.pop(0)

        out = frame.copy()
        _draw_trail(out, torso_trail, COLOR_TORSO)
        _draw_trail(out, head_trail,  COLOR_HEAD)
        _draw_legend(out)
        _draw_frame_info(
            out, frame_index, total,
            stable_count=head_gate.count,
            tracking=head_gate.tracking,
        )

        writer.write(out)
        frame_index += 1

        if frame_index % 50 == 0:
            print(f"[pose] {frame_index}/{total} frames processed...")

    cap.release()
    writer.release()
    tracker.close()

    head_det  = len(head_trail)
    torso_det = len(torso_trail)
    print(f"\n[pose] Head  recorded : {head_det}/{total} "
          f"({head_det/total*100:.1f}%)")
    print(f"[pose] Torso recorded : {torso_det}/{total} "
          f"({torso_det/total*100:.1f}%)")
    print(f"[pose] Output saved   : {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: py -3.12 tests/test_pose.py <video_path>")
        print("Example: py -3.12 tests/test_pose.py Test_vod/793471920.220478.mp4")
        sys.exit(1)

    run_pose_test(sys.argv[1])
