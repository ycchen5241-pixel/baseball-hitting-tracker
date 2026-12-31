import statistics

import cv2

from config import constants


class UnsupportedFrameRateError(ValueError):
    pass


# https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html
def probe_capture_fps(cap: cv2.VideoCapture, frame_count: int) -> float:
    times = []
    while len(times) < frame_count and cap.grab():
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    steps = [b - a for a, b in zip(times, times[1:]) if b > a]
    if not steps:
        raise UnsupportedFrameRateError(
            "Out of scope: cannot measure the capture frame rate"
        )
    return 1.0 / statistics.median(steps)


def require_capture_fps(capture_fps: float) -> None:
    tolerance = constants.VIDEO_FPS * constants.CAPTURE_FPS_TOLERANCE_RATIO
    if abs(capture_fps - constants.VIDEO_FPS) > tolerance:
        raise UnsupportedFrameRateError(
            f"Out of scope: video was captured at {capture_fps:.1f}fps,"
            f" only {constants.VIDEO_FPS}fps is supported"
        )


def read_frame_times(video_path: str) -> list[float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    times = []
    while cap.grab():
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    return times
