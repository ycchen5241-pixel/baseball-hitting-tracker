# visualizer/video_writer.py
# 輸出影片寫入：背景執行緒 + ffmpeg 多執行緒 MPEG-4 編碼

import queue
import shutil
import subprocess
import threading

import cv2
import numpy as np

from config import constants


class _FfmpegWriter:
    """把 BGR 影格經管線交給 ffmpeg 編碼成 MPEG-4（介面同 cv2.VideoWriter）。"""

    def __init__(
        self, ffmpeg: str, path: str, fps: int, size: tuple[int, int],
    ):
        width, height = size
        self._process = subprocess.Popen(  # pylint: disable=consider-using-with
            [
                ffmpeg, "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                # yuv420p 需要偶數邊長
                "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "mpeg4", "-vtag", "mp4v", "-pix_fmt", "yuv420p",
                "-q:v", str(constants.OUTPUT_VIDEO_QSCALE),
                "-threads", str(constants.OUTPUT_ENCODER_THREADS),
                path,
            ],
            stdin=subprocess.PIPE,
        )
        self._frames: queue.Queue = queue.Queue(
            maxsize=constants.FRAME_QUEUE_SIZE,
        )
        self._error: OSError | None = None
        self._thread = threading.Thread(target=self._feed, daemon=True)
        self._thread.start()

    def _feed(self) -> None:
        while (frame := self._frames.get()) is not None:
            if self._error is not None:
                continue  # ffmpeg 已失敗：排空佇列避免主執行緒卡住
            try:
                self._process.stdin.write(frame.data)
            except OSError as exc:
                self._error = exc

    def write(self, frame: np.ndarray) -> None:
        """排入一幀；呼叫後不可再修改該陣列。"""
        self._frames.put(np.ascontiguousarray(frame))

    def release(self) -> None:
        """寫完所有影格並等 ffmpeg 結束。

        Raises:
            RuntimeError: ffmpeg 編碼失敗。
        """
        self._frames.put(None)
        self._thread.join()
        self._process.stdin.close()
        if self._process.wait() != 0 or self._error is not None:
            raise RuntimeError(
                f"ffmpeg failed to write video: {self._error or 'see above'}"
            )


def open_video_writer(path: str, fps: int, size: tuple[int, int]):
    """開啟輸出影片；系統沒有 ffmpeg 時退回 OpenCV 編碼（較慢）。

    Args:
        path: 輸出檔案路徑。
        fps: 整數幀率。
        size: (width, height)。

    Returns:
        具有 write(frame) 與 release() 的寫入器。
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("[main] ffmpeg not found; using the slower OpenCV encoder")
        return cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size,
        )
    return _FfmpegWriter(ffmpeg, path, fps, size)
