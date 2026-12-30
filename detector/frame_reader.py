# detector/frame_reader.py
# 背景執行緒解碼：讓影片解碼與 YOLO 推論同時進行

import queue
import threading
from collections.abc import Iterator

import cv2
import numpy as np

from config import constants


def read_frame_batches(
    cap: cv2.VideoCapture,
    batch_size: int,
) -> Iterator[list[np.ndarray]]:
    """依序讀完 cap 剩餘的影格，每次產出至多 batch_size 幀。

    Args:
        cap: 已開啟的影片；迭代期間只能由本函式讀取。
        batch_size: 每批幀數。

    Yields:
        依原順序排列的影格清單。

    Raises:
        Exception: 解碼執行緒中發生的例外會在呼叫端重新拋出。
    """
    frames: queue.Queue = queue.Queue(maxsize=constants.FRAME_QUEUE_SIZE)
    errors: list[BaseException] = []

    def _decode() -> None:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.put(frame)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            errors.append(exc)
        finally:
            frames.put(None)

    threading.Thread(target=_decode, daemon=True).start()

    batch: list[np.ndarray] = []
    while (frame := frames.get()) is not None:
        batch.append(frame)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if errors:
        raise errors[0]
    if batch:
        yield batch
