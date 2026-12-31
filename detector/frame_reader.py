import queue
import threading
from collections.abc import Iterator

import cv2
import numpy as np

from config import constants


def read_frame_batches(
    cap: cv2.VideoCapture,
    batch_size: int,
    frame_times: list[float],
) -> Iterator[list[np.ndarray]]:
    frames: queue.Queue = queue.Queue(maxsize=constants.FRAME_QUEUE_SIZE)
    errors: list[BaseException] = []

    def _decode() -> None:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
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
