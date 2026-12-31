import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from config import constants


@dataclass
class Detection:
    class_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    frame_index: int
    keypoints: np.ndarray | None = None


@dataclass
class FrameDetections:
    frame_index: int
    detections: list[Detection] = field(default_factory=list)

    def get_by_class(self, class_name: str) -> list[Detection]:
        return [d for d in self.detections if d.class_name == class_name]

    def best_by_class(self, class_name: str) -> 'Detection | None':
        dets = self.get_by_class(class_name)
        return max(dets, key=lambda d: d.confidence) if dets else None

    def best_moving_by_class(
        self,
        class_name: str,
        frame_curr: np.ndarray,
        frame_prev: np.ndarray,
        min_motion: float,
    ) -> 'Detection | None':
        dets = self.get_by_class(class_name)
        if not dets:
            return None
        if frame_prev is None or frame_prev.size == 0:
            return max(dets, key=lambda d: d.confidence)
        scored = [
            (detection_motion_score(d, frame_curr, frame_prev), d)
            for d in dets
        ]
        moving = [(s, d) for s, d in scored if s >= min_motion]
        if moving:
            return max(moving, key=lambda sd: sd[0])[1]
        return max(dets, key=lambda d: d.confidence)

    def nearest_by_class(
        self,
        class_name: str,
        ref_x: float,
        ref_y: float,
    ) -> 'Detection | None':
        dets = self.get_by_class(class_name)
        if not dets:
            return None
        def _cx(d: Detection) -> float:
            return (d.bbox[0] + d.bbox[2]) / 2.0
        def _cy(d: Detection) -> float:
            return (d.bbox[1] + d.bbox[3]) / 2.0
        return min(
            dets,
            key=lambda d: math.sqrt(
                (_cx(d) - ref_x) ** 2 + (_cy(d) - ref_y) ** 2
            ),
        )


def detection_motion_score(
    det: 'Detection',
    frame_curr: np.ndarray,
    frame_prev: np.ndarray,
) -> float:
    if frame_prev is None or frame_prev.size == 0:
        return 0.0
    h, w = frame_curr.shape[:2]
    x1 = max(0, int(det.bbox[0]))
    y1 = max(0, int(det.bbox[1]))
    x2 = min(w, int(det.bbox[2]))
    y2 = min(h, int(det.bbox[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi_curr = frame_curr[y1:y2, x1:x2].astype(np.float32)
    roi_prev = frame_prev[y1:y2, x1:x2].astype(np.float32)
    return float(np.mean(np.abs(roi_curr - roi_prev)))


def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def detect_content_roi(
    frames: list[np.ndarray],
    brightness_threshold: float = 30.0,
    min_height: int = 100,
) -> tuple[int, int] | None:
    avg = np.stack(frames).mean(axis=0).astype(np.uint8)
    row_bright = cv2.cvtColor(avg, cv2.COLOR_BGR2GRAY).mean(axis=1)
    mask = row_bright > brightness_threshold

    best: tuple[int, int] | None = None
    best_len = 0
    start: int | None = None

    for i, bright in enumerate(mask):
        if bright and start is None:
            start = i
        elif not bright and start is not None:
            seg_len = i - start
            if seg_len >= min_height and seg_len > best_len:
                best_len = seg_len
                best = (start, i - 1)
            start = None

    if start is not None:
        seg_len = len(mask) - start
        if seg_len >= min_height and seg_len > best_len:
            best = (start, len(mask) - 1)

    return best


def run_inference_batch(
    model: YOLO,
    frames: list[np.ndarray],
    start_index: int,
    crop_roi: tuple[int, int] | None = None,
) -> list[FrameDetections]:
    y_offset = 0
    infer_frames = frames
    if crop_roi is not None:
        y0, y1 = crop_roi
        infer_frames = [frame[y0: y1 + 1] for frame in frames]
        y_offset = y0

    results = model(
        infer_frames,
        conf=constants.YOLO_CONFIDENCE_THRESHOLD,
        iou=constants.YOLO_IOU_THRESHOLD,
        agnostic_nms=False,
        verbose=False,
    )

    return [
        _to_frame_detections(result, model.names, start_index + i, y_offset)
        for i, result in enumerate(results)
    ]


def run_inference(
    model: YOLO,
    frame: np.ndarray,
    frame_index: int,
    crop_roi: tuple[int, int] | None = None,
) -> FrameDetections:
    return run_inference_batch(model, [frame], frame_index, crop_roi)[0]


def _to_frame_detections(
    result,
    names: dict,
    frame_index: int,
    y_offset: int,
) -> FrameDetections:
    frame_dets = FrameDetections(frame_index=frame_index)
    boxes = result.boxes
    if boxes is None:
        return frame_dets

    rows = boxes.data.cpu().tolist()
    for i, row in enumerate(rows):
        class_name = names[int(row[-1])]
        if class_name not in constants.VALID_CLASSES:
            continue

        x1, y1, x2, y2 = row[:4]
        y1 += y_offset
        y2 += y_offset
        confidence = row[-2]

        kpts = None
        if result.keypoints is not None:
            kp_xy = result.keypoints.xy
            if i < len(kp_xy):
                kpts = kp_xy[i].cpu().numpy().copy()
                if kpts is not None and len(kpts):
                    kpts[:, 1] += y_offset

        frame_dets.detections.append(Detection(
            class_name=class_name,
            bbox=(x1, y1, x2, y2),
            confidence=confidence,
            frame_index=frame_index,
            keypoints=kpts,
        ))

    return frame_dets
