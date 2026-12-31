import math
from dataclasses import dataclass

from config import constants
from detector.yolo_tracker import FrameDetections


@dataclass
class BarrelPosition:
    x: float
    y: float
    frame_index: int
    source: str
    confidence: float


class BarrelTracker:
    def update(
        self,
        frame_dets: FrameDetections,
        frame_index: int,
    ) -> BarrelPosition | None:
        top = frame_dets.best_by_class(constants.CLASS_BAT_HEAD)
        body = frame_dets.best_by_class(constants.CLASS_BAT)
        buttom = frame_dets.best_by_class(constants.CLASS_BAT_TAIL)

        return (
            self._from_bat_top(top, frame_index)
            or self._from_triangulate(body, buttom, frame_index)
            or self._from_body(body, frame_index)
        )

    @staticmethod
    def _center(det) -> tuple[float, float]:
        return (
            (det.bbox[0] + det.bbox[2]) / 2.0,
            (det.bbox[1] + det.bbox[3]) / 2.0,
        )

    def _from_bat_top(self, top, frame_index: int) -> BarrelPosition | None:
        if top is None:
            return None
        cx, cy = self._center(top)
        return BarrelPosition(cx, cy, frame_index, "BAT_TOP", top.confidence)

    def _from_triangulate(
        self, body, buttom, frame_index: int,
    ) -> BarrelPosition | None:
        if body is None or buttom is None:
            return None
        bx, by = self._center(body)
        tx, ty = self._center(buttom)
        cx = 2.0 * bx - tx
        cy = 2.0 * by - ty
        conf = min(body.confidence, buttom.confidence)
        return BarrelPosition(cx, cy, frame_index, "TRIANGULATE", conf)

    def _from_body(self, body, frame_index: int) -> BarrelPosition | None:
        if body is None:
            return None
        cx, cy = self._center(body)
        return BarrelPosition(
            cx, cy, frame_index, "BAT_BODY", body.confidence * 0.5,
        )
