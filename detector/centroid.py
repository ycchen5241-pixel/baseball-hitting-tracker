from dataclasses import dataclass


@dataclass
class BallPosition:
    x: float
    y: float
    frame_index: int
    confidence: float


def ball_position_from_bbox(
    bbox: tuple[float, float, float, float],
    frame_index: int,
    confidence: float,
) -> BallPosition:
    return BallPosition(
        x=(bbox[0] + bbox[2]) / 2.0,
        y=(bbox[1] + bbox[3]) / 2.0,
        frame_index=frame_index,
        confidence=confidence,
    )


def make_raw_positions(ball_dets: dict) -> list[BallPosition]:
    return sorted(
        [
            ball_position_from_bbox(d.bbox, fi, d.confidence)
            for fi, d in ball_dets.items()
        ],
        key=lambda p: p.frame_index,
    )


@dataclass
class BatPositionsInput:
    positions: list[BallPosition]
    source: str

    @classmethod
    def cleaned(cls, positions: list[BallPosition]) -> "BatPositionsInput":
        return cls(positions, source="cleaned")

    @classmethod
    def raw(cls, positions: list[BallPosition]) -> "BatPositionsInput":
        return cls(positions, source="raw")
