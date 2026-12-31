import math

from detector.centroid import BallPosition
from detector.clustering import dist, make_xy_clusters


def _pos(x: float, y: float) -> BallPosition:
    return BallPosition(x=x, y=y, frame_index=0, confidence=1.0)


def test_dist_basic():
    assert dist(0, 0, 3, 4) == 5.0
    assert dist(1, 1, 1, 1) == 0.0


def test_make_xy_clusters_empty_list():
    assert make_xy_clusters([], radius=10.0) == []


def test_make_xy_clusters_single_point():
    clusters = make_xy_clusters([_pos(5, 5)], radius=10.0)
    assert len(clusters) == 1
    assert len(clusters[0]) == 1


def test_make_xy_clusters_two_points_within_radius_merge():
    pts = [_pos(0, 0), _pos(3, 4)]
    clusters = make_xy_clusters(pts, radius=10.0)
    assert len(clusters) == 1
    assert len(clusters[0]) == 2


def test_make_xy_clusters_two_points_outside_radius_split():
    pts = [_pos(0, 0), _pos(100, 100)]
    clusters = make_xy_clusters(pts, radius=10.0)
    assert len(clusters) == 2


def test_make_xy_clusters_multiple_distinct_groups():
    pts = [
        _pos(0, 0), _pos(1, 1), _pos(2, 0),
        _pos(500, 500), _pos(501, 501),
    ]
    clusters = make_xy_clusters(pts, radius=10.0)
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [2, 3]


def test_make_xy_clusters_centroid_recomputed_as_group_grows():
    pts = [_pos(0, 0), _pos(6, 0), _pos(12, 0)]
    assert dist(0, 0, 12, 0) > 10.0

    clusters = make_xy_clusters(pts, radius=10.0)

    assert len(clusters) == 1
    assert len(clusters[0]) == 3
