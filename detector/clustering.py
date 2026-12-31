import math


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def make_xy_clusters(pts: list, radius: float) -> list:
    clusters: list[list] = []
    for p in pts:
        placed = False
        for c in clusters:
            cx = sum(q.x for q in c) / len(c)
            cy = sum(q.y for q in c) / len(c)
            if dist(p.x, p.y, cx, cy) < radius:
                c.append(p)
                placed = True
                break
        if not placed:
            clusters.append([p])
    return clusters
