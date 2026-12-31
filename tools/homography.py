import itertools
import math

import cv2
import numpy as np

from config import constants


HOME_PLATE_REAL_COORDS = np.array([
    [0.0, 0.0],
    [constants.HOME_PLATE_FRONT_WIDTH_CM, 0.0],
    [constants.HOME_PLATE_FRONT_WIDTH_CM, constants.HOME_PLATE_SIDE_LENGTH_CM],
    [0.0, constants.HOME_PLATE_SIDE_LENGTH_CM],
], dtype=np.float32)

HOME_PLATE_TIP_DEPTH_CM: float = math.sqrt(
    constants.HOME_PLATE_REAR_DIAGONAL_CM ** 2
    - (constants.HOME_PLATE_FRONT_WIDTH_CM / 2.0) ** 2
)

HOME_PLATE_REAL_COORDS_5PT = np.array([
    [0.0, 0.0],
    [constants.HOME_PLATE_FRONT_WIDTH_CM, 0.0],
    [constants.HOME_PLATE_FRONT_WIDTH_CM, constants.HOME_PLATE_SIDE_LENGTH_CM],
    [constants.HOME_PLATE_FRONT_WIDTH_CM / 2.0,
     constants.HOME_PLATE_SIDE_LENGTH_CM + HOME_PLATE_TIP_DEPTH_CM],
    [0.0, constants.HOME_PLATE_SIDE_LENGTH_CM],
], dtype=np.float32)


def _quad_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(
        float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    )


def _select_best_4_corners(pts: np.ndarray, sort_fn=None) -> np.ndarray:
    if sort_fn is None:
        sort_fn = sort_corners

    if len(pts) == 4:
        return sort_fn(pts.astype(np.float32))

    best_corners: np.ndarray | None = None
    best_area = -1.0
    for indices in itertools.combinations(range(len(pts)), 4):
        candidate = pts[list(indices)].astype(np.float32)
        ordered = sort_fn(candidate)
        area = _quad_area(ordered)
        if area > best_area:
            best_area = area
            best_corners = ordered
    return best_corners  # type: ignore[return-value]


def sort_corners(corners: np.ndarray) -> np.ndarray:
    x_order = np.argsort(corners[:, 0])
    front_indices = x_order[2:]
    rear_indices  = x_order[:2]

    front = corners[front_indices]
    front_sorted = front[np.argsort(front[:, 1])]

    rear = corners[rear_indices]
    rear_sorted = rear[np.argsort(rear[:, 1])]

    return np.array(
        [front_sorted[0], front_sorted[1], rear_sorted[1], rear_sorted[0]],
        dtype=np.float32,
    )


def sort_pentagon_corners(pts: np.ndarray) -> np.ndarray:
    pts_f = pts.astype(np.float32)
    tip_x = float(HOME_PLATE_REAL_COORDS_5PT[3, 0])
    tip_y = float(HOME_PLATE_REAL_COORDS_5PT[3, 1])

    best_score = float('inf')
    best_arr = pts_f

    for tip_idx in range(5):
        other_pts = pts_f[[i for i in range(5) if i != tip_idx]]
        tip_pt = pts_f[tip_idx]

        quad = sort_corners(other_pts)
        h, _ = cv2.findHomography(quad, HOME_PLATE_REAL_COORDS, 0)
        if h is None:
            continue

        cx, cy = pixels_to_metric((float(tip_pt[0]), float(tip_pt[1])), h)
        score = (cx - tip_x) ** 2 + (cy - tip_y) ** 2

        if score < best_score:
            best_score = score
            best_arr = np.array(
                [quad[0], quad[1], quad[2], tip_pt, quad[3]],
                dtype=np.float32,
            )

    return best_arr


def sort_corners_polar(corners: np.ndarray) -> np.ndarray:
    pts = corners.astype(np.float32)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    cyclic = pts[np.argsort(angles)]

    def _elen(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    e = [_elen(cyclic[i], cyclic[(i + 1) % 4]) for i in range(4)]

    if e[0] + e[2] >= e[1] + e[3]:
        mid_a = (cyclic[0] + cyclic[1]) / 2.0
        mid_b = (cyclic[2] + cyclic[3]) / 2.0
        front, back = (
            (cyclic[[0, 1]], cyclic[[2, 3]]) if mid_a[0] >= mid_b[0]
            else (cyclic[[2, 3]], cyclic[[0, 1]])
        )
    else:
        mid_a = (cyclic[1] + cyclic[2]) / 2.0
        mid_b = (cyclic[3] + cyclic[0]) / 2.0
        front, back = (
            (cyclic[[1, 2]], cyclic[[3, 0]]) if mid_a[0] >= mid_b[0]
            else (cyclic[[3, 0]], cyclic[[1, 2]])
        )

    fl, fr = front[np.argsort(front[:, 1])]
    bl, br = back[np.argsort(back[:, 1])]
    return np.array([fl, fr, br, bl], dtype=np.float32)


def sort_pentagon_corners_polar(pts: np.ndarray) -> np.ndarray:
    pts_f = pts.astype(np.float32)
    tip_x = float(HOME_PLATE_REAL_COORDS_5PT[3, 0])
    tip_y = float(HOME_PLATE_REAL_COORDS_5PT[3, 1])

    centroid = pts_f.mean(axis=0)
    angles = np.arctan2(pts_f[:, 1] - centroid[1], pts_f[:, 0] - centroid[0])
    cyclic = pts_f[np.argsort(angles)]

    best_score = float('inf')
    best_arr = pts_f

    for tip_i in range(5):
        tip_pt = cyclic[tip_i]
        others = np.array([cyclic[j] for j in range(5) if j != tip_i], dtype=np.float32)
        for rot in range(4):
            quad = np.roll(others, rot, axis=0)
            h, _ = cv2.findHomography(quad, HOME_PLATE_REAL_COORDS, 0)
            if h is None:
                continue
            cx, cy = pixels_to_metric((float(tip_pt[0]), float(tip_pt[1])), h)
            score = (cx - tip_x) ** 2 + (cy - tip_y) ** 2
            if score < best_score:
                best_score = score
                best_arr = np.array(
                    [quad[0], quad[1], quad[2], tip_pt, quad[3]], dtype=np.float32
                )

    return best_arr


def _select_best_5_corners(pts: np.ndarray, sort_fn=None) -> np.ndarray | None:
    if sort_fn is None:
        sort_fn = sort_pentagon_corners

    if len(pts) < 5:
        return None
    if len(pts) == 5:
        return sort_fn(pts.astype(np.float32))

    best_corners: np.ndarray | None = None
    best_area = -1.0
    for indices in itertools.combinations(range(len(pts)), 5):
        candidate = pts[list(indices)].astype(np.float32)
        ordered = sort_fn(candidate)
        area = _quad_area(ordered)
        if area > best_area:
            best_area = area
            best_corners = ordered
    return best_corners


# https://doi.org/10.1109/TSMC.1979.4310076
def _otsu_canny_thresh(blurred: np.ndarray) -> float:
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.clip(np.sqrt(gx ** 2 + gy ** 2), 0, 255).astype(np.uint8)
    high, _ = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return max(float(high), constants.HOME_PLATE_CANNY_MIN_HIGH_THRESH)


def _passes_contour_area_filter(
    contour: np.ndarray, roi_w: int, roi_h: int,
) -> bool:
    min_area = roi_w * roi_h * constants.HOME_PLATE_MIN_CONTOUR_RATIO
    return cv2.contourArea(contour) >= min_area


def _try_single_contour_corners(
    contour: np.ndarray,
    roi_w: int,
    roi_h: int,
    sort_fn_4=None,
) -> np.ndarray | None:
    if not _passes_contour_area_filter(contour, roi_w, roi_h):
        return None

    arc_len = cv2.arcLength(contour, closed=True)
    eps = constants.HOME_PLATE_APPROX_EPSILON * arc_len
    approx = cv2.approxPolyDP(contour, eps, closed=True)

    if len(approx) < 4:
        return None

    corners = _select_best_4_corners(approx.reshape(-1, 2), sort_fn_4)
    if _quad_area(corners) < constants.HOME_PLATE_MIN_CORNER_AREA_PX:
        return None

    return corners


def _try_5corner_contour_corners(
    contour: np.ndarray,
    roi_w: int,
    roi_h: int,
    sort_fn_5=None,
) -> np.ndarray | None:
    if not _passes_contour_area_filter(contour, roi_w, roi_h):
        return None

    arc_len = cv2.arcLength(contour, closed=True)
    eps = (
        constants.HOME_PLATE_APPROX_EPSILON
        * constants.FIVE_CORNER_EPSILON_FACTOR
        * arc_len
    )
    approx = cv2.approxPolyDP(contour, eps, closed=True)
    pts = approx.reshape(-1, 2)

    if len(pts) < 5:
        return None

    corners = _select_best_5_corners(pts, sort_fn_5)
    if corners is None:
        return None
    if _quad_area(corners) < constants.HOME_PLATE_MIN_CORNER_AREA_PX:
        return None

    return corners


def _try_merged_contours_corners(
    contours: list,
    roi_w: int,
    roi_h: int,
    sort_fn_4=None,
    sort_fn_5=None,
) -> np.ndarray | None:
    if len(contours) < 2:
        return None
    top_n = sorted(contours, key=cv2.contourArea, reverse=True)[
        :constants.HOME_PLATE_MULTI_CONTOUR_TOP_N
    ]
    merged = np.concatenate([c.reshape(-1, 2) for c in top_n])
    hull = cv2.convexHull(merged.reshape(-1, 1, 2))  # pylint: disable=too-many-function-args
    corners = _try_5corner_contour_corners(hull, roi_w, roi_h, sort_fn_5)
    if corners is not None:
        return corners
    return _try_single_contour_corners(hull, roi_w, roi_h, sort_fn_4)


def _try_corners_from_edges(
    edges: np.ndarray,
    roi_w: int,
    roi_h: int,
    sort_fn_4=None,
    sort_fn_5=None,
) -> np.ndarray | None:
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)

    corners = _try_5corner_contour_corners(largest, roi_w, roi_h, sort_fn_5)
    if corners is not None:
        return corners

    corners = _try_single_contour_corners(largest, roi_w, roi_h, sort_fn_4)
    if corners is not None:
        return corners

    return _try_merged_contours_corners(contours, roi_w, roi_h, sort_fn_4, sort_fn_5)


# https://doi.org/10.1109/TPAMI.1986.4767851
def _auto_canny_with_retries(
    blurred: np.ndarray,
    roi_w: int,
    roi_h: int,
    sort_fn_4=None,
    sort_fn_5=None,
) -> np.ndarray | None:
    high_thresh = _otsu_canny_thresh(blurred)
    for retry in range(constants.HOME_PLATE_CANNY_MAX_RETRIES + 1):
        t = high_thresh * (constants.HOME_PLATE_CANNY_RETRY_FACTOR ** retry)
        low = t * constants.HOME_PLATE_CANNY_LOW_HIGH_RATIO
        edges = cv2.Canny(blurred, int(low), int(t))
        corners = _try_corners_from_edges(edges, roi_w, roi_h, sort_fn_4, sort_fn_5)
        if corners is not None:
            return corners
    return None


def extract_home_plate_corners(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    min_roi_height: int | None = None,
    polar: bool = False,
) -> np.ndarray:
    x1, y1, x2, y2 = (int(v) for v in bbox)
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        raise ValueError(f"Empty ROI for home_plate bbox {bbox}")

    roi_h, roi_w = roi.shape[:2]

    _min_h = (
        min_roi_height if min_roi_height is not None
        else constants.HOME_PLATE_CANNY_MIN_ROI_HEIGHT_PX
    )
    if roi_h < _min_h:
        raise ValueError(
            f"ROI too short for reliable corner detection "
            f"({roi_w}x{roi_h} < min height {_min_h}px)"
        )

    k = constants.HOME_PLATE_BLUR_KERNEL
    blurred = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (k, k), 0)
    offset = np.array([x1, y1], dtype=np.float32)

    sort_fn_4 = sort_corners_polar if polar else None
    sort_fn_5 = sort_pentagon_corners_polar if polar else None
    corners = _auto_canny_with_retries(blurred, roi_w, roi_h, sort_fn_4, sort_fn_5)
    if corners is None:
        high_thresh = _otsu_canny_thresh(blurred)
        raise ValueError(
            f"No valid home plate corners after "
            f"{constants.HOME_PLATE_CANNY_MAX_RETRIES + 1} threshold attempts"
            f" (Otsu high={high_thresh:.1f}, ROI {roi_w}x{roi_h})"
        )
    return corners + offset


def extract_corners_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    if keypoints is None or len(keypoints) < 5:
        raise ValueError(
            f"Need >= 5 keypoints, got "
            f"{len(keypoints) if keypoints is not None else 0}"
        )

    pts = keypoints[:5, :2].astype(np.float32)

    zero_mask = np.all(pts == 0, axis=1)
    if zero_mask.any():
        raise ValueError(
            "Undetected keypoints at indices: "
            f"{np.where(zero_mask)[0].tolist()}"
        )

    return sort_pentagon_corners(pts)


def _estimate_tip_pixel(corners_4: np.ndarray) -> np.ndarray:
    m_front = (corners_4[0] + corners_4[1]) / 2.0
    m_back  = (corners_4[2] + corners_4[3]) / 2.0
    direction = m_back - m_front
    ratio = HOME_PLATE_TIP_DEPTH_CM / constants.HOME_PLATE_SIDE_LENGTH_CM
    return (m_back + direction * ratio).astype(np.float32)


def validate_homography(
    h_matrix: np.ndarray | None,
    corners_pixels: np.ndarray,
    max_error_cm: float,
) -> bool:
    if h_matrix is None:
        return False

    if corners_pixels.shape[0] == 4:
        expected = HOME_PLATE_REAL_COORDS
    elif corners_pixels.shape[0] == 5:
        expected = HOME_PLATE_REAL_COORDS_5PT
    else:
        return False

    for (px, py), (ex, ey) in zip(corners_pixels, expected):
        cx, cy = pixels_to_metric((float(px), float(py)), h_matrix)
        if math.sqrt((cx - ex) ** 2 + (cy - ey) ** 2) > max_error_cm:
            return False
    return True


# https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html
def compute_homography(corners_pixels: np.ndarray) -> np.ndarray:
    thresh = constants.HOMOGRAPHY_VALIDATE_MAX_ERROR_CM

    if corners_pixels.shape == (4, 2):
        tip = _estimate_tip_pixel(corners_pixels)
        corners_5 = np.array([
            corners_pixels[0],
            corners_pixels[1],
            corners_pixels[2],
            tip,
            corners_pixels[3],
        ], dtype=np.float32)
        homography_matrix, _ = cv2.findHomography(
            corners_5,
            HOME_PLATE_REAL_COORDS_5PT,
            cv2.RANSAC,
            thresh,
        )
    elif corners_pixels.shape == (5, 2):
        homography_matrix, _ = cv2.findHomography(
            corners_pixels,
            HOME_PLATE_REAL_COORDS_5PT,
            cv2.RANSAC,
            thresh,
        )
    else:
        raise ValueError(
            f"Expected (4,2) or (5,2) corners, got {corners_pixels.shape}"
        )
    return homography_matrix


def bbox_corners(
    bbox: tuple[float, float, float, float],
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def pixels_to_metric(
    point_pixels: tuple[float, float],
    homography_matrix: np.ndarray,
) -> tuple[float, float]:
    pt = np.array([[[point_pixels[0], point_pixels[1]]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(pt, homography_matrix)
    x_cm, y_cm = transformed[0][0]
    return float(x_cm), float(y_cm)
