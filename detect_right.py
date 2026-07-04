# -*- coding: utf-8 -*-
"""右侧视场（right）的独立检测与标注逻辑。
检测逻辑与 detect_top.py 完全一致，仅标签不同。
"""

import cv2
import numpy as np
import math

_yolo_detector = None
_detection_method = 'none'
_last_half_black_quad = None
_last_half_black_score = 0.0
_half_black_confirm_frames = 0
_half_black_miss_frames = 0

def init(yolo_detector):
    global _yolo_detector
    _yolo_detector = yolo_detector

def get_detection_method():
    return _detection_method

_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

def _auto_gamma(gray):
    try:
        mean_v = float(np.mean(gray))
    except Exception:
        mean_v = 128.0
    if mean_v < 70:
        gamma = 0.70
    elif mean_v < 100:
        gamma = 0.85
    elif mean_v > 190:
        gamma = 1.20
    else:
        gamma = 1.00
    if abs(gamma - 1.0) < 1e-6:
        return gray
    inv_gamma = 1.0 / gamma
    table = (np.arange(256, dtype=np.float32) / 255.0) ** inv_gamma
    table = np.clip(table * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, table)

def _enhance_gray(gray):
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        pass
    try:
        gray = _auto_gamma(gray)
    except Exception:
        pass
    try:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        gray = cv2.addWeighted(gray, 1.25, blur, -0.25, 0)
    except Exception:
        pass
    return gray

def _preprocess_thresh(img_cv):
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray = _enhance_gray(gray)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 5)
    return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, _kernel, iterations=3)

def _preprocess_edges(img_cv):
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray = _enhance_gray(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, _kernel, iterations=1)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, _kernel, iterations=2)

def _sort_points_clockwise(points):
    pts = np.array(points, dtype=np.float32)
    if pts.shape[0] != 4:
        return pts
    center = np.mean(pts, axis=0)
    angles = [math.atan2(p[1] - center[1], p[0] - center[0]) for p in pts]
    return pts[np.argsort(angles)]

def _is_valid_quad(approx):
    if len(approx) != 4:
        return False
    area = cv2.contourArea(approx)
    hull = cv2.convexHull(approx)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0:
        return False
    return float(area) / hull_area > 0.85

def _contour_is_dark(gray, cnt, dark_threshold=115):
    mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, thickness=3)
    pixels = gray[mask > 0]
    if len(pixels) < 10:
        return False
    return float(np.mean(pixels)) < float(dark_threshold)

def _is_rect_like(cnt):
    area = float(cv2.contourArea(cnt))
    if area <= 0:
        return False
    rect = cv2.minAreaRect(cnt)
    (_cx, _cy), (rw, rh), _ = rect
    if rw < 15 or rh < 15:
        return False
    aspect = max(rw, rh) / max(1.0, min(rw, rh))
    if aspect > 4.0:
        return False
    rect_area = max(1.0, float(rw * rh))
    fill_ratio = area / rect_area
    return 0.30 <= fill_ratio <= 1.20

def _quad_center(quad):
    if quad is None:
        return None
    q = np.array(quad, dtype=np.float32)
    return np.mean(q, axis=0)

def _bbox_to_quad(bbox):
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

def _reset_half_black_state():
    global _last_half_black_quad, _last_half_black_score, _half_black_confirm_frames, _half_black_miss_frames
    _last_half_black_quad = None
    _last_half_black_score = 0.0
    _half_black_confirm_frames = 0
    _half_black_miss_frames = 0

def _quad_to_bbox(quad):
    if quad is None:
        return None
    try:
        pts = np.array(quad, dtype=np.float32).reshape(-1, 2)
    except Exception:
        return None
    if pts.size == 0:
        return None
    return (
        float(np.min(pts[:, 0])),
        float(np.min(pts[:, 1])),
        float(np.max(pts[:, 0])),
        float(np.max(pts[:, 1])),
    )

def _bbox_iou(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return float(inter_area / union_area)

def _blend_bbox(prev_bbox, cur_bbox, prev_weight):
    if prev_bbox is None:
        return cur_bbox
    if cur_bbox is None:
        return prev_bbox
    prev_weight = max(0.0, min(0.92, float(prev_weight)))
    cur_weight = 1.0 - prev_weight
    return (
        prev_bbox[0] * prev_weight + cur_bbox[0] * cur_weight,
        prev_bbox[1] * prev_weight + cur_bbox[1] * cur_weight,
        prev_bbox[2] * prev_weight + cur_bbox[2] * cur_weight,
        prev_bbox[3] * prev_weight + cur_bbox[3] * cur_weight,
    )

def _mean_gray(roi, default=255.0):
    if roi is None or roi.size == 0:
        return float(default)
    return float(np.mean(roi))

def _strip_support(mask_strip, axis, occupancy_thr=0.18):
    if mask_strip is None or mask_strip.size == 0:
        return 0.0
    binary = (mask_strip > 0).astype(np.uint8)
    if axis == 0:
        line_density = np.mean(binary, axis=0)
    else:
        line_density = np.mean(binary, axis=1)
    if line_density.size == 0:
        return 0.0
    return float(np.mean(line_density >= occupancy_thr))

def _tighten_mask_bbox(mask, x, y, bw, bh):
    if mask is None or mask.size == 0 or bw < 6 or bh < 6:
        return x, y, bw, bh
    roi = mask[y:y + bh, x:x + bw]
    if roi.size == 0:
        return x, y, bw, bh
    binary = (roi > 0).astype(np.uint8)
    row_density = np.mean(binary, axis=1)
    col_density = np.mean(binary, axis=0)
    if row_density.size == 0 or col_density.size == 0:
        return x, y, bw, bh

    row_thr = max(0.06, min(0.28, 0.45 * max(0.10, float(np.max(row_density)))))
    col_thr = max(0.06, min(0.28, 0.45 * max(0.10, float(np.max(col_density)))))
    row_idx = np.where(row_density >= row_thr)[0]
    col_idx = np.where(col_density >= col_thr)[0]
    if row_idx.size < 2 or col_idx.size < 2:
        return x, y, bw, bh

    pad = max(1, int(round(min(bw, bh) * 0.03)))
    ny0 = max(0, int(row_idx[0]) - pad)
    ny1 = min(bh, int(row_idx[-1]) + 1 + pad)
    nx0 = max(0, int(col_idx[0]) - pad)
    nx1 = min(bw, int(col_idx[-1]) + 1 + pad)
    nbw = max(1, nx1 - nx0)
    nbh = max(1, ny1 - ny0)
    if nbw < 12 or nbh < 12:
        return x, y, bw, bh
    return x + nx0, y + ny0, nbw, nbh

def _measure_partial_frame_projection(mask, x, y, bw, bh, side_hint=None):
    if mask is None or mask.size == 0 or bw < 8 or bh < 8:
        return None
    roi = mask[y:y + bh, x:x + bw]
    if roi.size == 0:
        return None
    binary = (roi > 0).astype(np.uint8)
    row_density = np.mean(binary, axis=1)
    col_density = np.mean(binary, axis=0)
    if row_density.size == 0 or col_density.size == 0:
        return None

    top_h = max(1, int(round(bh * 0.35)))
    bottom_h = max(1, int(round(bh * 0.35)))
    edge_w = max(1, int(round(bw * 0.28)))
    far_w = max(1, int(round(bw * 0.40)))

    top_peak = float(np.max(row_density[:top_h]))
    bottom_peak = float(np.max(row_density[-bottom_h:]))
    side_key = str(side_hint or "").strip().lower()
    if side_key == "left":
        expected_peak = float(np.max(col_density[-edge_w:]))
        far_peak = float(np.max(col_density[:far_w]))
    elif side_key == "right":
        expected_peak = float(np.max(col_density[:edge_w]))
        far_peak = float(np.max(col_density[-far_w:]))
    else:
        expected_peak = float(np.max(col_density[:edge_w]))
        far_peak = float(np.max(col_density[-far_w:]))

    row_thr = max(0.08, min(0.30, 0.55 * max(0.10, float(np.max(row_density)))))
    col_thr = max(0.08, min(0.30, 0.55 * max(0.10, float(np.max(col_density)))))
    row_idx = np.where(row_density >= row_thr)[0]
    col_idx = np.where(col_density >= col_thr)[0]
    row_span = 0.0
    col_span = 0.0
    if row_idx.size >= 2:
        row_span = float(row_idx[-1] - row_idx[0] + 1) / max(1.0, float(bh))
    if col_idx.size >= 2:
        col_span = float(col_idx[-1] - col_idx[0] + 1) / max(1.0, float(bw))

    return {
        "top_peak": top_peak,
        "bottom_peak": bottom_peak,
        "expected_peak": expected_peak,
        "far_peak": far_peak,
        "row_span": row_span,
        "col_span": col_span,
    }

def _measure_half_black_signature(gray, mask, x, y, bw, bh):
    edge = max(3, int(round(min(bw, bh) * 0.10)))
    if edge >= min(bw, bh):
        return None

    top_gray = gray[y:y + edge, x:x + bw]
    bottom_gray = gray[y + bh - edge:y + bh, x:x + bw]
    left_gray = gray[y:y + bh, x:x + edge]
    right_gray = gray[y:y + bh, x + bw - edge:x + bw]

    top_mask = mask[y:y + edge, x:x + bw]
    bottom_mask = mask[y + bh - edge:y + bh, x:x + bw]
    left_mask = mask[y:y + bh, x:x + edge]
    right_mask = mask[y:y + bh, x + bw - edge:x + bw]

    side_scores = {
        "top": _strip_support(top_mask, axis=0),
        "bottom": _strip_support(bottom_mask, axis=0),
        "left": _strip_support(left_mask, axis=1),
        "right": _strip_support(right_mask, axis=1),
    }
    ranked_scores = sorted(side_scores.values(), reverse=True)
    strong_count = int(sum(score >= 0.42 for score in side_scores.values()))
    strong_three_avg = float(sum(ranked_scores[:3]) / max(1, min(3, len(ranked_scores))))

    center_margin = max(edge + 1, int(round(min(bw, bh) * 0.22)))
    cx0 = x + center_margin
    cy0 = y + center_margin
    cx1 = x + bw - center_margin
    cy1 = y + bh - center_margin
    if cx1 > cx0 and cy1 > cy0:
        center_gray = gray[cy0:cy1, cx0:cx1]
        center_mask = mask[cy0:cy1, cx0:cx1]
        center_dark_ratio = float(np.mean(center_mask > 0))
        center_mean = _mean_gray(center_gray)
    else:
        center_dark_ratio = 0.0
        center_mean = 255.0

    contrast_hits = 0
    contrast_margin = 6.0
    if top_gray.size > 0 and y > 0:
        outer = gray[max(0, y - edge):y, x:x + bw]
        if outer.size > 0 and (_mean_gray(outer) - _mean_gray(top_gray)) >= contrast_margin:
            contrast_hits += 1
    if bottom_gray.size > 0 and y + bh < gray.shape[0]:
        outer = gray[y + bh:min(gray.shape[0], y + bh + edge), x:x + bw]
        if outer.size > 0 and (_mean_gray(outer) - _mean_gray(bottom_gray)) >= contrast_margin:
            contrast_hits += 1
    if left_gray.size > 0 and x > 0:
        outer = gray[y:y + bh, max(0, x - edge):x]
        if outer.size > 0 and (_mean_gray(outer) - _mean_gray(left_gray)) >= contrast_margin:
            contrast_hits += 1
    if right_gray.size > 0 and x + bw < gray.shape[1]:
        outer = gray[y:y + bh, x + bw:min(gray.shape[1], x + bw + edge)]
        if outer.size > 0 and (_mean_gray(outer) - _mean_gray(right_gray)) >= contrast_margin:
            contrast_hits += 1

    return {
        "side_scores": side_scores,
        "strong_count": strong_count,
        "strong_three_avg": strong_three_avg,
        "center_dark_ratio": center_dark_ratio,
        "center_mean": center_mean,
        "contrast_hits": contrast_hits,
    }

def _stabilize_half_black_bbox(best_bbox, best_score, frame_diag):
    global _last_half_black_quad, _last_half_black_score, _half_black_confirm_frames, _half_black_miss_frames

    prev_bbox = _quad_to_bbox(_last_half_black_quad)
    prev_score = float(_last_half_black_score)

    if best_bbox is None:
        if prev_bbox is not None and _half_black_confirm_frames >= 2 and _half_black_miss_frames < 3:
            _half_black_miss_frames += 1
            return _last_half_black_quad
        _reset_half_black_state()
        return None

    cur_bbox = tuple(float(v) for v in best_bbox)
    if prev_bbox is not None:
        prev_center = np.array([(prev_bbox[0] + prev_bbox[2]) * 0.5, (prev_bbox[1] + prev_bbox[3]) * 0.5], dtype=np.float32)
        cur_center = np.array([(cur_bbox[0] + cur_bbox[2]) * 0.5, (cur_bbox[1] + cur_bbox[3]) * 0.5], dtype=np.float32)
        dist = float(np.linalg.norm(cur_center - prev_center))
        iou = _bbox_iou(prev_bbox, cur_bbox)
        if (
            _half_black_confirm_frames >= 2
            and dist > 0.18 * max(1.0, float(frame_diag))
            and iou < 0.06
            and best_score < max(prev_score * 1.35, 1.0)
        ):
            _half_black_miss_frames = min(3, _half_black_miss_frames + 1)
            return _last_half_black_quad

        if iou >= 0.12 or dist < 0.16 * max(1.0, float(frame_diag)):
            prev_weight = 0.62 if _half_black_confirm_frames >= 2 else 0.46
            if iou > 0.45:
                prev_weight += 0.10
            if dist < 0.05 * max(1.0, float(frame_diag)):
                prev_weight += 0.08
            cur_bbox = _blend_bbox(prev_bbox, cur_bbox, prev_weight)

    stabilized_bbox = tuple(int(round(v)) for v in cur_bbox)
    stabilized_quad = _bbox_to_quad(stabilized_bbox)
    _last_half_black_quad = stabilized_quad
    _last_half_black_score = float(best_score)
    _half_black_confirm_frames = min(8, _half_black_confirm_frames + 1)
    _half_black_miss_frames = 0
    return stabilized_quad

def _detect_half_black_rect(frame, side_hint=None):
    global _last_half_black_quad
    if frame is None or frame.size == 0:
        _reset_half_black_state()
        return None

    h, w = frame.shape[:2]
    if h < 8 or w < 8:
        _reset_half_black_state()
        return None

    frame_area = float(h * w)
    frame_diag = float(max(1.0, math.hypot(w, h)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        pass

    try:
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
    except Exception:
        pass

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    best_bbox = None
    best_score = -1.0
    prev_center = _quad_center(_last_half_black_quad)
    prev_bbox = _quad_to_bbox(_last_half_black_quad)

    for thr in (55, 70, 85, 100, 120):
        mask = cv2.inRange(gray, 0, thr)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if isinstance(contours_info, tuple) and len(contours_info) == 3:
            _, contours, _ = contours_info
        else:
            contours, _ = contours_info

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            x, y, bw, bh = _tighten_mask_bbox(mask, x, y, bw, bh)
            bbox_area = float(bw * bh)
            if bw < 18 or bh < 18:
                continue
            if bbox_area < frame_area * 0.010 or bbox_area > frame_area * 0.45:
                continue

            if bw > w * 0.82 or bh > h * 0.82:
                continue

            fill_ratio = float(cv2.countNonZero(mask[y:y + bh, x:x + bw])) / max(1.0, bbox_area)
            if fill_ratio < 0.05 or fill_ratio > 0.42:
                continue

            mean_dark = 255.0 - float(np.mean(gray[y:y + bh, x:x + bw]))
            if mean_dark < 35.0:
                continue

            aspect = max(float(bw) / max(1.0, float(bh)), float(bh) / max(1.0, float(bw)))
            if aspect > 4.5:
                continue

            touch_margin = 6
            expected_edge_gap = min(float(max(0, x)), float(max(0, w - (x + bw)))) / max(1.0, float(w))
            near_expected_edge = False
            if side_hint == "left":
                expected_edge_gap = float(max(0, w - (x + bw))) / max(1.0, float(w))
                near_expected_edge = x + bw >= w - max(touch_margin + 2, int(round(w * 0.12)))
            elif side_hint == "right":
                expected_edge_gap = float(max(0, x)) / max(1.0, float(w))
                near_expected_edge = x <= max(touch_margin + 2, int(round(w * 0.12)))
            touch_count = int(x <= touch_margin) + int(y <= touch_margin)
            touch_count += int(x + bw >= w - touch_margin) + int(y + bh >= h - touch_margin)
            if touch_count >= 3:
                continue
            if touch_count >= 2 and not near_expected_edge:
                continue

            inner_margin = max(3, int(round(min(bw, bh) * 0.18)))
            ix0 = x + inner_margin
            iy0 = y + inner_margin
            ix1 = x + bw - inner_margin
            iy1 = y + bh - inner_margin
            center_fill = 0.0
            ring_fill = fill_ratio
            if ix1 > ix0 and iy1 > iy0:
                inner_area = float((ix1 - ix0) * (iy1 - iy0))
                inner_dark = float(cv2.countNonZero(mask[iy0:iy1, ix0:ix1]))
                center_fill = inner_dark / max(1.0, inner_area)
                ring_area = max(1.0, bbox_area - inner_area)
                ring_fill = max(0.0, float(cv2.countNonZero(mask[y:y + bh, x:x + bw])) - inner_dark) / ring_area
                max_center_fill = 0.24 if near_expected_edge else 0.18
                min_ring_fill = 0.08 if near_expected_edge else 0.10
                if center_fill > max_center_fill:
                    continue
                if ring_fill < min_ring_fill:
                    continue

            signature = _measure_half_black_signature(gray, mask, x, y, bw, bh)
            if signature is None:
                continue
            projection = _measure_partial_frame_projection(mask, x, y, bw, bh, side_hint=side_hint)
            if projection is None:
                continue
            side_scores = signature["side_scores"]
            top_bottom_support = max(side_scores["top"], side_scores["bottom"])
            lateral_support = max(side_scores["left"], side_scores["right"])
            expected_side_support = lateral_support
            if side_hint == "left":
                expected_side_support = side_scores["right"]
            elif side_hint == "right":
                expected_side_support = side_scores["left"]

            strict_ok = (
                signature["strong_count"] >= 3
                and signature["strong_three_avg"] >= 0.50
                and top_bottom_support >= 0.45
                and lateral_support >= 0.40
                and not (signature["center_dark_ratio"] > 0.12 and signature["center_mean"] < 165.0)
                and not (signature["contrast_hits"] < 2 and signature["strong_three_avg"] < 0.62)
            )
            relaxed_ok = (
                near_expected_edge
                and signature["strong_count"] >= 2
                and signature["strong_three_avg"] >= 0.38
                and top_bottom_support >= 0.32
                and expected_side_support >= 0.22
                and signature["center_dark_ratio"] <= 0.22
                and signature["center_mean"] >= 150.0
                and (signature["contrast_hits"] >= 1 or ring_fill >= 0.14)
            )
            projection_ok = (
                near_expected_edge
                and projection["expected_peak"] >= 0.20
                and max(projection["top_peak"], projection["bottom_peak"]) >= 0.18
                and projection["row_span"] >= 0.48
                and projection["col_span"] >= 0.34
                and (
                    (projection["top_peak"] >= 0.18 and projection["bottom_peak"] >= 0.14)
                    or projection["far_peak"] >= 0.12
                )
                and signature["center_mean"] >= 145.0
            )
            if not (strict_ok or relaxed_ok or projection_ok):
                continue

            center_x_ratio = float(x + bw * 0.5) / max(1.0, float(w))
            side_bonus = 1.0
            if side_hint == "left":
                side_bonus += max(0.0, center_x_ratio - 0.5) * 0.18
                side_bonus += max(0.0, 0.22 - expected_edge_gap) * 1.20
            elif side_hint == "right":
                side_bonus += max(0.0, 0.5 - center_x_ratio) * 0.18
                side_bonus += max(0.0, 0.22 - expected_edge_gap) * 1.20
            if relaxed_ok:
                side_bonus *= 1.08
            if projection_ok:
                side_bonus *= 1.12

            track_bonus = 1.0
            cur_center = np.array([x + bw * 0.5, y + bh * 0.5], dtype=np.float32)
            if prev_center is not None:
                dist = float(np.linalg.norm(cur_center - prev_center))
                track_bonus = 0.35 + 0.65 * max(0.0, 1.0 - dist / (0.55 * frame_diag))

            cur_bbox = (float(x), float(y), float(x + bw), float(y + bh))
            overlap_bonus = 1.0
            size_bonus = 1.0
            if prev_bbox is not None:
                overlap_bonus = 0.82 + 0.18 * _bbox_iou(prev_bbox, cur_bbox)
                prev_area = max(1.0, float((prev_bbox[2] - prev_bbox[0]) * (prev_bbox[3] - prev_bbox[1])))
                area_ratio = min(prev_area, bbox_area) / max(prev_area, bbox_area)
                size_bonus = 0.80 + 0.20 * area_ratio

            support_bonus = 0.78 + 0.42 * signature["strong_three_avg"] + 0.05 * float(signature["strong_count"])
            contrast_bonus = 0.92 + 0.04 * float(signature["contrast_hits"])
            projection_bonus = 0.88 + 0.14 * projection["row_span"] + 0.12 * projection["col_span"]
            projection_bonus += 0.10 * min(1.0, projection["expected_peak"])
            score = bbox_area * (0.5 + mean_dark / 255.0) * side_bonus * (1.15 - min(fill_ratio, 0.35))
            score *= track_bonus * overlap_bonus * size_bonus * support_bonus * contrast_bonus * projection_bonus
            if score > best_score:
                best_score = score
                best_bbox = (int(x), int(y), int(x + bw), int(y + bh))

    return _stabilize_half_black_bbox(best_bbox, best_score, frame_diag)

def detect_squares(frame, min_area=800, max_area=30000, yolo_enabled=True):
    global _detection_method
    _detection_method = 'none'

    if yolo_enabled and _yolo_detector is not None:
        try:
            yolo_boxes = _yolo_detector.detect(frame)
        except Exception:
            yolo_boxes = []
            try:
                _yolo_detector.last_boxes = []
                _yolo_detector.last_best = None
            except Exception:
                pass
        if yolo_boxes:
            best = max(yolo_boxes, key=lambda b: float(b[4]) if len(b) > 4 else 0.0)
            try:
                _yolo_detector.last_best = best
            except Exception:
                pass
            x1, y1, x2, y2, conf, cls = best
            outer = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            _reset_half_black_state()
            _detection_method = 'yolo'
            return outer, None
        else:
            try:
                _yolo_detector.last_best = None
            except Exception:
                pass

    h, w = frame.shape[:2]
    frame_area = float(h * w)
    if min_area == 800 and max_area == 30000:
        min_area = max(min_area, int(frame_area * 0.0008))
        max_area = max(max_area, int(frame_area * 0.50))
        if max_area <= min_area:
            max_area = min_area * 10

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _find_quads(processed_img):
        contours_info = cv2.findContours(processed_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if isinstance(contours_info, tuple) and len(contours_info) == 3:
            _, contours, hierarchy = contours_info
        else:
            contours, hierarchy = contours_info
        outer_local, inner_local = None, None
        if contours and hierarchy is not None:
            hierarchy = hierarchy[0]
            for i, cnt in enumerate(contours):
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                if len(approx) == 4 and _is_valid_quad(approx):
                    if not _is_rect_like(cnt):
                        continue
                    if not _contour_is_dark(gray, cnt):
                        continue
                    pts = _sort_points_clockwise(approx.reshape(4, 2))
                    parent = hierarchy[i][3] if i < len(hierarchy) else -1
                    if parent == -1:
                        outer_local = pts
                    else:
                        inner_local = pts
        return outer_local, inner_local

    outer, inner = _find_quads(_preprocess_thresh(frame))
    if outer is not None or inner is not None:
        _reset_half_black_state()
        _detection_method = 'opencv'
        return outer, inner

    outer2, inner2 = _find_quads(_preprocess_edges(frame))
    if outer2 is not None or inner2 is not None:
        _reset_half_black_state()
        _detection_method = 'opencv'
        return outer2, inner2

    half_quad = _detect_half_black_rect(frame, side_hint="right")
    if half_quad is not None:
        _detection_method = 'opencv-half-black'
        return half_quad, None

    _detection_method = 'none'
    return None, None

def annotate_frame(frame, yolo_enabled=False):
    if frame is None:
        return None
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    outer_pts, inner_pts = detect_squares(annotated, yolo_enabled=yolo_enabled)

    if yolo_enabled:
        try:
            best = getattr(_yolo_detector, 'last_best', None) if _yolo_detector else None
            if best is not None and len(best) >= 6:
                x1, y1, x2, y2, conf, cls = best
                x1, y1 = int(max(0, min(w - 1, x1))), int(max(0, min(h - 1, y1)))
                x2, y2 = int(max(0, min(w - 1, x2))), int(max(0, min(h - 1, y2)))
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2, cv2.LINE_AA)
                    label = f"YOLO cls:{int(cls)} conf:{float(conf):.2f}"
                    ty = y1 - 8 if y1 - 8 > 10 else y1 + 18
                    cv2.putText(annotated, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    try:
        method_name = str(get_detection_method() or "").lower()
        blue, yellow = (255, 0, 0), (0, 255, 255)
        if outer_pts is not None:
            outer_poly = outer_pts.astype(np.int32)
            if "half-black" in method_name:
                cv2.polylines(annotated, [outer_poly], True, (255, 255, 255), 5, cv2.LINE_AA)
                cv2.polylines(annotated, [outer_poly], True, (0, 0, 0), 3, cv2.LINE_AA)
            else:
                cv2.polylines(annotated, [outer_poly], True, blue, 2, cv2.LINE_AA)
        if inner_pts is not None:
            cv2.polylines(annotated, [inner_pts.astype(np.int32)], True, blue, 2, cv2.LINE_AA)
        pts_for_center = outer_pts if outer_pts is not None else inner_pts
        if pts_for_center is not None:
            cx_cy = np.mean(pts_for_center, axis=0)
            cx_i, cy_i = int(round(cx_cy[0])), int(round(cx_cy[1]))
            cx_i, cy_i = max(0, min(w - 1, cx_i)), max(0, min(h - 1, cy_i))
            cv2.circle(annotated, (cx_i, cy_i), 4, yellow, -1, cv2.LINE_AA)
    except Exception:
        pass

    return annotated
