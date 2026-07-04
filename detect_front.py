# -*- coding: utf-8 -*-
"""前方视场（front）的独立检测与标注逻辑。

基于 detect_top.py 完整逻辑复用，额外增加：
1) 黑色矩形优先检测（针对倾斜黑色方框标靶）
2) EMA 平滑抑制跳动
"""

import cv2
import numpy as np
import math

from bar_gap_detector import blend_measurements, clone_measurement, draw_gap_measurement, measure_vertical_gap

_yolo_detector = None
_detection_method = 'none'
_last_smooth_quad = None
_last_gap_measurement = None
_gap_hold_frames = 0

def init(yolo_detector):
    global _yolo_detector
    _yolo_detector = yolo_detector

def get_detection_method():
    return _detection_method


def clear_gap_measurement():
    global _last_gap_measurement
    global _gap_hold_frames
    _last_gap_measurement = None
    _gap_hold_frames = 0


def get_gap_measurement():
    return clone_measurement(_last_gap_measurement)


def measure_bar_gap(frame, smooth=True):
    global _last_gap_measurement
    global _gap_hold_frames

    measurement = measure_vertical_gap(frame, prev_measurement=_last_gap_measurement)
    if measurement is None:
        if _last_gap_measurement is not None and _gap_hold_frames < 2:
            _gap_hold_frames += 1
            return clone_measurement(_last_gap_measurement)
        clear_gap_measurement()
        return None

    _gap_hold_frames = 0
    if smooth and _last_gap_measurement is not None:
        measurement = blend_measurements(_last_gap_measurement, measurement, alpha=0.36)
    _last_gap_measurement = clone_measurement(measurement)
    return clone_measurement(_last_gap_measurement)

# ---- 图像预处理（与 top 一致） ----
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

# ---- 几何工具（与 top 一致） ----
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

# ---- EMA 平滑 ----
def _smooth_quad(quad, alpha=0.30):
    global _last_smooth_quad
    if quad is None:
        _last_smooth_quad = None
        return None
    q = np.array(quad, dtype=np.float32)
    if _last_smooth_quad is None:
        _last_smooth_quad = q.copy()
        return q
    prev = _last_smooth_quad
    shift = float(np.max(np.abs(q - prev)))
    span = max(float(q[:, 0].max() - q[:, 0].min()),
               float(q[:, 1].max() - q[:, 1].min()), 1.0)
    if shift > span * 1.5:
        _last_smooth_quad = q.copy()
        return q
    smoothed = (1.0 - alpha) * prev + alpha * q
    _last_smooth_quad = smoothed.copy()
    return smoothed

def _quad_center(quad):
    if quad is None:
        return None
    q = np.array(quad, dtype=np.float32)
    return np.mean(q, axis=0)

# ---- 黑色矩形专用检测（front 独有增强） ----
def _contour_is_dark(gray, cnt, dark_threshold=100):
    """验证轮廓边缘像素确实是暗色/黑色。"""
    mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, thickness=3)
    pixels = gray[mask > 0]
    if len(pixels) < 10:
        return False
    return float(np.mean(pixels)) < dark_threshold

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

def _detect_black_rect(frame):
    """专门检测黑色矩形框（如绿板上的黑色方框）。"""
    h, w = frame.shape[:2]
    frame_area = float(h * w)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    candidates = []
    for thr in [70, 90, 110]:
        mask = cv2.inRange(gray, 0, thr)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel, iterations=1)

        cnts_info = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if isinstance(cnts_info, tuple) and len(cnts_info) == 3:
            _, contours, hierarchy = cnts_info
        else:
            contours, hierarchy = cnts_info

        if not contours or hierarchy is None:
            continue
        hier = hierarchy[0]

        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.005 or area > frame_area * 0.45:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) != 4:
                continue
            if not _is_valid_quad(approx):
                continue

            # 验证轮廓确实是黑色
            if not _contour_is_dark(gray, cnt, dark_threshold=thr + 15):
                continue

            # 长宽比约束
            rect = cv2.minAreaRect(cnt)
            (_cx, _cy), (rw, rh), _ = rect
            if rw < 15 or rh < 15:
                continue
            aspect = max(rw, rh) / max(1.0, min(rw, rh))
            if aspect > 3.5:
                continue

            pts = _sort_points_clockwise(approx.reshape(4, 2))
            has_child = (hier[i][2] >= 0)
            bonus = 1.5 if has_child else 1.0
            score = area * bonus
            candidates.append((score, pts))

    if not candidates:
        return None

    # 使用历史平滑框中心进行时序约束，优先选择位置连续的候选，减少跳变。
    prev_c = _quad_center(_last_smooth_quad)
    if prev_c is not None:
        ranked = []
        for score, pts in candidates:
            c = _quad_center(pts)
            dist = float(np.linalg.norm(c - prev_c)) if c is not None else 1e9
            ranked.append((score / (1.0 + 0.02 * dist), pts))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked[0][1]

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

# ---- 核心检测 ----
def detect_squares(frame, min_area=800, max_area=30000, yolo_enabled=True):
    global _detection_method
    global _last_smooth_quad
    _detection_method = 'none'

    # 1) YOLO 优先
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
            _detection_method = 'yolo'
            return _smooth_quad(outer), None
        else:
            try:
                _yolo_detector.last_best = None
            except Exception:
                pass

    # 2) 黑色矩形优先（front 特有）
    black_quad = _detect_black_rect(frame)
    if black_quad is not None:
        _detection_method = 'opencv-black-rect'
        return _smooth_quad(black_quad), None

    # 3) 通用四边形回退（与 top 一致）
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
                    if not _contour_is_dark(gray, cnt, dark_threshold=115):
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
        _detection_method = 'opencv'
        result = outer if outer is not None else inner
        return _smooth_quad(result), None

    outer2, inner2 = _find_quads(_preprocess_edges(frame))
    if outer2 is not None or inner2 is not None:
        _detection_method = 'opencv'
        result = outer2 if outer2 is not None else inner2
        return _smooth_quad(result), None

    # 连续丢失后清空
    _last_smooth_quad = None
    _detection_method = 'none'
    return None, None

# ---- 标注 ----
def annotate_frame(frame, yolo_enabled=False):
    if frame is None:
        return None
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    outer_pts, inner_pts = detect_squares(annotated, yolo_enabled=yolo_enabled)
    gap_measurement = measure_bar_gap(frame, smooth=True)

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
        blue, yellow = (255, 0, 0), (0, 255, 255)
        if outer_pts is not None:
            cv2.polylines(annotated, [outer_pts.astype(np.int32)], True, blue, 2, cv2.LINE_AA)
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

    try:
        if gap_measurement is not None:
            draw_gap_measurement(annotated, gap_measurement, label="FRONT GAP")
    except Exception:
        pass

    return annotated
