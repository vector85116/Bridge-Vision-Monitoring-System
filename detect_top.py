# -*- coding: utf-8 -*-
"""上方视场（top）的独立检测与标注逻辑。
修改此文件只影响上方视场，不影响其余三个视场。
"""

import cv2
import numpy as np
import math

from bar_gap_detector import blend_measurements, clone_measurement, draw_gap_measurement, measure_vertical_gap

# ---- 共享的 YOLO 检测器（由 main 注入） ----
_yolo_detector = None
_detection_method = 'none'
_last_selected_quad = None
_last_smooth_quad = None
_target_template = None
_last_template_similarity = None
_template_accept_threshold = 0.40
_last_gap_measurement = None
_gap_hold_frames = 0
_quad_hold_frames = 0

def init(yolo_detector):
    """由 main 调用，传入全局 yolo_detector 实例。"""
    global _yolo_detector
    _yolo_detector = yolo_detector

def get_detection_method():
    return _detection_method

def get_template_similarity_score():
    return _last_template_similarity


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

def _extract_quad_features(cnt, frame_area):
    area = float(cv2.contourArea(cnt))
    rect = cv2.minAreaRect(cnt)
    (_cx, _cy), (rw, rh), _ = rect
    short_edge = max(1.0, min(rw, rh))
    long_edge = max(rw, rh)
    aspect = float(long_edge / short_edge)
    rect_area = max(1.0, float(rw * rh))
    fill_ratio = float(np.clip(area / rect_area, 0.0, 3.0))
    area_ratio = float(np.clip(area / max(1.0, frame_area), 0.0, 1.0))
    return {
        "area_ratio": area_ratio,
        "aspect": aspect,
        "fill_ratio": fill_ratio,
    }

def _template_similarity(feat, templ):
    if templ is None:
        return 1.0
    da = abs(float(feat["area_ratio"]) - float(templ["area_ratio"]))
    ds = abs(float(feat["aspect"]) - float(templ["aspect"]))
    df = abs(float(feat["fill_ratio"]) - float(templ["fill_ratio"]))

    # 归一化差值，越小越相似
    sa = float(np.clip(1.0 - da / 0.12, 0.0, 1.0))
    ss = float(np.clip(1.0 - ds / 2.0, 0.0, 1.0))
    sf = float(np.clip(1.0 - df / 0.9, 0.0, 1.0))
    return 0.45 * sa + 0.35 * ss + 0.20 * sf

def capture_target_template(frame, yolo_enabled=False):
    """记录当前视场下最可靠目标的形状模板。"""
    global _target_template
    global _last_selected_quad

    if frame is None:
        return False, "当前无有效画面"

    outer, inner = detect_squares(frame, yolo_enabled=yolo_enabled)
    pts = outer if outer is not None else inner
    if pts is None:
        return False, "未检测到可记忆的目标"

    h, w = frame.shape[:2]
    frame_area = float(max(1, h * w))
    cnt = pts.astype(np.int32).reshape(-1, 1, 2)
    _target_template = _extract_quad_features(cnt, frame_area)
    _last_selected_quad = pts.astype(np.float32).copy()
    return True, (
        f"模板已记忆: area={_target_template['area_ratio']:.4f}, "
        f"aspect={_target_template['aspect']:.2f}, "
        f"fill={_target_template['fill_ratio']:.2f}"
    )

def clear_target_template():
    global _target_template
    global _last_template_similarity
    _target_template = None
    _last_template_similarity = None

# ---- 图像预处理 ----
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

# ---- 几何工具 ----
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

def _quad_geometry_ok(cnt):
    """过滤明显不可能的背景细长条。"""
    rect = cv2.minAreaRect(cnt)
    (_cx, _cy), (rw, rh), _ = rect
    if rw < 12 or rh < 12:
        return False
    short_edge = max(1.0, min(rw, rh))
    long_edge = max(rw, rh)
    aspect = long_edge / short_edge
    # 过于细长的目标通常是背景横梁/边线
    if aspect > 3.8:
        return False

    # 过滤过于稀薄/破碎的轮廓，降低背景碎片误检
    area = float(cv2.contourArea(cnt))
    rect_area = max(1.0, float(rw * rh))
    fill_ratio = area / rect_area
    if fill_ratio < 0.22:
        return False
    return True

def _quad_dark_score(gray, cnt):
    """暗度软评分（0~1），不再使用硬阈值一刀切。"""
    mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, thickness=-1)
    pixels = gray[mask > 0]
    if len(pixels) < 20:
        return 0.0
    mean_v = float(np.mean(pixels))
    # 越暗分越高；保留一定亮度容忍，减少漏检
    return float(np.clip((205.0 - mean_v) / 170.0, 0.0, 1.0))

def _quad_center(pts):
    q = np.array(pts, dtype=np.float32)
    return np.mean(q, axis=0)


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


# ---- 核心检测 ----
def detect_squares(frame, min_area=800, max_area=30000, yolo_enabled=True):
    """检测矩形，返回 (outer_points, inner_points)。"""
    global _detection_method
    global _last_selected_quad
    global _last_smooth_quad
    global _last_template_similarity
    global _quad_hold_frames
    _detection_method = 'none'
    _last_template_similarity = None

    # YOLO 优先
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
            _quad_hold_frames = 0
            smoothed_outer = _smooth_quad(outer)
            _last_selected_quad = smoothed_outer.copy()
            # 计算 YOLO 框对应的特征并保存相似度，便于侧边栏显示
            try:
                h, w = frame.shape[:2]
                frame_area = float(max(1, h * w))
                cnt = outer.astype(np.int32).reshape(-1, 1, 2)
                feat = _extract_quad_features(cnt, frame_area)
                sim = _template_similarity(feat, _target_template) if _target_template is not None else None
                _last_template_similarity = sim
            except Exception:
                _last_template_similarity = None
            return smoothed_outer, None
        else:
            try:
                _yolo_detector.last_best = None
            except Exception:
                pass

    # 传统方法回退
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
        candidates = []
        if contours and hierarchy is not None:
            hierarchy = hierarchy[0]
            prev_center = _quad_center(_last_selected_quad) if _last_selected_quad is not None else None
            frame_diag = max(1.0, float(math.hypot(w, h)))
            for i, cnt in enumerate(contours):
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                if len(approx) == 4 and _is_valid_quad(approx):
                    if not _quad_geometry_ok(cnt):
                        continue
                    dark_score = _quad_dark_score(gray, cnt)
                    # 极亮候选直接抑制
                    if dark_score < 0.05:
                        continue
                    pts = _sort_points_clockwise(approx.reshape(4, 2))
                    has_child = (hierarchy[i][2] >= 0) if i < len(hierarchy) else False
                    center = _quad_center(pts)
                    feat = _extract_quad_features(cnt, frame_area)
                    templ_sim = _template_similarity(feat, _target_template)
                    if _target_template is not None and templ_sim < 0.20:
                        continue
                    if prev_center is not None:
                        dist = float(np.linalg.norm(center - prev_center))
                        track_score = float(np.clip(1.0 - dist / (0.65 * frame_diag), 0.0, 1.0))
                    else:
                        track_score = 0.55

                    score = float(area)
                    score *= (1.2 if has_child else 1.0)
                    score *= (0.65 + 0.35 * dark_score)
                    score *= (0.45 + 0.55 * track_score)
                    score *= (0.35 + 0.65 * templ_sim)
                    candidates.append((score, pts, templ_sim))
        if not candidates:
            return None, None, None
        # top 只返回一个最可能框
        best = max(candidates, key=lambda x: x[0])
        best_pts = best[1]
        best_sim = best[2]

        # 当已记忆模板时，若最佳候选与模板相似度过低，则视为“没看到”。
        if _target_template is not None and (best_sim is None or float(best_sim) < float(_template_accept_threshold)):
            return None, None, best_sim
        return best_pts, None, best_sim

    # 阈值法
    outer, inner, sim = _find_quads(_preprocess_thresh(frame))
    if outer is not None or inner is not None:
        _detection_method = 'opencv'
        _quad_hold_frames = 0
        result = outer if outer is not None else inner
        smoothed_result = _smooth_quad(result)
        _last_selected_quad = smoothed_result.copy()
        _last_template_similarity = sim if _target_template is not None else None
        return smoothed_result, None

    # 边缘法兜底
    outer2, inner2, sim2 = _find_quads(_preprocess_edges(frame))
    if outer2 is not None or inner2 is not None:
        _detection_method = 'opencv'
        _quad_hold_frames = 0
        result = outer2 if outer2 is not None else inner2
        smoothed_result = _smooth_quad(result)
        _last_selected_quad = smoothed_result.copy()
        _last_template_similarity = sim2 if _target_template is not None else None
        return smoothed_result, None

    if _last_smooth_quad is not None and _quad_hold_frames < 2:
        _quad_hold_frames += 1
        _detection_method = 'opencv-hold'
        _last_selected_quad = _last_smooth_quad.copy()
        return _last_smooth_quad.copy(), None

    _detection_method = 'none'
    _last_smooth_quad = None
    _last_selected_quad = None
    _quad_hold_frames = 0
    return None, None

# ---- 标注 ----
def annotate_frame(frame, yolo_enabled=False):
    """对帧运行检测并绘制标注，返回标注后的帧副本。"""
    if frame is None:
        return None
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    outer_pts, inner_pts = detect_squares(annotated, yolo_enabled=yolo_enabled)
    gap_measurement = measure_bar_gap(frame, smooth=True)

    # YOLO 框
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

    # 轮廓与中心点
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
            draw_gap_measurement(annotated, gap_measurement, label="TOP GAP")
    except Exception:
        pass

    return annotated
