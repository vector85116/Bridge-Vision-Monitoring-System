# -*- coding: utf-8 -*-
"""Detect the vertical gap between two dark horizontal bars."""

import cv2
import numpy as np


_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))


def clone_measurement(measurement):
    if measurement is None:
        return None

    cloned = {}
    for key, value in measurement.items():
        if isinstance(value, dict):
            cloned[key] = dict(value)
        elif isinstance(value, (list, tuple)):
            cloned[key] = tuple(value)
        else:
            cloned[key] = value
    return cloned


def _blend_rect(prev_rect, cur_rect, alpha):
    if prev_rect is None:
        return tuple(cur_rect)
    if cur_rect is None:
        return tuple(prev_rect)
    return tuple(
        int(round((1.0 - alpha) * float(prev_v) + alpha * float(cur_v)))
        for prev_v, cur_v in zip(prev_rect, cur_rect)
    )


def blend_measurements(prev_measurement, cur_measurement, alpha=0.38):
    if prev_measurement is None:
        return clone_measurement(cur_measurement)
    if cur_measurement is None:
        return clone_measurement(prev_measurement)

    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = clone_measurement(cur_measurement)
    blended["upper_rect"] = _blend_rect(prev_measurement.get("upper_rect"), cur_measurement.get("upper_rect"), alpha)
    blended["lower_rect"] = _blend_rect(prev_measurement.get("lower_rect"), cur_measurement.get("lower_rect"), alpha)

    upper_rect = blended.get("upper_rect")
    lower_rect = blended.get("lower_rect")
    if upper_rect is not None:
        blended["upper_line_y"] = int(upper_rect[3] - 1)
    if lower_rect is not None:
        blended["lower_line_y"] = int(lower_rect[1])

    cur_ref_x = float(cur_measurement.get("reference_x", 0.0))
    prev_ref_x = float(prev_measurement.get("reference_x", cur_ref_x))
    blended["reference_x"] = int(round((1.0 - alpha) * prev_ref_x + alpha * cur_ref_x))

    cur_gap = float(cur_measurement.get("gap_px", 0.0))
    prev_gap = float(prev_measurement.get("gap_px", cur_gap))
    blended["gap_px"] = (1.0 - alpha) * prev_gap + alpha * cur_gap

    cur_center_gap = float(cur_measurement.get("center_gap_px", cur_gap))
    prev_center_gap = float(prev_measurement.get("center_gap_px", cur_center_gap))
    blended["center_gap_px"] = (1.0 - alpha) * prev_center_gap + alpha * cur_center_gap
    return blended


def _enhance_gray(gray):
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        pass

    try:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
        gray = cv2.addWeighted(gray, 1.18, blur, -0.18, 0)
    except Exception:
        pass

    return gray


def _refine_box(mask, x, y, w, h):
    roi = mask[y:y + h, x:x + w]
    if roi.size == 0:
        return None

    row_support = np.mean(roi > 0, axis=1)
    col_support = np.mean(roi > 0, axis=0)
    active_rows = np.where(row_support >= 0.25)[0]
    active_cols = np.where(col_support >= 0.12)[0]
    if active_rows.size == 0 or active_cols.size == 0:
        return None

    y1 = int(y + active_rows[0])
    y2 = int(y + active_rows[-1] + 1)
    x1 = int(x + active_cols[0])
    x2 = int(x + active_cols[-1] + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _bbox_iou(rect_a, rect_b):
    if rect_a is None or rect_b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, ax2 - ax1) * max(1, ay2 - ay1))
    area_b = float(max(1, bx2 - bx1) * max(1, by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)


def _rect_temporal_score(rect, prev_rect, frame_w, frame_h):
    if rect is None or prev_rect is None:
        return 0.5

    iou = _bbox_iou(rect, prev_rect)
    rcx = float(rect[0] + rect[2]) * 0.5
    rcy = float(rect[1] + rect[3]) * 0.5
    pcx = float(prev_rect[0] + prev_rect[2]) * 0.5
    pcy = float(prev_rect[1] + prev_rect[3]) * 0.5
    diag = max(1.0, float(np.hypot(frame_w, frame_h)))
    center_dist = float(np.hypot(rcx - pcx, rcy - pcy))
    center_score = float(np.clip(1.0 - center_dist / (0.18 * diag), 0.0, 1.0))

    rect_w = float(max(1, rect[2] - rect[0]))
    rect_h = float(max(1, rect[3] - rect[1]))
    prev_w = float(max(1, prev_rect[2] - prev_rect[0]))
    prev_h = float(max(1, prev_rect[3] - prev_rect[1]))
    width_score = float(min(rect_w, prev_w) / max(rect_w, prev_w))
    height_score = float(min(rect_h, prev_h) / max(rect_h, prev_h))
    size_score = 0.6 * width_score + 0.4 * height_score
    return 0.45 * iou + 0.35 * center_score + 0.20 * size_score


def _collect_candidates(gray, frame_w, frame_h):
    frame_area = float(frame_w * frame_h)
    candidates = []

    for thr in (45, 60, 75, 90, 105):
        mask = cv2.inRange(gray, 0, thr)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)

        contours_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if isinstance(contours_info, tuple) and len(contours_info) == 3:
            _, contours, _ = contours_info
        else:
            contours, _ = contours_info

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < max(48, int(frame_w * 0.12)):
                continue
            if h < 6 or h > max(56, int(frame_h * 0.22)):
                continue
            if float(w * h) < frame_area * 0.003:
                continue

            rect = _refine_box(mask, x, y, w, h)
            if rect is None:
                continue

            x1, y1, x2, y2 = rect
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect = float(bw) / float(max(1, bh))
            if aspect < 2.2:
                continue

            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            fill_ratio = float(cv2.countNonZero(mask[y1:y2, x1:x2])) / float(max(1, bw * bh))
            if fill_ratio < 0.30:
                continue

            dark_score = 255.0 - float(np.mean(roi))
            if dark_score < 35.0:
                continue

            touch_count = int(x1 <= 3) + int(y1 <= 3)
            touch_count += int(x2 >= frame_w - 3) + int(y2 >= frame_h - 3)
            if touch_count >= 3:
                continue

            center_y = y1 + bh * 0.5
            if center_y < frame_h * 0.18 or center_y > frame_h * 0.94:
                continue

            score = float(bw * bh)
            score *= 0.55 + min(aspect, 12.0) / 12.0
            score *= 0.55 + min(dark_score, 160.0) / 160.0
            score *= 0.65 + min(fill_ratio, 0.85)
            candidates.append(
                {
                    "rect": (int(x1), int(y1), int(x2), int(y2)),
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "width": int(bw),
                    "height": int(bh),
                    "cx": float(x1 + x2) * 0.5,
                    "cy": float(y1 + y2) * 0.5,
                    "dark_score": float(dark_score),
                    "fill_ratio": float(fill_ratio),
                    "score": float(score),
                    "thr": int(thr),
                }
            )

    picked = []
    for cand in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if any(_bbox_iou(cand["rect"], prev["rect"]) > 0.65 for prev in picked):
            continue
        picked.append(cand)
        if len(picked) >= 8:
            break

    return picked


def measure_vertical_gap(frame, prev_measurement=None):
    if frame is None or getattr(frame, "size", 0) == 0:
        return None

    frame_h, frame_w = frame.shape[:2]
    if frame_h < 12 or frame_w < 12:
        return None

    prev_upper_rect = None
    prev_lower_rect = None
    prev_gap = None
    prev_ref_x = None
    if prev_measurement is not None:
        prev_upper_rect = prev_measurement.get("upper_rect")
        prev_lower_rect = prev_measurement.get("lower_rect")
        try:
            prev_gap = float(prev_measurement.get("gap_px", 0.0))
        except Exception:
            prev_gap = None
        try:
            prev_ref_x = float(prev_measurement.get("reference_x", 0.0))
        except Exception:
            prev_ref_x = None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = _enhance_gray(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    candidates = _collect_candidates(gray, frame_w, frame_h)
    if len(candidates) < 2:
        return None

    best_pair = None
    best_score = -1.0
    for upper in candidates:
        for lower in candidates:
            if lower["cy"] <= upper["cy"]:
                continue

            edge_gap = float(lower["y1"] - upper["y2"])
            if edge_gap < max(3.0, frame_h * 0.01) or edge_gap > frame_h * 0.55:
                continue

            overlap = max(0, min(upper["x2"], lower["x2"]) - max(upper["x1"], lower["x1"]))
            overlap_ratio = float(overlap) / max(1.0, float(min(upper["width"], lower["width"])))
            if overlap_ratio < 0.22:
                continue

            center_dx = abs(float(upper["cx"]) - float(lower["cx"])) / max(1.0, float(frame_w))
            width_ratio = float(min(upper["width"], lower["width"])) / max(1.0, float(max(upper["width"], lower["width"])))
            if width_ratio < 0.18:
                continue
            pair_score = float(upper["score"] + lower["score"])
            pair_score *= 0.70 + 0.45 * min(overlap_ratio, 1.0)
            pair_score *= 0.55 + 0.45 * width_ratio
            pair_score *= 1.05 - min(center_dx, 0.5) * 0.35
            pair_score *= 0.90 + 0.10 * min(float(lower["cy"]) / max(1.0, float(frame_h)), 1.0)

            if prev_measurement is not None:
                upper_track = _rect_temporal_score(upper["rect"], prev_upper_rect, frame_w, frame_h)
                lower_track = _rect_temporal_score(lower["rect"], prev_lower_rect, frame_w, frame_h)
                gap_track = 0.5
                if prev_gap is not None and prev_gap > 0:
                    gap_track = float(
                        np.clip(1.0 - abs(edge_gap - prev_gap) / max(8.0, prev_gap * 0.45), 0.0, 1.0)
                    )

                ref_track = 0.5
                if prev_ref_x is not None:
                    pair_ref_x = float(max(upper["x1"], lower["x1"]) + min(upper["x2"], lower["x2"])) * 0.5
                    ref_track = float(
                        np.clip(1.0 - abs(pair_ref_x - prev_ref_x) / max(12.0, frame_w * 0.18), 0.0, 1.0)
                    )

                temporal_score = 0.35 * upper_track + 0.35 * lower_track + 0.20 * gap_track + 0.10 * ref_track
                pair_score *= 0.72 + 0.58 * temporal_score
            if pair_score > best_score:
                best_score = pair_score
                best_pair = (upper, lower)

    if best_pair is None:
        return None

    upper, lower = best_pair
    line_x1 = int(max(upper["x1"], lower["x1"]))
    line_x2 = int(min(upper["x2"], lower["x2"]))
    if line_x2 - line_x1 < 20:
        line_x1 = int(min(upper["x1"], lower["x1"]))
        line_x2 = int(max(upper["x2"], lower["x2"]))
    reference_x = int(round((line_x1 + line_x2) * 0.5))
    upper_line_y = int(upper["y2"] - 1)
    lower_line_y = int(lower["y1"])
    gap_px = float(lower_line_y - upper_line_y)
    if gap_px <= 0:
        return None

    center_gap_px = float(lower["cy"] - upper["cy"])
    return {
        "upper_rect": tuple(upper["rect"]),
        "lower_rect": tuple(lower["rect"]),
        "line_x1": int(line_x1),
        "line_x2": int(line_x2),
        "reference_x": int(reference_x),
        "upper_line_y": int(upper_line_y),
        "lower_line_y": int(lower_line_y),
        "gap_px": float(gap_px),
        "center_gap_px": float(center_gap_px),
        "confidence": float(best_score / max(1.0, float(frame_w * frame_h))),
        "method": "dark-horizontal-bars",
    }


def draw_gap_measurement(frame, measurement, label="BAR GAP", mm_per_pixel=None):
    if frame is None or measurement is None:
        return frame

    upper_rect = measurement.get("upper_rect")
    lower_rect = measurement.get("lower_rect")
    if upper_rect is None or lower_rect is None:
        return frame

    ux1, uy1, ux2, uy2 = upper_rect
    lx1, ly1, lx2, ly2 = lower_rect
    line_x1 = int(measurement.get("line_x1", max(ux1, lx1)))
    line_x2 = int(measurement.get("line_x2", min(ux2, lx2)))
    reference_x = int(measurement.get("reference_x", (line_x1 + line_x2) // 2))
    upper_line_y = int(measurement.get("upper_line_y", uy2 - 1))
    lower_line_y = int(measurement.get("lower_line_y", ly1))
    gap_px = float(measurement.get("gap_px", lower_line_y - upper_line_y))

    cyan = (0, 200, 255)
    green = (64, 220, 128)
    white = (255, 255, 255)
    black = (0, 0, 0)

    cv2.rectangle(frame, (ux1, uy1), (ux2 - 1, uy2 - 1), green, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (lx1, ly1), (lx2 - 1, ly2 - 1), green, 2, cv2.LINE_AA)
    cv2.line(frame, (line_x1, upper_line_y), (line_x2, upper_line_y), cyan, 2, cv2.LINE_AA)
    cv2.line(frame, (line_x1, lower_line_y), (line_x2, lower_line_y), cyan, 2, cv2.LINE_AA)
    cv2.line(frame, (reference_x, upper_line_y), (reference_x, lower_line_y), white, 3, cv2.LINE_AA)
    cv2.line(frame, (reference_x, upper_line_y), (reference_x, lower_line_y), black, 1, cv2.LINE_AA)

    text = f"{label}: {gap_px:.1f}px"
    if mm_per_pixel is not None:
        try:
            gap_cm = (gap_px * float(mm_per_pixel)) / 10.0
            text += f" / {gap_cm:.2f}cm"
        except Exception:
            pass

    text_x = max(8, min(frame.shape[1] - 220, line_x1))
    text_y = max(26, min(frame.shape[0] - 12, upper_line_y - 10))
    cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, white, 3, cv2.LINE_AA)
    cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, cyan, 1, cv2.LINE_AA)
    return frame
