from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from .models import Point2D


@dataclass
class BarDetection:
    cx: float
    cy: float
    plate_r: Optional[float]
    score: float
    method: str


def _detect_bumper_plate_dt(
    gray: np.ndarray,
    roi_box: tuple[int, int, int, int],
    torso_px: float,
) -> Optional[BarDetection]:
    """Detect dark circular bumper plate via hole-filled distance transform + metallic hub."""
    x1, y1, x2, y2 = roi_box
    if x2 - x1 < 30 or y2 - y1 < 30:
        return None
    roi = gray[y1:y2, x1:x2]
    dark = (roi < 65).astype(np.uint8)

    # Fill enclosed bright holes (the metallic barbell endcap/sleeve inside the plate)
    inv = (1 - dark).astype(np.uint8) * 255
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(inv)
    max_hole_area = max(400.0, (0.28 * torso_px) ** 2)
    filled = dark.copy()
    for k in range(1, n_lbl):
        # Skip components touching the ROI border (background)
        bx, by, bw, bh, area = stats[k]
        touches_border = bx == 0 or by == 0 or (bx + bw) >= roi.shape[1] or (by + bh) >= roi.shape[0]
        if not touches_border and area < max_hole_area:
            filled[lbl == k] = 1

    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    _, max_r, _, max_loc = cv2.minMaxLoc(dist)

    min_r = max(16.0, 0.22 * torso_px)
    max_allowed_r = max(min_r + 12.0, 0.90 * torso_px)
    if not (min_r <= max_r <= max_allowed_r):
        return None

    pcx = x1 + max_loc[0]
    pcy = y1 + max_loc[1]

    # Refine to the bright metallic barbell sleeve closest to the plate center
    hr = max(8, int(round(max_r * 0.22)))
    hx1, hy1 = max(0, pcx - hr), max(0, pcy - hr)
    hx2, hy2 = min(gray.shape[1], pcx + hr), min(gray.shape[0], pcy + hr)
    final_cx, final_cy = float(pcx), float(pcy)
    hub_bonus = 0.0

    if hx2 > hx1 + 6 and hy2 > hy1 + 6:
        sub = gray[hy1:hy2, hx1:hx2]
        bright = (sub > 115).astype(np.uint8)
        nb, blbl, bstats, bcent = cv2.connectedComponentsWithStats(bright)
        best_comp = None
        best_dist = 1e9
        scx, scy = pcx - hx1, pcy - hy1
        for k in range(1, nb):
            area = bstats[k, cv2.CC_STAT_AREA]
            if area < 12:
                continue
            cx_k, cy_k = bcent[k]
            d = float(np.hypot(cx_k - scx, cy_k - scy))
            if d < max_r * 0.16 and d < best_dist:
                best_dist = d
                best_comp = (cx_k, cy_k)
        if best_comp is not None:
            final_cx = hx1 + float(best_comp[0])
            final_cy = hy1 + float(best_comp[1])
            hub_bonus = 0.25

    conf = min(0.96, 0.65 + hub_bonus)
    return BarDetection(
        cx=final_cx,
        cy=final_cy,
        plate_r=float(max_r),
        score=conf,
        method="bumper_dt",
    )


def _detect_hough_circle(
    gray: np.ndarray,
    roi_box: tuple[int, int, int, int],
    torso_px: float,
) -> Optional[BarDetection]:
    """Fallback circle detector for lighter/iron plates or bare barbell sleeves."""
    x1, y1, x2, y2 = roi_box
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None
    roi = gray[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(roi, (5, 5), 1.2)
    min_hr = max(6, int(round(0.05 * torso_px)))
    max_hr = max(min_hr + 8, int(round(0.60 * torso_px)))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(16, int(round(0.2 * torso_px))),
        param1=90,
        param2=30,
        minRadius=min_hr,
        maxRadius=max_hr,
    )
    if circles is None or len(circles[0]) == 0:
        return None

    rcx, rcy = roi.shape[1] * 0.5, roi.shape[0] * 0.55
    best_c = min(circles[0][:6], key=lambda c: float(np.hypot(c[0] - rcx, c[1] - rcy)))
    cx, cy, cr = best_c
    return BarDetection(
        cx=x1 + float(cx),
        cy=y1 + float(cy),
        plate_r=float(cr) if cr >= 0.22 * torso_px else None,
        score=0.62,
        method="hough",
    )


def track_barbell(
    frames_bgr: list[np.ndarray],
    shoulder_px: list[Optional[tuple[float, float]]],
    torso_px_list: list[Optional[float]],
) -> tuple[list[Optional[Point2D]], Optional[float]]:
    """Detect and track the barbell across sampled frames with explicit occlusion handling."""
    n = len(frames_bgr)
    if n == 0:
        return [], None

    h, w = frames_bgr[0].shape[:2]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    valid_torsos = [t for t in torso_px_list if t is not None and t > 20]
    med_torso = float(np.median(valid_torsos)) if valid_torsos else h * 0.22

    # First pass: try per-frame bumper-plate distance transform inside shoulder ROI
    dt_dets: list[Optional[BarDetection]] = [None] * n
    dt_count = 0
    for i in range(n):
        if shoulder_px[i] is None:
            continue
        sx, sy = shoulder_px[i]  # type: ignore[misc]
        roi = (
            max(0, int(round(sx - 0.85 * med_torso))),
            max(0, int(round(sy - 1.05 * med_torso))),
            min(w, int(round(sx + 0.85 * med_torso))),
            min(h, int(round(sy + 0.50 * med_torso))),
        )
        det = _detect_bumper_plate_dt(grays[i], roi, med_torso)
        if det is not None:
            dt_dets[i] = det
            dt_count += 1

    # If bumper-plate detector succeeded on >= 40% of frames, use it with temporal continuity filtering!
    if dt_count >= max(3, int(n * 0.40)):
        plate_radii = [d.plate_r for d in dt_dets if d is not None and d.plate_r is not None]
        med_plate_r_px = float(np.median(plate_radii)) if plate_radii else None
        med_plate_r_norm = (med_plate_r_px / w) if med_plate_r_px else None

        # Reject isolated single-frame outliers vs median shoulder-relative offset
        rel_dx = [
            dt_dets[i].cx - shoulder_px[i][0]  # type: ignore[union-attr, index]
            for i in range(n)
            if dt_dets[i] is not None and shoulder_px[i] is not None
        ]
        rel_dy = [
            dt_dets[i].cy - shoulder_px[i][1]  # type: ignore[union-attr, index]
            for i in range(n)
            if dt_dets[i] is not None and shoulder_px[i] is not None
        ]
        med_dx = float(np.median(rel_dx)) if rel_dx else 0.0
        med_dy = float(np.median(rel_dy)) if rel_dy else 0.0

        out: list[Optional[Point2D]] = []
        for i in range(n):
            det = dt_dets[i]
            sh = shoulder_px[i]
            if det is not None:
                # Sanity check against shoulder offset if available
                if sh is not None and np.hypot((det.cx - sh[0]) - med_dx, (det.cy - sh[1]) - med_dy) > 0.48 * med_torso:
                    det = None

            if det is not None:
                out.append(
                    Point2D(
                        x=round(det.cx / w, 5),
                        y=round(det.cy / h, 5),
                        confidence=round(det.score, 3),
                        status="observed",
                        source="bar_tracker_plate_dt",
                        note="Directly tracked barbell hub inside bumper plate",
                    )
                )
            elif sh is not None:
                out.append(
                    Point2D(
                        x=round(float(np.clip((sh[0] + med_dx) / w, 0, 1)), 5),
                        y=round(float(np.clip((sh[1] + med_dy) / h, 0, 1)), 5),
                        confidence=0.38,
                        status="estimated",
                        source="bar_tracker_shoulder_fallback",
                        note="Estimated from shoulder offset during brief plate tracking miss",
                    )
                )
            else:
                out.append(None)

        # Suppress isolated 1-frame detection spikes (if frame i jumps > 0.03*h from neighbor midpoint)
        for i in range(1, len(out) - 1):
            p_prev, p_cur, p_next = out[i - 1], out[i], out[i + 1]
            if p_prev and p_cur and p_next:
                mid_x = 0.5 * (p_prev.x + p_next.x)
                mid_y = 0.5 * (p_prev.y + p_next.y)
                if np.hypot(p_cur.x - mid_x, p_cur.y - mid_y) > 0.025:
                    out[i] = Point2D(
                        x=round(mid_x, 5),
                        y=round(mid_y, 5),
                        confidence=0.45,
                        status="estimated",
                        source="bar_tracker_spike_interp",
                        note="Interpolated across isolated 1-frame detection spike",
                    )
        return out, med_plate_r_norm

    # Fallback Strategy: HoughCircles + Bidirectional Forward-Backward Lucas-Kanade Optical Flow
    probe_indices = [i for i in np.linspace(0, n - 1, min(12, n), dtype=int) if shoulder_px[i] is not None]
    detections: dict[int, BarDetection] = {}
    for idx in probe_indices:
        sx, sy = shoulder_px[idx]  # type: ignore[misc]
        roi = (
            max(0, int(round(sx - 0.75 * med_torso))),
            max(0, int(round(sy - 0.95 * med_torso))),
            min(w, int(round(sx + 0.75 * med_torso))),
            min(h, int(round(sy + 0.45 * med_torso))),
        )
        det = _detect_hough_circle(grays[idx], roi, med_torso)
        if det is not None:
            detections[idx] = det

    if len(detections) < 2:
        return [None] * n, None

    rel_offsets = {
        idx: (det.cx - shoulder_px[idx][0], det.cy - shoulder_px[idx][1])  # type: ignore[index]
        for idx, det in detections.items()
    }
    med_dx = float(np.median([v[0] for v in rel_offsets.values()]))
    med_dy = float(np.median([v[1] for v in rel_offsets.values()]))

    anchor_idx = max(
        detections.keys(),
        key=lambda i: detections[i].score
        - 0.005 * np.hypot(rel_offsets[i][0] - med_dx, rel_offsets[i][1] - med_dy),
    )
    anchor_det = detections[anchor_idx]
    plate_radii = [d.plate_r for d in detections.values() if d.plate_r is not None]
    med_plate_r_norm = (float(np.median(plate_radii)) / w) if plate_radii else None

    patch_r = max(14, int(round(0.08 * med_torso)))
    ax, ay = int(round(anchor_det.cx)), int(round(anchor_det.cy))
    if ax - patch_r < 0 or ax + patch_r >= w or ay - patch_r < 0 or ay + patch_r >= h:
        patch_r = max(8, min(ax, w - 1 - ax, ay, h - 1 - ay))
    anchor_tmpl = grays[anchor_idx][ay - patch_r : ay + patch_r + 1, ax - patch_r : ax + patch_r + 1]

    tracked_px: list[Optional[tuple[float, float, float, str]]] = [None] * n
    tracked_px[anchor_idx] = (anchor_det.cx, anchor_det.cy, anchor_det.score, "observed")
    lk_params = dict(
        winSize=(25, 25),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    def _propagate(step_indices: list[int]) -> None:
        prev_idx = anchor_idx
        for cur_idx in step_indices:
            prev_pt = tracked_px[prev_idx]
            if prev_pt is None or prev_pt[3] != "observed":
                prev_idx = cur_idx
                continue
            px, py = prev_pt[0], prev_pt[1]
            offsets = [(0, 0), (-6, 0), (6, 0), (0, -6), (0, 6)]
            p0 = np.array([[[px + ox, py + oy]] for ox, oy in offsets], dtype=np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(grays[prev_idx], grays[cur_idx], p0, None, **lk_params)
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(grays[cur_idx], grays[prev_idx], p1, None, **lk_params)
            good_pts = [
                (float(p1[k][0][0] - offsets[k][0]), float(p1[k][0][1] - offsets[k][1]))
                for k in range(len(offsets))
                if st1[k][0] == 1
                and st2[k][0] == 1
                and np.hypot(p0[k][0][0] - p0_back[k][0][0], p0[k][0][1] - p0_back[k][0][1]) < 6.0
            ]
            if good_pts:
                cx = float(np.median([g[0] for g in good_pts]))
                cy = float(np.median([g[1] for g in good_pts]))
                step_d = float(np.hypot(cx - px, cy - py))
                sh_ok = True
                if shoulder_px[cur_idx] is not None:
                    sx, sy = shoulder_px[cur_idx]  # type: ignore[misc]
                    sh_ok = np.hypot(cx - sx, cy - sy) <= 0.75 * med_torso
                if sh_ok and step_d < 0.22 * med_torso:
                    tracked_px[cur_idx] = (cx, cy, 0.72, "observed")
                elif shoulder_px[cur_idx] is not None:
                    sx, sy = shoulder_px[cur_idx]  # type: ignore[misc]
                    tracked_px[cur_idx] = (sx + med_dx, sy + med_dy, 0.35, "estimated")
            prev_idx = cur_idx

    _propagate(list(range(anchor_idx + 1, n)))
    _propagate(list(range(anchor_idx - 1, -1, -1)))

    out_fb: list[Optional[Point2D]] = []
    for item in tracked_px:
        if item is None:
            out_fb.append(None)
        else:
            cx, cy, conf, status = item
            out_fb.append(
                Point2D(
                    x=round(float(np.clip(cx / w, 0, 1)), 5),
                    y=round(float(np.clip(cy / h, 0, 1)), 5),
                    confidence=round(conf, 3),
                    status=status,  # type: ignore[arg-type]
                    source="bar_tracker_hough_lk",
                    note="Tracked barbell circle" if status == "observed" else "Estimated from shoulder offset",
                )
            )
    return out_fb, med_plate_r_norm
