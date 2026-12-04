from __future__ import annotations

from typing import Optional
import numpy as np

from .models import FrameTelemetry, RepMeasurements, RepSegment


def _smooth_1d(arr: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(arr) < win:
        return arr.copy()
    kernel = np.ones(win, dtype=float) / win
    pad = win // 2
    padded = np.pad(arr, (pad, win - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _interp_short_gaps(vals: list[Optional[float]], max_gap: int = 8) -> Optional[np.ndarray]:
    n = len(vals)
    idx_valid = [i for i, v in enumerate(vals) if v is not None]
    if len(idx_valid) < max(5, int(n * 0.25)):
        return None
    out = np.empty(n, dtype=float)
    out[:] = np.nan
    for i in idx_valid:
        out[i] = float(vals[i])  # type: ignore[arg-type]

    # Linearly interpolate across gaps <= max_gap; hold edges for boundary gaps
    for k in range(len(idx_valid) - 1):
        a, b = idx_valid[k], idx_valid[k + 1]
        if b - a <= max_gap + 1:
            out[a : b + 1] = np.linspace(out[a], out[b], b - a + 1)

    # Fill any remaining NaNs by nearest valid for signal segmentation only
    valid_mask = ~np.isnan(out)
    if not np.any(valid_mask):
        return None
    xs = np.arange(n)
    out = np.interp(xs, xs[valid_mask], out[valid_mask])
    return out


def _estimate_scales(telemetry: list[FrameTelemetry]) -> tuple[float, Optional[float]]:
    torso_lengths = []
    foot_lengths = []
    for f in telemetry:
        sh = f.landmarks.get("shoulder")
        hp = f.landmarks.get("hip")
        if sh and hp and sh.status != "occluded" and hp.status != "occluded":
            torso_lengths.append(float(np.hypot(sh.x - hp.x, sh.y - hp.y)))
        hl = f.landmarks.get("heel")
        toe = f.landmarks.get("foot_index")
        if hl and toe and hl.status == "observed" and toe.status == "observed":
            fl = float(np.hypot(toe.x - hl.x, toe.y - hl.y))
            if fl > 0.015:
                foot_lengths.append(fl)

    torso = float(np.median(torso_lengths)) if torso_lengths else 0.22
    foot = float(np.median(foot_lengths)) if foot_lengths else None
    return max(0.08, torso), foot


def detect_repetitions(
    telemetry: list[FrameTelemetry],
    sampled_fps: float,
    video_width: int,
) -> list[RepSegment]:
    """Detect barbell squat repetitions and extract per-rep biomechanical metrics."""
    if len(telemetry) < 6 or sampled_fps <= 0:
        return []

    hip_y_raw: list[Optional[float]] = [
        f.landmarks["hip"].y
        if ("hip" in f.landmarks and f.landmarks["hip"].status != "occluded")
        else None
        for f in telemetry
    ]
    hip_y_filled = _interp_short_gaps(hip_y_raw, max_gap=10)
    if hip_y_filled is None:
        return []

    win = max(3, int(round(sampled_fps * 0.18)))
    if win % 2 == 0:
        win += 1
    hip_smooth = _smooth_1d(hip_y_filled, win)

    torso_scale, foot_scale = _estimate_scales(telemetry)
    # Standing hip Y is near the 15th percentile (smaller y = higher in frame)
    stand_y = float(np.percentile(hip_smooth, 15))
    min_drop = max(0.055, 0.28 * torso_scale)
    min_dist = max(4, int(round(sampled_fps * 1.1)))

    # Local maxima of hip_smooth (bottom of squat = largest y)
    candidate_peaks: list[int] = []
    for i in range(1, len(hip_smooth) - 1):
        if hip_smooth[i] >= hip_smooth[i - 1] and hip_smooth[i] > hip_smooth[i + 1]:
            if hip_smooth[i] - stand_y >= min_drop:
                candidate_peaks.append(i)

    # Non-maximum suppression within min_dist
    candidate_peaks.sort(key=lambda idx: hip_smooth[idx], reverse=True)
    selected_peaks: list[int] = []
    for idx in candidate_peaks:
        if all(abs(idx - p) >= min_dist for p in selected_peaks):
            selected_peaks.append(idx)
    selected_peaks.sort()

    reps: list[RepSegment] = []
    for rep_num, peak_idx in enumerate(selected_peaks, start=1):
        peak_val = hip_smooth[peak_idx]

        # Walk left to standing threshold / local minimum
        left_bound = 0 if rep_num == 1 else (selected_peaks[rep_num - 2] + peak_idx) // 2
        local_min_left = float(np.min(hip_smooth[left_bound : peak_idx + 1]))
        drop_left = peak_val - local_min_left
        if drop_left < min_drop:
            continue

        start_thresh = local_min_left + 0.12 * drop_left
        start_idx = peak_idx
        while start_idx > left_bound and hip_smooth[start_idx] > start_thresh:
            start_idx -= 1
        # Refine slightly outward to capture descent initiation
        while start_idx > left_bound and hip_smooth[start_idx - 1] < hip_smooth[start_idx]:
            start_idx -= 1

        # Walk right to standing threshold / local minimum
        right_bound = (
            len(hip_smooth) - 1
            if rep_num == len(selected_peaks)
            else (peak_idx + selected_peaks[rep_num]) // 2
        )
        local_min_right = float(np.min(hip_smooth[peak_idx : right_bound + 1]))
        drop_right = peak_val - local_min_right
        if drop_right < min_drop * 0.75:
            # Incomplete rep (never stood back up) - still avoid fake rep unless at least 75% return
            continue

        end_thresh = local_min_right + 0.12 * drop_right
        end_idx = peak_idx
        while end_idx < right_bound and hip_smooth[end_idx] > end_thresh:
            end_idx += 1
        while end_idx < right_bound and hip_smooth[end_idx + 1] < hip_smooth[end_idx]:
            end_idx += 1

        if end_idx - start_idx < max(4, int(round(sampled_fps * 0.6))):
            continue

        # Refine exact bottom frame near peak_idx using raw hip.y if available
        search_lo = max(start_idx, peak_idx - 3)
        search_hi = min(end_idx, peak_idx + 3)
        bottom_idx = peak_idx
        best_y = -1.0
        for j in range(search_lo, search_hi + 1):
            hp = telemetry[j].landmarks.get("hip")
            y_val = hp.y if (hp and hp.status != "occluded") else float(hip_y_filled[j])
            if y_val > best_y:
                best_y = y_val
                bottom_idx = j

        seg_frames = telemetry[start_idx : end_idx + 1]
        n_seg = len(seg_frames)
        b_tel = telemetry[bottom_idx]
        s_tel = telemetry[start_idx]
        e_tel = telemetry[end_idx]

        # Turnaround dwell: frames within 4% of rep_drop from bottom
        rep_drop = max(drop_left, drop_right)
        dwell_thresh = hip_smooth[peak_idx] - 0.04 * rep_drop
        dwell_frames = sum(1 for j in range(start_idx, end_idx + 1) if hip_smooth[j] >= dwell_thresh)
        dwell_sec = round(dwell_frames / sampled_fps, 2)

        # Early ascent back angle delta (at ~25% ascent)
        early_ascent_delta: Optional[float] = None
        if b_tel.angles.back_angle_deg is not None:
            target_y = hip_smooth[peak_idx] - 0.25 * drop_right
            early_idx = None
            for j in range(bottom_idx + 1, end_idx + 1):
                if hip_smooth[j] <= target_y:
                    early_idx = j
                    break
            if early_idx is not None and telemetry[early_idx].angles.back_angle_deg is not None:
                early_ascent_delta = round(
                    telemetry[early_idx].angles.back_angle_deg - b_tel.angles.back_angle_deg, 1
                )

        # Barbell metrics across rep (using observed barbell frames only)
        obs_bar_xs = [
            f.barbell.x for f in seg_frames if f.barbell and f.barbell.status == "observed"
        ]
        obs_bar_offsets_fl = [
            abs(f.bar_offset_from_midfoot_fl)
            for f in seg_frames
            if f.barbell
            and f.barbell.status == "observed"
            and f.bar_offset_from_midfoot_fl is not None
        ]

        bar_drift_px: Optional[float] = None
        bar_drift_fl: Optional[float] = None
        if len(obs_bar_xs) >= 3:
            drift_norm = max(obs_bar_xs) - min(obs_bar_xs)
            bar_drift_px = round(drift_norm * video_width, 1)
            if foot_scale:
                bar_drift_fl = round(drift_norm / foot_scale, 2)

        bar_mean_offset = (
            round(float(np.mean(obs_bar_offsets_fl)), 2) if obs_bar_offsets_fl else None
        )
        bar_bottom_offset = (
            round(abs(b_tel.bar_offset_from_midfoot_fl), 2)
            if (b_tel.barbell and b_tel.barbell.status == "observed" and b_tel.bar_offset_from_midfoot_fl is not None)
            else None
        )

        # Heel lift relative to start/end standing heel height
        heel_stand_ys = []
        for idx_zone in list(range(start_idx, min(end_idx + 1, start_idx + max(2, n_seg // 6)))) + list(
            range(max(start_idx, end_idx - max(2, n_seg // 6)), end_idx + 1)
        ):
            hl = telemetry[idx_zone].landmarks.get("heel")
            if hl and hl.status == "observed":
                heel_stand_ys.append(hl.y)

        max_heel_lift_fl: Optional[float] = None
        if heel_stand_ys and foot_scale:
            base_heel_y = float(np.median(heel_stand_ys))
            rep_heel_ys = [
                f.landmarks["heel"].y
                for f in seg_frames
                if f.landmarks.get("heel") and f.landmarks["heel"].status == "observed"
            ]
            if rep_heel_ys:
                # Positive = heel moved upward (smaller y)
                max_lift_norm = max(0.0, base_heel_y - min(rep_heel_ys))
                max_heel_lift_fl = round(max_lift_norm / foot_scale, 2)

        # Visibility / observation ratios
        bar_obs_ratio = round(
            sum(1 for f in seg_frames if f.barbell and f.barbell.status == "observed") / n_seg, 3
        )
        pose_obs_ratio = round(
            sum(
                1
                for f in seg_frames
                if f.landmarks.get("hip") and f.landmarks["hip"].status == "observed"
                and f.landmarks.get("knee") and f.landmarks["knee"].status == "observed"
                and f.landmarks.get("shoulder") and f.landmarks["shoulder"].status != "occluded"
            )
            / n_seg,
            3,
        )
        foot_obs_ratio = round(
            sum(
                1
                for f in seg_frames
                if f.landmarks.get("heel") and f.landmarks["heel"].status == "observed"
                and f.landmarks.get("foot_index") and f.landmarks["foot_index"].status == "observed"
            )
            / n_seg,
            3,
        )
        head_obs_ratio = round(
            sum(
                1
                for f in seg_frames
                if f.landmarks.get("ear") and f.landmarks["ear"].status == "observed"
                and f.landmarks.get("nose") and f.landmarks["nose"].status == "observed"
            )
            / n_seg,
            3,
        )

        hip_st = b_tel.landmarks["hip"].status if "hip" in b_tel.landmarks else "missing"
        knee_st = b_tel.landmarks["knee"].status if "knee" in b_tel.landmarks else "missing"

        notes: list[str] = []
        if foot_scale is None:
            notes.append("Foot length reference unavailable (heel/toe obscured or cropped).")
        if bar_obs_ratio < 0.5:
            notes.append("Barbell directly observed in <50% of rep frames.")

        reps.append(
            RepSegment(
                rep_index=len(reps) + 1,
                start_frame=s_tel.frame_index,
                bottom_frame=b_tel.frame_index,
                end_frame=e_tel.frame_index,
                start_sec=round(s_tel.timestamp_sec, 2),
                bottom_sec=round(b_tel.timestamp_sec, 2),
                end_sec=round(e_tel.timestamp_sec, 2),
                duration_sec=round(e_tel.timestamp_sec - s_tel.timestamp_sec, 2),
                measurements=RepMeasurements(
                    bottom_thigh_below_parallel_deg=b_tel.angles.thigh_below_parallel_deg,
                    bottom_back_angle_deg=b_tel.angles.back_angle_deg,
                    bottom_hip_angle_deg=b_tel.angles.hip_angle_deg,
                    bottom_knee_angle_deg=b_tel.angles.knee_angle_deg,
                    bottom_head_pitch_deg=b_tel.angles.head_pitch_deg,
                    early_ascent_back_angle_delta_deg=early_ascent_delta,
                    bar_horizontal_drift_px=bar_drift_px,
                    bar_horizontal_drift_fl=bar_drift_fl,
                    bar_mean_abs_offset_midfoot_fl=bar_mean_offset,
                    bar_bottom_offset_midfoot_fl=bar_bottom_offset,
                    max_heel_lift_fl=max_heel_lift_fl,
                    turnaround_dwell_sec=dwell_sec,
                    bar_observed_ratio=bar_obs_ratio,
                    pose_observed_ratio=pose_obs_ratio,
                    foot_observed_ratio=foot_obs_ratio,
                    head_observed_ratio=head_obs_ratio,
                    hip_knee_status_at_bottom=f"hip:{hip_st}, knee:{knee_st}",
                    measurement_notes=notes,
                ),
            )
        )

    return reps
