from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
import numpy as np

from .bar_tracker import track_barbell
from .models import FrameAngles, FrameTelemetry, Point2D, VideoInfo

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"

# MediaPipe Pose landmark indices
IDX_NOSE = 0
IDX_L_EAR = 7
IDX_R_EAR = 8
IDX_L_SHOULDER = 11
IDX_R_SHOULDER = 12
IDX_L_ELBOW = 13
IDX_R_ELBOW = 14
IDX_L_WRIST = 15
IDX_R_WRIST = 16
IDX_L_HIP = 23
IDX_R_HIP = 24
IDX_L_KNEE = 25
IDX_R_KNEE = 26
IDX_L_ANKLE = 27
IDX_R_ANKLE = 28
IDX_L_HEEL = 29
IDX_R_HEEL = 30
IDX_L_TOE = 31
IDX_R_TOE = 32


def _to_point(lm: object, min_obs: float = 0.55, min_est: float = 0.30) -> Point2D:
    x = float(getattr(lm, "x"))
    y = float(getattr(lm, "y"))
    vis = float(getattr(lm, "visibility", 0.0))
    pres = float(getattr(lm, "presence", 0.0))
    conf = min(vis, pres) if pres > 0 else vis

    in_bounds = 0.01 <= x <= 0.99 and 0.01 <= y <= 0.99
    if not in_bounds or conf < min_est:
        status = "occluded"
        note = "Out of frame" if not in_bounds else f"Low visibility ({conf:.2f})"
    elif conf < min_obs:
        status = "estimated"
        note = f"Moderate visibility ({conf:.2f}); inferred position"
    else:
        status = "observed"
        note = None

    return Point2D(
        x=round(x, 5),
        y=round(y, 5),
        confidence=round(conf, 3),
        status=status,  # type: ignore[arg-type]
        source="mediapipe_pose",
        note=note,
    )


def _angle_between_vectors_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def process_video_pose_and_bar(
    video_path: Path,
    target_sample_fps: float = 15.0,
    max_duration_sec: float = 90.0,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[VideoInfo, list[FrameTelemetry], Optional[float]]:
    """Decode video, run MediaPipe Pose + barbell tracking, and compute diagnostic geometry."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe pose model missing at {MODEL_PATH}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video file.")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 1.0 or native_fps > 240.0:
        native_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if w <= 0 or h <= 0:
        cap.release()
        raise ValueError("Video stream has invalid dimensions.")

    duration_sec = total_frames / native_fps if total_frames > 0 else 0.0
    if duration_sec > max_duration_sec:
        cap.release()
        raise ValueError(
            f"Video duration ({duration_sec:.1f}s) exceeds the {max_duration_sec:.0f}s limit. "
            "Please trim to a single squat set."
        )

    stride = max(1, int(round(native_fps / target_sample_fps)))
    sampled_fps = native_fps / stride

    if progress_cb:
        progress_cb(15, "Decoding video frames and running pose estimation...")

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    sampled_frames_bgr: list[np.ndarray] = []
    sampled_indices: list[int] = []
    sampled_timestamps: list[float] = []
    raw_poses: list[Optional[list[object]]] = []

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round(frame_idx * 1000.0 / native_fps))
                res = landmarker.detect_for_video(mp_img, ts_ms)
                sampled_frames_bgr.append(frame)
                sampled_indices.append(frame_idx)
                sampled_timestamps.append(frame_idx / native_fps)
                raw_poses.append(res.pose_landmarks[0] if res.pose_landmarks else None)

                if progress_cb and total_frames > 0 and len(sampled_frames_bgr) % 15 == 0:
                    pct = 15 + int(45 * min(1.0, frame_idx / total_frames))
                    progress_cb(pct, f"Pose tracking frame {frame_idx}/{total_frames}...")
            frame_idx += 1

    cap.release()
    if frame_idx == 0:
        raise ValueError("Uploaded file contained zero readable video frames.")
    if duration_sec <= 0:
        duration_sec = frame_idx / native_fps

    # Determine dominant near_side (left vs right) across detected frames
    left_score = 0.0
    right_score = 0.0
    for pts in raw_poses:
        if not pts:
            continue
        for li in (IDX_L_HIP, IDX_L_KNEE, IDX_L_ANKLE):
            left_score += float(getattr(pts[li], "visibility", 0.0)) - 0.5 * float(getattr(pts[li], "z", 0.0))
        for ri in (IDX_R_HIP, IDX_R_KNEE, IDX_R_ANKLE):
            right_score += float(getattr(pts[ri], "visibility", 0.0)) - 0.5 * float(getattr(pts[ri], "z", 0.0))

    near_side: str = "left" if left_score >= right_score else "right"
    if left_score == 0.0 and right_score == 0.0:
        near_side = "unknown"

    if progress_cb:
        progress_cb(65, "Tracking barbell path and checking plate occlusions...")

    # Prepare pixel shoulder positions & torso scales for barbell tracker
    sh_idx = IDX_L_SHOULDER if near_side != "right" else IDX_R_SHOULDER
    hp_idx = IDX_L_HIP if near_side != "right" else IDX_R_HIP

    shoulder_px: list[Optional[tuple[float, float]]] = []
    torso_px_list: list[Optional[float]] = []
    for pts in raw_poses:
        if not pts:
            shoulder_px.append(None)
            torso_px_list.append(None)
            continue
        sh_pt = pts[sh_idx]
        hp_pt = pts[hp_idx]
        sx, sy = float(getattr(sh_pt, "x")) * w, float(getattr(sh_pt, "y")) * h
        hx, hy = float(getattr(hp_pt, "x")) * w, float(getattr(hp_pt, "y")) * h
        shoulder_px.append((sx, sy))
        torso_px_list.append(math.hypot(sx - hx, sy - hy))

    bar_points, plate_r_norm = track_barbell(sampled_frames_bgr, shoulder_px, torso_px_list)
    plate_r_px = (plate_r_norm * w) if plate_r_norm else None

    if progress_cb:
        progress_cb(82, "Computing diagnostic squat angles and midfoot alignment...")

    telemetry: list[FrameTelemetry] = []
    for i, pts in enumerate(raw_poses):
        f_idx = sampled_indices[i]
        ts = sampled_timestamps[i]
        bar_pt = bar_points[i]
        warnings: list[str] = []

        if not pts or near_side == "unknown":
            telemetry.append(
                FrameTelemetry(
                    frame_index=f_idx,
                    timestamp_sec=round(ts, 3),
                    near_side="unknown",
                    barbell=bar_pt,
                    tracking_warnings=["No human pose detected in this frame."],
                )
            )
            continue

        is_left = near_side == "left"
        idx_map = {
            "nose": IDX_NOSE,
            "ear": IDX_L_EAR if is_left else IDX_R_EAR,
            "shoulder": IDX_L_SHOULDER if is_left else IDX_R_SHOULDER,
            "elbow": IDX_L_ELBOW if is_left else IDX_R_ELBOW,
            "wrist": IDX_L_WRIST if is_left else IDX_R_WRIST,
            "hip": IDX_L_HIP if is_left else IDX_R_HIP,
            "knee": IDX_L_KNEE if is_left else IDX_R_KNEE,
            "ankle": IDX_L_ANKLE if is_left else IDX_R_ANKLE,
            "heel": IDX_L_HEEL if is_left else IDX_R_HEEL,
            "foot_index": IDX_L_TOE if is_left else IDX_R_TOE,
            "left_shoulder": IDX_L_SHOULDER,
            "right_shoulder": IDX_R_SHOULDER,
        }

        landmarks: dict[str, Point2D] = {
            name: _to_point(pts[li]) for name, li in idx_map.items()
        }

        # Explicitly check if barbell weight plate occludes upper-body/head landmarks
        if plate_r_px and bar_pt and bar_pt.status == "observed":
            bx_px, by_px = bar_pt.x * w, bar_pt.y * h
            occl_r = plate_r_px * 0.95
            for lname in ("nose", "ear"):
                pt = landmarks[lname]
                dist_px = math.hypot(pt.x * w - bx_px, pt.y * h - by_px)
                if dist_px <= occl_r:
                    landmarks[lname] = Point2D(
                        x=pt.x,
                        y=pt.y,
                        confidence=min(pt.confidence, 0.20),
                        status="occluded",
                        source="plate_occlusion_gate",
                        note="Occluded behind barbell weight plate",
                    )
            for lname in ("shoulder", "elbow"):
                pt = landmarks[lname]
                dist_px = math.hypot(pt.x * w - bx_px, pt.y * h - by_px)
                if dist_px <= occl_r and pt.status == "observed":
                    landmarks[lname] = Point2D(
                        x=pt.x,
                        y=pt.y,
                        confidence=min(pt.confidence, 0.50),
                        status="estimated",
                        source="plate_occlusion_gate",
                        note="Joint behind barbell weight plate; inferred by pose model",
                    )
            if landmarks["nose"].status == "occluded":
                warnings.append("Head/face landmarks occluded by barbell plate.")

        # Estimate midfoot from heel and toe
        heel = landmarks["heel"]
        toe = landmarks["foot_index"]
        midfoot: Optional[Point2D] = None
        foot_len_px: Optional[float] = None
        if heel.status != "occluded" and toe.status != "occluded":
            midfoot = Point2D(
                x=round(0.5 * (heel.x + toe.x), 5),
                y=round(0.5 * (heel.y + toe.y), 5),
                confidence=round(min(heel.confidence, toe.confidence), 3),
                status="estimated",
                source="estimated_from_heel_toe",
                note="Midpoint between heel and toe",
            )
            foot_len_px = math.hypot((toe.x - heel.x) * w, (toe.y - heel.y) * h)
            if foot_len_px < 10:
                foot_len_px = None

        # Compute diagnostic angles in pixel space (aspect-ratio-correct!)
        sh = landmarks["shoulder"]
        hp = landmarks["hip"]
        kn = landmarks["knee"]
        ak = landmarks["ankle"]
        ear = landmarks["ear"]
        nose = landmarks["nose"]

        angles = FrameAngles()
        if sh.status != "occluded" and hp.status != "occluded":
            dx_t = abs(sh.x - hp.x) * w
            dy_t = (hp.y - sh.y) * h  # positive when shoulder is above hip
            angles.back_angle_deg = round(math.degrees(math.atan2(dy_t, max(1e-3, dx_t))), 1)

        if hp.status != "occluded" and kn.status != "occluded":
            # Thigh below parallel: positive when hip is lower (larger y) than knee
            dx_f = abs(hp.x - kn.x) * w
            dy_f = (hp.y - kn.y) * h
            angles.thigh_below_parallel_deg = round(math.degrees(math.atan2(dy_f, max(1e-3, dx_f))), 1)

        if sh.status != "occluded" and hp.status != "occluded" and kn.status != "occluded":
            v_torso = ((sh.x - hp.x) * w, (sh.y - hp.y) * h)
            v_femur = ((kn.x - hp.x) * w, (kn.y - hp.y) * h)
            angles.hip_angle_deg = round(_angle_between_vectors_deg(v_torso, v_femur), 1)

        if hp.status != "occluded" and kn.status != "occluded" and ak.status != "occluded":
            v_femur_k = ((hp.x - kn.x) * w, (hp.y - kn.y) * h)
            v_shank_k = ((ak.x - kn.x) * w, (ak.y - kn.y) * h)
            angles.knee_angle_deg = round(_angle_between_vectors_deg(v_femur_k, v_shank_k), 1)

        if ear.status == "observed" and nose.status == "observed":
            dx_h = abs(nose.x - ear.x) * w
            dy_h = (ear.y - nose.y) * h  # positive when nose is higher than ear (looking up)
            angles.head_pitch_deg = round(math.degrees(math.atan2(dy_h, max(1e-3, dx_h))), 1)

        bar_off_px: Optional[float] = None
        bar_off_fl: Optional[float] = None
        if bar_pt and bar_pt.status != "occluded" and midfoot is not None:
            # Signed offset in facing direction (positive = forward toward toes)
            facing_sign = 1.0
            if heel.status != "occluded" and toe.status != "occluded":
                facing_sign = 1.0 if toe.x >= heel.x else -1.0
            bar_off_px = round((bar_pt.x - midfoot.x) * w * facing_sign, 1)
            if foot_len_px:
                bar_off_fl = round(bar_off_px / foot_len_px, 3)

        telemetry.append(
            FrameTelemetry(
                frame_index=f_idx,
                timestamp_sec=round(ts, 3),
                near_side=near_side,  # type: ignore[arg-type]
                landmarks=landmarks,
                barbell=bar_pt,
                midfoot=midfoot,
                angles=angles,
                bar_offset_from_midfoot_px=bar_off_px,
                bar_offset_from_midfoot_fl=bar_off_fl,
                tracking_warnings=warnings,
            )
        )

    video_info = VideoInfo(
        filename=video_path.name,
        width=w,
        height=h,
        fps=round(native_fps, 2),
        frame_count=frame_idx,
        duration_sec=round(duration_sec, 2),
        sampled_fps=round(sampled_fps, 2),
        sampled_frame_count=len(telemetry),
    )
    return video_info, telemetry, plate_r_norm
