from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional
import cv2
import imageio_ffmpeg
import numpy as np

from .models import FrameTelemetry, Point2D, RepSegment


def ensure_browser_playable_mp4(input_path: Path, output_path: Path) -> Path:
    """Convert uploaded video to browser-compatible H.264 MP4 if needed."""
    cap = cv2.VideoCapture(str(input_path))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).lower()
    cap.release()

    if input_path.suffix.lower() == ".mp4" and fourcc in ("avc1", "avc3", "h264", "x264"):
        return input_path

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ff,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path


def _nearest_telemetry(telemetry: list[FrameTelemetry], frame_idx: int) -> Optional[FrameTelemetry]:
    if not telemetry:
        return None
    # Binary search on sorted frame_index
    lo, hi = 0, len(telemetry) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if telemetry[mid].frame_index < frame_idx:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(telemetry[lo - 1].frame_index - frame_idx) < abs(telemetry[lo].frame_index - frame_idx):
        return telemetry[lo - 1]
    return telemetry[lo]


def _draw_point(img: np.ndarray, pt: Point2D, color: tuple[int, int, int], w: int, h: int, r: int = 7) -> None:
    cx, cy = int(round(pt.x * w)), int(round(pt.y * h))
    if pt.status == "observed":
        cv2.circle(img, (cx, cy), r, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r + 2, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    elif pt.status == "estimated":
        cv2.circle(img, (cx, cy), r + 1, color, 2, lineType=cv2.LINE_AA)
    else:
        cv2.line(img, (cx - 6, cy - 6), (cx + 6, cy + 6), (60, 60, 235), 2, lineType=cv2.LINE_AA)
        cv2.line(img, (cx - 6, cy + 6), (cx + 6, cy - 6), (60, 60, 235), 2, lineType=cv2.LINE_AA)


def render_annotated_mp4(
    source_video: Path,
    output_mp4: Path,
    telemetry: list[FrameTelemetry],
    repetitions: list[RepSegment],
) -> Path:
    """Burn skeleton, barbell path, midfoot line, and angle HUD into a downloadable H.264 MP4."""
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise ValueError("Cannot open source video for annotation export.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_out = output_mp4.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    links = [
        ("shoulder", "hip"),
        ("hip", "knee"),
        ("knee", "ankle"),
        ("ankle", "heel"),
        ("heel", "foot_index"),
        ("ankle", "foot_index"),
    ]
    colors = {
        "shoulder": (255, 200, 0),
        "hip": (70, 230, 120),
        "knee": (0, 180, 255),
        "ankle": (235, 110, 255),
        "heel": (255, 120, 70),
        "foot_index": (90, 90, 255),
    }

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tel = _nearest_telemetry(telemetry, idx)
        if tel is not None:
            # Find active rep if any
            active_rep = next(
                (r for r in repetitions if r.start_frame <= idx <= r.end_frame),
                None,
            )

            # Vertical midfoot reference line
            if tel.midfoot is not None:
                mx, my = int(round(tel.midfoot.x * w)), int(round(tel.midfoot.y * h))
                cv2.line(frame, (mx, int(0.15 * h)), (mx, my + 20), (255, 230, 80), 2, lineType=cv2.LINE_AA)
                cv2.circle(frame, (mx, my), 6, (255, 230, 80), 2, lineType=cv2.LINE_AA)

            # Parallel knee reference line
            kn = tel.landmarks.get("knee")
            if kn and kn.status != "occluded":
                ky = int(round(kn.y * h))
                kx = int(round(kn.x * w))
                cv2.line(frame, (max(0, kx - int(0.22 * w)), ky), (min(w, kx + int(0.22 * w)), ky), (0, 180, 255), 2, lineType=cv2.LINE_AA)

            # Skeleton links
            for a_name, b_name in links:
                pa, pb = tel.landmarks.get(a_name), tel.landmarks.get(b_name)
                if pa and pb and pa.status != "occluded" and pb.status != "occluded":
                    cv2.line(
                        frame,
                        (int(round(pa.x * w)), int(round(pa.y * h))),
                        (int(round(pb.x * w)), int(round(pb.y * h))),
                        (230, 235, 245),
                        3,
                        lineType=cv2.LINE_AA,
                    )
            for nm, col in colors.items():
                if nm in tel.landmarks:
                    _draw_point(frame, tel.landmarks[nm], col, w, h)

            # Bar path trace for active rep (or recent frames)
            if active_rep is not None:
                rep_pts = [
                    t for t in telemetry
                    if active_rep.start_frame <= t.frame_index <= min(idx, active_rep.end_frame) and t.barbell
                ]
                for k in range(1, len(rep_pts)):
                    p0, p1 = rep_pts[k - 1].barbell, rep_pts[k].barbell
                    if p0 and p1:
                        col = (255, 190, 40) if rep_pts[k].frame_index <= active_rep.bottom_frame else (80, 240, 140)
                        cv2.line(
                            frame,
                            (int(round(p0.x * w)), int(round(p0.y * h))),
                            (int(round(p1.x * w)), int(round(p1.y * h))),
                            col,
                            4,
                            lineType=cv2.LINE_AA,
                        )
            if tel.barbell:
                _draw_point(frame, tel.barbell, (0, 240, 255), w, h, r=9)

            # Compact HUD badge
            overlay = frame.copy()
            cv2.rectangle(overlay, (16, 16), (340, 145), (15, 20, 30), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
            rep_txt = f"Rep {active_rep.rep_index}" if active_rep else "Setup / Rest"
            cv2.putText(frame, f"{rep_txt} | t={idx/fps:.2f}s", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            a = tel.angles
            cv2.putText(frame, f"Back: {a.back_angle_deg if a.back_angle_deg is not None else '--'} deg", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1)
            cv2.putText(frame, f"Depth: {a.thigh_below_parallel_deg if a.thigh_below_parallel_deg is not None else '--'} deg", (28, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 255, 190), 1)
            cv2.putText(frame, f"Knee: {a.knee_angle_deg if a.knee_angle_deg is not None else '--'} deg | Hip: {a.hip_angle_deg if a.hip_angle_deg is not None else '--'} deg", (28, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 215, 225), 1)

        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ff, "-y", "-i", str(raw_out), "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_mp4)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if raw_out.exists():
        raw_out.unlink()
    return output_mp4
