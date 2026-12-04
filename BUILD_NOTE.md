# Build Note

## Architecture Overview
The application follows a decoupled **Perception -> Segmentation -> Skill-Driven Assessment -> Synchronized Visualization** pipeline:

1. **Skill Layer (`skills/low_bar_squat_standard/`)**:
   - Extracted from `Document_for_skill.pdf` (Reference pages 1–35 / Combined PDF pages 4–38) into `SKILL.md` and `rules.yaml`.
   - `backend/skill_loader.py` reads `rules.yaml` dynamically per run, allowing rule changes (e.g., tolerances, observability status, coaching feedback) to take effect immediately via `POST /api/jobs/{job_id}/reassess` without rewriting code.
2. **Perception Layer (`backend/pose_tracker.py`, `backend/bar_tracker.py`)**:
   - Samples uploaded video at ~15 fps using **MediaPipe `PoseLandmarker` (`pose_landmarker_full.task`)** in `RunningMode.VIDEO` so tracking stays continuous even when weight plates partially occlude the head/shoulder at bottom depth.
   - Detects dark circular bumper plates via hole-filled `cv2.distanceTransform` + bright metallic hub localization (falling back to `HoughCircles` + forward-backward Lucas-Kanade optical flow for lighter/iron plates or bare barbells).
   - Uses the detected plate disk radius to enforce a **geometric plate-occlusion gate**, overriding MediaPipe's overconfident visibility scores for landmarks physically hidden behind the plate (`nose`/`ear` -> `occluded`; `shoulder`/`elbow` -> `estimated`).
3. **Segmentation & Kinematics (`backend/rep_detector.py`)**:
   - Smooths vertical hip trajectories, detects squat troughs exceeding `max(0.055, 0.28 * torso_length)` with non-maximum suppression, segments `[start, bottom, end]` frames, and computes per-rep measurements normalized by scale-invariant foot-lengths (`FL`) where applicable.
4. **Skill Assessment Agent (`backend/assessment_agent.py`)**:
   - Evaluates camera suitability (rejecting frontal/oblique views via left/right shoulder separation ratio and low-visibility/cropped clips) and grades each repetition against `rules.yaml`, outputting `meets_standard`, `does_not_meet_standard`, or `cannot_assess` with exact frame/timestamp evidence and citations.
5. **Consumer Experience (`frontend/`, `backend/video_annotator.py`)**:
   - FastAPI serves the static web app, handles chunked uploads with progress polling, transcodes non-H.264 formats via bundled `imageio-ffmpeg`, renders crisp vector overlays onto an HTML5 `<canvas>` synchronized with `<video>`, and exports a burned-in H.264 annotated MP4 on demand.

## Model & Tool Choices
- **MediaPipe PoseLandmarker Full (`VIDEO` mode)**: Fast CPU inference (~5–7s per 8s 1080p clip at 15fps), runs completely locally with zero API cost, and provides 33 anatomical landmarks including heel and toe (`foot_index`) needed to estimate midfoot.
- **OpenCV Distance Transform + Optical Flow (`bar_tracker.py`)**: Purpose-built for barbell sleeves/plates without requiring custom YOLO weights or GPU hosting.
- **FastAPI + Vanilla JS/Canvas**: Minimal runtime footprint, zero Node build step required to launch locally, deterministic `object-fit: contain` canvas coordinate mapping.
- **Optional Gemini (`google-genai`, `gemini-2.5-flash`)**: Only invoked if `GEMINI_API_KEY`/`GOOGLE_API_KEY` is set, strictly constrained to summarize already-verified JSON findings.

## Time Spent & Cost Estimate
- **Actual Time Spent**: ~1 hour (including downloading and visually inspecting the common sample, iterating on plate occlusion and barbell tracking fixes, building the UI, and running unit + E2E verification).
- **Build & Per-Video Cost**:
  - **Local default mode**: **\$0.00** per video (CPU-only MediaPipe + OpenCV).
  - **With optional Gemini synthesis enabled**: ~\$0.0003–\$0.0005 per video (~500 input tokens, ~120 output tokens on `gemini-2.5-flash`).

## Key Trade-Offs & Known Limitations
1. **Local Execution vs. Cloud Hosting**: Delivered as a reproducible local FastAPI + Python app instead of a hosted cloud deployment to stay well within the time box and avoid shipping raw video files over third-party servers.
2. **2D Side-View Geometry Limits**: A single 2D side-view camera cannot measure lateral stance width, ~30° toe-out angle, knee valgus ("knees out"), grip symmetry, or Valsalva bracing; these are explicitly marked `cannot_assess`.
3. **Depth Landmark Proxy Offset**: The reference text defines depth using surface anatomy (*"top of the patella (A)"* and *"apex in the crease of the shorts (B)"*, Ref p. 2 Fig. 2-1), whereas pose models output internal hip and knee joint centers. Borderline angles in `[-3°, +2°]` are marked `cannot_assess` with an explicit proxy note rather than inventing false precision.
4. **Barbell Tracker Assumptions**: Optimized for side-view barbell squats with circular plates or visible endcaps. Heavy gym clutter directly behind an empty bar without plates, or extreme motion blur, can force fallback to shoulder-offset estimates (labeled `estimated`).
5. **Rack / Walkout Visibility**: Unrack and walkout criteria (Ref pp. 26–31) require the squat rack and walkout phase to be inside the video; pre-walked-out clips mark those checks `cannot_assess`.
