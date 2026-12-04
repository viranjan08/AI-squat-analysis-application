# Barbell Squat Coach (Document-Grounded AI Form Analysis)

A consumer-facing side-view barbell squat analysis web application that tracks human movement and barbell path, segments repetitions, and evaluates technique strictly against a separate, inspectable agent skill derived from `Document_for_skill.pdf` (Reference pages 1–35 / Combined PDF pages 4–38).

## Key Features

- **Document-Derived Agent Skill (`skills/low_bar_squat_standard/`)**:
  - `SKILL.md` + `rules.yaml` encode all standards, failure modes, exact source citations (Ref pp. 1–35 / Combined pp. 4–38), and explicit side-view observability rules.
  - Loaded dynamically on each analysis run (and via **Re-run Skill** / `POST /api/jobs/{job_id}/reassess`) so rules can be edited and tested immediately without modifying application code.
- **Upload-to-Feedback Flow**:
  - Supports `.mp4`, `.mov`, `.webm`, `.mkv`, `.avi` (up to 150 MB, 90 seconds max) with live upload progress, processing stage progress, and explicit error reporting.
  - Non-H.264 uploads are automatically transcoded to browser-playable H.264 via bundled `imageio-ffmpeg`.
- **Movement & Barbell Tracking (`backend/pose_tracker.py`, `backend/bar_tracker.py`, `backend/rep_detector.py`)**:
  - MediaPipe `PoseLandmarker` (`VIDEO` mode) tracks near-side shoulder, hip, knee, ankle, heel, toe, ear, and nose landmarks.
  - Hole-filled distance transform + metallic sleeve detection (with Hough + forward-backward optical flow fallback) tracks the barbell path and detects weight-plate occlusion disks.
  - Explicitly distinguishes **Observed** (solid circles), **Estimated** (dashed rings — e.g., midfoot midpoint or shoulder behind plate), and **Occluded** (red `×`) points.
- **Interactive Video Overlays & Annotated MP4 Export**:
  - Real-time `<canvas>` overlays synchronized with `<video>` playback (0.25x / 0.5x / 1.0x, frame-step `-1f`/`+1f`, rep bottom jump buttons, layer toggles) plus downloadable burned-in H.264 MP4 (`GET /api/jobs/{job_id}/annotated-video`).
- **Honest Non-Assessment (`cannot_assess`)**:
  - Borderline depth near parallel, occluded heads/feet, cropped framing, oblique/frontal camera angles, and non-side-view criteria (stance width, 30° toe-out, lateral knee tracking, grip/wrists, Valsalva bracing) are explicitly marked `cannot_assess` rather than inventing precision.

---

## Setup & Local Launch

### Prerequisites
- Python 3.11+
- Internet access on first setup only (to install Python packages and verify/fetch the MediaPipe model if not already present in `models/pose_landmarker_full.task`).

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(Both `models/pose_landmarker_full.task` and `samples/` are included directly in this repository for immediate local launch; runtime uploads are stored in git-ignored `jobs_data/`.)*

### 2. Optional Environment Variables
No API keys are required for the core computer-vision and skill-driven assessment pipeline (runs 100% locally at \$0/video).

If you want the optional AI Coach executive synthesis paragraph enabled on top of the deterministic skill findings, set:
- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) — optional Google Gemini API key
- `GEMINI_MODEL` — optional model override (defaults to `gemini-2.5-flash`)

*(Never commit secret values.)*

### 3. Run the Application
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### 4. Run Verification Tests
```powershell
# Unit tests (borderline depth gating, frontal rejection, non-squat sway, live rules.yaml reload)
.\.venv\Scripts\python.exe tests/test_skill_and_assessment.py

# End-to-end HTTP verification (requires server running on 127.0.0.1:8000; cleans up temporary test artifacts)
.\.venv\Scripts\python.exe tests/verify_e2e.py
```

---

## Repository Structure

```
├── skills/low_bar_squat_standard/
│   ├── SKILL.md                  # Human-readable skill specification & citations
│   └── rules.yaml                # Machine-readable criteria loaded at runtime
├── backend/
│   ├── app.py                    # FastAPI server, upload/job/video/reassess API
│   ├── models.py                 # Pydantic schemas (landmarks, telemetry, findings)
│   ├── skill_loader.py           # Dynamic skill loader
│   ├── pose_tracker.py           # MediaPipe PoseLandmarker + plate occlusion gate + angles
│   ├── bar_tracker.py            # Distance-transform + metallic hub + LK barbell tracker
│   ├── rep_detector.py           # Squat repetition segmentation & metrics
│   ├── assessment_agent.py       # Skill-driven evaluator & optional Gemini synthesis
│   └── video_annotator.py        # H.264 playback prep & burned-in MP4 export
├── frontend/
│   ├── index.html                # Consumer upload, player, findings & skill inspector UI
│   ├── styles.css                # Responsive dark studio stylesheet
│   └── app.js                    # XHR upload, polling, synchronized canvas overlay
├── models/                       # MediaPipe pose_landmarker_full.task
├── samples/                      # Common YouTube sample + cropped framing test clip
├── tests/
│   ├── test_skill_and_assessment.py
│   └── verify_e2e.py
├── BUILD_NOTE.md
├── AI_USAGE.md
├── EVIDENCE.md
└── requirements.txt
```
