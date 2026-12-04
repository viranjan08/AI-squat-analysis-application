from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .assessment_agent import assess_squat_session
from .models import AnalysisResult
from .pose_tracker import process_video_pose_and_bar
from .rep_detector import detect_repetitions
from .skill_loader import load_skill_markdown, load_skill_rules
from .video_annotator import ensure_browser_playable_mp4, render_annotated_mp4

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
SAMPLES_DIR = BASE_DIR / "samples"
JOBS_DIR = BASE_DIR / "jobs_data"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
MAX_FILE_BYTES = 150 * 1024 * 1024  # 150 MB
MAX_DURATION_SEC = 90.0

app = FastAPI(title="Barbell Squat Form Coach (Document-Grounded)", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job registry (backed by JSON files on disk for restart resilience)
JOBS: dict[str, AnalysisResult] = {}
JOBS_LOCK = threading.Lock()


def _save_job(job: AnalysisResult) -> None:
    snapshot = job.model_copy(deep=True)
    job_file = JOBS_DIR / job.job_id / "result.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    with JOBS_LOCK:
        JOBS[job.job_id] = snapshot
        job_file.write_text(snapshot.model_dump_json(), encoding="utf-8")


def _load_job(job_id: str) -> AnalysisResult:
    with JOBS_LOCK:
        if job_id in JOBS:
            return JOBS[job_id].model_copy(deep=True)
    job_file = JOBS_DIR / job_id / "result.json"
    if job_file.exists():
        job = AnalysisResult.model_validate_json(job_file.read_text(encoding="utf-8"))
        with JOBS_LOCK:
            JOBS[job_id] = job
        return job.model_copy(deep=True)
    raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")


def _run_analysis_pipeline(job_id: str, raw_video_path: Path) -> None:
    def update_progress(pct: int, msg: str) -> None:
        job = _load_job(job_id)
        job.status = "processing"
        job.progress_pct = pct
        job.stage_message = msg
        _save_job(job)

    try:
        update_progress(5, "Preparing browser-playable video stream...")
        playable_target = raw_video_path.parent / "playable.mp4"
        playable_path = ensure_browser_playable_mp4(raw_video_path, playable_target)

        video_info, telemetry, _ = process_video_pose_and_bar(
            playable_path,
            target_sample_fps=15.0,
            max_duration_sec=MAX_DURATION_SEC,
            progress_cb=update_progress,
        )

        update_progress(88, "Segmenting repetitions and turnaround points...")
        repetitions = detect_repetitions(telemetry, video_info.sampled_fps, video_info.width)

        update_progress(94, "Running document-derived skill assessment...")
        skill_meta, quality, findings, summary = assess_squat_session(telemetry, repetitions)

        job = _load_job(job_id)
        job.status = "completed"
        job.progress_pct = 100
        job.stage_message = "Analysis complete."
        job.video_info = video_info
        job.skill_metadata = skill_meta
        job.quality_report = quality
        job.repetitions = repetitions
        job.findings = findings
        job.overall_summary = summary
        job.frame_telemetry = telemetry
        job.source_video_url = f"/api/jobs/{job_id}/video"
        job.annotated_video_url = f"/api/jobs/{job_id}/annotated-video"
        _save_job(job)
    except Exception as exc:
        job = _load_job(job_id)
        job.status = "failed"
        job.progress_pct = 0
        job.stage_message = "Processing failed."
        job.error_message = str(exc)
        _save_job(job)


@app.get("/api/health")
def health() -> dict[str, Any]:
    rules = load_skill_rules()
    return {
        "status": "ok",
        "skill_id": rules.get("skill_id"),
        "skill_version": rules.get("skill_version"),
        "supported_formats": sorted(ALLOWED_EXTENSIONS),
        "max_file_mb": MAX_FILE_BYTES // (1024 * 1024),
        "max_duration_sec": MAX_DURATION_SEC,
        "llm_synthesis_enabled": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    }


@app.get("/api/skill")
def get_skill() -> dict[str, Any]:
    """Return the active document-derived skill rules and markdown for inspection."""
    return {
        "rules": load_skill_rules(),
        "markdown": load_skill_markdown(),
    }


@app.get("/api/samples")
def list_samples() -> list[dict[str, str]]:
    """List local sample videos available for one-click upload testing."""
    if not SAMPLES_DIR.exists():
        return []
    items = []
    for p in sorted(SAMPLES_DIR.glob("*.mp4")):
        label = p.stem.replace("_", " ").title()
        items.append({"name": p.name, "label": label, "url": f"/samples/{p.name}"})
    return items


@app.post("/api/analyze")
async def analyze_video(file: UploadFile = File(...)) -> dict[str, str]:
    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    raw_path = job_dir / f"source{ext}"

    total_bytes = 0
    with raw_path.open("wb") as out_f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_FILE_BYTES:
                out_f.close()
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB upload limit.",
                )
            out_f.write(chunk)

    initial_job = AnalysisResult(
        job_id=job_id,
        status="queued",
        progress_pct=2,
        stage_message="Video received. Queuing analysis...",
    )
    _save_job(initial_job)

    t = threading.Thread(target=_run_analysis_pipeline, args=(job_id, raw_path), daemon=True)
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> AnalysisResult:
    return _load_job(job_id)


@app.post("/api/jobs/{job_id}/reassess")
def reassess_job(job_id: str) -> AnalysisResult:
    """Re-run the skill assessment agent on already-tracked telemetry (picks up live rules.yaml edits)."""
    job = _load_job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=400, detail="Job must be completed before reassessing.")
    skill_meta, quality, findings, summary = assess_squat_session(
        job.frame_telemetry, job.repetitions
    )
    job.skill_metadata = skill_meta
    job.quality_report = quality
    job.findings = findings
    job.overall_summary = summary
    _save_job(job)
    return job


@app.get("/api/jobs/{job_id}/video")
def stream_source_video(job_id: str) -> FileResponse:
    job_dir = JOBS_DIR / job_id
    playable = job_dir / "playable.mp4"
    if playable.exists():
        return FileResponse(playable, media_type="video/mp4")
    for p in job_dir.glob("source.*"):
        return FileResponse(p, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="Video file not found.")


@app.get("/api/jobs/{job_id}/annotated-video")
def download_annotated_video(job_id: str) -> FileResponse:
    job = _load_job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete.")

    job_dir = JOBS_DIR / job_id
    annotated = job_dir / "annotated.mp4"
    if not annotated.exists():
        playable = job_dir / "playable.mp4"
        if not playable.exists():
            playable = next(job_dir.glob("source.*"), None)
        if playable is None:
            raise HTTPException(status_code=404, detail="Source video missing.")
        render_annotated_mp4(playable, annotated, job.frame_telemetry, job.repetitions)

    return FileResponse(
        annotated,
        media_type="video/mp4",
        filename=f"squat_annotated_{job_id}.mp4",
    )


if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    idx_file = FRONTEND_DIR / "index.html"
    if not idx_file.exists():
        return HTMLResponse("<h1>Frontend not built yet.</h1>", status_code=404)
    return HTMLResponse(idx_file.read_text(encoding="utf-8"))
