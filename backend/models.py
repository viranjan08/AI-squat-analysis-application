from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


LandmarkStatus = Literal["observed", "estimated", "occluded"]
AssessmentOutcome = Literal["meets_standard", "does_not_meet_standard", "cannot_assess"]


class Point2D(BaseModel):
    """Normalized [0..1] image coordinates plus tracking provenance."""
    x: float
    y: float
    confidence: float = 0.0
    status: LandmarkStatus = "occluded"
    source: str = "mediapipe"
    note: Optional[str] = None


class FrameAngles(BaseModel):
    """Diagnostic angles defined in Reference pp. 9, 11 (Fig. 2-5)."""
    back_angle_deg: Optional[float] = None          # Torso plane to horizontal floor
    hip_angle_deg: Optional[float] = None           # Torso plane to femur
    knee_angle_deg: Optional[float] = None          # Femur to tibia (shank)
    thigh_below_parallel_deg: Optional[float] = None  # Positive = hip below knee
    head_pitch_deg: Optional[float] = None          # Ear-to-nose relative to horizontal


class FrameTelemetry(BaseModel):
    frame_index: int
    timestamp_sec: float
    near_side: Literal["left", "right", "unknown"]
    landmarks: dict[str, Point2D] = Field(default_factory=dict)
    barbell: Optional[Point2D] = None
    midfoot: Optional[Point2D] = None
    angles: FrameAngles = Field(default_factory=FrameAngles)
    bar_offset_from_midfoot_px: Optional[float] = None
    bar_offset_from_midfoot_fl: Optional[float] = None  # Normalized by foot length
    tracking_warnings: list[str] = Field(default_factory=list)


class RepMeasurements(BaseModel):
    bottom_thigh_below_parallel_deg: Optional[float] = None
    bottom_back_angle_deg: Optional[float] = None
    bottom_hip_angle_deg: Optional[float] = None
    bottom_knee_angle_deg: Optional[float] = None
    bottom_head_pitch_deg: Optional[float] = None
    early_ascent_back_angle_delta_deg: Optional[float] = None
    bar_horizontal_drift_px: Optional[float] = None
    bar_horizontal_drift_fl: Optional[float] = None
    bar_mean_abs_offset_midfoot_fl: Optional[float] = None
    bar_bottom_offset_midfoot_fl: Optional[float] = None
    max_heel_lift_fl: Optional[float] = None
    turnaround_dwell_sec: Optional[float] = None
    bar_observed_ratio: float = 0.0
    pose_observed_ratio: float = 0.0
    foot_observed_ratio: float = 0.0
    head_observed_ratio: float = 0.0
    hip_knee_status_at_bottom: str = "unknown"
    measurement_notes: list[str] = Field(default_factory=list)


class RepSegment(BaseModel):
    rep_index: int
    start_frame: int
    bottom_frame: int
    end_frame: int
    start_sec: float
    bottom_sec: float
    end_sec: float
    duration_sec: float
    measurements: RepMeasurements


class CriterionFinding(BaseModel):
    rep_index: Optional[int] = None  # None = set-level / non-rep criterion
    criterion_id: str
    criterion_name: str
    category: str
    observability: str
    source_citations: list[str]
    result: AssessmentOutcome
    timestamp_sec: Optional[float] = None
    frame_index: Optional[int] = None
    observed_measurement: Optional[str] = None
    measurement_basis: Literal["observed", "estimated", "mixed", "unobservable"] = "unobservable"
    explanation: str
    uncertainty_note: Optional[str] = None
    actionable_feedback: str


class VideoQualityReport(BaseModel):
    view_type: Literal["side_view", "oblique_or_front_view", "unclear_view"]
    is_side_view: bool
    facing_direction: Literal["left_facing", "right_facing", "unknown"]
    near_side: Literal["left", "right", "unknown"]
    pose_observed_ratio: float
    barbell_observed_ratio: float
    foot_observed_ratio: float
    framing_warnings: list[str] = Field(default_factory=list)
    suitable_for_assessment: bool
    suitability_summary: str


class VideoInfo(BaseModel):
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    sampled_fps: float
    sampled_frame_count: int


class OverallSummary(BaseModel):
    total_reps_detected: int
    meets_count: int
    does_not_meet_count: int
    cannot_assess_count: int
    headline: str
    key_strengths: list[str] = Field(default_factory=list)
    priority_corrections: list[str] = Field(default_factory=list)
    unassessable_limitations: list[str] = Field(default_factory=list)
    llm_coaching_note: Optional[str] = None


class AnalysisResult(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress_pct: int = 0
    stage_message: str = ""
    error_message: Optional[str] = None
    video_info: Optional[VideoInfo] = None
    skill_metadata: dict[str, Any] = Field(default_factory=dict)
    quality_report: Optional[VideoQualityReport] = None
    repetitions: list[RepSegment] = Field(default_factory=list)
    findings: list[CriterionFinding] = Field(default_factory=list)
    overall_summary: Optional[OverallSummary] = None
    frame_telemetry: list[FrameTelemetry] = Field(default_factory=list)
    source_video_url: Optional[str] = None
    annotated_video_url: Optional[str] = None
