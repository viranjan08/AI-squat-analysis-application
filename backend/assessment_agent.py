from __future__ import annotations

import json
import os
from typing import Any, Optional

from .models import (
    CriterionFinding,
    FrameTelemetry,
    OverallSummary,
    RepSegment,
    VideoQualityReport,
)
from .skill_loader import load_skill_rules


def _get_criterion_map(rules: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in rules.get("criteria", [])}


def _evaluate_squat_depth(
    rep: RepSegment,
    bottom_frame: Optional[FrameTelemetry],
    criterion: dict[str, Any],
) -> CriterionFinding:
    cfg = criterion.get("evaluation_config", {})
    fb = criterion.get("feedback", {})
    pass_min = float(cfg.get("pass_min_thigh_below_horizontal_deg", 2.0))
    band = cfg.get("borderline_band_deg", [-3.0, 2.0])
    min_conf = float(cfg.get("min_landmark_confidence", 0.45))

    m = rep.measurements
    hip = bottom_frame.landmarks.get("hip") if bottom_frame else None
    knee = bottom_frame.landmarks.get("knee") if bottom_frame else None

    if (
        bottom_frame is None
        or hip is None
        or knee is None
        or hip.status == "occluded"
        or knee.status == "occluded"
        or hip.confidence < min_conf
        or knee.confidence < min_conf
        or m.bottom_thigh_below_parallel_deg is None
    ):
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=None,
            measurement_basis="unobservable",
            explanation=(
                f"At bottom frame #{rep.bottom_frame} ({rep.bottom_sec:.2f}s), "
                f"hip status={hip.status if hip else 'missing'} (conf={(hip.confidence if hip else 0.0):.2f}), "
                f"knee status={knee.status if knee else 'missing'} (conf={(knee.confidence if knee else 0.0):.2f})."
            ),
            uncertainty_note="Insufficient landmark visibility at the bottom position to determine depth without guessing.",
            actionable_feedback=fb.get("cannot_assess", "Ensure hip and knee are clearly visible in side view."),
        )

    angle = m.bottom_thigh_below_parallel_deg
    basis = "observed" if (hip.status == "observed" and knee.status == "observed") else "estimated"
    if angle >= 0:
        obs_str = f"Thigh {angle:.1f}° below parallel ({angle:+.1f}°, hip vs knee center)"
    else:
        obs_str = f"Thigh {abs(angle):.1f}° above parallel ({angle:+.1f}°, hip vs knee center)"

    proxy_note = (
        "Engineering proxy note: pose tracking measures anatomical hip & knee joint centers rather than "
        "surface shorts crease (B) and top of patella (A) from Ref p. 2 Fig. 2-1."
    )
    if basis == "estimated":
        proxy_note += " One or more bottom landmarks were partially occluded and estimated."

    if angle >= pass_min and basis == "observed":
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="meets_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Hip center dropped {angle:.1f}° below horizontal relative to knee center at the bottom of Rep {rep.rep_index}.",
            uncertainty_note=proxy_note,
            actionable_feedback=fb.get("meets_standard", ""),
        )

    if band[0] <= angle < pass_min or (angle >= pass_min and basis == "estimated"):
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=(
                f"Bottom thigh angle ({angle:+.1f}°) falls within the [{band[0]:+.1f}°, {pass_min:+.1f}°] "
                f"parallel uncertainty zone (basis: {basis})."
            ),
            uncertainty_note=(
                proxy_note
                + " Because the joint-center proxy sits slightly differently from the shorts-crease-to-patella plane, "
                "a borderline value near 0° is marked cannot_assess rather than inventing precision."
            ),
            actionable_feedback=fb.get("borderline", fb.get("cannot_assess", "")),
        )

    return CriterionFinding(
        rep_index=rep.rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="does_not_meet_standard",
        timestamp_sec=rep.bottom_sec,
        frame_index=rep.bottom_frame,
        observed_measurement=obs_str,
        measurement_basis=basis,
        explanation=f"Hip remained above parallel with the knee ({angle:+.1f}°, below the {band[0]:+.1f}° threshold) at the lowest point.",
        uncertainty_note=proxy_note,
        actionable_feedback=fb.get("does_not_meet_standard", ""),
    )


def _evaluate_bar_path(
    rep: RepSegment,
    criterion: dict[str, Any],
) -> CriterionFinding:
    cfg = criterion.get("evaluation_config", {})
    fb = criterion.get("feedback", {})
    max_drift_fl = float(cfg.get("max_drift_foot_lengths_pass", 0.40))
    max_offset_fl = float(cfg.get("max_offset_from_midfoot_foot_lengths_pass", 0.45))
    min_bar_ratio = float(cfg.get("min_barbell_observed_ratio", 0.40))
    min_foot_ratio = float(cfg.get("min_foot_observed_ratio", cfg.get("min_foot_confidence", 0.40)))

    m = rep.measurements
    if (
        m.bar_observed_ratio < min_bar_ratio
        or m.foot_observed_ratio < min_foot_ratio
        or m.bar_horizontal_drift_fl is None
        or m.bar_mean_abs_offset_midfoot_fl is None
    ):
        reasons = []
        if m.bar_observed_ratio < min_bar_ratio:
            reasons.append(f"barbell directly observed in only {m.bar_observed_ratio*100:.0f}% of rep frames")
        if m.foot_observed_ratio < min_foot_ratio:
            reasons.append(f"foot landmarks (heel/toe) observed in only {m.foot_observed_ratio*100:.0f}% of rep frames")
        if m.bar_horizontal_drift_fl is None:
            reasons.append("foot scale reference missing")
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=None,
            measurement_basis="unobservable",
            explanation=f"Insufficient visual tracking for bar-over-midfoot assessment: {'; '.join(reasons)}.",
            uncertainty_note="Midfoot balance requires both an unoccluded barbell/plate hub and visible heel/toe landmarks.",
            actionable_feedback=fb.get("cannot_assess", ""),
        )

    drift = m.bar_horizontal_drift_fl
    offset = m.bar_mean_abs_offset_midfoot_fl
    obs_str = f"Drift {drift:.2f} foot-lengths; mean offset {offset:.2f} foot-lengths from midfoot"
    basis = "observed" if m.bar_observed_ratio >= 0.75 else "mixed"
    uncertainty = (
        f"Barbell directly tracked in {m.bar_observed_ratio*100:.0f}% of frames; midfoot is geometrically estimated "
        "as the midpoint of heel and toe markers. Operational tolerance "
        f"(drift <= {max_drift_fl:.2f} FL, offset <= {max_offset_fl:.2f} FL) approximates the document's qualitative "
        "vertical-over-midfoot standard (Ref pp. 6–11); load weight is unknown (Ref p. 8 notes light loads tolerate slight forward offset)."
    )

    if drift <= max_drift_fl and offset <= max_offset_fl:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="meets_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Bar path stayed compact (drift {drift:.2f} FL <= {max_drift_fl:.2f} FL) and centered near midfoot (offset {offset:.2f} FL <= {max_offset_fl:.2f} FL).",
            uncertainty_note=uncertainty,
            actionable_feedback=fb.get("meets_standard", ""),
        )

    return CriterionFinding(
        rep_index=rep.rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="does_not_meet_standard",
        timestamp_sec=rep.bottom_sec,
        frame_index=rep.bottom_frame,
        observed_measurement=obs_str,
        measurement_basis=basis,
        explanation=(
            f"Bar path exhibited horizontal drift ({drift:.2f} FL) or off-midfoot deviation ({offset:.2f} FL) "
            f"exceeding the vertical-balance tolerance ({max_drift_fl:.2f} / {max_offset_fl:.2f} FL)."
        ),
        uncertainty_note=uncertainty,
        actionable_feedback=fb.get("does_not_meet_standard", ""),
    )


def _evaluate_back_angle(
    rep: RepSegment,
    bottom_frame: Optional[FrameTelemetry],
    criterion: dict[str, Any],
) -> CriterionFinding:
    cfg = criterion.get("evaluation_config", {})
    fb = criterion.get("feedback", {})
    acceptable_range = cfg.get("acceptable_bottom_range_deg", [28.0, 62.0])
    too_vert = float(cfg.get("too_vertical_deg", 65.0))
    too_horiz = float(cfg.get("too_horizontal_deg", 25.0))
    min_conf = float(cfg.get("min_landmark_confidence", 0.45))

    shoulder = bottom_frame.landmarks.get("shoulder") if bottom_frame else None
    hip = bottom_frame.landmarks.get("hip") if bottom_frame else None
    angle = rep.measurements.bottom_back_angle_deg

    if (
        bottom_frame is None
        or shoulder is None
        or hip is None
        or shoulder.status == "occluded"
        or hip.status == "occluded"
        or shoulder.confidence < min_conf
        or hip.confidence < min_conf
        or angle is None
    ):
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=None,
            measurement_basis="unobservable",
            explanation="Shoulder or hip landmark was occluded or low-confidence at the bottom position.",
            uncertainty_note="Requires visible shoulder and hip landmarks to estimate torso inclination to the floor.",
            actionable_feedback=fb.get("cannot_assess", ""),
        )

    basis = "observed" if (shoulder.status == "observed" and hip.status == "observed") else "estimated"
    obs_str = f"Bottom back angle {angle:.1f}° from horizontal"
    uncertainty = (
        f"Document states 'about 45 degrees, not at all vertical' (Ref p. 22) without rigid cutoffs; the "
        f"[{acceptable_range[0]:.0f}°, {acceptable_range[1]:.0f}°] band is an operational tolerance accounting for lifter "
        "limb proportions and 2D shoulder-to-hip line approximation. "
        "Subtle lumbar flexion cannot be reliably separated from neutral spine if clothing/plates obscure the lower back."
    )

    if acceptable_range[0] <= angle <= acceptable_range[1]:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="meets_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Bottom torso angle ({angle:.1f}°) is in the inclined low-bar range (~45°, Ref p. 22).",
            uncertainty_note=uncertainty,
            actionable_feedback=fb.get("meets_standard", ""),
        )

    if angle > acceptable_range[1]:
        detail = "strongly vertical" if angle >= too_vert else "more vertical than typical ~45° low-bar angle"
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="does_not_meet_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Torso was {detail} ({angle:.1f}° > {acceptable_range[1]:.0f}°), resembling a high-bar or front-squat posture.",
            uncertainty_note=uncertainty,
            actionable_feedback=fb.get("does_not_meet_standard_vertical", ""),
        )

    detail = "collapsed near horizontal" if angle <= too_horiz else "more horizontal than typical ~45° range"
    return CriterionFinding(
        rep_index=rep.rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="does_not_meet_standard",
        timestamp_sec=rep.bottom_sec,
        frame_index=rep.bottom_frame,
        observed_measurement=obs_str,
        measurement_basis=basis,
        explanation=f"Torso was {detail} ({angle:.1f}° < {acceptable_range[0]:.0f}°), risking forward bar drift.",
        uncertainty_note=uncertainty,
        actionable_feedback=fb.get("does_not_meet_standard_horizontal", ""),
    )


def _evaluate_hip_drive(
    rep: RepSegment,
    criterion: dict[str, Any],
) -> CriterionFinding:
    cfg = criterion.get("evaluation_config", {})
    fb = criterion.get("feedback", {})
    max_dwell = float(cfg.get("max_bottom_dwell_sec", 1.0))
    max_chest_lead = float(cfg.get("max_chest_lead_deg", 12.0))
    max_hip_strip = float(cfg.get("max_hip_strip_deg", -10.0))

    m = rep.measurements
    if (
        m.turnaround_dwell_sec is None
        or m.early_ascent_back_angle_delta_deg is None
        or m.pose_observed_ratio < 0.45
    ):
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=None,
            measurement_basis="unobservable",
            explanation="Hip or shoulder tracking was incomplete during turnaround and early ascent.",
            uncertainty_note="Continuous hip and shoulder visibility across the bottom transition is required.",
            actionable_feedback=fb.get("cannot_assess", ""),
        )

    dwell = m.turnaround_dwell_sec
    delta = m.early_ascent_back_angle_delta_deg
    obs_str = f"Bottom dwell {dwell:.2f}s; early-ascent back-angle delta {delta:+.1f}°"
    basis = "observed" if m.pose_observed_ratio >= 0.75 else "mixed"

    if dwell > max_dwell:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="does_not_meet_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Lifter paused ~{dwell:.2f}s at the bottom (> {max_dwell:.1f}s operational threshold), losing stretch-reflex rebound.",
            uncertainty_note="Document states 'don't stop at the bottom' (Ref p. 32) without a numeric seconds cutoff; if intentionally performing pause squats, this pause is deliberate.",
            actionable_feedback=fb.get("does_not_meet_standard_pause", ""),
        )

    if delta > max_chest_lead:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="does_not_meet_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Back angle pitched {delta:+.1f}° more vertical in early ascent (> {max_chest_lead:+.0f}° operational threshold), indicating chest lifted before hip drive.",
            uncertainty_note="Measured over the first 25% of hip vertical ascent; numeric angle delta threshold is an operational approximation of Ref p. 35.",
            actionable_feedback=fb.get("does_not_meet_standard_chest_lead", ""),
        )

    if delta < max_hip_strip:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="does_not_meet_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Torso pitched {delta:+.1f}° more horizontal in early ascent (< {max_hip_strip:+.0f}° operational threshold; hips rose faster than shoulders).",
            uncertainty_note="Measured over the first 25% of hip vertical ascent; numeric angle delta threshold is an operational approximation of Ref p. 32.",
            actionable_feedback=fb.get("does_not_meet_standard_strip", ""),
        )

    return CriterionFinding(
        rep_index=rep.rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="meets_standard",
        timestamp_sec=rep.bottom_sec,
        frame_index=rep.bottom_frame,
        observed_measurement=obs_str,
        measurement_basis=basis,
        explanation=f"Smooth bottom turnaround ({dwell:.2f}s) with coordinated hip-and-chest rise ({delta:+.1f}° early torso change).",
        uncertainty_note="Assessed from 2D hip/shoulder kinematics using operational tolerances (dwell <= "
        f"{max_dwell:.1f}s, delta in [{max_hip_strip:+.0f}°, {max_chest_lead:+.0f}°]); internal muscle recruitment is inferred.",
        actionable_feedback=fb.get("meets_standard", ""),
    )


def _evaluate_foot_stability(
    rep: RepSegment,
    criterion: dict[str, Any],
) -> CriterionFinding:
    cfg = criterion.get("evaluation_config", {})
    fb = criterion.get("feedback", {})
    max_lift = float(cfg.get("max_heel_lift_foot_lengths", 0.12))
    min_foot_ratio = float(cfg.get("min_foot_observed_ratio", cfg.get("min_foot_confidence", 0.45)))

    m = rep.measurements
    if m.foot_observed_ratio < min_foot_ratio or m.max_heel_lift_fl is None:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=None,
            measurement_basis="unobservable",
            explanation=f"Foot landmarks were only observed in {m.foot_observed_ratio*100:.0f}% of frames or cropped/occluded.",
            uncertainty_note="Shoes/heels/toes must be fully visible inside the frame to check heel lift.",
            actionable_feedback=fb.get("cannot_assess", ""),
        )

    lift = m.max_heel_lift_fl
    obs_str = f"Max heel lift {lift:.2f} foot-lengths"
    basis = "observed" if m.foot_observed_ratio >= 0.75 else "mixed"

    if lift <= max_lift:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="meets_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis=basis,
            explanation=f"Heel stayed planted on the floor (max vertical shift {lift:.2f} FL <= {max_lift:.2f} FL).",
            uncertainty_note=f"Minor shoe/landmark jitter near the floor is absorbed by the {max_lift:.2f} FL operational tolerance.",
            actionable_feedback=fb.get("meets_standard", ""),
        )

    return CriterionFinding(
        rep_index=rep.rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="does_not_meet_standard",
        timestamp_sec=rep.bottom_sec,
        frame_index=rep.bottom_frame,
        observed_measurement=obs_str,
        measurement_basis=basis,
        explanation=f"Heel appeared to lift ({lift:.2f} FL > {max_lift:.2f} FL), indicating forward balance shift.",
        uncertainty_note="Verify visually whether the heel visibly leaves the shoe sole/floor or if rack/plate shadows affected ankle/heel tracking.",
        actionable_feedback=fb.get("does_not_meet_standard", ""),
    )


def _evaluate_eye_gaze(
    rep: RepSegment,
    bottom_frame: Optional[FrameTelemetry],
    criterion: dict[str, Any],
) -> CriterionFinding:
    cfg = criterion.get("evaluation_config", {})
    fb = criterion.get("feedback", {})
    upward_thresh = float(cfg.get("upward_head_pitch_deg", 18.0))
    min_conf = float(cfg.get("min_head_confidence", 0.50))

    ear = bottom_frame.landmarks.get("ear") if bottom_frame else None
    nose = bottom_frame.landmarks.get("nose") if bottom_frame else None
    pitch = rep.measurements.bottom_head_pitch_deg

    if (
        bottom_frame is None
        or ear is None
        or nose is None
        or ear.status != "observed"
        or nose.status != "observed"
        or ear.confidence < min_conf
        or nose.confidence < min_conf
        or rep.measurements.head_observed_ratio < min_conf
        or pitch is None
    ):
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="cannot_assess",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=None,
            measurement_basis="unobservable",
            explanation="Head/facial landmarks (ear/nose) were occluded (e.g., by barbell plates) or low-confidence at bottom.",
            uncertainty_note="Eye gaze direction itself cannot be tracked if plates block the profile face.",
            actionable_feedback=fb.get("cannot_assess", ""),
        )

    obs_str = f"Head pitch (ear->nose) {pitch:+.1f}° from horizontal"
    uncertainty = (
        "Head pitch estimates cervical tilt via ear-to-nose vector; actual eye-ball focal distance "
        "(4–5 ft ahead on floor, Ref p. 24) cannot be directly verified from profile landmarks."
    )

    if pitch > upward_thresh:
        return CriterionFinding(
            rep_index=rep.rep_index,
            criterion_id=criterion["id"],
            criterion_name=criterion["name"],
            category=criterion["category"],
            observability=criterion["observability"],
            source_citations=criterion["source_citations"],
            result="does_not_meet_standard",
            timestamp_sec=rep.bottom_sec,
            frame_index=rep.bottom_frame,
            observed_measurement=obs_str,
            measurement_basis="observed",
            explanation=f"Head pitched upward ({pitch:+.1f}° > {upward_thresh:.0f}°), indicating cervical extension / looking up.",
            uncertainty_note=uncertainty,
            actionable_feedback=fb.get("does_not_meet_standard", ""),
        )

    return CriterionFinding(
        rep_index=rep.rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="meets_standard",
        timestamp_sec=rep.bottom_sec,
        frame_index=rep.bottom_frame,
        observed_measurement=obs_str,
        measurement_basis="observed",
        explanation=f"Head pitch ({pitch:+.1f}°) remained neutral/chin-down rather than craned upward.",
        uncertainty_note=uncertainty,
        actionable_feedback=fb.get("meets_standard", ""),
    )


def _build_unassessable_finding(
    criterion: dict[str, Any],
    rep_index: Optional[int],
    reason: str,
    timestamp_sec: Optional[float] = None,
    frame_index: Optional[int] = None,
) -> CriterionFinding:
    fb = criterion.get("feedback", {})
    return CriterionFinding(
        rep_index=rep_index,
        criterion_id=criterion["id"],
        criterion_name=criterion["name"],
        category=criterion["category"],
        observability=criterion["observability"],
        source_citations=criterion["source_citations"],
        result="cannot_assess",
        timestamp_sec=timestamp_sec,
        frame_index=frame_index,
        observed_measurement=None,
        measurement_basis="unobservable",
        explanation=reason,
        uncertainty_note="Side-view camera geometry or visual occlusion prevents reliable verification.",
        actionable_feedback=fb.get("cannot_assess", criterion.get("document_standard", "")),
    )


def build_video_quality_report(
    telemetry: list[FrameTelemetry],
    repetitions: list[RepSegment],
) -> VideoQualityReport:
    if not telemetry:
        return VideoQualityReport(
            view_type="unclear_view",
            is_side_view=False,
            facing_direction="unknown",
            near_side="unknown",
            pose_observed_ratio=0.0,
            barbell_observed_ratio=0.0,
            foot_observed_ratio=0.0,
            framing_warnings=["No readable frames could be decoded from this video."],
            suitable_for_assessment=False,
            suitability_summary="Video could not be decoded or contained zero valid frames.",
        )

    n = len(telemetry)
    pose_obs = sum(
        1
        for f in telemetry
        if f.landmarks.get("hip") and f.landmarks["hip"].status == "observed"
        and f.landmarks.get("knee") and f.landmarks["knee"].status == "observed"
        and f.landmarks.get("shoulder") and f.landmarks["shoulder"].status != "occluded"
    ) / n
    bar_obs = sum(
        1 for f in telemetry if f.barbell and f.barbell.status == "observed"
    ) / n
    foot_obs = sum(
        1
        for f in telemetry
        if f.landmarks.get("heel") and f.landmarks["heel"].status == "observed"
        and f.landmarks.get("foot_index") and f.landmarks["foot_index"].status == "observed"
    ) / n

    # Determine facing direction from near-side heel vs toe
    dx_list = []
    shoulder_sep_ratios = []
    near_sides = []
    edge_cropped_frames = 0

    for f in telemetry:
        if f.near_side != "unknown":
            near_sides.append(f.near_side)
        heel = f.landmarks.get("heel")
        toe = f.landmarks.get("foot_index")
        if heel and toe and heel.status != "occluded" and toe.status != "occluded":
            dx_list.append(toe.x - heel.x)

        ls = f.landmarks.get("left_shoulder")
        rs = f.landmarks.get("right_shoulder")
        sh = f.landmarks.get("shoulder")
        hp = f.landmarks.get("hip")
        if ls and rs and sh and hp and sh.status != "occluded" and hp.status != "occluded":
            torso_h = max(0.05, ((sh.x - hp.x) ** 2 + (sh.y - hp.y) ** 2) ** 0.5)
            shoulder_sep_ratios.append(abs(ls.x - rs.x) / torso_h)

        # Check if critical points touch image boundary
        for k in ("shoulder", "hip", "knee", "ankle", "heel", "foot_index"):
            pt = f.landmarks.get(k)
            if pt and pt.status != "occluded":
                if pt.x < 0.02 or pt.x > 0.98 or pt.y < 0.02 or pt.y > 0.98:
                    edge_cropped_frames += 1
                    break

    facing = "unknown"
    if dx_list:
        med_dx = sorted(dx_list)[len(dx_list) // 2]
        if med_dx > 0.01:
            facing = "right_facing"
        elif med_dx < -0.01:
            facing = "left_facing"

    near_side = "unknown"
    if near_sides:
        near_side = max(set(near_sides), key=near_sides.count)

    is_side_view = True
    view_type = "side_view"
    warnings: list[str] = []

    if shoulder_sep_ratios:
        med_sep = sorted(shoulder_sep_ratios)[len(shoulder_sep_ratios) // 2]
        if med_sep > 0.55:
            is_side_view = False
            view_type = "oblique_or_front_view"
            warnings.append(
                f"Camera angle appears front-facing or strongly oblique (shoulder separation ratio {med_sep:.2f}). "
                "Side-view depth, bar path, and back angle measurements will be unreliable or distorted."
            )
        elif med_sep > 0.35:
            warnings.append(
                f"Camera angle appears slightly oblique (shoulder separation ratio {med_sep:.2f}); "
                "minor perspective parallax may affect horizontal bar-over-midfoot measurements."
            )
    elif pose_obs < 0.25:
        is_side_view = False
        view_type = "unclear_view"

    if pose_obs < 0.40:
        warnings.append(f"Primary body landmarks were clearly observed in only {pose_obs*100:.0f}% of frames.")
    if bar_obs < 0.35:
        warnings.append(
            f"Barbell/plate center was directly tracked in only {bar_obs*100:.0f}% of frames "
            "(shoulder-proxy estimates or occlusions limit bar-path confidence)."
        )
    if foot_obs < 0.40:
        warnings.append(
            f"Foot landmarks (heel/toe) were clearly observed in only {foot_obs*100:.0f}% of frames "
            "(midfoot balance and heel lift cannot be verified when feet are cropped or blocked)."
        )
    if edge_cropped_frames > n * 0.2:
        warnings.append("Subject approaches or exits frame edges in >20% of frames; framing may be too tight.")
    if not repetitions:
        warnings.append("No complete squat repetitions met the minimum vertical hip excursion threshold.")

    suitable = is_side_view and pose_obs >= 0.40 and len(repetitions) > 0
    if suitable:
        summary = (
            f"Valid side-view recording ({facing.replace('_', ' ')}, {near_side}-side facing camera) with "
            f"{len(repetitions)} detected repetition(s). Pose observed {pose_obs*100:.0f}%, barbell {bar_obs*100:.0f}%, feet {foot_obs*100:.0f}%."
        )
    else:
        summary = (
            "Recording is unsuitable or incomplete for reliable side-view squat assessment. "
            + " ".join(warnings[:2])
        )

    return VideoQualityReport(
        view_type=view_type,  # type: ignore[arg-type]
        is_side_view=is_side_view,
        facing_direction=facing,  # type: ignore[arg-type]
        near_side=near_side,  # type: ignore[arg-type]
        pose_observed_ratio=round(pose_obs, 3),
        barbell_observed_ratio=round(bar_obs, 3),
        foot_observed_ratio=round(foot_obs, 3),
        framing_warnings=warnings,
        suitable_for_assessment=suitable,
        suitability_summary=summary,
    )


def _optional_llm_synthesis(
    summary_payload: dict[str, Any],
    skill_rules: dict[str, Any],
) -> Optional[str]:
    """Optional Gemini synthesis over verified findings (never invents measurements).

    Runs only if GEMINI_API_KEY or GOOGLE_API_KEY is configured in the environment.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = (
            "You are an expert barbell squat coach summarizing verified biomechanical findings.\n"
            "STRICT RULES:\n"
            "1. Only reference measurements, timestamps, and outcomes present in the JSON below.\n"
            "2. Only cite rules/pages present in the skill criteria.\n"
            "3. Never turn 'cannot_assess' into a pass or fail.\n"
            "4. Write 3-4 concise sentences for a non-technical lifter explaining what went well, "
            "the #1 priority fix (with reference page citation), and what could not be assessed from side view.\n\n"
            f"Skill: {skill_rules.get('skill_id')} v{skill_rules.get('skill_version')}\n"
            f"Findings JSON:\n{json.dumps(summary_payload, indent=2)}"
        )
        resp = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
        text = getattr(resp, "text", None)
        return text.strip() if text else None
    except Exception:
        return None


def assess_squat_session(
    telemetry: list[FrameTelemetry],
    repetitions: list[RepSegment],
) -> tuple[dict[str, Any], VideoQualityReport, list[CriterionFinding], OverallSummary]:
    """Run the skill-driven squat assessment on tracked telemetry and repetitions."""
    rules = load_skill_rules()
    criteria = rules.get("criteria", [])
    cmap = _get_criterion_map(rules)
    frame_lookup = {f.frame_index: f for f in telemetry}

    quality = build_video_quality_report(telemetry, repetitions)
    findings: list[CriterionFinding] = []

    skill_meta = {
        "skill_id": rules.get("skill_id"),
        "skill_version": rules.get("skill_version"),
        "source_document": rules.get("source_document"),
        "citation_convention": rules.get("citation_convention"),
        "criteria_count": len(criteria),
    }

    if not quality.is_side_view or quality.pose_observed_ratio < 0.35 or not repetitions:
        # Still emit explicit cannot_assess findings for transparency
        if not quality.is_side_view:
            reason = "Camera view is not a usable side view (" + quality.view_type + ")."
        elif quality.pose_observed_ratio < 0.35:
            reason = (
                f"Primary body landmarks were observed in only {quality.pose_observed_ratio*100:.0f}% "
                "of frames (poor framing or severe occlusion)."
            )
        else:
            reason = "No complete squat repetitions were detected in the video."
        for crit in criteria:
            findings.append(
                _build_unassessable_finding(
                    crit,
                    rep_index=None,
                    reason=f"{reason} {quality.suitability_summary}",
                )
            )
    else:
        # Evaluate rep-by-rep for side-view assessable & partially assessable criteria
        for rep in repetitions:
            b_frame = frame_lookup.get(rep.bottom_frame)
            if "squat_depth" in cmap:
                findings.append(_evaluate_squat_depth(rep, b_frame, cmap["squat_depth"]))
            if "bar_path_midfoot" in cmap:
                findings.append(_evaluate_bar_path(rep, cmap["bar_path_midfoot"]))
            if "back_angle" in cmap:
                findings.append(_evaluate_back_angle(rep, b_frame, cmap["back_angle"]))
            if "hip_drive_ascent" in cmap:
                findings.append(_evaluate_hip_drive(rep, cmap["hip_drive_ascent"]))
            if "foot_stability" in cmap:
                findings.append(_evaluate_foot_stability(rep, cmap["foot_stability"]))
            if "eye_gaze_neck" in cmap:
                findings.append(_evaluate_eye_gaze(rep, b_frame, cmap["eye_gaze_neck"]))
            if "bar_placement_low_bar" in cmap:
                findings.append(
                    _build_unassessable_finding(
                        cmap["bar_placement_low_bar"],
                        rep_index=rep.rep_index,
                        timestamp_sec=rep.bottom_sec,
                        frame_index=rep.bottom_frame,
                        reason=(
                            "Exact low-bar placement below the spine of the scapula cannot be reliably "
                            "verified from a side-view video because plates/arms cover the upper back and "
                            "scapular spine landmarks cannot be palpated visually."
                        ),
                    )
                )

        # Evaluate set-level / non-side-view criteria once per set
        for crit in criteria:
            if crit["observability"] in ("cannot_assess_from_side_view", "conditionally_assessable"):
                findings.append(
                    _build_unassessable_finding(
                        crit,
                        rep_index=None,
                        reason=crit.get("feedback", {}).get(
                            "cannot_assess",
                            "Criterion is not observable from a 2D side-view squat clip.",
                        ),
                    )
                )

    meets_count = sum(1 for f in findings if f.result == "meets_standard")
    dnm_count = sum(1 for f in findings if f.result == "does_not_meet_standard")
    ca_count = sum(1 for f in findings if f.result == "cannot_assess")

    strengths = []
    corrections = []
    unassessable = []

    seen_strength_ids = set()
    seen_corr_ids = set()
    seen_ua_ids = set()

    for f in findings:
        if f.result == "meets_standard" and f.criterion_id not in seen_strength_ids:
            seen_strength_ids.add(f.criterion_id)
            strengths.append(f"{f.criterion_name}: {f.actionable_feedback}")
        elif f.result == "does_not_meet_standard" and f.criterion_id not in seen_corr_ids:
            seen_corr_ids.add(f.criterion_id)
            rep_lbl = f"Rep {f.rep_index}" if f.rep_index else "Set"
            corrections.append(f"[{rep_lbl}] {f.criterion_name}: {f.actionable_feedback}")
        elif f.result == "cannot_assess" and f.criterion_id not in seen_ua_ids:
            seen_ua_ids.add(f.criterion_id)
            unassessable.append(f"{f.criterion_name} ({f.observability}): {f.explanation}")

    if not repetitions:
        headline = "No complete squat repetitions detected — see recording diagnostics below."
    elif not quality.is_side_view:
        headline = "Recording does not appear to be a side view — criteria marked cannot assess."
    elif dnm_count == 0 and meets_count > 0:
        headline = (
            f"Detected {len(repetitions)} rep(s): all {meets_count} assessable checks met the "
            f"reference standard ({ca_count} unassessable from side view)."
        )
    else:
        headline = (
            f"Detected {len(repetitions)} rep(s): {meets_count} check(s) met standard, "
            f"{dnm_count} need correction, {ca_count} cannot be assessed from this recording."
        )

    llm_note = _optional_llm_synthesis(
        {
            "quality": quality.model_dump(),
            "reps": len(repetitions),
            "counts": {"meets": meets_count, "does_not_meet": dnm_count, "cannot_assess": ca_count},
            "corrections": corrections[:4],
            "strengths": strengths[:4],
        },
        rules,
    )

    overall = OverallSummary(
        total_reps_detected=len(repetitions),
        meets_count=meets_count,
        does_not_meet_count=dnm_count,
        cannot_assess_count=ca_count,
        headline=headline,
        key_strengths=strengths,
        priority_corrections=corrections,
        unassessable_limitations=unassessable,
        llm_coaching_note=llm_note,
    )

    return skill_meta, quality, findings, overall
