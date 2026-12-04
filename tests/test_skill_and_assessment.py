from __future__ import annotations

import pathlib
import sys
import tempfile
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from backend.assessment_agent import assess_squat_session
from backend.models import FrameAngles, FrameTelemetry, Point2D, RepMeasurements, RepSegment
from backend.rep_detector import detect_repetitions
from backend.skill_loader import RULES_PATH, load_skill_rules


def _make_frame(
    idx: int,
    t: float,
    hip_y: float = 0.70,
    knee_y: float = 0.68,
    sh_x: float = 0.55,
    l_sh_x: float = 0.55,
    r_sh_x: float = 0.57,
    thigh_deg: float = 4.0,
    back_deg: float = 45.0,
    foot_status: str = "observed",
) -> FrameTelemetry:
    return FrameTelemetry(
        frame_index=idx,
        timestamp_sec=t,
        near_side="left",
        landmarks={
            "shoulder": Point2D(x=sh_x, y=0.45, confidence=0.9, status="observed"),
            "left_shoulder": Point2D(x=l_sh_x, y=0.45, confidence=0.9, status="observed"),
            "right_shoulder": Point2D(x=r_sh_x, y=0.45, confidence=0.9, status="observed"),
            "hip": Point2D(x=0.60, y=hip_y, confidence=0.95, status="observed"),
            "knee": Point2D(x=0.48, y=knee_y, confidence=0.95, status="observed"),
            "ankle": Point2D(x=0.52, y=0.88, confidence=0.95, status="observed"),
            "heel": Point2D(x=0.55, y=0.92, confidence=0.9, status=foot_status),  # type: ignore[arg-type]
            "foot_index": Point2D(x=0.43, y=0.92, confidence=0.9, status=foot_status),  # type: ignore[arg-type]
            "ear": Point2D(x=0.54, y=0.36, confidence=0.85, status="observed"),
            "nose": Point2D(x=0.50, y=0.37, confidence=0.85, status="observed"),
        },
        barbell=Point2D(x=0.50, y=0.42, confidence=0.9, status="observed"),
        midfoot=Point2D(x=0.49, y=0.92, confidence=0.9, status="estimated") if foot_status == "observed" else None,
        angles=FrameAngles(
            back_angle_deg=back_deg,
            hip_angle_deg=70.0,
            knee_angle_deg=65.0,
            thigh_below_parallel_deg=thigh_deg,
            head_pitch_deg=-10.0,
        ),
        bar_offset_from_midfoot_px=5.0,
        bar_offset_from_midfoot_fl=0.05,
    )


def test_borderline_depth_returns_cannot_assess() -> None:
    tel = [_make_frame(i, i / 15.0, thigh_deg=-0.8) for i in range(15)]
    rep = RepSegment(
        rep_index=1,
        start_frame=0,
        bottom_frame=7,
        end_frame=14,
        start_sec=0.0,
        bottom_sec=0.47,
        end_sec=0.93,
        duration_sec=0.93,
        measurements=RepMeasurements(
            bottom_thigh_below_parallel_deg=-0.8,
            bottom_back_angle_deg=45.0,
            bottom_head_pitch_deg=-10.0,
            early_ascent_back_angle_delta_deg=2.0,
            bar_horizontal_drift_px=15.0,
            bar_horizontal_drift_fl=0.15,
            bar_mean_abs_offset_midfoot_fl=0.08,
            max_heel_lift_fl=0.02,
            turnaround_dwell_sec=0.2,
            bar_observed_ratio=1.0,
            pose_observed_ratio=1.0,
            foot_observed_ratio=1.0,
            head_observed_ratio=1.0,
        ),
    )
    _, _, findings, _ = assess_squat_session(tel, [rep])
    depth = next(f for f in findings if f.criterion_id == "squat_depth")
    assert depth.result == "cannot_assess", f"Expected cannot_assess on borderline -0.8 deg, got {depth.result}"


def test_frontal_view_rejected_honestly() -> None:
    # Wide horizontal separation between left and right shoulders => frontal/oblique view
    tel = [_make_frame(i, i / 15.0, l_sh_x=0.35, r_sh_x=0.65) for i in range(15)]
    rep = RepSegment(
        rep_index=1,
        start_frame=0,
        bottom_frame=7,
        end_frame=14,
        start_sec=0.0,
        bottom_sec=0.47,
        end_sec=0.93,
        duration_sec=0.93,
        measurements=RepMeasurements(
            bottom_thigh_below_parallel_deg=5.0,
            bottom_back_angle_deg=45.0,
            bar_observed_ratio=1.0,
            pose_observed_ratio=1.0,
            foot_observed_ratio=1.0,
        ),
    )
    _, qual, findings, _ = assess_squat_session(tel, [rep])
    assert not qual.is_side_view
    assert qual.view_type == "oblique_or_front_view"
    assert all(f.result == "cannot_assess" for f in findings)


def test_dynamic_skill_reload() -> None:
    rules = load_skill_rules()
    assert rules["skill_id"] == "low-bar-squat-standard"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        modified = dict(rules)
        modified["skill_version"] = "9.9.9-test"
        yaml.safe_dump(modified, tf)
        tmp_path = pathlib.Path(tf.name)
    reloaded = load_skill_rules(tmp_path)
    assert reloaded["skill_version"] == "9.9.9-test"
    tmp_path.unlink(missing_ok=True)


def test_non_squat_motion_detects_zero_reps() -> None:
    # Subtle walking/standing sway (< 0.03 hip vertical shift) must not produce squat reps
    tel = [_make_frame(i, i / 15.0, hip_y=0.60 + 0.015 * ((i % 6) / 6.0)) for i in range(45)]
    reps = detect_repetitions(tel, sampled_fps=15.0, video_width=1080)
    assert reps == [], f"Expected 0 reps on non-squat sway, got {len(reps)}"
    _, qual, findings, _ = assess_squat_session(tel, reps)
    assert not qual.suitable_for_assessment
    assert all(f.result == "cannot_assess" for f in findings)


def test_live_rules_yaml_edit_changes_assessment() -> None:
    # Verify that editing rules.yaml changes assess_squat_session() without code edits
    tel = [_make_frame(i, i / 15.0, thigh_deg=-0.8) for i in range(15)]
    rep = RepSegment(
        rep_index=1,
        start_frame=0,
        bottom_frame=7,
        end_frame=14,
        start_sec=0.0,
        bottom_sec=0.47,
        end_sec=0.93,
        duration_sec=0.93,
        measurements=RepMeasurements(
            bottom_thigh_below_parallel_deg=-0.8,
            bottom_back_angle_deg=45.0,
            bar_observed_ratio=1.0,
            pose_observed_ratio=1.0,
            foot_observed_ratio=1.0,
        ),
    )
    _, _, before_findings, _ = assess_squat_session(tel, [rep])
    before_depth = next(f for f in before_findings if f.criterion_id == "squat_depth")
    assert before_depth.result == "cannot_assess"

    original_text = RULES_PATH.read_text(encoding="utf-8")
    try:
        rules = yaml.safe_load(original_text)
        for crit in rules["criteria"]:
            if crit["id"] == "squat_depth":
                crit["evaluation_config"]["pass_min_thigh_below_horizontal_deg"] = -2.0
                crit["evaluation_config"]["borderline_band_deg"] = [-5.0, -2.0]
        RULES_PATH.write_text(yaml.safe_dump(rules, sort_keys=False), encoding="utf-8")

        _, _, after_findings, _ = assess_squat_session(tel, [rep])
        after_depth = next(f for f in after_findings if f.criterion_id == "squat_depth")
        assert after_depth.result == "meets_standard", (
            f"Expected meets_standard after relaxing rules.yaml, got {after_depth.result}"
        )
    finally:
        RULES_PATH.write_text(original_text, encoding="utf-8")


if __name__ == "__main__":
    test_borderline_depth_returns_cannot_assess()
    test_frontal_view_rejected_honestly()
    test_dynamic_skill_reload()
    test_non_squat_motion_detects_zero_reps()
    test_live_rules_yaml_edit_changes_assessment()
    print("ALL UNIT TESTS PASSED!")
