# Verification Evidence

## 1. Common Sample Video (`samples/common_sample.mp4`)
- **Source**: `https://youtube.com/shorts/TRvg083BrXY` (1080×1920, 30.0 fps, 236 frames, 7.87s; sampled at 15.0 fps = 118 frames).
- **Quality & Tracking Verification**:
  - View detected: `side_view` (`left_facing`, `near_side = left`), `suitable_for_assessment = True`.
  - Tracking coverage: `pose_observed_ratio = 100%` (with shoulder explicitly tagged `estimated` when behind the 45 lb bumper plate), `barbell_observed_ratio = 98.3%`, `foot_observed_ratio = 100%`.
  - Visual inspection of exported bottom frames (`evidence/exported_rep1_bottom.jpg`, `evidence/exported_rep2_bottom.jpg`) confirmed:
    - Yellow barbell hub marker sits directly on the metallic sleeve center; descent bar path (cyan) tracks smoothly without rack-post spikes.
    - Solid circles appear on observed `hip`, `knee`, `ankle`, `heel`, and `foot_index`; hollow dashed ring appears on `shoulder` behind the plate; midfoot plumb line passes cleanly through the center of the shoe.
- **Repetitions & Document-Grounded Assessment** (full JSON snapshot in `evidence/common_sample_result.json`):
  - **2 repetitions detected**: Rep 1 (bottom @ `2.00s`, Frame #60), Rep 2 (bottom @ `6.00s`, Frame #180).
  - **Summary**: `6 meets_standard`, `4 does_not_meet_standard`, `9 cannot_assess`.
  - **Rep 1 & Rep 2 Key Findings**:
    - `squat_depth` (Ref pp. 2, 15, 17, 35): `does_not_meet_standard` — Rep 1 `Thigh 9.2° above parallel (-9.2°, hip vs knee center)`, Rep 2 `Thigh 10.7° above parallel (-10.7°, hip vs knee center)` (hip joint center remained slightly higher than knee joint center, resembling the half-squat boundary noted in Fig. 2-10).
    - `bar_path_midfoot` (Ref pp. 6–11, 32): `does_not_meet_standard` — Horizontal drift `0.65 FL` (Rep 1) / `0.58 FL` (Rep 2), with the bar shifting forward toward the forefoot at bottom relative to the midfoot plumb line.
    - `back_angle` (Ref pp. 9, 22, 32): `meets_standard` — `59.3°` (Rep 1) / `57.4°` (Rep 2) from horizontal (`basis=estimated` due to shoulder behind bumper plate).
    - `hip_drive_ascent` (Ref pp. 1–3, 22–23, 32): `meets_standard` — Turnaround dwell `0.20s` / `0.53s`; early ascent delta `+0.4°` / `+5.0°`.
    - `foot_stability` (Ref pp. 10, 22, 24): `meets_standard` — Max heel lift `0.04 FL` / `0.03 FL`.
    - `eye_gaze_neck` (Ref pp. 22–26): `cannot_assess` — `nose`/`ear` occluded behind the 45 lb bumper plate.
    - `bar_placement_low_bar` (Ref pp. 13–15, 29–30): `cannot_assess` — Upper back/scapular spine occluded by bumper plate.
    - Set-level non-side-view criteria (`unrack_walkout_rerack`, `stance_width_and_toes`, `knee_tracking_out`, `grip_and_wrists`, `breath_bracing`): `cannot_assess`.

## 2. Difficult / Unsuitable Recording (`samples/difficult_cropped_framing.mp4`)
- **Construction**: Cropped vertical framing (720×760, 7.87s) derived from the common sample to simulate tight gym framing that cuts off the lifter's shoes/ankles and bottom of the knees.
- **Expected & Observed Behavior** (full JSON snapshot in `evidence/difficult_cropped_result.json`):
  - `suitable_for_assessment = False`.
  - `pose_observed_ratio = 0%`, `foot_observed_ratio = 0%`.
  - Framing warnings explicitly report missing primary body landmarks and cropped foot landmarks.
  - All `12` criteria output `cannot_assess` rather than inventing precision on cropped limbs.

## 3. Additional Automated Tests (`tests/test_skill_and_assessment.py` & `tests/verify_e2e.py`)
- Invalid file upload (`.txt`): rejected immediately with HTTP `400`.
- Borderline depth (`-0.8°` inside `[-3.0°, +2.0°]` proxy uncertainty band): outputs `cannot_assess`.
- Frontal/oblique camera view (wide left/right shoulder separation): flagged as `oblique_or_front_view` (`suitable_for_assessment = False`) with all criteria marked `cannot_assess`.
- Non-squat standing/walking sway: detects `0` repetitions (`suitable_for_assessment = False`) with all criteria marked `cannot_assess`.
- Dynamic skill reload & live `rules.yaml` mutation (`assess_squat_session()` + `POST /api/jobs/{job_id}/reassess`): verified rule changes immediately alter assessment outcomes without modifying application code.
