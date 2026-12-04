# How AI Was Used & Errors Caught

## Delegation & Verification Workflow
- **Delegated to AI Coding Assistant**:
  - Extracting and structuring the 35-page reference PDF (`Document_for_skill.pdf`) into `skills/low_bar_squat_standard/SKILL.md` and `rules.yaml` with page/figure citations.
  - Scaffolding the FastAPI backend (`backend/app.py`), Pydantic models (`backend/models.py`), repetition segmenter (`backend/rep_detector.py`), and frontend UI (`frontend/`).
  - Writing automated unit and end-to-end verification tests (`tests/test_skill_and_assessment.py`, `tests/verify_e2e.py`).
- **Inspected & Verified Directly**:
  - Extracted raw frames from the common sample video (`samples/common_sample.mp4`), rendered tracked landmarks and bar paths onto JPEG frames, and visually inspected them before finalizing thresholds or UI claims.
  - Verified all HTTP endpoints, error codes, and exported annotated MP4 frames end-to-end.

## Meaningful Failures Caught & Corrected

### 1. MediaPipe `RunningMode.IMAGE` Dropout & Overconfident Occlusion Scores
- **What failed**: Initial single-frame `RunningMode.IMAGE` testing on `common_sample.mp4` returned **`NO POSE`** on bottom-of-squat frames (`frame_59`, `frame_177`) because the large black 45 lb bumper plate obscured the lifter's head and upper torso. Simultaneously, on standing frames (`frame_0`, `frame_118`), MediaPipe hallucinated `nose`, `ear`, and `shoulder` positions behind the solid black plate with `visibility > 0.98`.
- **How it was caught**: Printed per-frame landmark outputs and visually inspected `scratch_frames/pose_0.jpg` and `scratch_frames/pose_59.jpg`, seeing yellow `nose`/`ear` dots plotted right in the middle of the black bumper plate.
- **Fix applied**:
  1. Switched `PoseLandmarker` to `RunningMode.VIDEO`, achieving `118/118` sampled-frame tracking through the bottom of both reps.
  2. Added a geometric **plate occlusion gate** in `backend/pose_tracker.py` using the detected plate center and radius: landmarks inside `0.95 * plate_r` are downgraded to `occluded` (`nose`, `ear`) or `estimated` (`shoulder`, `elbow`) so `eye_gaze_neck` honestly outputs `cannot_assess` instead of grading an invisible face.

### 2. Barbell Tracker Latching onto Adjacent Black Rack Upright & Reflection Spikes
- **What failed**: The initial contour-based plate detector merged the black bumper plate with the adjacent black ROGUE rack upright in standing frames (`f=108..132`), pinning the tracked bar at `x=0.504` and producing large diagonal bar-path spikes above the lifter's head (`rep_1_bottom.jpg`, `rep_2_bottom.jpg`).
- **How it was caught**: Visually inspected `scratch_frames/rep_1_bottom.jpg` and `rep_2_bottom.jpg` and traced frame-by-frame `(x, y)` coordinates.
- **Fix applied**: Replaced contour detection with a scale-invariant **hole-filled `cv2.distanceTransform`** plate detector + bright metallic hub connected-component refinement + 1-frame spike suppression in `backend/bar_tracker.py`, eliminating rack-post lock-on and diagonal spikes (verified in `evidence/exported_rep1_bottom.jpg` and `evidence/exported_rep2_bottom.jpg`).

### 3. Runtime Crash & Hallucinated Verdicts on Cropped/Unsuitable Video
- **What failed**: Testing the difficult cropped-framing clip (`samples/difficult_cropped_framing.mp4`) triggered a Python f-string formatting crash (`Invalid format specifier '.2f if hip else 0:.2f'`) in `assessment_agent.py`, and after fixing the syntax error, `back_angle` still emitted `does_not_meet_standard` on hallucinated cropped-hip reps even though `pose_observed_ratio` was `0%`.
- **How it was caught**: Running `tests/verify_e2e.py` against `difficult_cropped_framing.mp4`.
- **Fix applied**: Fixed the f-string expression and added a `quality.pose_observed_ratio < 0.35` suitability gate in `assessment_agent.py` so severely cropped/occluded recordings mark all criteria `cannot_assess`.
