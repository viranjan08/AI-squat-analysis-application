---
name: low-bar-squat-standard
version: 1.0.0
description: >
  Document-derived biomechanical assessment skill for side-view barbell squat
  videos, extracted strictly from Document_for_skill.pdf (Reference pages 1-35;
  Combined PDF pages 4-38). Drives repetition-level assessment, source
  citations, observability gating, and actionable coaching feedback.
source_document: AI_Engineer_Hiring_Assignment.pdf (Document_for_skill.pdf, Reference pages 1-35 / Combined PDF pages 4-38)
rules_file: rules.yaml
---

# Low-Bar Barbell Squat Assessment Skill

This skill encodes the exact squat technique standards, anatomical definitions,
failure modes, and side-view observability constraints from the supplied
reference text (`Document_for_skill.pdf`, cited throughout as **Ref p. X /
Combined p. Y**).

> **Grounding & Anti-Hallucination Policy:**
> Every finding produced by the embedded assessment agent MUST trace back to a
> criterion in `rules.yaml` and cite its exact Reference Page(s) and Figure/Section.
> Do **not** invent arbitrary numeric cutoffs and present them as document
> requirements. When the document expresses a standard qualitatively or
> geometrically (e.g., *"about 45 degrees"*, *"hip joint below top of patella"*,
> *"directly over the midfoot"*), state the document standard verbatim and
> transparently label any geometric/pixel tolerance used to handle 2D pose proxy
> noise as a **measurement approximation**, not a document threshold.
> Whenever video evidence is occluded, out of frame, low-confidence, or
> orthogonal to a 2D side-view camera, output `cannot_assess` rather than
> guessing.

---

## 1. Core Mechanical Model (From Reference Text)

1. **Movement Purpose & Posterior Chain Recruitment** (Ref pp. 1–5; Combined pp. 4–8):
   - The full-range-of-motion low-bar back squat trains **hip drive** — active
     recruitment of the posterior chain (hamstrings, glutes, adductors) to
     produce hip extension out of the bottom.
   - Trunk/core muscles contract isometrically as the "transmission" while hips
     and legs act as the "engine" (Ref pp. 4–5; Fig. 2-2).
2. **Gravity, Balance & Midfoot Reference** (Ref pp. 6–11; Combined pp. 9–14; Figs. 2-3 to 2-7):
   - Gravity acts strictly vertically downward; the most efficient bar path is a
     **straight vertical line** directly over the **midfoot** (halfway between
     the heel and toe of the sole of the shoe).
   - Keeping the loaded bar vertically aligned over the midfoot through the
     entire range of motion is the definition of good barbell technique (Ref p. 11).
3. **Diagnostic Angles** (Ref p. 9, 11; Combined p. 12, 14; Fig. 2-5):
   - **Hip angle:** Angle between the plane of the torso and the femur.
   - **Knee angle:** Angle between the femur and the tibia ("shank").
   - **Back angle:** Angle between the plane of the torso and the horizontal floor.

---

## 2. Side-View Observability Classification

Before evaluating any repetition, the agent checks which criteria are physically
observable from a **2D side-view camera**:

### A. Directly Assessable (Subject to Visibility & Landmark Proxy Caveats)
| ID | Criterion | Source Citation | What Side View Observes | Explicit Uncertainty / Proxy Note |
|---|---|---|---|---|
| `squat_depth` | Full Squat Depth (Hip Below Top of Patella) | Ref p. 2 (Fig. 2-1), p. 15, p. 17 (Fig. 2-10), p. 35; Combined pp. 5, 18, 20, 38 | Vertical position of hip landmark vs knee landmark at lowest frame of rep | Pose trackers estimate anatomical hip & knee joint centers rather than "crease of the shorts (B)" and "top of patella (A)". Borderline reps near 0° thigh-to-horizontal must be flagged with proxy uncertainty. |
| `bar_path_midfoot` | Vertical Bar Path Over Midfoot | Ref pp. 6–11 (Figs. 2-3 to 2-7), p. 32 (Fig. 2-22); Combined pp. 9–14, 35 | Horizontal deviation of tracked barbell/plate center relative to estimated midfoot (heel-toe midpoint), plus total horizontal drift across ROM | Load weight is unknown from video alone (light loads allow slightly forward balance per Ref p. 8); barbell endcap vs bar-on-back may have minor perspective parallax if camera is not strictly perpendicular. |
| `back_angle` | Back Angle (~45° at Bottom, Not Vertical, No Forward Collapse) | Ref p. 9 (Fig. 2-5), pp. 11–14, p. 22 (Fig. 2-13), p. 32 (Fig. 2-22), p. 35; Combined pp. 12, 14–17, 25, 35, 38 | Torso inclination angle to horizontal floor at bottom and throughout rep | Document states "about 45 degrees" and "not at all vertical" without rigid degree cutoffs; individual femur/torso proportions affect exact angle needed to keep bar over midfoot. |
| `hip_drive_ascent` | Hip Drive & Stretch-Reflex Turnaround | Ref pp. 1–3, p. 16 (Fig. 2-9), pp. 22–23 (Fig. 2-14), p. 32 (Fig. 2-22), p. 35; Combined pp. 4–6, 19, 25–26, 35, 38 | Dwell time at bottom (no long pause unless intentional pause squat) and coordination of hip vs shoulder vertical rise during early ascent | If hips shoot up much faster than shoulders (torso flops horizontal) OR chest lifts first (torso pitches vertical), hip drive / back angle is compromised. |
| `foot_stability_knees_forward` | Feet Flat on Floor & Controlled Knee Forward Travel | Ref p. 10 (Fig. 2-6), p. 14, p. 17, p. 22 (Fig. 2-13); Combined pp. 13, 17, 20, 25 | Heel lift off floor and excessive forward knee translation past toes | Requires unoccluded foot/ankle/toe landmarks inside frame. |

### B. Partially / Conditionally Assessable from Side View
| ID | Criterion | Source Citation | Side-View Limitation |
|---|---|---|---|
| `eye_gaze_neck` | Eye Gaze Down (4–5 ft Ahead) & Neutral Cervical Spine | Ref pp. 22–26 (Figs. 2-13, 2-15, 2-16), p. 32, p. 35; Combined pp. 25–29, 35, 38 | Head pitch (ear-to-nose vector) indicates chin-up hyperextension vs chin-down gaze, but exact focal distance on floor cannot be measured and plates/hair frequently occlude the head. |
| `bar_placement_low_bar` | Low-Bar Placement (Below Spine of Scapula) | Ref p. 2, pp. 13–15 (Fig. 2-8), pp. 29–30 (Fig. 2-19), p. 35; Combined pp. 5, 16–18, 32–33, 38 | Scapular spine cannot be palpated on video and large weight plates often cover the shoulder. Can only infer rough vertical offset relative to shoulder joint when visible, or report `cannot_assess`. |
| `unrack_walkout_rerack` | Rack Height, Symmetrical Unrack & Step-Back Walkout | Ref pp. 26–31 (Figs. 2-20, 2-21), p. 33, p. 35; Combined pp. 29–34, 36, 38 | Only assessable if the clip actually shows the rack, unracking, walkout direction, and/or re-racking. Must return `cannot_assess` for pre-walked-out clips. |

### C. Cannot Be Assessed from a 2D Side-View Video
The agent MUST mark these as `cannot_assess` (never guess) on pure side-view video, while educating the user on what camera angle would be needed:
1. **Stance Width (Heels Shoulder-Width Apart)** — Ref pp. 14, 19–20 (Fig. 2-12), 35 (Combined pp. 17, 22–23, 38). Requires front/rear view.
2. **Toe-Out Angle (~30°)** — Ref pp. 14, 19–20 (Fig. 2-12), 35 (Combined pp. 17, 22–23, 38). Requires front/overhead view.
3. **Knee Tracking / Knees Shoved Out Parallel to Feet** — Ref pp. 14, 19, 21–22 (Fig. 2-13), 33, 35 (Combined pp. 17, 22, 24–25, 36, 38). Requires front or 45° front-oblique view.
4. **Grip Width, Thumbs-on-Top & Straight Wrists** — Ref pp. 27–29 (Figs. 2-17, 2-18) (Combined pp. 30–32). Requires rear/oblique view; occluded by plates in side view.
5. **Breath Hold / Valsalva Bracing** — Ref p. 32 (Combined p. 35). Internal bracing is not visually verifiable.

---

## 3. Assessment Procedure per Repetition

For each detected repetition `rep_index` (with `start_frame`, `bottom_frame`, `end_frame`):
1. **Verify Landmark & Barbell Tracking Integrity:**
   - Inspect mean landmark visibility/confidence for near-side `hip`, `knee`, `ankle`, `heel`, `foot_index`, `shoulder`, `ear`, `nose`, and tracked `barbell` across `[start_frame, end_frame]`.
   - If key landmarks for a criterion are missing/occluded or estimated with low confidence at the critical frame (e.g., `bottom_frame` for depth), output `cannot_assess` and explain the exact occlusion/framing cause.
2. **Evaluate Each Observable Criterion Against `rules.yaml`:**
   - Produce `result`: `meets_standard` | `does_not_meet_standard` | `cannot_assess`.
   - Attach `timestamp_sec`, `frame_index`, `observed_measurement` (explicitly noting whether landmarks were directly observed or estimated), short `explanation`, `uncertainty_note`, and `actionable_feedback` grounded strictly in the cited reference pages.
3. **Synthesize Overall Summary:**
   - Summarize rep count, assessable vs unassessable criteria, highest-priority correction based on the interrelated system model (Ref p. 35: *"all of these problems are extremely interrelated"*), and what additional camera angle (e.g., 45° front-oblique) would unlock the non-side-view criteria.
