from __future__ import annotations

import json
import pathlib
import time
import cv2
import httpx

BASE_URL = "http://127.0.0.1:8000"


def wait_for_server() -> None:
    for _ in range(20):
        try:
            r = httpx.get(f"{BASE_URL}/api/health", timeout=2.0)
            if r.status_code == 200:
                print("HEALTH:", r.json())
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server did not start in time.")


def upload_and_wait(path: pathlib.Path) -> tuple[str, dict]:
    print(f"\n=== UPLOADING {path.name} ===")
    with path.open("rb") as f:
        resp = httpx.post(
            f"{BASE_URL}/api/analyze",
            files={"file": (path.name, f, "video/mp4")},
            timeout=30.0,
        )
    resp.raise_for_status()
    jid = resp.json()["job_id"]
    print("Job ID:", jid)

    while True:
        st = httpx.get(f"{BASE_URL}/api/jobs/{jid}", timeout=10.0).json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.7)

    print("Status:", st["status"], "| Error:", st.get("error_message"))
    if st["status"] == "completed":
        q = st["quality_report"]
        s = st["overall_summary"]
        print("Quality:", q["view_type"], "| suitable=", q["suitable_for_assessment"], "| warnings=", q["framing_warnings"])
        print("Summary:", s["headline"])
        print(
            f"Counts: reps={s['total_reps_detected']} meets={s['meets_count']} "
            f"does_not_meet={s['does_not_meet_count']} cannot_assess={s['cannot_assess_count']}"
        )
        for fn in st["findings"]:
            if fn["rep_index"] is not None:
                print(
                    f"  Rep {fn['rep_index']} {fn['criterion_id']:22s}: {fn['result']:22s} | "
                    f"{fn['observed_measurement']} | basis={fn['measurement_basis']}"
                )
    return jid, st


def main() -> None:
    wait_for_server()

    sk = httpx.get(f"{BASE_URL}/api/skill", timeout=5.0).json()
    print("Skill criteria loaded:", len(sk["rules"]["criteria"]))

    bad = httpx.post(
        f"{BASE_URL}/api/analyze",
        files={"file": ("not_a_video.txt", b"hello", "text/plain")},
        timeout=10.0,
    )
    print("Invalid format HTTP:", bad.status_code, bad.json())
    assert bad.status_code == 400

    jid1, st1 = upload_and_wait(pathlib.Path("samples/common_sample.mp4"))
    assert st1["status"] == "completed"
    assert st1["overall_summary"]["total_reps_detected"] == 2

    jid2, st2 = upload_and_wait(pathlib.Path("samples/difficult_cropped_framing.mp4"))
    assert st2["status"] == "completed"
    assert st2["quality_report"]["suitable_for_assessment"] is False
    # On severely cropped/unsuitable framing, all findings must be cannot_assess rather than invented precision
    for f in st2["findings"]:
        assert f["result"] == "cannot_assess", f"Expected cannot_assess for unsuitable clip, got {f['result']} on {f['criterion_id']}"

    # Annotated MP4 export verification
    ann = httpx.get(f"{BASE_URL}/api/jobs/{jid1}/annotated-video", timeout=120.0)
    assert ann.status_code == 200
    out_mp4 = pathlib.Path("scratch_frames/common_annotated_export.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(ann.content)
    print("\nAnnotated MP4 saved:", out_mp4, f"({len(ann.content)} bytes)")

    # Extract bottom frame of Rep 1 & Rep 2 from exported annotated MP4 to visually inspect!
    cap = cv2.VideoCapture(str(out_mp4))
    for rep in st1["repetitions"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, rep["bottom_frame"])
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(f"scratch_frames/exported_rep{rep['rep_index']}_bottom.jpg", frame)
    cap.release()

    # Reassess endpoint verification
    ra = httpx.post(f"{BASE_URL}/api/jobs/{jid1}/reassess", timeout=10.0)
    assert ra.status_code == 200
    print("Reassess HTTP:", ra.status_code, ra.json()["overall_summary"]["headline"])

    # Save JSON snapshot for verification evidence
    pathlib.Path("scratch_frames/common_sample_result.json").write_text(
        json.dumps({k: v for k, v in st1.items() if k != "frame_telemetry"}, indent=2),
        encoding="utf-8",
    )
    pathlib.Path("scratch_frames/difficult_cropped_result.json").write_text(
        json.dumps({k: v for k, v in st2.items() if k != "frame_telemetry"}, indent=2),
        encoding="utf-8",
    )
    print("\nALL E2E ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
