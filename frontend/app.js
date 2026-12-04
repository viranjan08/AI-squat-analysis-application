const state = {
  jobId: null,
  analysis: null,
  pollTimer: null,
  isUploading: false,
  activeRepFilter: "all",
  activeOutcomeFilter: "all",
  rafId: null,
};

const el = (id) => document.getElementById(id);

const dropzone = el("dropzone");
const fileInput = el("file-input");
const progressPanel = el("progress-panel");
const progressStage = el("progress-stage");
const progressPct = el("progress-pct");
const progressFill = el("progress-fill");
const errorBanner = el("error-banner");
const errorText = el("error-text");

const uploadSection = el("upload-section");
const resultsSection = el("results-section");
const btnNewUpload = el("btn-new-upload");

const videoEl = el("video-player");
const canvasEl = el("overlay-canvas");
const ctx = canvasEl.getContext("2d");
const hudPill = el("hud-pill");
const scrubber = el("scrubber");
const timeReadout = el("time-readout");
const btnPlay = el("btn-play");

async function init() {
  try {
    const [healthRes, samplesRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/samples"),
    ]);
    if (healthRes.ok) {
      const h = await healthRes.json();
      el("upload-limits-text").textContent =
        `Supported: ${h.supported_formats.join(", ").toUpperCase()} · Max ${h.max_file_mb} MB · Max ${h.max_duration_sec}s · Skill v${h.skill_version}`;
    }
    if (samplesRes.ok) {
      const samples = await samplesRes.json();
      if (samples.length > 0) {
        el("sample-bar").classList.remove("hidden");
        const wrap = el("sample-buttons");
        samples.forEach((s) => {
          const btn = document.createElement("button");
          btn.className = "btn btn-sm btn-ghost";
          btn.textContent = `Test: ${s.label}`;
          btn.onclick = () => uploadSampleViaPipeline(s.url, s.name);
          wrap.appendChild(btn);
        });
      }
    }
  } catch (err) {
    console.error("Init error:", err);
  }

  setupUploadListeners();
  setupVideoListeners();
  setupModalListeners();
}

function setupUploadListeners() {
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadFile(fileInput.files[0]);
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadFile(e.dataTransfer.files[0]);
    }
  });

  btnNewUpload.addEventListener("click", () => {
    stopRenderLoop();
    videoEl.pause();
    resultsSection.classList.add("hidden");
    uploadSection.classList.remove("hidden");
    btnNewUpload.classList.add("hidden");
    progressPanel.classList.add("hidden");
    errorBanner.classList.add("hidden");
    fileInput.value = "";
  });
}

async function uploadSampleViaPipeline(url, filename) {
  if (state.isUploading) return;
  showError(null);
  state.analysis = null;
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
  setProgress(2, `Fetching sample file (${filename})...`);
  try {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error("Failed to fetch sample video.");
    const blob = await resp.blob();
    const file = new File([blob], filename, { type: "video/mp4" });
    uploadFile(file);
  } catch (err) {
    showError(err.message);
  }
}

function uploadFile(file) {
  if (state.isUploading) return;
  state.isUploading = true;
  state.analysis = null;
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
  showError(null);
  setProgress(1, `Uploading ${file.name}...`);

  const formData = new FormData();
  formData.append("file", file);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/analyze", true);

  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      const pct = Math.max(1, Math.round((e.loaded / e.total) * 100));
      setProgress(Math.min(12, Math.round(pct * 0.12)), `Uploading ${file.name} (${pct}%)...`);
    }
  };

  xhr.onload = () => {
    if (xhr.status >= 200 && xhr.status < 300) {
      const data = JSON.parse(xhr.responseText);
      state.jobId = data.job_id;
      startPolling(data.job_id);
    } else {
      state.isUploading = false;
      let msg = `Upload failed (HTTP ${xhr.status}).`;
      try {
        const j = JSON.parse(xhr.responseText);
        if (j.detail) msg = j.detail;
      } catch (_) {}
      progressPanel.classList.add("hidden");
      showError(msg);
    }
  };

  xhr.onerror = () => {
    state.isUploading = false;
    progressPanel.classList.add("hidden");
    showError("Network error while uploading video.");
  };

  xhr.send(formData);
}

function startPolling(jobId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  const poll = async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) throw new Error(`Status check failed (${res.status})`);
      const job = await res.json();
      setProgress(job.progress_pct, job.stage_message || job.status);

      if (job.status === "completed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.isUploading = false;
        state.analysis = job;
        renderAnalysisResult(job);
      } else if (job.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.isUploading = false;
        progressPanel.classList.add("hidden");
        showError(job.error_message || "Video analysis failed.");
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      state.isUploading = false;
      progressPanel.classList.add("hidden");
      showError(err.message);
    }
  };
  poll();
  state.pollTimer = setInterval(poll, 700);
}

function setProgress(pct, label) {
  progressPanel.classList.remove("hidden");
  progressPct.textContent = `${pct}%`;
  progressStage.textContent = label;
  progressFill.style.width = `${pct}%`;
}

function showError(msg) {
  if (!msg) {
    errorBanner.classList.add("hidden");
    errorText.textContent = "";
  } else {
    errorBanner.classList.remove("hidden");
    errorText.textContent = msg;
  }
}

function renderAnalysisResult(job) {
  uploadSection.classList.add("hidden");
  resultsSection.classList.remove("hidden");
  btnNewUpload.classList.remove("hidden");
  el("reassess-status").classList.add("hidden");

  // Adapt video stage aspect/height cleanly for landscape vs. portrait recordings
  const stage = el("video-stage");
  if (job.video_info && job.video_info.width && job.video_info.height) {
    const isLandscape = job.video_info.width > job.video_info.height;
    stage.style.height = isLandscape ? "auto" : "540px";
    stage.style.aspectRatio = isLandscape
      ? `${job.video_info.width} / ${job.video_info.height}`
      : "";
  }

  // Video setup
  videoEl.src = job.source_video_url;
  el("btn-download-mp4").href = job.annotated_video_url;
  state.activeRepFilter = "all";
  state.activeOutcomeFilter = "all";

  // Rep quick jump strip
  const jumpStrip = el("rep-jump-strip");
  jumpStrip.innerHTML = "";
  if (job.repetitions.length > 0) {
    job.repetitions.forEach((rep) => {
      const b = document.createElement("button");
      b.className = "btn btn-sm btn-ghost";
      b.textContent = `Rep ${rep.rep_index} Bottom (${rep.bottom_sec.toFixed(2)}s)`;
      b.onclick = () => jumpToTime(rep.bottom_sec);
      jumpStrip.appendChild(b);
    });
  } else {
    jumpStrip.innerHTML = `<span class="muted" style="font-size:0.8rem">No complete repetitions detected.</span>`;
  }

  renderQualityCard(job.quality_report, job.video_info);
  renderSummaryCard(job);
  renderRepTabs(job.repetitions);
  renderFindings();
  drawCurrentOverlay();
}

function renderQualityCard(q, info) {
  const card = el("quality-card");
  if (!q) {
    card.innerHTML = "";
    return;
  }
  const statusColor = q.suitable_for_assessment ? "var(--green)" : "var(--amber)";
  const warningsHtml = q.framing_warnings.length
    ? `<ul class="warning-list">${q.framing_warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`
    : "";

  card.innerHTML = `
    <h3>Recording Diagnostics <span style="color:${statusColor};font-size:0.8rem;font-weight:600">(${q.suitable_for_assessment ? "Suitable" : "Limited / Unsuitable"})</span></h3>
    <p class="muted" style="margin:0;font-size:0.82rem">${escapeHtml(q.suitability_summary)}</p>
    <div class="quality-grid">
      <div class="q-stat"><span class="muted">Camera View</span><span class="val">${escapeHtml(q.view_type.replaceAll("_", " "))}</span></div>
      <div class="q-stat"><span class="muted">Pose Tracked</span><span class="val">${Math.round(q.pose_observed_ratio * 100)}%</span></div>
      <div class="q-stat"><span class="muted">Barbell Observed</span><span class="val">${Math.round(q.barbell_observed_ratio * 100)}%</span></div>
      <div class="q-stat"><span class="muted">Feet Observed</span><span class="val">${Math.round(q.foot_observed_ratio * 100)}%</span></div>
    </div>
    <p class="muted mono" style="margin:4px 0 0;font-size:0.74rem">${info.width}x${info.height} · ${info.duration_sec}s · ${info.fps}fps (sampled @ ${info.sampled_fps}fps)</p>
    ${warningsHtml}
  `;
}

function renderSummaryCard(job) {
  const s = job.overall_summary;
  const meta = job.skill_metadata || {};
  el("skill-badge").textContent = `${meta.skill_id || "squat-skill"} v${meta.skill_version || "1.0"} · ${meta.citation_convention || ""}`;
  el("summary-headline").textContent = s.headline;

  el("kpi-row").innerHTML = `
    <div class="kpi"><div class="kpi-num">${s.total_reps_detected}</div><div class="kpi-lbl">Reps Detected</div></div>
    <div class="kpi meets"><div class="kpi-num">${s.meets_count}</div><div class="kpi-lbl">Meets Standard</div></div>
    <div class="kpi fix"><div class="kpi-num">${s.does_not_meet_count}</div><div class="kpi-lbl">Needs Correction</div></div>
    <div class="kpi na"><div class="kpi-num">${s.cannot_assess_count}</div><div class="kpi-lbl">Cannot Assess</div></div>
  `;

  const llmBox = el("llm-note-box");
  if (s.llm_coaching_note) {
    llmBox.classList.remove("hidden");
    llmBox.innerHTML = `<strong>AI Coach Synthesis:</strong> ${escapeHtml(s.llm_coaching_note)}`;
  } else {
    llmBox.classList.add("hidden");
  }

  const corrList = s.priority_corrections.length
    ? s.priority_corrections.map((c) => `<li>${escapeHtml(c)}</li>`).join("")
    : `<li class="muted">No failing criteria detected among assessable checks.</li>`;

  const strList = s.key_strengths.length
    ? s.key_strengths.map((c) => `<li>${escapeHtml(c)}</li>`).join("")
    : `<li class="muted">See individual finding cards below.</li>`;

  el("summary-lists").innerHTML = `
    <div class="summary-box">
      <h4 style="color:var(--red)">Priority Corrections</h4>
      <ul>${corrList}</ul>
    </div>
    <div class="summary-box">
      <h4 style="color:var(--green)">What Met the Standard</h4>
      <ul>${strList}</ul>
    </div>
  `;
}

function renderRepTabs(reps) {
  const wrap = el("rep-tabs");
  wrap.innerHTML = "";
  const makeBtn = (val, label) => {
    const b = document.createElement("button");
    b.className = `pill ${state.activeRepFilter === val ? "active" : ""}`;
    b.textContent = label;
    b.onclick = () => {
      state.activeRepFilter = val;
      renderRepTabs(reps);
      renderFindings();
    };
    return b;
  };
  wrap.appendChild(makeBtn("all", "All"));
  reps.forEach((r) => wrap.appendChild(makeBtn(String(r.rep_index), `Rep ${r.rep_index}`)));
  wrap.appendChild(makeBtn("set", "Set / Camera Limits"));
}

document.querySelectorAll("#outcome-filters .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#outcome-filters .pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.activeOutcomeFilter = btn.dataset.outcome;
    renderFindings();
  });
});

function renderFindings() {
  const list = el("findings-list");
  if (!state.analysis) return;

  const filtered = state.analysis.findings.filter((f) => {
    if (state.activeRepFilter === "set" && f.rep_index !== null) return false;
    if (state.activeRepFilter !== "all" && state.activeRepFilter !== "set" && String(f.rep_index) !== state.activeRepFilter) return false;
    if (state.activeOutcomeFilter !== "all" && f.result !== state.activeOutcomeFilter) return false;
    return true;
  });

  if (filtered.length === 0) {
    list.innerHTML = `<p class="muted">No findings match the current filter.</p>`;
    return;
  }

  list.innerHTML = filtered
    .map((f) => {
      const repTag = f.rep_index ? `Rep ${f.rep_index}` : "Set / Side-View Limit";
      const outcomeLabel = f.result.replaceAll("_", " ");
      const jumpBtn =
        f.timestamp_sec !== null && f.timestamp_sec !== undefined
          ? `<button class="jump-btn mono" onclick="window.jumpToTime(${f.timestamp_sec})">Jump to ${f.timestamp_sec.toFixed(2)}s · Frame #${f.frame_index ?? "--"}</button>`
          : "";
      const obsBadge = f.observed_measurement
        ? `<span class="basis-chip mono">${escapeHtml(f.observed_measurement)}</span>`
        : "";
      const cameraLimitBadge =
        f.observability === "cannot_assess_from_side_view"
          ? `<span class="basis-chip camera-limit-chip">Side-view camera limit</span>`
          : "";
      const uncHtml = f.uncertainty_note
        ? `<div class="finding-uncertainty"><strong>Uncertainty / Proxy Note:</strong> ${escapeHtml(f.uncertainty_note)}</div>`
        : "";
      const citHtml = (f.source_citations || [])
        .map((c) => `<div>&bull; ${escapeHtml(c)}</div>`)
        .join("");

      return `
        <article class="finding-item outcome-${f.result}">
          <div class="finding-head">
            <div class="finding-title-wrap">
              <span class="rep-tag">${repTag}</span>
              <span class="finding-title">${escapeHtml(f.criterion_name)}</span>
            </div>
            <span class="badge badge-${f.result}">${outcomeLabel}</span>
          </div>
          <div class="finding-meta">
            ${jumpBtn}
            ${obsBadge}
            ${cameraLimitBadge}
            <span class="basis-chip">Basis: ${escapeHtml(f.measurement_basis)}</span>
          </div>
          <div class="finding-body">
            <div>${escapeHtml(f.explanation)}</div>
            <div class="finding-feedback"><strong>Coaching Feedback:</strong> ${escapeHtml(f.actionable_feedback)}</div>
            ${uncHtml}
            <div class="finding-citations"><strong>Document Grounding:</strong>${citHtml}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

window.jumpToTime = function jumpToTime(sec) {
  videoEl.pause();
  videoEl.currentTime = Math.max(0, Math.min(videoEl.duration || sec, sec));
  updatePlayLabel();
  drawCurrentOverlay();
};

function setupVideoListeners() {
  btnPlay.addEventListener("click", () => {
    if (videoEl.paused) {
      videoEl.play();
    } else {
      videoEl.pause();
    }
    updatePlayLabel();
  });

  videoEl.addEventListener("play", () => {
    updatePlayLabel();
    startRenderLoop();
  });
  videoEl.addEventListener("pause", () => {
    updatePlayLabel();
    stopRenderLoop();
    drawCurrentOverlay();
  });
  videoEl.addEventListener("ended", () => {
    updatePlayLabel();
    stopRenderLoop();
    drawCurrentOverlay();
  });
  videoEl.addEventListener("seeked", drawCurrentOverlay);
  videoEl.addEventListener("timeupdate", drawCurrentOverlay);
  window.addEventListener("resize", drawCurrentOverlay);
  videoEl.addEventListener("loadedmetadata", () => {
    scrubber.max = String(videoEl.duration || 1);
    drawCurrentOverlay();
  });

  scrubber.addEventListener("input", () => {
    videoEl.pause();
    videoEl.currentTime = parseFloat(scrubber.value);
    updatePlayLabel();
    drawCurrentOverlay();
  });

  el("speed-select").addEventListener("change", (e) => {
    videoEl.playbackRate = parseFloat(e.target.value);
  });

  el("btn-step-back").addEventListener("click", () => stepFrame(-1));
  el("btn-step-fwd").addEventListener("click", () => stepFrame(1));

  ["tog-skeleton", "tog-barpath", "tog-guides", "tog-hud"].forEach((id) => {
    el(id).addEventListener("change", drawCurrentOverlay);
  });

  el("btn-reassess").addEventListener("click", async () => {
    if (!state.jobId) return;
    const btn = el("btn-reassess");
    const statusEl = el("reassess-status");
    btn.disabled = true;
    btn.textContent = "Re-running...";
    statusEl.classList.add("hidden");
    try {
      const res = await fetch(`/api/jobs/${state.jobId}/reassess`, { method: "POST" });
      if (!res.ok) throw new Error("Reassessment failed.");
      const updated = await res.json();
      state.analysis = updated;
      renderSummaryCard(updated);
      renderFindings();
      statusEl.textContent = `Re-assessed against latest rules.yaml (${new Date().toLocaleTimeString()})`;
      statusEl.classList.remove("hidden");
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Re-run Skill";
    }
  });
}

function stepFrame(dir) {
  videoEl.pause();
  const fps = state.analysis?.video_info?.fps || 30;
  videoEl.currentTime = Math.max(0, Math.min(videoEl.duration || 0, videoEl.currentTime + dir / fps));
  updatePlayLabel();
  drawCurrentOverlay();
}

function updatePlayLabel() {
  btnPlay.textContent = videoEl.paused ? "Play" : "Pause";
}

function startRenderLoop() {
  stopRenderLoop();
  const tick = () => {
    drawCurrentOverlay();
    if (!videoEl.paused && !videoEl.ended) {
      state.rafId = requestAnimationFrame(tick);
    } else {
      state.rafId = null;
    }
  };
  state.rafId = requestAnimationFrame(tick);
}

function stopRenderLoop() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

function getContainedVideoRect() {
  const cw = canvasEl.width;
  const ch = canvasEl.height;
  const vw = videoEl.videoWidth || state.analysis?.video_info?.width || 1080;
  const vh = videoEl.videoHeight || state.analysis?.video_info?.height || 1920;
  const scale = Math.min(cw / vw, ch / vh);
  const rw = vw * scale;
  const rh = vh * scale;
  return { x: (cw - rw) * 0.5, y: (ch - rh) * 0.5, w: rw, h: rh };
}

function findNearestTelemetry(tSec) {
  const arr = state.analysis?.frame_telemetry || [];
  if (arr.length === 0) return null;
  let lo = 0;
  let hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].timestamp_sec < tSec) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(arr[lo - 1].timestamp_sec - tSec) < Math.abs(arr[lo].timestamp_sec - tSec)) {
    return arr[lo - 1];
  }
  return arr[lo];
}

function drawCurrentOverlay() {
  if (!state.analysis) return;
  const rect = canvasEl.parentElement.getBoundingClientRect();
  if (canvasEl.width !== Math.round(rect.width) || canvasEl.height !== Math.round(rect.height)) {
    canvasEl.width = Math.round(rect.width);
    canvasEl.height = Math.round(rect.height);
  }
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

  const curTime = videoEl.currentTime || 0;
  const dur = videoEl.duration || state.analysis.video_info?.duration_sec || 0;
  scrubber.value = String(curTime);
  timeReadout.textContent = `${curTime.toFixed(2)}s / ${dur.toFixed(2)}s`;

  const tel = findNearestTelemetry(curTime);
  if (!tel) return;

  const box = getContainedVideoRect();
  const px = (nx) => box.x + nx * box.w;
  const py = (ny) => box.y + ny * box.h;

  const activeRep = (state.analysis.repetitions || []).find(
    (r) => tel.frame_index >= r.start_frame && tel.frame_index <= r.end_frame
  );

  // 1. Midfoot plumb & knee parallel depth guide
  if (el("tog-guides").checked) {
    if (tel.midfoot) {
      const mx = px(tel.midfoot.x);
      const my = py(tel.midfoot.y);
      ctx.save();
      ctx.strokeStyle = "rgba(253, 224, 71, 0.78)";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(mx, box.y + box.h * 0.14);
      ctx.lineTo(mx, my + 10);
      ctx.stroke();
      ctx.restore();

      drawLandmarkDot(mx, my, "#fde047", "estimated", 5);
    }

    const kn = tel.landmarks.knee;
    if (kn && kn.status !== "occluded") {
      const kx = px(kn.x);
      const ky = py(kn.y);
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(kx - box.w * 0.24, ky);
      ctx.lineTo(kx + box.w * 0.24, ky);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 2. Skeleton & observed/estimated/occluded markers
  if (el("tog-skeleton").checked) {
    const links = [
      ["shoulder", "hip"],
      ["hip", "knee"],
      ["knee", "ankle"],
      ["ankle", "heel"],
      ["heel", "foot_index"],
      ["ankle", "foot_index"],
    ];
    ctx.save();
    ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
    ctx.lineWidth = 2.5;
    links.forEach(([a, b]) => {
      const pa = tel.landmarks[a];
      const pb = tel.landmarks[b];
      if (pa && pb && pa.status !== "occluded" && pb.status !== "occluded") {
        ctx.beginPath();
        ctx.moveTo(px(pa.x), py(pa.y));
        ctx.lineTo(px(pb.x), py(pb.y));
        ctx.stroke();
      }
    });
    ctx.restore();

    const palette = {
      shoulder: "#60a5fa",
      hip: "#34d399",
      knee: "#fb923c",
      ankle: "#e879f9",
      heel: "#38bdf8",
      foot_index: "#f87171",
      nose: "#facc15",
      ear: "#facc15",
    };
    Object.entries(palette).forEach(([name, col]) => {
      const pt = tel.landmarks[name];
      if (pt) {
        drawLandmarkDot(px(pt.x), py(pt.y), col, pt.status, 5.5);
      }
    });
  }

  // 3. Barbell Path & Current Barbell
  if (el("tog-barpath").checked) {
    const telArr = state.analysis.frame_telemetry;
    const pathPts = activeRep
      ? telArr.filter((t) => t.frame_index >= activeRep.start_frame && t.frame_index <= Math.min(tel.frame_index, activeRep.end_frame) && t.barbell)
      : telArr.filter((t) => Math.abs(t.frame_index - tel.frame_index) <= 20 && t.frame_index <= tel.frame_index && t.barbell);

    for (let i = 1; i < pathPts.length; i++) {
      const p0 = pathPts[i - 1].barbell;
      const p1 = pathPts[i].barbell;
      if (!p0 || !p1) continue;
      const isDescent = activeRep ? pathPts[i].frame_index <= activeRep.bottom_frame : true;
      ctx.save();
      ctx.strokeStyle = isDescent ? "#38bdf8" : "#34d399";
      ctx.lineWidth = 3.2;
      if (p1.status !== "observed") ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(px(p0.x), py(p0.y));
      ctx.lineTo(px(p1.x), py(p1.y));
      ctx.stroke();
      ctx.restore();
    }

    if (tel.barbell) {
      drawLandmarkDot(px(tel.barbell.x), py(tel.barbell.y), "#fbbf24", tel.barbell.status, 7);
    }
  }

  // 4. Angle HUD
  if (el("tog-hud").checked) {
    hudPill.classList.remove("hidden");
    const a = tel.angles || {};
    const repLabel = activeRep ? `Rep ${activeRep.rep_index}` : "Setup / Rest";
    const barOff = tel.bar_offset_from_midfoot_fl !== null && tel.bar_offset_from_midfoot_fl !== undefined
      ? `${tel.bar_offset_from_midfoot_fl >= 0 ? "+" : ""}${tel.bar_offset_from_midfoot_fl.toFixed(2)} FL`
      : "--";
    const warnHtml = (tel.tracking_warnings && tel.tracking_warnings.length > 0)
      ? `<div style="color:#fcd34d;margin-top:3px">&#9888; ${escapeHtml(tel.tracking_warnings[0])}</div>`
      : "";
    const depthLabel = (a.thigh_below_parallel_deg !== null && a.thigh_below_parallel_deg !== undefined)
      ? `${Math.abs(a.thigh_below_parallel_deg).toFixed(1)}&deg; ${a.thigh_below_parallel_deg >= 0 ? "below parallel (hip below knee)" : "above parallel (hip above knee)"}`
      : "--";
    hudPill.innerHTML = `
      <div class="mono" style="font-weight:700;color:var(--accent)">${repLabel} · #${tel.frame_index} (${tel.timestamp_sec.toFixed(2)}s)</div>
      <div>Back Angle: <span class="mono">${a.back_angle_deg ?? "--"}&deg;</span></div>
      <div>Depth: <span class="mono">${depthLabel}</span></div>
      <div>Knee: <span class="mono">${a.knee_angle_deg ?? "--"}&deg;</span> · Hip: <span class="mono">${a.hip_angle_deg ?? "--"}&deg;</span></div>
      <div>Bar vs Midfoot: <span class="mono">${barOff}</span></div>
      ${warnHtml}
    `;
  } else {
    hudPill.classList.add("hidden");
  }
}

function drawLandmarkDot(x, y, color, status, radius) {
  ctx.save();
  if (status === "observed") {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.3;
    ctx.stroke();
  } else if (status === "estimated") {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.arc(x, y, radius + 1.5, 0, Math.PI * 2);
    ctx.stroke();
  } else {
    ctx.strokeStyle = "#f87171";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x - 5, y - 5);
    ctx.lineTo(x + 5, y + 5);
    ctx.moveTo(x - 5, y + 5);
    ctx.lineTo(x + 5, y - 5);
    ctx.stroke();
  }
  ctx.restore();
}

function setupModalListeners() {
  const modal = el("skill-modal");
  const openBtn = el("btn-view-skill");
  const closeFn = () => modal.classList.add("hidden");
  el("btn-close-modal").addEventListener("click", closeFn);
  el("skill-modal-close").addEventListener("click", closeFn);

  el("tab-rules-btn").addEventListener("click", () => {
    el("tab-rules-btn").classList.add("active");
    el("tab-md-btn").classList.remove("active");
    el("skill-rules-view").classList.remove("hidden");
    el("skill-md-view").classList.add("hidden");
  });

  el("tab-md-btn").addEventListener("click", () => {
    el("tab-md-btn").classList.add("active");
    el("tab-rules-btn").classList.remove("active");
    el("skill-md-view").classList.remove("hidden");
    el("skill-rules-view").classList.add("hidden");
  });

  openBtn.addEventListener("click", async () => {
    modal.classList.remove("hidden");
    const res = await fetch("/api/skill");
    if (!res.ok) return;
    const data = await res.json();
    const r = data.rules;
    el("skill-modal-meta").textContent = `${r.skill_id} v${r.skill_version} · ${r.source_document} · ${r.citation_convention}`;
    el("skill-md-view").textContent = data.markdown;
    el("skill-rules-view").innerHTML = (r.criteria || [])
      .map(
        (c) => `
        <div class="skill-rule-card">
          <h4>${escapeHtml(c.name)}</h4>
          <div class="muted" style="margin-bottom:6px">Observability: <strong>${escapeHtml(c.observability)}</strong></div>
          <p style="margin:0 0 8px">${escapeHtml(c.document_standard)}</p>
          <div class="muted" style="font-size:0.75rem">${(c.source_citations || []).map(escapeHtml).join("<br/>")}</div>
        </div>`
      )
      .join("");
  });
}

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

init();
