const cfg = window.APP_CONFIG || {};
const MODELS = cfg.MODELS || [];
const sb =
  window.supabase && cfg.SUPABASE_URL && cfg.SUPABASE_PUBLISHABLE_KEY
    ? window.supabase.createClient(cfg.SUPABASE_URL, cfg.SUPABASE_PUBLISHABLE_KEY)
    : null;

const MODEL_SPECS = {
  model_basketball: {
    architecture: "YOLO11n (Ultralytics 8.4.247)",
    inputShape: "1 x 3 x 640 x 640 (RGB float32, NCHW)",
    onnxSize: "10.17 MB",
    datasetImages: "419 images (Train 293 / Val 84 / Test 42)",
    notes: "Single-class detector (0: basketball) exported with opset 12 for ONNX Runtime Web.",
  },
  model_tennis: {
    architecture: "YOLO11n (Ultralytics 8.4.247)",
    inputShape: "1 x 3 x 640 x 640 (RGB float32, NCHW)",
    onnxSize: "10.17 MB",
    datasetImages: "939 images (Train 657 / Val 188 / Test 94)",
    notes: "Single-class detector (0: tennis_ball) tuned for court and fast-motion frames.",
  },
  model_golf: {
    architecture: "YOLO11n (Ultralytics 8.4.247)",
    inputShape: "1 x 3 x 640 x 640 (RGB float32, NCHW)",
    onnxSize: "10.17 MB",
    datasetImages: "2,573 images (Train 1,801 / Val 515 / Test 257)",
    notes: "Single-class detector (0: golf_ball) built with grouped splits to prevent near-duplicate frame leakage.",
  },
};

const els = {
  email: document.getElementById("email-input"),
  password: document.getElementById("password-input"),
  signinBtn: document.getElementById("signin-btn"),
  signupBtn: document.getElementById("signup-btn"),
  signoutBtn: document.getElementById("signout-btn"),
  userBadge: document.getElementById("user-badge"),
  openAdminBtn: document.getElementById("open-admin-btn"),
  openModelInfoBtn: document.getElementById("open-model-info-btn"),
  modelInfoInlineBtn: document.getElementById("model-info-inline-btn"),
  statTotalRuns: document.getElementById("stat-total-runs"),
  statTotalDets: document.getElementById("stat-total-dets"),
  statAvgMs: document.getElementById("stat-avg-ms"),
  statModelCount: document.getElementById("stat-model-count"),
  modelSelect: document.getElementById("model-select"),
  modelMetrics: document.getElementById("model-metrics"),
  confSlider: document.getElementById("conf-slider"),
  confValue: document.getElementById("conf-value"),
  iouSlider: document.getElementById("iou-slider"),
  iouValue: document.getElementById("iou-value"),
  imageInput: document.getElementById("image-input"),
  webcamBtn: document.getElementById("webcam-btn"),
  saveRunBtn: document.getElementById("save-run-btn"),
  saveBatchBtn: document.getElementById("save-batch-btn"),
  downloadImgBtn: document.getElementById("download-img-btn"),
  openFeedbackBtn: document.getElementById("open-feedback-btn"),
  exportCsvBtn: document.getElementById("export-csv-btn"),
  exportPdfBtn: document.getElementById("export-pdf-btn"),
  refreshRunsBtn: document.getElementById("refresh-runs-btn"),
  runSearchInput: document.getElementById("run-search-input"),
  runModelFilter: document.getElementById("run-model-filter"),
  runSourceFilter: document.getElementById("run-source-filter"),
  statusText: document.getElementById("status-text"),
  batchBar: document.getElementById("batch-bar"),
  batchPrevBtn: document.getElementById("batch-prev-btn"),
  batchNextBtn: document.getElementById("batch-next-btn"),
  batchLabel: document.getElementById("batch-label"),
  batchChips: document.getElementById("batch-chips"),
  canvas: document.getElementById("canvas"),
  video: document.getElementById("video"),
  detectionsList: document.getElementById("detections-list"),
  runsList: document.getElementById("runs-list"),
  analyticsBars: document.getElementById("analytics-bars"),
  feedbackList: document.getElementById("feedback-list"),
  modelInfoModal: document.getElementById("model-info-modal"),
  modelInfoTitle: document.getElementById("model-info-title"),
  modelInfoBody: document.getElementById("model-info-body"),
  closeModelInfoBtn: document.getElementById("close-model-info-btn"),
  feedbackModal: document.getElementById("feedback-modal"),
  feedbackTypeSelect: document.getElementById("feedback-type-select"),
  feedbackNotesInput: document.getElementById("feedback-notes-input"),
  submitFeedbackBtn: document.getElementById("submit-feedback-btn"),
  closeFeedbackBtn: document.getElementById("close-feedback-btn"),
  adminModal: document.getElementById("admin-modal"),
  adminStatusNote: document.getElementById("admin-status-note"),
  adminUsersList: document.getElementById("admin-users-list"),
  adminFeedbackList: document.getElementById("admin-feedback-list"),
  closeAdminBtn: document.getElementById("close-admin-btn"),
};

const ctx = els.canvas.getContext("2d");

let currentUser = null;
let currentProfile = null;
let currentModelCfg = MODELS[0] || null;
let session = null;
let sessionModelId = null;
let dbModelsMap = {};
let lastDetections = [];
let lastLatencyMs = 0;
let lastSourceType = "upload";
let hasRenderedFrame = false;
let webcamStream = null;
let rafId = null;
let busy = false;
let batchItems = [];
let activeBatchIndex = 0;
let allLoadedRuns = [];
let filteredRuns = [];
let allFeedback = [];

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setStatus(msg) {
  els.statusText.textContent = msg;
}

function getConf() {
  return parseFloat(els.confSlider.value) || 0.45;
}

function getIou() {
  return parseFloat(els.iouSlider.value) || 0.45;
}

function renderModelSelect() {
  els.modelSelect.innerHTML = MODELS.map(
    (m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)} (${escapeHtml(m.className)})</option>`
  ).join("");
  els.runModelFilter.innerHTML =
    `<option value="all">All Models</option>` +
    MODELS.map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}</option>`).join("");
  if (currentModelCfg) {
    els.modelSelect.value = currentModelCfg.id;
  }
  els.statModelCount.textContent = String(MODELS.length);
  renderMetrics();
}

function renderMetrics() {
  if (!currentModelCfg) return;
  const row = dbModelsMap[currentModelCfg.id] || {};
  const fmt = (v) => (typeof v === "number" ? v.toFixed(4) : v || "—");
  els.modelMetrics.innerHTML = `
    <div class="metric-card"><div class="k">Precision</div><div class="v">${fmt(row.precision)}</div></div>
    <div class="metric-card"><div class="k">Recall</div><div class="v">${fmt(row.recall)}</div></div>
    <div class="metric-card"><div class="k">mAP50</div><div class="v">${fmt(row.map50)}</div></div>
    <div class="metric-card"><div class="k">mAP50-95</div><div class="v">${fmt(row.map50_95)}</div></div>
  `;
}

async function loadDbModels() {
  if (!sb) return;
  const { data, error } = await sb.from("models").select("*");
  if (error) {
    console.warn("models fetch error:", error.message);
    return;
  }
  dbModelsMap = {};
  for (const row of data || []) {
    dbModelsMap[row.id] = row;
  }
  renderMetrics();
}

async function ensureSession(modelCfg) {
  if (session && sessionModelId === modelCfg.id) return session;
  setStatus(`Loading ONNX model: ${modelCfg.label}...`);
  if (window.ort && ort.env && ort.env.wasm) {
    ort.env.wasm.numThreads = 1;
  }
  session = await ort.InferenceSession.create(modelCfg.onnxPath, {
    executionProviders: ["wasm"],
  });
  sessionModelId = modelCfg.id;
  setStatus(`Loaded ${modelCfg.id}`);
  return session;
}

function computeIoU(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function nms(boxes, iouThresh) {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of sorted) {
    if (kept.every((k) => computeIoU(box, k) < iouThresh)) {
      kept.push(box);
    }
  }
  return kept;
}

function preprocessToTensor(source, size) {
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const octx = off.getContext("2d");
  octx.fillStyle = "#000000";
  octx.fillRect(0, 0, size, size);

  const srcW = source.videoWidth || source.naturalWidth || source.width;
  const srcH = source.videoHeight || source.naturalHeight || source.height;
  const scale = Math.min(size / srcW, size / srcH);
  const drawW = Math.round(srcW * scale);
  const drawH = Math.round(srcH * scale);
  const padX = Math.floor((size - drawW) / 2);
  const padY = Math.floor((size - drawH) / 2);
  octx.drawImage(source, padX, padY, drawW, drawH);

  const imgData = octx.getImageData(0, 0, size, size).data;
  const planeSize = size * size;
  const input = new Float32Array(3 * planeSize);
  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    input[i] = imgData[p] / 255;
    input[planeSize + i] = imgData[p + 1] / 255;
    input[2 * planeSize + i] = imgData[p + 2] / 255;
  }
  return {
    tensor: new ort.Tensor("float32", input, [1, 3, size, size]),
    scale,
    padX,
    padY,
    srcW,
    srcH,
  };
}

function decodeYolo11Output(output, meta, confThresh, iouThresh, className) {
  const data = output.data;
  const dims = output.dims;
  const numChannels = dims[1];
  const numAnchors = dims[2];
  const candidates = [];

  for (let i = 0; i < numAnchors; i++) {
    let bestScore = 0;
    for (let c = 4; c < numChannels; c++) {
      const s = data[c * numAnchors + i];
      if (s > bestScore) bestScore = s;
    }
    if (bestScore < confThresh) continue;

    const cx = data[0 * numAnchors + i];
    const cy = data[1 * numAnchors + i];
    const w = data[2 * numAnchors + i];
    const h = data[3 * numAnchors + i];

    const x1 = Math.max(0, Math.min(meta.srcW, (cx - w / 2 - meta.padX) / meta.scale));
    const y1 = Math.max(0, Math.min(meta.srcH, (cy - h / 2 - meta.padY) / meta.scale));
    const x2 = Math.max(0, Math.min(meta.srcW, (cx + w / 2 - meta.padX) / meta.scale));
    const y2 = Math.max(0, Math.min(meta.srcH, (cy + h / 2 - meta.padY) / meta.scale));

    candidates.push({
      label: className,
      score: bestScore,
      x1,
      y1,
      x2,
      y2,
      bbox: [
        Math.round(x1),
        Math.round(y1),
        Math.round(x2 - x1),
        Math.round(y2 - y1),
      ],
    });
  }

  return nms(candidates, iouThresh);
}

function drawDetections(source, detections) {
  const srcW = source.videoWidth || source.naturalWidth || source.width;
  const srcH = source.videoHeight || source.naturalHeight || source.height;
  els.canvas.width = srcW;
  els.canvas.height = srcH;
  ctx.drawImage(source, 0, 0, srcW, srcH);
  hasRenderedFrame = true;

  ctx.lineWidth = Math.max(2, Math.round(srcW / 240));
  ctx.font = `bold ${Math.max(14, Math.round(srcW / 45))}px system-ui, sans-serif`;

  for (const det of detections) {
    const w = det.x2 - det.x1;
    const h = det.y2 - det.y1;
    ctx.strokeStyle = "#38bdf8";
    ctx.strokeRect(det.x1, det.y1, w, h);

    const text = `${det.label} ${(det.score * 100).toFixed(1)}%`;
    const textW = ctx.measureText(text).width + 10;
    const textH = 24;
    const yTop = Math.max(0, det.y1 - textH);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(det.x1, yTop, textW, textH);

    ctx.fillStyle = "#06121f";
    ctx.fillText(text, det.x1 + 5, yTop + 17);
  }

  if (!detections.length) {
    els.detectionsList.innerHTML = `<div class="det-chip">No ${escapeHtml(currentModelCfg.className)} detections above ${getConf().toFixed(2)}.</div>`;
  } else {
    els.detectionsList.innerHTML = detections
      .map(
        (d, idx) =>
          `<div class="det-chip">#${idx + 1} <strong>${escapeHtml(d.label)}</strong> — ${(d.score * 100).toFixed(1)}% [${d.bbox.join(", ")}]</div>`
      )
      .join("");
  }
}

async function detectImageElement(img) {
  const sess = await ensureSession(currentModelCfg);
  const meta = preprocessToTensor(img, currentModelCfg.imgSize || 640);
  const inputName = sess.inputNames[0];

  const t0 = performance.now();
  const results = await sess.run({ [inputName]: meta.tensor });
  const latencyMs = Math.round(performance.now() - t0);

  const outputName = sess.outputNames[0];
  const detections = decodeYolo11Output(
    results[outputName],
    meta,
    getConf(),
    getIou(),
    currentModelCfg.className
  );
  return { detections, latencyMs };
}

function renderBatchControls() {
  const multi = batchItems.length > 1;
  els.batchBar.classList.toggle("hidden", !multi);
  els.saveBatchBtn.classList.toggle("hidden", !multi);
  if (!multi) return;

  const item = batchItems[activeBatchIndex];
  els.batchLabel.textContent = `Image ${activeBatchIndex + 1} of ${batchItems.length}: ${item.name} (${item.detections.length} dets, ${item.latencyMs} ms)`;
  els.batchChips.innerHTML = batchItems
    .map(
      (b, idx) =>
        `<button type="button" class="batch-chip ${idx === activeBatchIndex ? "active" : ""}" data-batch-idx="${idx}">${escapeHtml(b.name)} (${b.detections.length})</button>`
    )
    .join("");
}

function showBatchItem(index) {
  if (!batchItems.length) return;
  activeBatchIndex = Math.max(0, Math.min(batchItems.length - 1, index));
  const item = batchItems[activeBatchIndex];
  lastDetections = item.detections;
  lastLatencyMs = item.latencyMs;
  lastSourceType = "upload";
  drawDetections(item.img, item.detections);
  renderBatchControls();
  setStatus(`${currentModelCfg.id} [${item.name}]: ${item.detections.length} detection(s) in ${item.latencyMs} ms`);
}

async function runInferenceOnSource(source, sourceType) {
  if (!currentModelCfg || busy) return;
  busy = true;
  try {
    const sess = await ensureSession(currentModelCfg);
    const meta = preprocessToTensor(source, currentModelCfg.imgSize || 640);
    const inputName = sess.inputNames[0];

    const t0 = performance.now();
    const results = await sess.run({ [inputName]: meta.tensor });
    const latencyMs = Math.round(performance.now() - t0);

    const outputName = sess.outputNames[0];
    const dets = decodeYolo11Output(
      results[outputName],
      meta,
      getConf(),
      getIou(),
      currentModelCfg.className
    );

    lastDetections = dets;
    lastLatencyMs = latencyMs;
    lastSourceType = sourceType;

    drawDetections(source, dets);
    setStatus(`${currentModelCfg.id}: ${dets.length} detection(s) in ${latencyMs} ms`);
  } catch (err) {
    console.error(err);
    setStatus(`Inference error: ${err.message}`);
  } finally {
    busy = false;
  }
}

function loadImageFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Unable to decode image: ${file.name}`));
    };
    img.src = url;
  });
}

function stopWebcam() {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  els.webcamBtn.textContent = "Start Webcam";
}

async function webcamLoop() {
  if (!webcamStream) return;
  if (els.video.readyState >= 2) {
    await runInferenceOnSource(els.video, "webcam");
  }
  rafId = requestAnimationFrame(webcamLoop);
}

function renderSummaryAndAnalytics(runs) {
  const totalRuns = runs.length;
  const totalDets = runs.reduce((acc, r) => acc + (Number(r.detection_count) || 0), 0);
  const avgMs = totalRuns
    ? Math.round(runs.reduce((acc, r) => acc + (Number(r.inference_ms) || 0), 0) / totalRuns)
    : null;

  els.statTotalRuns.textContent = String(totalRuns);
  els.statTotalDets.textContent = String(totalDets);
  els.statAvgMs.textContent = avgMs !== null ? `${avgMs} ms` : "—";

  if (!totalRuns) {
    els.analyticsBars.innerHTML = `<div class="run-meta">Save detection runs to view per-model analytics.</div>`;
    return;
  }

  const byModel = {};
  for (const m of MODELS) {
    byModel[m.id] = { runs: 0, dets: 0, msSum: 0 };
  }
  for (const r of runs) {
    if (!byModel[r.model_id]) {
      byModel[r.model_id] = { runs: 0, dets: 0, msSum: 0 };
    }
    byModel[r.model_id].runs += 1;
    byModel[r.model_id].dets += Number(r.detection_count) || 0;
    byModel[r.model_id].msSum += Number(r.inference_ms) || 0;
  }

  const maxDets = Math.max(1, ...Object.values(byModel).map((x) => x.dets));
  const uploadCount = runs.filter((r) => r.source_type === "upload").length;
  const webcamCount = runs.filter((r) => r.source_type === "webcam").length;

  const barsHtml = Object.entries(byModel)
    .map(([modelId, stats]) => {
      const pct = Math.round((stats.dets / maxDets) * 100);
      const modelAvgMs = stats.runs ? Math.round(stats.msSum / stats.runs) : 0;
      return `
        <div class="bar-row">
          <div class="bar-label">
            <span>${escapeHtml(modelId)}</span>
            <span>${stats.dets} dets · ${stats.runs} runs · ${modelAvgMs} ms</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width: ${pct}%"></div>
          </div>
        </div>
      `;
    })
    .join("");

  els.analyticsBars.innerHTML = `
    ${barsHtml}
    <div class="run-meta" style="margin-top: 8px;">Source split: ${uploadCount} upload · ${webcamCount} webcam</div>
  `;
}

function applyRunFilters() {
  const query = els.runSearchInput.value.trim().toLowerCase();
  const modelFilter = els.runModelFilter.value;
  const sourceFilter = els.runSourceFilter.value;

  filteredRuns = allLoadedRuns.filter((r) => {
    if (modelFilter !== "all" && r.model_id !== modelFilter) return false;
    if (sourceFilter !== "all" && r.source_type !== sourceFilter) return false;
    if (query) {
      const dateText = new Date(r.created_at).toLocaleString().toLowerCase();
      const hay = `${r.model_id} ${r.source_type} ${dateText}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  if (!allLoadedRuns.length) {
    els.runsList.innerHTML = `<div class="run-card">No saved runs yet.</div>`;
    return;
  }
  if (!filteredRuns.length) {
    els.runsList.innerHTML = `<div class="run-card">No runs match the current search/filter.</div>`;
    return;
  }

  els.runsList.innerHTML = filteredRuns
    .map(
      (r) => `
      <div class="run-card">
        <strong>${escapeHtml(r.model_id)}</strong> — ${r.detection_count} det(s) (${r.inference_ms} ms)
        <div class="run-meta">${escapeHtml(r.source_type)} · conf ${Number(r.confidence_threshold ?? 0.45).toFixed(2)} · ${new Date(r.created_at).toLocaleString()}</div>
      </div>
    `
    )
    .join("");
}

async function loadRuns() {
  if (!sb) return;
  const { data, error } = await sb
    .from("detection_runs")
    .select("id, model_id, source_type, confidence_threshold, iou_threshold, detection_count, inference_ms, created_at")
    .order("created_at", { ascending: false })
    .limit(50);

  if (error) {
    els.runsList.innerHTML = `<div class="run-card">Runs load error: ${escapeHtml(error.message)}</div>`;
    return;
  }
  allLoadedRuns = data || [];
  renderSummaryAndAnalytics(allLoadedRuns);
  applyRunFilters();
}

async function loadFeedback() {
  if (!sb || !currentUser) {
    els.feedbackList.innerHTML = `<div class="run-meta">Sign in to submit or view feedback.</div>`;
    return;
  }
  const { data, error } = await sb
    .from("detection_feedback")
    .select("id, model_id, feedback_type, notes, status, created_at")
    .order("created_at", { ascending: false })
    .limit(15);

  if (error) {
    els.feedbackList.innerHTML = `<div class="run-meta">Feedback unavailable: ${escapeHtml(error.message)}</div>`;
    return;
  }
  allFeedback = data || [];
  if (!allFeedback.length) {
    els.feedbackList.innerHTML = `<div class="run-meta">No misdetection reports submitted yet.</div>`;
    return;
  }
  els.feedbackList.innerHTML = allFeedback
    .slice(0, 5)
    .map(
      (f) => `
      <div class="run-card">
        <strong>${escapeHtml(f.model_id)}</strong> · ${escapeHtml(f.feedback_type)} (${escapeHtml(f.status)})
        <div class="run-meta">${escapeHtml(f.notes)}</div>
      </div>
    `
    )
    .join("");
}

async function loadCurrentProfile() {
  currentProfile = null;
  if (!sb || !currentUser) return;
  const { data } = await sb
    .from("user_profiles")
    .select("id, email, role, is_active")
    .eq("id", currentUser.id)
    .maybeSingle();
  currentProfile = data || null;
  const roleLabel = currentProfile && currentProfile.role === "admin" ? " [ADMIN]" : "";
  els.userBadge.textContent = `${currentUser.email}${roleLabel}`;
  els.openAdminBtn.classList.toggle("hidden", !currentUser);
}

function syncAuthUI(user) {
  currentUser = user;
  const signedIn = Boolean(user);
  els.email.classList.toggle("hidden", signedIn);
  els.password.classList.toggle("hidden", signedIn);
  els.signinBtn.classList.toggle("hidden", signedIn);
  els.signupBtn.classList.toggle("hidden", signedIn);
  els.signoutBtn.classList.toggle("hidden", !signedIn);
  els.userBadge.classList.toggle("hidden", !signedIn);
  els.openAdminBtn.classList.toggle("hidden", !signedIn);
  if (signedIn) {
    els.userBadge.textContent = user.email;
    loadCurrentProfile();
    loadFeedback();
  } else {
    currentProfile = null;
    els.feedbackList.innerHTML = `<div class="run-meta">Sign in to submit or view feedback.</div>`;
  }
}

function openModelInfoModal() {
  const m = currentModelCfg || MODELS[0];
  const spec = MODEL_SPECS[m.id] || {};
  const dbRow = dbModelsMap[m.id] || {};
  const fmt = (v) => (typeof v === "number" ? v.toFixed(4) : v || "—");

  const comparisonRows = MODELS.map((item) => {
    const r = dbModelsMap[item.id] || {};
    const s = MODEL_SPECS[item.id] || {};
    return `
      <tr>
        <td><strong>${escapeHtml(item.id)}</strong></td>
        <td>${escapeHtml(item.className)}</td>
        <td>${escapeHtml(s.datasetImages || "—")}</td>
        <td>${fmt(r.precision)}</td>
        <td>${fmt(r.recall)}</td>
        <td>${fmt(r.map50)}</td>
        <td>${fmt(r.map50_95)}</td>
      </tr>
    `;
  }).join("");

  els.modelInfoTitle.textContent = `Model Specifications — ${m.label}`;
  els.modelInfoBody.innerHTML = `
    <table class="spec-table">
      <tbody>
        <tr><th>Model ID</th><td>${escapeHtml(m.id)}</td></tr>
        <tr><th>Target Class</th><td>0: ${escapeHtml(m.className)}</td></tr>
        <tr><th>Architecture</th><td>${escapeHtml(spec.architecture || "YOLO11n")}</td></tr>
        <tr><th>Input Tensor</th><td>${escapeHtml(spec.inputShape || "1 x 3 x 640 x 640")}</td></tr>
        <tr><th>ONNX Artifact</th><td>${escapeHtml(m.onnxPath)} (${escapeHtml(spec.onnxSize || "10.17 MB")})</td></tr>
        <tr><th>Dataset Split</th><td>${escapeHtml(spec.datasetImages || "—")}</td></tr>
        <tr><th>License / Source</th><td>${escapeHtml(dbRow.license || "Roboflow CC BY 4.0")}</td></tr>
        <tr><th>Engineering Notes</th><td>${escapeHtml(spec.notes || "")}</td></tr>
      </tbody>
    </table>
    <h3 style="font-size: 14px; margin: 16px 0 6px;">Held-Out Test Benchmark Comparison</h3>
    <table class="spec-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Class</th>
          <th>Dataset</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>mAP50</th>
          <th>mAP50-95</th>
        </tr>
      </thead>
      <tbody>${comparisonRows}</tbody>
    </table>
  `;
  els.modelInfoModal.classList.remove("hidden");
}

function downloadAnnotatedPng() {
  if (!hasRenderedFrame) {
    setStatus("Run an image or webcam detection before downloading PNG.");
    return;
  }
  const link = document.createElement("a");
  link.download = `${currentModelCfg.id}_detections_${Date.now()}.png`;
  link.href = els.canvas.toDataURL("image/png");
  link.click();
  setStatus("Downloaded annotated PNG.");
}

function exportFilteredCsv() {
  if (!filteredRuns.length) {
    setStatus("No detection runs available to export.");
    return;
  }
  const headers = [
    "id",
    "model_id",
    "source_type",
    "confidence_threshold",
    "iou_threshold",
    "detection_count",
    "inference_ms",
    "created_at",
  ];
  const escapeCsv = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
  const lines = [
    headers.join(","),
    ...filteredRuns.map((r) => headers.map((h) => escapeCsv(r[h])).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `ball_detection_report_${Date.now()}.csv`;
  link.click();
  URL.revokeObjectURL(url);
  setStatus(`Exported ${filteredRuns.length} run(s) to CSV.`);
}

function exportPrintPdfReport() {
  const rowsHtml = filteredRuns
    .map(
      (r) => `
      <tr>
        <td>${escapeHtml(r.model_id)}</td>
        <td>${escapeHtml(r.source_type)}</td>
        <td>${Number(r.confidence_threshold ?? 0.45).toFixed(2)}</td>
        <td>${r.detection_count}</td>
        <td>${r.inference_ms} ms</td>
        <td>${escapeHtml(new Date(r.created_at).toLocaleString())}</td>
      </tr>
    `
    )
    .join("");

  const modelRows = MODELS.map((m) => {
    const r = dbModelsMap[m.id] || {};
    const fmt = (v) => (typeof v === "number" ? v.toFixed(4) : "—");
    return `
      <tr>
        <td>${escapeHtml(m.id)}</td>
        <td>${escapeHtml(m.className)}</td>
        <td>${fmt(r.precision)}</td>
        <td>${fmt(r.recall)}</td>
        <td>${fmt(r.map50)}</td>
        <td>${fmt(r.map50_95)}</td>
      </tr>
    `;
  }).join("");

  const printWin = window.open("", "_blank", "width=920,height=720");
  if (!printWin) {
    window.print();
    return;
  }

  printWin.document.write(`
    <!DOCTYPE html>
    <html>
    <head>
      <title>Ball Object Detection Report</title>
      <style>
        body { font-family: Arial, sans-serif; color: #0f172a; padding: 24px; }
        h1, h2 { margin-bottom: 6px; }
        p { color: #475569; font-size: 13px; }
        table { width: 100%; border-collapse: collapse; margin: 14px 0 22px; font-size: 12px; }
        th, td { border: 1px solid #cbd5e1; padding: 7px 9px; text-align: left; }
        th { background: #f1f5f9; }
      </style>
    </head>
    <body>
      <h1>Ball Object Detection — Evaluation &amp; Run Report</h1>
      <p>Generated on ${escapeHtml(new Date().toLocaleString())} · Total Filtered Runs: ${filteredRuns.length}</p>
      <h2>Held-Out Model Metrics</h2>
      <table>
        <thead>
          <tr><th>Model ID</th><th>Class</th><th>Precision</th><th>Recall</th><th>mAP50</th><th>mAP50-95</th></tr>
        </thead>
        <tbody>${modelRows}</tbody>
      </table>
      <h2>Detection Runs Log</h2>
      <table>
        <thead>
          <tr><th>Model</th><th>Source</th><th>Confidence</th><th>Detections</th><th>Latency</th><th>Timestamp</th></tr>
        </thead>
        <tbody>${rowsHtml || '<tr><td colspan="6">No runs recorded.</td></tr>'}</tbody>
      </table>
    </body>
    </html>
  `);
  printWin.document.close();
  printWin.focus();
  printWin.print();
}

async function openAdminModal() {
  els.adminModal.classList.remove("hidden");
  if (!sb || !currentUser) {
    els.adminStatusNote.textContent = "Sign in first to access user management.";
    return;
  }
  const isAdmin = currentProfile && currentProfile.role === "admin";
  els.adminStatusNote.textContent = isAdmin
    ? "Signed in as Admin. Role and status changes are enforced by Supabase RLS."
    : "Signed in as standard user (read-only self profile via RLS). Promote your account to admin in Supabase to manage all users.";

  const { data: profiles, error: profErr } = await sb
    .from("user_profiles")
    .select("id, email, role, is_active, created_at")
    .order("created_at", { ascending: true });

  if (profErr) {
    els.adminUsersList.innerHTML = `<div class="run-meta">Profile query error: ${escapeHtml(profErr.message)}</div>`;
  } else {
    els.adminUsersList.innerHTML = (profiles || [])
      .map(
        (p) => `
        <div class="admin-row">
          <div>
            <strong>${escapeHtml(p.email)}</strong>
            <div class="run-meta">Role: ${escapeHtml(p.role)} · Status: ${p.is_active ? "Active" : "Disabled"}</div>
          </div>
          ${
            isAdmin
              ? `<div style="display:flex; gap:6px;">
                  <button type="button" class="btn-secondary" data-toggle-role="${escapeHtml(p.id)}" data-next-role="${p.role === "admin" ? "user" : "admin"}">
                    Make ${p.role === "admin" ? "User" : "Admin"}
                  </button>
                  <button type="button" class="btn-secondary" data-toggle-active="${escapeHtml(p.id)}" data-next-active="${p.is_active ? "false" : "true"}">
                    ${p.is_active ? "Disable" : "Enable"}
                  </button>
                </div>`
              : ""
          }
        </div>
      `
      )
      .join("");
  }

  const { data: fbRows } = await sb
    .from("detection_feedback")
    .select("id, model_id, feedback_type, notes, status, created_at")
    .order("created_at", { ascending: false })
    .limit(20);

  els.adminFeedbackList.innerHTML = (fbRows || []).length
    ? fbRows
        .map(
          (f) => `
          <div class="admin-row">
            <div>
              <strong>${escapeHtml(f.model_id)}</strong> — ${escapeHtml(f.feedback_type)} [${escapeHtml(f.status)}]
              <div class="run-meta">${escapeHtml(f.notes)}</div>
            </div>
            ${
              isAdmin
                ? `<button type="button" class="btn-secondary" data-resolve-fb="${escapeHtml(f.id)}" data-next-status="${f.status === "resolved" ? "open" : "resolved"}">
                    ${f.status === "resolved" ? "Reopen" : "Mark Resolved"}
                  </button>`
                : ""
            }
          </div>
        `
        )
        .join("")
    : `<div class="run-meta">No feedback reports found.</div>`;
}

els.modelSelect.addEventListener("change", async () => {
  currentModelCfg = MODELS.find((m) => m.id === els.modelSelect.value) || MODELS[0];
  session = null;
  sessionModelId = null;
  renderMetrics();
  setStatus(`Switched to ${currentModelCfg.id}`);
  if (!webcamStream && batchItems.length) {
    busy = true;
    try {
      for (const item of batchItems) {
        const res = await detectImageElement(item.img);
        item.detections = res.detections;
        item.latencyMs = res.latencyMs;
      }
      showBatchItem(activeBatchIndex);
    } finally {
      busy = false;
    }
  }
});

els.confSlider.addEventListener("input", () => {
  els.confValue.textContent = parseFloat(els.confSlider.value).toFixed(2);
});

els.iouSlider.addEventListener("input", () => {
  els.iouValue.textContent = parseFloat(els.iouSlider.value).toFixed(2);
});

async function rerunActiveUploadOnThresholdChange() {
  if (webcamStream || !batchItems.length || busy) return;
  busy = true;
  try {
    const item = batchItems[activeBatchIndex];
    const res = await detectImageElement(item.img);
    item.detections = res.detections;
    item.latencyMs = res.latencyMs;
    showBatchItem(activeBatchIndex);
  } finally {
    busy = false;
  }
}

els.confSlider.addEventListener("change", rerunActiveUploadOnThresholdChange);
els.iouSlider.addEventListener("change", rerunActiveUploadOnThresholdChange);

els.imageInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  stopWebcam();
  busy = true;
  try {
    const nextBatch = [];
    for (let i = 0; i < files.length; i++) {
      setStatus(`Processing image ${i + 1} of ${files.length}: ${files[i].name}...`);
      const img = await loadImageFile(files[i]);
      const res = await detectImageElement(img);
      nextBatch.push({
        name: files[i].name,
        img,
        detections: res.detections,
        latencyMs: res.latencyMs,
      });
    }
    batchItems = nextBatch;
    showBatchItem(0);
  } catch (err) {
    console.error(err);
    setStatus(`Upload error: ${err.message}`);
  } finally {
    busy = false;
    els.imageInput.value = "";
  }
});

els.batchPrevBtn.addEventListener("click", () => showBatchItem(activeBatchIndex - 1));
els.batchNextBtn.addEventListener("click", () => showBatchItem(activeBatchIndex + 1));
els.batchChips.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-batch-idx]");
  if (!btn) return;
  showBatchItem(Number(btn.getAttribute("data-batch-idx")));
});

els.webcamBtn.addEventListener("click", async () => {
  if (webcamStream) {
    stopWebcam();
    setStatus("Webcam stopped.");
    return;
  }
  try {
    batchItems = [];
    renderBatchControls();
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    els.video.srcObject = webcamStream;
    await els.video.play();
    els.webcamBtn.textContent = "Stop Webcam";
    webcamLoop();
  } catch (err) {
    setStatus(`Webcam error: ${err.message}`);
  }
});

els.saveRunBtn.addEventListener("click", async () => {
  if (!sb) return setStatus("Supabase client not configured.");
  if (!currentUser) return setStatus("Sign in first to save a detection run.");
  if (!currentModelCfg) return;

  const { error } = await sb.from("detection_runs").insert({
    user_id: currentUser.id,
    model_id: currentModelCfg.id,
    source_type: lastSourceType,
    confidence_threshold: getConf(),
    iou_threshold: getIou(),
    inference_ms: lastLatencyMs,
    detection_count: lastDetections.length,
    detections_json: lastDetections,
  });

  if (error) {
    setStatus(`Save failed: ${error.message}`);
  } else {
    setStatus(`Saved run (${lastDetections.length} detection(s)) to Supabase.`);
    await loadRuns();
  }
});

els.saveBatchBtn.addEventListener("click", async () => {
  if (!sb) return setStatus("Supabase client not configured.");
  if (!currentUser) return setStatus("Sign in first to save batch runs.");
  if (!batchItems.length || !currentModelCfg) return;

  const payload = batchItems.map((item) => ({
    user_id: currentUser.id,
    model_id: currentModelCfg.id,
    source_type: "upload",
    confidence_threshold: getConf(),
    iou_threshold: getIou(),
    inference_ms: item.latencyMs,
    detection_count: item.detections.length,
    detections_json: item.detections,
  }));

  const { error } = await sb.from("detection_runs").insert(payload);
  if (error) {
    setStatus(`Batch save failed: ${error.message}`);
  } else {
    setStatus(`Saved all ${payload.length} batch run(s) to Supabase.`);
    await loadRuns();
  }
});

els.downloadImgBtn.addEventListener("click", downloadAnnotatedPng);
els.exportCsvBtn.addEventListener("click", exportFilteredCsv);
els.exportPdfBtn.addEventListener("click", exportPrintPdfReport);

els.runSearchInput.addEventListener("input", applyRunFilters);
els.runModelFilter.addEventListener("change", applyRunFilters);
els.runSourceFilter.addEventListener("change", applyRunFilters);

els.openModelInfoBtn.addEventListener("click", openModelInfoModal);
els.modelInfoInlineBtn.addEventListener("click", openModelInfoModal);
els.closeModelInfoBtn.addEventListener("click", () => els.modelInfoModal.classList.add("hidden"));

els.openFeedbackBtn.addEventListener("click", () => {
  if (!currentUser) {
    setStatus("Sign in first to report an incorrect detection.");
    return;
  }
  els.feedbackModal.classList.remove("hidden");
});
els.closeFeedbackBtn.addEventListener("click", () => els.feedbackModal.classList.add("hidden"));

els.submitFeedbackBtn.addEventListener("click", async () => {
  if (!sb || !currentUser) return setStatus("Sign in first to submit feedback.");
  const notes = els.feedbackNotesInput.value.trim();
  if (!notes) {
    setStatus("Enter a short description before submitting feedback.");
    return;
  }
  const latestRunId = allLoadedRuns[0] ? allLoadedRuns[0].id : null;
  const { error } = await sb.from("detection_feedback").insert({
    user_id: currentUser.id,
    run_id: latestRunId,
    model_id: currentModelCfg.id,
    feedback_type: els.feedbackTypeSelect.value,
    notes,
  });

  if (error) {
    setStatus(`Feedback error: ${error.message}`);
  } else {
    els.feedbackNotesInput.value = "";
    els.feedbackModal.classList.add("hidden");
    setStatus("Submitted misdetection feedback.");
    await loadFeedback();
  }
});

els.openAdminBtn.addEventListener("click", openAdminModal);
els.closeAdminBtn.addEventListener("click", () => els.adminModal.classList.add("hidden"));

els.adminUsersList.addEventListener("click", async (e) => {
  const roleBtn = e.target.closest("[data-toggle-role]");
  if (roleBtn) {
    const userId = roleBtn.getAttribute("data-toggle-role");
    const nextRole = roleBtn.getAttribute("data-next-role");
    await sb.from("user_profiles").update({ role: nextRole }).eq("id", userId);
    await loadCurrentProfile();
    await openAdminModal();
    return;
  }
  const activeBtn = e.target.closest("[data-toggle-active]");
  if (activeBtn) {
    const userId = activeBtn.getAttribute("data-toggle-active");
    const nextActive = activeBtn.getAttribute("data-next-active") === "true";
    await sb.from("user_profiles").update({ is_active: nextActive }).eq("id", userId);
    await openAdminModal();
  }
});

els.adminFeedbackList.addEventListener("click", async (e) => {
  const fbBtn = e.target.closest("[data-resolve-fb]");
  if (!fbBtn) return;
  const fbId = fbBtn.getAttribute("data-resolve-fb");
  const nextStatus = fbBtn.getAttribute("data-next-status");
  await sb.from("detection_feedback").update({ status: nextStatus }).eq("id", fbId);
  await loadFeedback();
  await openAdminModal();
});

els.signinBtn.addEventListener("click", async () => {
  if (!sb) return;
  const { error } = await sb.auth.signInWithPassword({
    email: els.email.value.trim(),
    password: els.password.value,
  });
  setStatus(error ? `Sign-in error: ${error.message}` : "Signed in.");
  if (!error) await loadRuns();
});

els.signupBtn.addEventListener("click", async () => {
  if (!sb) return;
  const { error } = await sb.auth.signUp({
    email: els.email.value.trim(),
    password: els.password.value,
  });
  setStatus(error ? `Sign-up error: ${error.message}` : "Account created and signed in.");
});

els.signoutBtn.addEventListener("click", async () => {
  if (!sb) return;
  await sb.auth.signOut();
  allLoadedRuns = [];
  filteredRuns = [];
  renderSummaryAndAnalytics([]);
  applyRunFilters();
  setStatus("Signed out.");
});

els.refreshRunsBtn.addEventListener("click", loadRuns);

(async function init() {
  renderModelSelect();
  if (sb) {
    const { data } = await sb.auth.getSession();
    syncAuthUI(data.session ? data.session.user : null);
    sb.auth.onAuthStateChange((_event, sess) => {
      syncAuthUI(sess ? sess.user : null);
    });
    await loadDbModels();
    await loadRuns();
  } else {
    setStatus("Running offline/local without Supabase client.");
  }
})();