const cfg = window.APP_CONFIG || {};
const MODELS = cfg.MODELS || [];
const sb =
  window.supabase && cfg.SUPABASE_URL && cfg.SUPABASE_PUBLISHABLE_KEY
    ? window.supabase.createClient(cfg.SUPABASE_URL, cfg.SUPABASE_PUBLISHABLE_KEY)
    : null;

const els = {
  email: document.getElementById("email-input"),
  password: document.getElementById("password-input"),
  signinBtn: document.getElementById("signin-btn"),
  signupBtn: document.getElementById("signup-btn"),
  signoutBtn: document.getElementById("signout-btn"),
  userBadge: document.getElementById("user-badge"),
  modelSelect: document.getElementById("model-select"),
  modelMetrics: document.getElementById("model-metrics"),
  confSlider: document.getElementById("conf-slider"),
  confValue: document.getElementById("conf-value"),
  iouSlider: document.getElementById("iou-slider"),
  iouValue: document.getElementById("iou-value"),
  imageInput: document.getElementById("image-input"),
  webcamBtn: document.getElementById("webcam-btn"),
  saveRunBtn: document.getElementById("save-run-btn"),
  refreshRunsBtn: document.getElementById("refresh-runs-btn"),
  statusText: document.getElementById("status-text"),
  canvas: document.getElementById("canvas"),
  video: document.getElementById("video"),
  detectionsList: document.getElementById("detections-list"),
  runsList: document.getElementById("runs-list"),
};

const ctx = els.canvas.getContext("2d");

let currentUser = null;
let currentModelCfg = MODELS[0] || null;
let session = null;
let sessionModelId = null;
let dbModelsMap = {};
let lastDetections = [];
let lastLatencyMs = 0;
let lastSourceType = "upload";
let webcamStream = null;
let rafId = null;
let busy = false;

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
    (m) => `<option value="${m.id}">${m.label} (${m.className})</option>`
  ).join("");
  if (currentModelCfg) {
    els.modelSelect.value = currentModelCfg.id;
  }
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
  const dims = output.dims; // expected [1, 5, 8400]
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
    els.detectionsList.innerHTML = `<div class="det-chip">No ${currentModelCfg.className} detections above ${getConf().toFixed(2)}.</div>`;
  } else {
    els.detectionsList.innerHTML = detections
      .map(
        (d, idx) =>
          `<div class="det-chip">#${idx + 1} <strong>${d.label}</strong> — ${(d.score * 100).toFixed(1)}% [${d.bbox.join(", ")}]</div>`
      )
      .join("");
  }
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

async function loadRuns() {
  if (!sb) return;
  const { data, error } = await sb
    .from("detection_runs")
    .select("id, model_id, source_type, detection_count, inference_ms, created_at")
    .order("created_at", { ascending: false })
    .limit(12);

  if (error) {
    els.runsList.innerHTML = `<div class="run-card">Runs load error: ${error.message}</div>`;
    return;
  }
  if (!data || !data.length) {
    els.runsList.innerHTML = `<div class="run-card">No saved runs yet.</div>`;
    return;
  }
  els.runsList.innerHTML = data
    .map(
      (r) => `
      <div class="run-card">
        <strong>${r.model_id}</strong> — ${r.detection_count} det(s) (${r.inference_ms} ms)
        <div class="run-meta">${r.source_type} · ${new Date(r.created_at).toLocaleString()}</div>
      </div>
    `
    )
    .join("");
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
  if (signedIn) {
    els.userBadge.textContent = user.email;
  }
}

els.modelSelect.addEventListener("change", () => {
  currentModelCfg = MODELS.find((m) => m.id === els.modelSelect.value) || MODELS[0];
  session = null;
  sessionModelId = null;
  renderMetrics();
  setStatus(`Switched to ${currentModelCfg.id}`);
});

els.confSlider.addEventListener("input", () => {
  els.confValue.textContent = parseFloat(els.confSlider.value).toFixed(2);
});

els.iouSlider.addEventListener("input", () => {
  els.iouValue.textContent = parseFloat(els.iouSlider.value).toFixed(2);
});

els.imageInput.addEventListener("change", async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  stopWebcam();
  const img = new Image();
  img.onload = async () => {
    await runInferenceOnSource(img, "upload");
    URL.revokeObjectURL(img.src);
  };
  img.src = URL.createObjectURL(file);
});

els.webcamBtn.addEventListener("click", async () => {
  if (webcamStream) {
    stopWebcam();
    setStatus("Webcam stopped.");
    return;
  }
  try {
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

els.signinBtn.addEventListener("click", async () => {
  if (!sb) return;
  const { error } = await sb.auth.signInWithPassword({
    email: els.email.value.trim(),
    password: els.password.value,
  });
  setStatus(error ? `Sign-in error: ${error.message}` : "Signed in.");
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
