const $ = (id) => document.getElementById(id);

let config = { api: {}, app: {} };
let sseSource = null;
const trainPollTimers = new Map();
const TRAIN_JOBS_STORAGE_KEY = "aidor_train_job_ids";
const TRAIN_POLL_MAX_FAIL = 3;
const TRAIN_JOB_STORAGE_KEY = "aidor_train_job_id";
let trainLogOffset = 0;
let trainPollFailCount = 0;
let tasksEventSource = null;
let tasksStreamConnected = false;
let allTasksCache = [];
const draftPersistSeq = new Map();
let batchSuccessToastCount = 0;
const TAB_STATE_STORAGE_KEY = "aidor_tab_state";
let configFormSnapshot = null;
const modalFocusCleanups = new Map();
const VIRTUAL_QUEUE_ITEM_HEIGHT = 56;
const VIRTUAL_QUEUE_THRESHOLD = 50;
const queueVirtualState = {
  pending: { paths: [], virtual: false, refresh: null },
  completed: { paths: [], virtual: false, refresh: null },
};
let taskSidebarFilterTimer = null;
const tabTaskSelected = { produce: null, annotate: null, train: null, infer: null, automation: null };
const tabTaskPollers = new Map();
const autoLogsByRun = new Map();
const inferResultsByTask = new Map();
let primaryAnnotJobId = null;
const activeAnnotJobIds = new Set();
const TASK_KIND_LABELS = {
  annotate: "数据标注",
  produce: "视频切帧",
  train: "模型训练",
  infer: "模型测试",
  automation: "自动化",
};
const inferState = { mode: "image", frames: [], frameIndex: 0 };
const AUTO_STORAGE_KEY = "aidor_automation_prefs";
const automationRuns = new Map();
let allImages = [];
let pendingImages = [];
let completedImages = [];
let selectedImage = "";
let selectionSource = "pending"; // pending | completed
let editor = null;
let batchRunning = false;
let detectingOne = false;
let detectElapsedTimer = null;
let batchCurrentRelPath = "";
let tweakBaseline = [];
let tweakApplying = false;
const imageLocalTweak = new Map();

const TWEAK_OFFSET_STEP = 1;
const TWEAK_SCALE_STEP = 0.05;
const DEFAULT_LOCAL_TWEAK = { x: 0, y: 0, sx: 1, sy: 1 };

function scaleBoxXYWH(x1, y1, x2, y2, scaleX, scaleY) {
  if (scaleX === 1 && scaleY === 1) return [x1, y1, x2, y2];
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const w = Math.max(x2 - x1, 1) * scaleX;
  const h = Math.max(y2 - y1, 1) * scaleY;
  return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
}

function inverseScaleBoxXYWH(x1, y1, x2, y2, scaleX, scaleY) {
  if (scaleX === 1 && scaleY === 1) return [x1, y1, x2, y2];
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const w = Math.max(x2 - x1, 1) / scaleX;
  const h = Math.max(y2 - y1, 1) / scaleY;
  return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
}

function clampBoxToImage(x1, y1, x2, y2, imgW, imgH) {
  let a = Math.max(0, Math.min(x1, imgW));
  let b = Math.max(0, Math.min(y1, imgH));
  let c = Math.max(0, Math.min(x2, imgW));
  let d = Math.max(0, Math.min(y2, imgH));
  if (c - a < 8) c = Math.min(imgW, a + 8);
  if (d - b < 8) d = Math.min(imgH, b + 8);
  return [a, b, c, d];
}

function transformBoxWithTweak(bbox, xOff, yOff, scaleX, scaleY, imgW, imgH) {
  let [x1, y1, x2, y2] = scaleBoxXYWH(bbox[0], bbox[1], bbox[2], bbox[3], scaleX, scaleY);
  x1 += xOff;
  y1 += yOff;
  x2 += xOff;
  y2 += yOff;
  return clampBoxToImage(x1, y1, x2, y2, imgW, imgH);
}

function inverseTransformBoxWithTweak(bbox, xOff, yOff, scaleX, scaleY, imgW, imgH) {
  let x1 = bbox[0] - xOff;
  let y1 = bbox[1] - yOff;
  let x2 = bbox[2] - xOff;
  let y2 = bbox[3] - yOff;
  [x1, y1, x2, y2] = inverseScaleBoxXYWH(x1, y1, x2, y2, scaleX, scaleY);
  return clampBoxToImage(x1, y1, x2, y2, imgW, imgH);
}

function readGlobalTweak() {
  return {
    x: Number($("xOffset")?.value || 0),
    y: Number($("yOffset")?.value || 0),
    sx: Number($("boxScaleX")?.value || 1),
    sy: Number($("boxScaleY")?.value || 1),
  };
}

function readLocalTweak() {
  return {
    x: Number($("localXOffset")?.value || 0),
    y: Number($("localYOffset")?.value || 0),
    sx: Number($("localBoxScaleX")?.value || 1),
    sy: Number($("localBoxScaleY")?.value || 1),
  };
}

function writeLocalTweak(t) {
  $("localXOffset").value = t.x;
  $("localYOffset").value = t.y;
  $("localBoxScaleX").value = t.sx;
  $("localBoxScaleY").value = t.sy;
}

function resetGlobalTweakParams() {
  $("xOffset").value = 0;
  $("yOffset").value = 0;
  $("boxScaleX").value = 1;
  $("boxScaleY").value = 1;
}

let globalTweakSaveTimer = null;
let appConfigSaveTimer = null;

function readGlobalTweakPayload() {
  return {
    x_offset: Number($("xOffset")?.value || 0),
    y_offset: Number($("yOffset")?.value || 0),
    box_scale_x: Number($("boxScaleX")?.value || 1),
    box_scale_y: Number($("boxScaleY")?.value || 1),
  };
}

async function persistGlobalTweakNow() {
  const payload = readGlobalTweakPayload();
  await api("/api/config/app", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  if (config?.app) Object.assign(config.app, payload);
}

function persistGlobalTweak() {
  clearTimeout(globalTweakSaveTimer);
  globalTweakSaveTimer = setTimeout(() => {
    persistGlobalTweakNow().catch(() => {});
  }, 400);
}

function flushGlobalTweakSave() {
  if (!globalTweakSaveTimer) return;
  clearTimeout(globalTweakSaveTimer);
  globalTweakSaveTimer = null;
  return persistGlobalTweakNow().catch(() => {});
}

function resetLocalTweakParams() {
  writeLocalTweak({ ...DEFAULT_LOCAL_TWEAK });
}

function persistLocalTweak() {
  if (!selectedImage) return;
  imageLocalTweak.set(selectedImage, readLocalTweak());
}

function loadLocalTweakForImage(relPath) {
  const t = imageLocalTweak.get(relPath) || { ...DEFAULT_LOCAL_TWEAK };
  writeLocalTweak(t);
}

function bakeBaselineFromDisplay() {
  if (!editor?.imgW) return;
  const g = readGlobalTweak();
  const l = readLocalTweak();
  tweakBaseline = editor.getObjects().map((o) => {
    let bbox = inverseTransformBoxWithTweak(o.bbox, l.x, l.y, l.sx, l.sy, editor.imgW, editor.imgH);
    bbox = inverseTransformBoxWithTweak(bbox, g.x, g.y, g.sx, g.sy, editor.imgW, editor.imgH);
    return {
      label: o.label,
      confidence: o.confidence,
      bbox,
      valid: true,
    };
  });
}

function setTweakBaselineFromObjects(objects, review = false) {
  const g = readGlobalTweak();
  const l = readLocalTweak();
  tweakBaseline = (objects || [])
    .filter((o) => Array.isArray(o.bbox) && o.bbox.length === 4)
    .map((o) => {
      let bbox = o.bbox.map(Number);
      if (review && editor?.imgW) {
        bbox = inverseTransformBoxWithTweak(bbox, l.x, l.y, l.sx, l.sy, editor.imgW, editor.imgH);
        bbox = inverseTransformBoxWithTweak(bbox, g.x, g.y, g.sx, g.sy, editor.imgW, editor.imgH);
      }
      return {
        label: o.label || defaultCategory(),
        confidence: o.confidence ?? 1,
        bbox,
        valid: true,
      };
    });
}

function syncBaselineFromDisplay() {
  if (!editor?.imgW) return;
  bakeBaselineFromDisplay();
  persistLocalTweak();
}

function applyBoxTweak() {
  if (!editor?.imgW) return;
  if (!tweakBaseline.length) {
    tweakApplying = true;
    editor.setBoxes([]);
    tweakApplying = false;
    updateBoxCount(0);
    return;
  }
  const g = readGlobalTweak();
  const l = readLocalTweak();
  const objects = tweakBaseline.map((o) => {
    let bbox = transformBoxWithTweak(o.bbox, g.x, g.y, g.sx, g.sy, editor.imgW, editor.imgH);
    bbox = transformBoxWithTweak(bbox, l.x, l.y, l.sx, l.sy, editor.imgW, editor.imgH);
    return {
      label: o.label,
      confidence: o.confidence,
      bbox,
      valid: true,
    };
  });
  tweakApplying = true;
  editor.setBoxes(objects);
  tweakApplying = false;
  updateBoxCount(objects.length);
}

function tweakHoldMultiplier(elapsedMs) {
  if (elapsedMs < 350) return 1;
  const t = (elapsedMs - 350) / 1000;
  return Math.min(50, Math.max(1, Math.round(1 + t * 4 + t * t * 6)));
}

function nudgeTweakField(field, delta, multiplier = 1, scope = "global") {
  const el = $(field);
  if (!el) return;
  const baseStep = field.includes("Scale") ? TWEAK_SCALE_STEP : TWEAK_OFFSET_STEP;
  const step = baseStep * multiplier;
  const cur = Number(el.value || 0);
  const next = field.includes("Scale")
    ? Math.round((cur + delta * step) * 1000) / 1000
    : cur + delta * step;
  if (field.includes("Scale")) {
    el.value = Math.max(0.1, Math.min(3, next));
  } else {
    el.value = next;
  }
  if (scope === "local") persistLocalTweak();
  else persistGlobalTweak();
  applyBoxTweak();
}

function bindRepeatTweakButton(btn, action) {
  if (!btn) return;
  let holdTimer = null;
  let repeatTimer = null;
  let holdStart = 0;
  const HOLD_DELAY_MS = 350;
  const REPEAT_MS = 50;

  const stop = () => {
    clearTimeout(holdTimer);
    clearInterval(repeatTimer);
    holdTimer = null;
    repeatTimer = null;
    holdStart = 0;
  };

  const tick = () => {
    const mult = tweakHoldMultiplier(Date.now() - holdStart);
    action(mult);
  };

  const start = (e) => {
    if (e.type === "mousedown" && e.button !== 0) return;
    e.preventDefault();
    stop();
    holdStart = Date.now();
    action(1);
    holdTimer = setTimeout(() => {
      tick();
      repeatTimer = setInterval(tick, REPEAT_MS);
    }, HOLD_DELAY_MS);
  };

  btn.addEventListener("mousedown", start);
  btn.addEventListener("mouseup", stop);
  btn.addEventListener("mouseleave", stop);
  btn.addEventListener("touchstart", start, { passive: false });
  btn.addEventListener("touchend", stop);
  btn.addEventListener("touchcancel", stop);
  window.addEventListener("mouseup", stop);
}

function bindTweakControls() {
  bindRepeatTweakButton($("tweakXDec"), (m) => nudgeTweakField("xOffset", -1, m, "global"));
  bindRepeatTweakButton($("tweakXInc"), (m) => nudgeTweakField("xOffset", 1, m, "global"));
  bindRepeatTweakButton($("tweakYDec"), (m) => nudgeTweakField("yOffset", -1, m, "global"));
  bindRepeatTweakButton($("tweakYInc"), (m) => nudgeTweakField("yOffset", 1, m, "global"));
  bindRepeatTweakButton($("tweakScaleXDec"), (m) => nudgeTweakField("boxScaleX", -1, m, "global"));
  bindRepeatTweakButton($("tweakScaleXInc"), (m) => nudgeTweakField("boxScaleX", 1, m, "global"));
  bindRepeatTweakButton($("tweakScaleYDec"), (m) => nudgeTweakField("boxScaleY", -1, m, "global"));
  bindRepeatTweakButton($("tweakScaleYInc"), (m) => nudgeTweakField("boxScaleY", 1, m, "global"));

  bindRepeatTweakButton($("localTweakXDec"), (m) => nudgeTweakField("localXOffset", -1, m, "local"));
  bindRepeatTweakButton($("localTweakXInc"), (m) => nudgeTweakField("localXOffset", 1, m, "local"));
  bindRepeatTweakButton($("localTweakYDec"), (m) => nudgeTweakField("localYOffset", -1, m, "local"));
  bindRepeatTweakButton($("localTweakYInc"), (m) => nudgeTweakField("localYOffset", 1, m, "local"));
  bindRepeatTweakButton($("localTweakScaleXDec"), (m) => nudgeTweakField("localBoxScaleX", -1, m, "local"));
  bindRepeatTweakButton($("localTweakScaleXInc"), (m) => nudgeTweakField("localBoxScaleX", 1, m, "local"));
  bindRepeatTweakButton($("localTweakScaleYDec"), (m) => nudgeTweakField("localBoxScaleY", -1, m, "local"));
  bindRepeatTweakButton($("localTweakScaleYInc"), (m) => nudgeTweakField("localBoxScaleY", 1, m, "local"));

  $("btnTweakReset")?.addEventListener("click", () => {
    resetGlobalTweakParams();
    applyBoxTweak();
    persistGlobalTweakNow().catch(() => {});
  });
  $("btnLocalTweakReset")?.addEventListener("click", () => {
    resetLocalTweakParams();
    persistLocalTweak();
    applyBoxTweak();
  });
  ["xOffset", "yOffset", "boxScaleX", "boxScaleY"].forEach((id) => {
    $(id)?.addEventListener("change", () => {
      persistGlobalTweak();
      applyBoxTweak();
    });
  });
  ["localXOffset", "localYOffset", "localBoxScaleX", "localBoxScaleY"].forEach((id) => {
    $(id)?.addEventListener("change", () => {
      persistLocalTweak();
      applyBoxTweak();
    });
  });
}

function defaultCategory() {
  const cats = readAnnotPayload(getSelectedTabTask("annotate")).categories;
  return cats[0] || "object";
}

function setWorkflowStep(step) {
  document.querySelectorAll("#workflowSteps .step").forEach((el) => {
    const n = Number(el.dataset.step);
    el.classList.toggle("active", n === step);
    el.classList.toggle("done", n < step);
  });
}

function updateBoxCount(n) {
  const el = $("editorBoxCount");
  if (el) el.textContent = `${n} 个框`;
}

function initEditor() {
  editor = new BBoxEditor($("editorCanvas"));
  editor.onChange((objects) => {
    updateBoxCount(objects.length);
    setPreviewMeta(`${objects.length} 个框 · ${selectedImage || ""}`);
    if (objects.length) setWorkflowStep(3);
    if (!tweakApplying) syncBaselineFromDisplay();
  });
  editor.onSelect((box) => {
    if (box?.label && $("editorLabel")) $("editorLabel").value = box.label;
  });
  window.addEventListener("resize", () => editor.resize());
  $("editorLabel").value = defaultCategory();
  $("editorLabel").addEventListener("change", () => {
    editor.setDefaultLabel($("editorLabel").value.trim() || defaultCategory());
    const sel = editor.getSelected();
    if (sel) {
      sel.label = editor.defaultLabel;
      editor.redraw();
      editor._emit();
    }
  });
}

function setReviewMode(on) {
  const badge = $("reviewModeBadge");
  if (badge) badge.classList.toggle("hidden", !on);
}

async function loadEditorForImage(relPath, objects = null, review = false, opts = {}) {
  const stage = $("previewStage");
  const annotPayload = readAnnotPayload(getSelectedTabTask("annotate"));
  const url = cacheBust(withQuery(`/files/input/${encodePathSegments(relPath)}`, { input_dir: annotPayload.input_dir }));
  await editor.loadImage(url);
  stage.classList.add("has-image");

  let objs = objects;
  let source = review ? "saved" : "manual";
  if (objs === null) {
    try {
      const r = await api(
        `/api/annotate/result?${new URLSearchParams({
          image: relPath,
          input_dir: annotPayload.input_dir || "",
          output_dir: annotPayload.output_dir || "",
          yolo_dataset_name: annotPayload.yolo_dataset_name || "",
        })}`
      );
      objs = r.objects || [];
      source = r.source;
    } catch {
      objs = [];
    }
  }
  const objectsAreFinal = !!opts.objectsAreFinal;
  editor.setDefaultLabel($("editorLabel").value.trim() || defaultCategory());
  loadLocalTweakForImage(relPath);
  setTweakBaselineFromObjects(objs, review || objectsAreFinal);
  editor.setMode("select");
  $("btnEditorAdd").classList.remove("active");
  applyBoxTweak();
  const boxCount = editor.getObjects().length;
  setReviewMode(review);
  if (review) {
    setWorkflowStep(3);
    const srcLabel = source === "json" ? "已保存结果" : source === "yolo" ? "YOLO 标注" : "标注数据";
    setPreviewMeta(`审查 · ${boxCount} 个框 · ${srcLabel} · ${relPath}`);
  } else {
    setWorkflowStep(boxCount ? 3 : 1);
    setPreviewMeta(`${boxCount} 个框 · ${source === "json" ? "已加载保存结果" : "原图"} · ${relPath}`);
  }
}

function selectFromPending(path) {
  selectedImage = path;
  selectionSource = "pending";
  renderQueueLists();
  const name = path.split("/").pop();
  $("previewLabel").textContent = name;
  setReviewMode(false);
  setWorkflowStep(1);
  loadEditorForImage(path, null, false).catch((e) => notify("加载图像失败: " + e.message));
}

function selectFromCompleted(path) {
  selectedImage = path;
  selectionSource = "completed";
  renderQueueLists();
  const name = path.split("/").pop();
  $("previewLabel").textContent = name;
  loadEditorForImage(path, null, true).catch((e) => notify("加载图像失败: " + e.message));
}

function currentQueue() {
  return selectionSource === "completed" ? completedImages : pendingImages;
}

function navigateImage(delta) {
  const queue = currentQueue();
  if (!queue.length) return;
  let idx = queue.indexOf(selectedImage);
  if (idx < 0) idx = 0;
  idx = (idx + delta + queue.length) % queue.length;
  if (selectionSource === "completed") selectFromCompleted(queue[idx]);
  else selectFromPending(queue[idx]);
}

async function saveEditorAnnotation() {
  if (!selectedImage) return notify("请先选择图片");
  const objects = editor.getObjects();
  if (!objects.length) {
    if (!confirm("当前没有任何框，保存将跳过该图导出。继续？")) return;
  }
  const r = await api("/api/annotate/save", {
    method: "POST",
    body: JSON.stringify({
      image: selectedImage,
      objects,
      ...readAnnotPayload(getSelectedTabTask("annotate")),
    }),
  });
  toast(`已保存 ${objects.length} 个框`);
  appendLog(`✓ 手动保存: ${selectedImage} — ${objects.length} 个框`);
  setPreviewMeta(`已保存 · ${objects.length} 个框 · ${selectedImage}`);
  setWorkflowStep(4);
  selectionSource = "completed";
  setReviewMode(true);
  bakeBaselineFromDisplay();
  resetLocalTweakParams();
  persistLocalTweak();
  await refreshQueues();
  return r;
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { raw: text }; }
  if (!res.ok) throw new Error(data?.detail || data?.raw || res.statusText);
  return data;
}

function selectedFormats() {
  const fmts = [];
  if ($("fmtYolo").checked) fmts.push("yolo");
  if ($("fmtAnnotated").checked) fmts.push("annotated");
  if ($("fmtJson").checked) fmts.push("json");
  if ($("fmtVoc").checked) fmts.push("voc");
  return fmts;
}

function readProducePayload() {
  return {
    subdir: ($("produceSubdir")?.value || "").trim(),
    video_mode: $("videoMode")?.value || "interval",
    video_interval: Number($("videoInterval")?.value || 30),
    video_seconds: Number($("videoSeconds")?.value || 1),
    video_max_frames: Number($("videoMaxFrames")?.value || 0),
    video_prefix: ($("videoPrefix")?.value || "frame").trim() || "frame",
    video_source_mode: $("videoSourceMode")?.value || "file",
    video_server_dir: ($("videoServerDir")?.value || "").trim(),
    video_server_recursive: !!$("videoServerRecursive")?.checked,
  };
}

function readAnnotPayload(task = getSelectedTabTask("annotate")) {
  const meta = task?.meta || {};
  return {
    input_dir: meta.input_dir || $("inputDir").value.trim(),
    output_dir: meta.output_dir || $("outputDir").value.trim(),
    categories: meta.categories?.length
      ? meta.categories
      : $("categories").value.split(/[,，]/).map((s) => s.trim()).filter(Boolean),
    custom_prompt: meta.custom_prompt ?? $("customPrompt").value,
    x_offset: meta.x_offset ?? Number($("xOffset").value || 0),
    y_offset: meta.y_offset ?? Number($("yOffset").value || 0),
    box_scale_x: meta.box_scale_x ?? Number($("boxScaleX").value || 1),
    box_scale_y: meta.box_scale_y ?? Number($("boxScaleY").value || 1),
    output_formats: meta.output_formats?.length ? meta.output_formats : selectedFormats(),
    yolo_dataset_name: meta.yolo_dataset_name || $("yoloName").value.trim() || "example",
    yolo_val_ratio: meta.yolo_val_ratio ?? Number($("yoloVal").value || 0.2),
  };
}

function trainPayload(extra = {}) {
  return {
    server: $("trainServer").value.trim(),
    token: $("trainToken").value,
    ...extra,
  };
}

function joinPath(base, sub) {
  const b = (base || "").trim().replace(/\/+$/, "");
  const s = (sub || "").trim().replace(/^\/+/, "");
  if (!b) return s || "—";
  if (!s) return b;
  return `${b}/${s}`;
}

function updateProduceBatchFullPath() {
  const el = $("produceBatchFullPath");
  if (!el) return;
  const sub = ($("produceSubdir")?.value || "").trim();
  el.textContent = sub ? joinPath($("inputDir")?.value, sub) : joinPath($("inputDir")?.value, "（填写子目录名）");
}

function fillForm() {
  const a = config.app || {};
  const apiCfg = config.api || {};
  $("inputDir").value = a.input_dir || "";
  $("outputDir").value = a.output_dir || "";
  $("categories").value = (a.categories || []).join(", ");
  $("customPrompt").value = a.custom_prompt || "";
  $("xOffset").value = a.x_offset ?? 0;
  $("yOffset").value = a.y_offset ?? 0;
  $("boxScaleX").value = a.box_scale_x ?? 1;
  $("boxScaleY").value = a.box_scale_y ?? 1;
  $("yoloName").value = a.yolo_dataset_name || "example";
  $("yoloVal").value = a.yolo_val_ratio ?? 0.2;
  $("apiEndpoint").value = apiCfg.api_endpoint || "";
  $("apiModel").value = apiCfg.model || "";
  const t = a.train || {};
  $("trainServer").value = t.server || "";
  $("trainToken").value = t.token || "";
  $("jobModel").value = t.wl_job_model || "";
  $("jobOut").value = t.wl_job_out || "";
  if ($("inferModel")) $("inferModel").value = t.wl_job_model || "";
  if ($("inferConf")) $("inferConf").value = t.infer_conf ?? 0.25;
  if ($("inferImgsz")) $("inferImgsz").value = t.infer_imgsz ?? t.imgsz ?? 640;
  $("jobEpochs").value = t.epochs ?? 5;
  $("jobBatch").value = t.batch ?? 8;
  $("jobImgsz").value = t.imgsz ?? 640;
  const fmts = a.output_formats || ["yolo", "annotated"];
  $("fmtYolo").checked = fmts.includes("yolo");
  $("fmtAnnotated").checked = fmts.includes("annotated");
  $("fmtJson").checked = fmts.includes("json");
  $("fmtVoc").checked = fmts.includes("voc");

  const p = a.produce || {};
  if ($("produceSubdir")) $("produceSubdir").value = p.subdir || "";
  if ($("videoMode")) $("videoMode").value = p.video_mode || "interval";
  if ($("videoInterval")) $("videoInterval").value = p.video_interval ?? 30;
  if ($("videoSeconds")) $("videoSeconds").value = p.video_seconds ?? 1;
  if ($("videoMaxFrames")) $("videoMaxFrames").value = p.video_max_frames ?? 0;
  if ($("videoPrefix")) $("videoPrefix").value = p.video_prefix || "frame";
  if ($("videoSourceMode")) $("videoSourceMode").value = p.video_source_mode || "file";
  if ($("videoServerDir")) $("videoServerDir").value = p.video_server_dir || "";
  if ($("videoServerRecursive")) $("videoServerRecursive").checked = p.video_server_recursive !== false;
  updateVideoModeFields();
  updateVideoSourceMode();
  updateProduceBatchFullPath();
  syncExportFormatFromModal();
  loadAutomationPrefs();
  setTrainStep(1);
}

async function persistAppConfigNow(silent = true) {
  await api("/api/config/api", {
    method: "PUT",
    body: JSON.stringify({
      api_endpoint: $("apiEndpoint").value.trim(),
      model: $("apiModel").value.trim(),
    }),
  });
  await api("/api/config/app", {
    method: "PUT",
    body: JSON.stringify({
      ...readAnnotPayload(),
      produce: readProducePayload(),
      train: {
        ...(config.app?.train || {}),
        server: $("trainServer").value.trim(),
        token: $("trainToken").value,
        wl_job_model: ($("inferModel")?.value.trim() || $("jobModel").value.trim()),
        wl_job_out: $("jobOut").value.trim(),
        infer_conf: Number($("inferConf")?.value || 0.25),
        infer_imgsz: Number($("inferImgsz")?.value || 640),
        epochs: Number($("jobEpochs").value || 5),
        batch: Number($("jobBatch").value || 8),
        imgsz: Number($("jobImgsz").value || 640),
      },
      automation: readAutomationPrefsPayload(),
    }),
  });
  config = await api("/api/config");
  if (!silent) toast("配置已保存");
}

function scheduleAppConfigSave() {
  clearTimeout(appConfigSaveTimer);
  appConfigSaveTimer = setTimeout(() => {
    persistAppConfigNow(true).catch(() => {});
  }, 500);
}

function flushAppConfigSave() {
  if (!appConfigSaveTimer) return Promise.resolve();
  clearTimeout(appConfigSaveTimer);
  appConfigSaveTimer = null;
  return persistAppConfigNow(true).catch(() => {});
}

function bindConfigAutoSave() {
  const selectors = [
    "#inputDir",
    "#outputDir",
    "#categories",
    "#customPrompt",
    "#apiEndpoint",
    "#apiModel",
    "#yoloName",
    "#yoloVal",
    "#fmtYolo",
    "#fmtAnnotated",
    "#fmtJson",
    "#fmtVoc",
    "#trainServer",
    "#trainToken",
    "#jobModel",
    "#jobOut",
    "#jobEpochs",
    "#jobBatch",
    "#jobImgsz",
    "#inferModel",
    "#inferConf",
    "#inferImgsz",
    "#produceSubdir",
    "#videoMode",
    "#videoInterval",
    "#videoSeconds",
    "#videoMaxFrames",
    "#videoPrefix",
    "#videoSourceMode",
    "#videoServerDir",
    "#videoServerRecursive",
  ];
  selectors.forEach((sel) => {
    document.querySelectorAll(sel).forEach((el) => {
      el.addEventListener("change", scheduleAppConfigSave);
      if (el.tagName === "INPUT" && !["checkbox", "radio", "file"].includes(el.type)) {
        el.addEventListener("input", scheduleAppConfigSave);
      }
    });
  });
  ["#inputDir", "#outputDir", "#produceSubdir"].forEach((sel) => {
    document.querySelectorAll(sel).forEach((el) => {
      el.addEventListener("input", updateProduceBatchFullPath);
      el.addEventListener("change", updateProduceBatchFullPath);
    });
  });
}

async function loadConfig() {
  config = await api("/api/config");
  fillForm();
  await refreshQueues();
  await checkOllama();
}

function encodePathSegments(p) {
  return p.split("/").map(encodeURIComponent).join("/");
}

function withQuery(url, params = {}) {
  const [base, raw = ""] = String(url || "").split("?");
  const qs = new URLSearchParams(raw);
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v) !== "") qs.set(k, String(v));
  });
  const out = qs.toString();
  return out ? `${base}?${out}` : base;
}

function cacheBust(url) {
  return withQuery(url, { t: Date.now() });
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function toast(msg, msOrOpts = 2200) {
  const el = $("toast");
  if (!el) return;
  let type = "success";
  let ms = 2200;
  if (typeof msOrOpts === "number") {
    ms = msOrOpts;
  } else if (msOrOpts && typeof msOrOpts === "object") {
    ms = msOrOpts.ms ?? msOrOpts.duration ?? 2200;
    type = msOrOpts.type || "success";
  }
  el.textContent = msg;
  el.className = `toast toast-${type}`;
  el.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => el.classList.add("hidden"), ms);
}

function notify(msg, ms = 4000) {
  toast(msg, { type: "error", ms });
}

function notifyWarn(msg, ms = 3500) {
  toast(msg, { type: "warn", ms });
}

function setTasksStreamBadge(connected) {
  tasksStreamConnected = connected;
  const badge = $("taskStreamBadge");
  if (!badge) return;
  badge.classList.toggle("hidden", connected);
  badge.classList.toggle("badge-stream-off", !connected);
  badge.textContent = connected ? "" : "任务流重连中…";
}

function trapFocusInModal(modalId) {
  const modal = $(modalId);
  if (!modal) return () => {};
  const selector = 'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
  const getFocusable = () => [...modal.querySelectorAll(selector)].filter((el) => el.offsetParent !== null);
  const onKeyDown = (e) => {
    if (e.key !== "Tab" || modal.classList.contains("hidden")) return;
    const nodes = getFocusable();
    if (!nodes.length) return;
    const first = nodes[0];
    const last = nodes[nodes.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  };
  document.addEventListener("keydown", onKeyDown);
  setTimeout(() => getFocusable()[0]?.focus(), 30);
  return () => document.removeEventListener("keydown", onKeyDown);
}

function openModalWithFocus(modalId) {
  modalFocusCleanups.get(modalId)?.();
  modalFocusCleanups.set(modalId, trapFocusInModal(modalId));
}

function closeModalFocus(modalId) {
  modalFocusCleanups.get(modalId)?.();
  modalFocusCleanups.delete(modalId);
}

function saveTabState() {
  try {
    localStorage.setItem(
      TAB_STATE_STORAGE_KEY,
      JSON.stringify({
        tab: document.querySelector(".tab.active")?.dataset.tab || "annot",
        selected: { ...tabTaskSelected },
        taskFilters: {
          q: $("taskSidebarSearch")?.value || "",
          status: $("taskSidebarStatusFilter")?.value || "",
        },
      })
    );
  } catch {
    /* ignore */
  }
}

function restoreTabSelectionAfterLoad() {
  try {
    const raw = localStorage.getItem(TAB_STATE_STORAGE_KEY);
    if (!raw) return;
    const state = JSON.parse(raw);
    if (state.tab) {
      document.querySelector(`.tab[data-tab="${state.tab}"]`)?.click();
    }
    if (state.selected) {
      Object.assign(tabTaskSelected, state.selected);
    }
    Object.keys(tabTaskSelected).forEach((kind) => {
      const id = tabTaskSelected[kind];
      const task = id ? allTasksCache.find((t) => t.id === id && t.kind === kind) : null;
      if (!task) tabTaskSelected[kind] = null;
    });
    if (state.taskFilters) {
      if ($("taskSidebarSearch")) $("taskSidebarSearch").value = state.taskFilters.q || "";
      if ($("taskSidebarStatusFilter")) $("taskSidebarStatusFilter").value = state.taskFilters.status || "";
    }
    const kind = getActiveTabKind();
    const id = tabTaskSelected[kind];
    if (!id) {
      syncTabWorkspace(kind);
      return;
    }
    const task = allTasksCache.find((t) => t.id === id && t.kind === kind);
    if (task) selectTabTask(kind, task).catch(() => syncTabWorkspace(kind));
    else syncTabWorkspace(kind);
  } catch {
    syncTabWorkspace(getActiveTabKind());
  }
}

function snapshotConfigForm() {
  configFormSnapshot = JSON.stringify({
    input_dir: $("inputDir")?.value || "",
    output_dir: $("outputDir")?.value || "",
    categories: $("categories")?.value || "",
    custom_prompt: $("customPrompt")?.value || "",
    fmtYolo: !!$("fmtYolo")?.checked,
    fmtAnnotated: !!$("fmtAnnotated")?.checked,
    fmtJson: !!$("fmtJson")?.checked,
    fmtVoc: !!$("fmtVoc")?.checked,
    apiEndpoint: $("apiEndpoint")?.value || "",
    apiModel: $("apiModel")?.value || "",
  });
}

function isConfigFormDirty() {
  if (!configFormSnapshot) return false;
  const now = JSON.stringify({
    input_dir: $("inputDir")?.value || "",
    output_dir: $("outputDir")?.value || "",
    categories: $("categories")?.value || "",
    custom_prompt: $("customPrompt")?.value || "",
    fmtYolo: !!$("fmtYolo")?.checked,
    fmtAnnotated: !!$("fmtAnnotated")?.checked,
    fmtJson: !!$("fmtJson")?.checked,
    fmtVoc: !!$("fmtVoc")?.checked,
    apiEndpoint: $("apiEndpoint")?.value || "",
    apiModel: $("apiModel")?.value || "",
  });
  return now !== configFormSnapshot;
}

function syncExportFormatFromModal() {
  const sel = $("exportFormat");
  if (!sel) return;
  const fmts = selectedFormats();
  if (fmts.length >= 3 || fmts.length === 4) sel.value = "all";
  else if (fmts.includes("voc") && fmts.length === 1) sel.value = "voc";
  else if (fmts.includes("annotated") && fmts.length === 1) sel.value = "annotated";
  else if (fmts.includes("json") && fmts.length === 1) sel.value = "json";
  else if (fmts.includes("yolo")) sel.value = "yolo";
  else sel.value = "yolo";
}

function syncExportFormatToModal(fmt) {
  const all = fmt === "all";
  $("fmtYolo").checked = all || fmt === "yolo";
  $("fmtAnnotated").checked = all || fmt === "annotated";
  $("fmtJson").checked = all || fmt === "json";
  $("fmtVoc").checked = all || fmt === "voc";
}

function appendListEmptyCta(ul, message, actions = []) {
  const empty = document.createElement("li");
  empty.className = "list-empty list-empty-cta";
  const msg = document.createElement("span");
  msg.textContent = message;
  empty.appendChild(msg);
  actions.forEach(({ label, onClick }) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-link";
    btn.textContent = label;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick();
    });
    empty.appendChild(btn);
  });
  ul.appendChild(empty);
}

function scrollQueueItemIntoView(path) {
  if (!path) return;
  for (const kind of ["pending", "completed"]) {
    const state = queueVirtualState[kind];
    const ulId = kind === "pending" ? "pendingList" : "completedList";
    const hostId = kind === "pending" ? "pendingListHost" : "completedListHost";
    const host = $(hostId);
    const idx = state.paths?.indexOf(path);
    if (idx < 0) continue;

    if (state.virtual && host) {
      host.scrollTop = Math.max(0, idx * VIRTUAL_QUEUE_ITEM_HEIGHT - host.clientHeight / 3);
      state.refresh?.();
      return;
    }
    const li = document.querySelector(`#${ulId} li[data-path="${CSS.escape(path)}"]`);
    li?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    return;
  }
}

function updateJumpCurrentBtn() {
  $("btnJumpCurrent")?.classList.toggle("hidden", !batchRunning || !batchCurrentRelPath);
}

function jumpToCurrentBatchItem() {
  if (batchCurrentRelPath) scrollQueueItemIntoView(batchCurrentRelPath);
}

function populatePendingBatchFilter() {
  const sel = $("pendingBatchFilter");
  if (!sel) return;
  const current = sel.value;
  const batches = new Set();
  pendingImages.forEach((p) => {
    const slash = p.indexOf("/");
    if (slash > 0) batches.add(p.slice(0, slash));
  });
  sel.innerHTML = '<option value="">全部批次</option>';
  [...batches].sort().forEach((b) => {
    const opt = document.createElement("option");
    opt.value = b;
    opt.textContent = `${b} (${pendingImages.filter((p) => p === b || p.startsWith(`${b}/`)).length})`;
    sel.appendChild(opt);
  });
  if (current && [...sel.options].some((o) => o.value === current)) sel.value = current;
}

function filterQueuePaths(images, searchQ, focusImages, batchPrefix = "") {
  return images.filter((f) => {
    if (focusImages?.length && !focusImages.includes(f)) return false;
    if (batchPrefix && f !== batchPrefix && !f.startsWith(`${batchPrefix}/`)) return false;
    if (searchQ && !f.toLowerCase().includes(searchQ)) return false;
    return true;
  });
}

function buildQueueItemElement(f, active, onClick, extraClass = "") {
  const li = document.createElement("li");
  li.title = f;
  li.dataset.path = f;
  if (extraClass) li.classList.add(extraClass);
  const parts = f.split("/");
  const name = parts.pop() || f;
  const nameEl = document.createElement("span");
  nameEl.className = "name";
  nameEl.textContent = name;
  const pathEl = document.createElement("span");
  pathEl.className = "path";
  pathEl.textContent = f;
  li.append(nameEl, pathEl);
  if (f === active) li.classList.add("active");
  if (batchRunning && f === batchCurrentRelPath) li.classList.add("batch-active");
  const focusMeta = getAnnotateFocusMeta();
  if (focusMeta?.images?.length) {
    const idx = focusMeta.images.indexOf(f);
    if (idx >= 0) {
      const processed = focusMeta.processed ?? 0;
      if (idx < processed && f !== batchCurrentRelPath && f !== focusMeta.current_rel_path) {
        li.classList.add("task-queue-done");
      } else if (f === batchCurrentRelPath || f === focusMeta.current_rel_path) {
        li.classList.add("task-queue-current");
      } else {
        li.classList.add("task-queue-active");
      }
    }
  }
  li.addEventListener("click", () => onClick(f));
  return li;
}

function renderQueueListPanel(kind, items, activePath, onClick, extraClass = "") {
  const ulId = kind === "pending" ? "pendingList" : "completedList";
  const hostId = kind === "pending" ? "pendingListHost" : "completedListHost";
  const ul = $(ulId);
  const host = $(hostId);
  if (!ul || !host) return;

  const focusMeta = getAnnotateFocusMeta();
  const useVirtual =
    items.length >= VIRTUAL_QUEUE_THRESHOLD && !(focusMeta?.images?.length && batchRunning);
  queueVirtualState[kind] = { paths: items, virtual: useVirtual, refresh: null };
  host.querySelector(".virtual-list-stats")?.remove();

  if (!useVirtual) {
    ul.classList.remove("virtual-mode");
    ul.style.removeProperty("--vl-pad-top");
    ul.style.removeProperty("--vl-pad-bottom");
    host.onscroll = null;
    ul.innerHTML = "";
    items.forEach((f) => ul.appendChild(buildQueueItemElement(f, activePath, onClick, extraClass)));
    return;
  }

  ul.classList.add("virtual-mode");
  const itemH = VIRTUAL_QUEUE_ITEM_HEIGHT;
  const buffer = 10;

  const paint = () => {
    const scrollTop = host.scrollTop;
    const viewH = host.clientHeight || 400;
    const total = items.length;
    let start = Math.floor(scrollTop / itemH) - buffer;
    let end = Math.ceil((scrollTop + viewH) / itemH) + buffer;
    start = Math.max(0, start);
    end = Math.min(total, end);

    ul.style.setProperty("--vl-pad-top", `${start * itemH}px`);
    ul.style.setProperty("--vl-pad-bottom", `${Math.max(0, total - end) * itemH}px`);
    ul.innerHTML = "";
    for (let i = start; i < end; i++) {
      ul.appendChild(buildQueueItemElement(items[i], activePath, onClick, extraClass));
    }

    let stats = host.querySelector(".virtual-list-stats");
    if (!stats) {
      stats = document.createElement("div");
      stats.className = "virtual-list-stats";
      host.appendChild(stats);
    }
    stats.textContent = `共 ${total} 项 · 显示 ${start + 1}–${end}`;
  };

  host.onscroll = () => paint();
  queueVirtualState[kind].refresh = paint;
  paint();
}

function setPreviewMeta(text) {
  const el = $("previewMeta");
  if (!el) return;
  el.textContent = text;
  el.title = text || "";
}

function setInferTestOverlay(active, text = "推理中…") {
  const overlay = $("inferTestOverlay");
  if (!overlay) return;
  overlay.classList.toggle("hidden", !active);
  overlay.setAttribute("aria-hidden", active ? "false" : "true");
  if ($("inferTestOverlayText") && text) $("inferTestOverlayText").textContent = text;
  $("btnRunInferTest")?.toggleAttribute("aria-busy", active);
}

function setTrainQuickLoading(active, text = "训练准备中…") {
  const btn = $("btnTrainQuickStart");
  if (btn) {
    btn.disabled = !!active;
    btn.classList.toggle("is-loading", !!active);
    btn.toggleAttribute("aria-busy", !!active);
  }
  if ($("trainJobStatus") && active) $("trainJobStatus").textContent = text;
}

async function saveConfig(silent = false) {
  clearTimeout(appConfigSaveTimer);
  appConfigSaveTimer = null;
  await persistAppConfigNow(silent);
}

async function checkOllama() {
  const el = $("ollamaStatus");
  try {
    const r = await api("/api/health");
    if (r.ollama) {
      el.textContent = "Ollama 已连接";
      el.className = "badge badge-ok";
    } else {
      el.textContent = "Ollama 未连接";
      el.className = "badge badge-bad";
    }
  } catch {
    el.textContent = "服务异常";
    el.className = "badge badge-bad";
  }
}

function renderQueueItem(ul, f, active, onClick, extraClass = "") {
  ul.appendChild(buildQueueItemElement(f, active, onClick, extraClass));
}

function renderQueueLists() {
  if (!tabTaskSelected.annotate && !batchRunning) return;
  const pendingQ = ($("pendingSearch")?.value || "").trim().toLowerCase();
  const completedQ = ($("completedSearch")?.value || "").trim().toLowerCase();
  const batchPrefix = ($("pendingBatchFilter")?.value || "").trim();
  const focusMeta = getAnnotateFocusMeta();
  const focusImages = focusMeta?.images;

  const pendingFiltered = filterQueuePaths(pendingImages, pendingQ, focusImages, batchPrefix);
  const pendingUl = $("pendingList");
  if (!pendingFiltered.length) {
    if (pendingUl) {
      const host = $("pendingListHost");
      host && (host.onscroll = null);
      pendingUl.classList.remove("virtual-mode");
      pendingUl.innerHTML = "";
      queueVirtualState.pending = { paths: [], virtual: false, refresh: null };
      host?.querySelector(".virtual-list-stats")?.remove();
    }
    appendListEmptyCta(
      pendingUl,
      focusImages?.length ? "该任务队列中无匹配项" : pendingQ || batchPrefix ? "无匹配项" : "暂无待标注图片",
      pendingQ || batchPrefix || focusImages?.length
        ? []
        : [
            { label: "打开目录配置", onClick: () => openAnnotConfigModal() },
            { label: "上传图片", onClick: () => $("uploadFiles")?.click() },
            { label: "去数据制作", onClick: () => document.querySelector('.tab[data-tab="produce"]')?.click() },
          ]
    );
  } else {
    renderQueueListPanel(
      "pending",
      pendingFiltered,
      selectionSource === "pending" ? selectedImage : "",
      selectFromPending
    );
  }

  const completedFiltered = filterQueuePaths(completedImages, completedQ, focusImages);
  const completedUl = $("completedList");
  if (!completedFiltered.length) {
    if (completedUl) {
      const host = $("completedListHost");
      host && (host.onscroll = null);
      completedUl.classList.remove("virtual-mode");
      completedUl.innerHTML = "";
      queueVirtualState.completed = { paths: [], virtual: false, refresh: null };
      host?.querySelector(".virtual-list-stats")?.remove();
    }
    const empty = document.createElement("li");
    empty.className = "list-empty";
    empty.textContent = focusImages?.length ? "该任务暂无已标注项" : completedQ ? "无匹配项" : "暂无已标注";
    completedUl?.appendChild(empty);
  } else {
    renderQueueListPanel(
      "completed",
      completedFiltered,
      selectionSource === "completed" ? selectedImage : "",
      selectFromCompleted,
      "done-item"
    );
  }
  updateJumpCurrentBtn();
}

async function refreshQueues() {
  const dir = $("inputDir").value.trim();
  const q = dir ? `?input_dir=${encodeURIComponent(dir)}` : "";
  const r = await api(`/api/images/queues${q}`);
  pendingImages = r.pending || [];
  completedImages = r.completed || [];
  allImages = [...pendingImages, ...completedImages];
  const counts = r.counts || {};
  $("pendingCount").textContent = counts.pending ?? pendingImages.length;
  $("completedCount").textContent = counts.completed ?? completedImages.length;
  populatePendingBatchFilter();

  if (selectedImage && !allImages.includes(selectedImage)) selectedImage = "";
  if (!tabTaskSelected.annotate && !batchRunning) return;
  const annotateTask = getSelectedTabTask("annotate");
  if (annotateTask?.status === "draft") {
    renderQueueLists();
    return;
  }
  if (!selectedImage) {
    if (pendingImages.length) {
      selectFromPending(pendingImages[0]);
      return;
    }
    if (completedImages.length) {
      selectFromCompleted(completedImages[0]);
      return;
    }
  }
  renderQueueLists();
}

async function refreshImages() {
  await refreshQueues();
}

function clearEditorView(skipLists = false) {
  selectedImage = "";
  $("previewLabel").textContent = "未选择图片";
  $("previewStage")?.classList.remove("has-image");
  if (editor) {
    editor.image = null;
    editor.setBoxes([]);
  }
  tweakBaseline = [];
  resetLocalTweakParams();
  $("previewMeta").textContent = "";
  setReviewMode(false);
  setWorkflowStep(1);
  if (!skipLists) renderQueueLists();
}

async function clearPendingQueue() {
  const n = pendingImages.length;
  if (!n) return notify("待标注列表为空");
  if (!confirm(`将永久删除 ${n} 张待标注原图（不可恢复）。\n\n确定继续？`)) return;
  const r = await api("/api/images/clear-pending", {
    method: "POST",
    body: JSON.stringify({ input_dir: $("inputDir").value.trim() || undefined }),
  });
  toast(`已删除 ${r.count} 张待标注原图`);
  appendLog(`清空待标注: 删除 ${r.count} 张原图`);
  await refreshQueues();
  if (!allImages.length) clearEditorView();
}

async function clearCompletedQueue() {
  const n = completedImages.length;
  if (!n) return notify("已标注列表为空");
  if (!confirm(`将清除 ${n} 张图的标注结果（JSON/YOLO/标注图等）。\n原图保留并回到待标注列表。\n\n确定继续？`)) return;
  const r = await api("/api/images/clear-completed", {
    method: "POST",
    body: JSON.stringify({ input_dir: $("inputDir").value.trim() || undefined }),
  });
  toast(`已清除 ${r.count} 张已标注结果`);
  appendLog(`清空已标注: 清除 ${r.count} 张标注输出`);
  await refreshQueues();
  if (!allImages.length) clearEditorView();
}

function exportFormatLabel(fmt) {
  const map = {
    yolo: "YOLO 数据集",
    json: "JSON 标注",
    annotated: "标注图",
    voc: "VOC",
    all: "全部格式",
  };
  return map[fmt] || fmt;
}

async function exportCompleted(images = null) {
  const fmt = $("exportFormat")?.value || "yolo";
  const scope = images ? images.length : completedImages.length;
  if (!scope) return notify("没有可导出的已标注图像");

  const label = exportFormatLabel(fmt);
  const scopeText = images
    ? `当前选中的 1 张图`
    : `全部 ${scope} 张已标注图`;
  if (!confirm(`将打包导出 ${scopeText}（${label}）。\n\n确定继续？`)) return;

  $("btnExportCompleted")?.setAttribute("disabled", "disabled");
  $("btnExportCurrent")?.setAttribute("disabled", "disabled");
  try {
    const r = await api("/api/images/export-completed", {
      method: "POST",
      body: JSON.stringify({
        input_dir: $("inputDir").value.trim() || undefined,
        images: images || undefined,
        format: fmt,
      }),
    });
    if (r.download_url) {
      const a = document.createElement("a");
      a.href = r.download_url;
      a.download = r.filename || "aidor_export.zip";
      a.rel = "noopener";
      document.body.appendChild(a);
      a.click();
      a.remove();
    }
    toast(`已导出 ${r.count} 张 · ${r.filename}`);
    appendLog(`导出已标注: ${r.count} 张 (${label}) → ${r.filename}`);
  } finally {
    $("btnExportCompleted")?.removeAttribute("disabled");
    $("btnExportCurrent")?.removeAttribute("disabled");
  }
}

async function exportCurrentCompleted() {
  if (selectionSource !== "completed" || !selectedImage) {
    return notify("请先在已标注列表中选择一张图");
  }
  if (!completedImages.includes(selectedImage)) {
    return notify("当前图像不在已标注列表中");
  }
  await exportCompleted([selectedImage]);
}

function appendLog(msg) {
  const box = $("logBox");
  box.textContent += msg + "\n";
  box.scrollTop = box.scrollHeight;
}

function taskStatusLabel(status) {
  const map = {
    running: "运行中",
    pending: "等待中",
    draft: "草稿",
    completed: "已完成",
    failed: "失败",
    stopped: "已停止",
  };
  return map[status] || status || "未知";
}

const LOCAL_FILE_TASK_KINDS = ["produce", "infer", "automation", "train"];
const SOURCE_WORKSPACE_KINDS = ["produce", "annotate", "infer", "automation", "train"];

function taskCanPersistSource(status) {
  return ["draft", "completed", "failed", "stopped"].includes(status);
}

const TAB_KIND_MAP = {
  produce: "produce",
  annot: "annotate",
  train: "train",
  test: "infer",
  auto: "automation",
};

const KIND_SIDEBAR_TITLE = {
  produce: "切帧任务",
  annotate: "标注任务",
  train: "训练任务",
  infer: "测试任务",
  automation: "自动化任务",
};

const TAB_PANEL_IDS = {
  produce: "tab-produce",
  annotate: "tab-annot",
  train: "tab-train",
  infer: "tab-test",
  automation: "tab-auto",
};

const TASK_CREATE_HINTS = {
  produce: "请填写任务名称、选择数据源类型并配置来源；「导入图片」可直接上传图片或 Zip。",
  annotate: "可选择输入目录已有数据，或直接上传图片/Zip 作为待标注数据源。",
  train: "训练数据可来自输出目录 YOLO 导出，或直接上传 YOLO Zip 包。",
  infer: "选择测试类型、填写模型路径，并预选测试文件；创建后可直接开始推理。",
  automation: "勾选流水线步骤并为各步配置数据源（视频、批次、训练参数、测试图等）。",
};

let taskCreateKind = "annotate";
const taskDraftLocalFiles = { infer: {}, automation: {}, train: {} };

function assignFileToInput(input, file) {
  if (!input || !file) return false;
  try {
    const dt = new DataTransfer();
    dt.items.add(file);
    input.files = dt.files;
    return input.files?.length > 0;
  } catch {
    return false;
  }
}

function clearFileInput(input) {
  if (!input) return;
  try {
    input.value = "";
  } catch {
    /* ignore */
  }
}

function cloneDraftLocalFiles(fromId, toId, kind) {
  if (!fromId || !toId || fromId === toId) return;
  if (kind === "produce") {
    const src = produceState.draftSources[fromId];
    if (!src) return;
    if (src.type === "file" && src.file) {
      produceState.draftSources[toId] = { type: "file", file: src.file, label: src.label || src.file.name };
    } else if (src.type === "folder" && src.folderFiles?.length) {
      produceState.draftSources[toId] = {
        type: "folder",
        folderFiles: src.folderFiles,
        label: src.label,
        videoCount: src.videoCount,
      };
    }
    persistDraftFilesToStore("produce", toId);
    if (typeof DraftFileStore !== "undefined") DraftFileStore.cloneTask(fromId, toId, "produce").catch(() => {});
    return;
  }
  if (kind === "infer" && taskDraftLocalFiles.infer[fromId]) {
    taskDraftLocalFiles.infer[toId] = { ...taskDraftLocalFiles.infer[fromId] };
    persistDraftFilesToStore("infer", toId);
    if (typeof DraftFileStore !== "undefined") DraftFileStore.cloneTask(fromId, toId, "infer").catch(() => {});
  }
  if (kind === "automation" && taskDraftLocalFiles.automation[fromId]) {
    taskDraftLocalFiles.automation[toId] = { ...taskDraftLocalFiles.automation[fromId] };
    persistDraftFilesToStore("automation", toId);
    if (typeof DraftFileStore !== "undefined") DraftFileStore.cloneTask(fromId, toId, "automation").catch(() => {});
  }
  if (kind === "train" && taskDraftLocalFiles.train[fromId]) {
    taskDraftLocalFiles.train[toId] = { ...taskDraftLocalFiles.train[fromId] };
    persistDraftFilesToStore("train", toId);
    if (typeof DraftFileStore !== "undefined") DraftFileStore.cloneTask(fromId, toId, "train").catch(() => {});
  }
}

function resolveInferTestFile() {
  const isVideo = inferState.mode === "video";
  const input = isVideo ? $("inferVideoFile") : $("inferImageFile");
  if (input?.files?.[0]) return input.files[0];
  const task = getSelectedTabTask("infer");
  const local = task?.id ? taskDraftLocalFiles.infer[task.id] : null;
  if (local?.file && (local.mode === "video") === isVideo) return local.file;
  return null;
}

function resolveAutomationDraftFiles() {
  const task = getSelectedTabTask("automation");
  const local = task?.id ? taskDraftLocalFiles.automation[task.id] : null;
  return {
    video: $("autoVideoFile")?.files?.[0] || local?.video?.file || null,
    testImage: $("autoTestImage")?.files?.[0] || local?.testImage?.file || null,
  };
}

function updateTaskCreateModalSize(kind) {
  const dialog = document.querySelector("#taskCreateModal .modal-dialog");
  if (!dialog) return;
  dialog.classList.toggle("modal-dialog-lg", kind === "automation");
  dialog.classList.toggle("modal-dialog-md", kind !== "automation");
  dialog.classList.remove("modal-dialog-sm");
}

function getActiveTabKind() {
  const tab = document.querySelector(".tab.active")?.dataset.tab;
  return TAB_KIND_MAP[tab] || "annotate";
}

function getSelectedTabTask(kind = getActiveTabKind()) {
  const id = tabTaskSelected[kind];
  if (!id) return null;
  const task = allTasksCache.find((t) => t.id === id && t.kind === kind) || null;
  if (!task) {
    tabTaskSelected[kind] = null;
    saveTabState();
  }
  return task;
}

/** 从任务记录解析标注 job_id（仅信任任务 meta，避免串台） */
function resolveAnnotJobId(task) {
  if (task?.meta?.job_id) return task.meta.job_id;
  if (task?.id?.startsWith("annot_")) return task.id.replace(/^annot_/, "");
  return null;
}

/** 从任务记录解析训练 wl job_id */
function resolveTrainJobId(task) {
  if (task?.meta?.job_id) return task.meta.job_id;
  if (task?.id?.startsWith("train_")) return task.id.replace(/^train_/, "");
  return null;
}

function taskCanStartRun(task) {
  if (!task?.id) return true;
  return ["draft", "completed", "failed", "stopped"].includes(task.status);
}

function snapshotTaskForRollback(task) {
  if (!task) return null;
  return {
    status: task.status,
    title: task.title,
    message: task.message,
    progress: task.progress,
    meta: { ...(task.meta || {}) },
  };
}

function rollbackOptimisticRun(kind, taskId, snapshot) {
  if (!taskId || !snapshot) return;
  const task = allTasksCache.find((t) => t.id === taskId);
  if (!task) return;
  task.status = snapshot.status;
  task.title = snapshot.title;
  task.message = snapshot.message;
  task.progress = snapshot.progress;
  task.meta = { ...snapshot.meta };
  if (tabTaskSelected[kind] === taskId && snapshot.status === "draft") {
    showDraftBanner(kind, getDraftBannerMessage(kind, task));
  }
  renderTaskSidebar();
}

function imageMatchesBatchPrefix(relPath, prefix) {
  const p = (prefix || "").trim().replace(/^\/+|\/+$/g, "").replace(/\\/g, "/");
  const r = (relPath || "").trim().replace(/\\/g, "/");
  if (!p) return true;
  if (r === p) return true;
  return r.startsWith(`${p}/`);
}

function yoloDatasetForBatch(prefix, base = "example") {
  if (!prefix) return base;
  const tail = prefix.split("/").filter(Boolean).pop() || prefix;
  const safe = tail.replace(/[^\w\u4e00-\u9fff-]/g, "_").replace(/_+/g, "_").slice(0, 48);
  if (!safe) return base;
  const b = (base || "example").replace(/[^\w-]/g, "_").slice(0, 32) || "example";
  return `${b}_${safe}`;
}

function isProduceTaskExtracting(taskId) {
  return !!(taskId && produceExtractJobs.has(taskId));
}

function resetLocalRuntimeStateFromServer() {
  produceExtractJobs.clear();
  produceState.liveExtracting = false;
  produceState.liveExtractTaskId = null;
  activeAnnotJobIds.clear();
  primaryAnnotJobId = null;
  batchRunning = false;
  batchSuccessToastCount = 0;
  if (sseSource) {
    try {
      sseSource.close();
    } catch {
      /* ignore */
    }
    sseSource = null;
  }
}

function automationTaskMatchesRun(task, runId) {
  if (!task || task.kind !== "automation" || !runId) return false;
  return task.meta?.run_id === runId || task.id === `auto_${runId}`;
}

function syncActiveAnnotJobIdsFromStatus(s) {
  if (!Array.isArray(s?.jobs)) {
    if (s?.job_id) {
      if (s.running) activeAnnotJobIds.add(s.job_id);
      else activeAnnotJobIds.delete(s.job_id);
    }
    if (activeAnnotJobIds.size === 1) primaryAnnotJobId = [...activeAnnotJobIds][0];
    return;
  }
  activeAnnotJobIds.clear();
  (s?.jobs || []).forEach((j) => {
    if (j.running && j.job_id) activeAnnotJobIds.add(j.job_id);
  });
  if (s?.primary_job_id) primaryAnnotJobId = s.primary_job_id;
  else if (activeAnnotJobIds.size === 1) primaryAnnotJobId = [...activeAnnotJobIds][0];
}

function annotateJobsStillRunning(s) {
  if (s?.running) return true;
  return (s?.jobs || []).some((j) => j.running);
}

function setTabWorkspaceGated(kind, gated) {
  const panel = $(TAB_PANEL_IDS[kind]);
  if (!panel) return;
  panel.classList.toggle("panel-gated", gated);
}

function clearTabWorkspaceData(kind) {
  switch (kind) {
    case "produce":
      if ($("produceSourceList")) $("produceSourceList").innerHTML = "";
      if ($("produceProcessedList")) $("produceProcessedList").innerHTML = "";
      if ($("producePreviewGrid")) $("producePreviewGrid").innerHTML = "";
      if ($("produceProcessedCount")) $("produceProcessedCount").textContent = "0";
      if ($("produceSourceCount")) $("produceSourceCount").textContent = "0";
      if ($("producePreviewLabel")) $("producePreviewLabel").textContent = "未选择批次";
      if ($("producePreviewCount")) $("producePreviewCount").textContent = "0 张";
      if ($("producePreviewMeta")) $("producePreviewMeta").textContent = "";
      $("producePreviewStage")?.classList.remove("has-image", "has-video");
      $("producePreviewEmpty")?.classList.remove("hidden");
      if ($("producePreviewLarge")) $("producePreviewLarge").classList.add("hidden");
      clearProduceVideoPreview();
      $("producePreviewPager")?.classList.add("hidden");
      produceState.subdir = "";
      produceState.selectedRel = "";
      produceState.selectedSourceFile = null;
      produceState.draftFolderFiles = null;
      produceState.selectedSourceKey = "";
      produceState.selectedSourceRel = "";
      break;
    case "annotate":
      if ($("pendingList")) $("pendingList").innerHTML = "";
      if ($("completedList")) $("completedList").innerHTML = "";
      if ($("pendingCount")) $("pendingCount").textContent = "0";
      if ($("completedCount")) $("completedCount").textContent = "0";
      clearEditorView(true);
      if ($("progressBar")) $("progressBar").style.width = "0%";
      if ($("progressText")) $("progressText").textContent = "就绪 · 请选择左侧任务";
      setRunningUI(false, 0);
      break;
    case "train":
      if ($("trainLog")) $("trainLog").textContent = "";
      updateTrainJobStatus("就绪 · 请选择左侧任务");
      updateTrainConnBadge(false, "未连接");
      break;
    case "infer":
      inferState.frames = [];
      inferState.frameIndex = 0;
      $("inferVideoNav")?.classList.add("hidden");
      $("inferPreviewImage")?.classList.add("hidden");
      $("inferPreviewEmpty")?.classList.remove("hidden");
      if ($("inferSummary")) $("inferSummary").textContent = "";
      if ($("inferTestStatus")) $("inferTestStatus").textContent = "就绪 · 请选择左侧任务";
      if ($("inferStatusPill")) {
        $("inferStatusPill").textContent = "就绪";
        $("inferStatusPill").className = "pill muted-pill";
      }
      break;
    case "automation":
      if ($("autoLog")) $("autoLog").textContent = "";
      $("autoPreviewWrap")?.classList.add("hidden");
      if ($("autoRunHint")) $("autoRunHint").textContent = "请选择左侧任务后查看流水线日志";
      if ($("autoStatusPill")) {
        $("autoStatusPill").textContent = "就绪";
        $("autoStatusPill").className = "pill muted-pill";
      }
      break;
    default:
      break;
  }
}

function syncTabWorkspace(kind = getActiveTabKind()) {
  const selected = getSelectedTabTask(kind);
  setTabWorkspaceGated(kind, !selected);
  if (!selected) {
    hideDraftBanner(kind);
    clearTabWorkspaceData(kind);
  }
}

function showDraftBanner(kind, message) {
  const ws = $(TAB_PANEL_IDS[kind])?.querySelector(".workspace-data");
  if (!ws) return;
  let el = ws.querySelector(".task-draft-banner");
  if (!el) {
    el = document.createElement("div");
    el.className = "task-draft-banner";
    ws.insertBefore(el, ws.firstChild);
  }
  el.textContent = message;
  el.classList.remove("hidden");
}

function hideDraftBanner(kind = getActiveTabKind()) {
  $(TAB_PANEL_IDS[kind])?.querySelector(".task-draft-banner")?.classList.add("hidden");
}

function produceSourceTypeLabel(type) {
  const map = {
    file: "单个视频文件",
    folder: "本地视频文件夹",
    server: "服务器目录",
    import: "导入图片",
  };
  return map[type] || type || "未配置";
}

function updateTaskCreateSourcePanels() {
  const mode = $("taskCreateSourceType")?.value || "file";
  $("taskCreateFileWrap")?.classList.toggle("hidden", mode !== "file");
  $("taskCreateFolderWrap")?.classList.toggle("hidden", mode !== "folder");
  $("taskCreateServerWrap")?.classList.toggle("hidden", mode !== "server");
  $("taskCreateImportWrap")?.classList.toggle("hidden", mode !== "import");
  updateTaskCreateModalSize(taskCreateKind);
}

function summarizeTaskCreateUploadFiles(imagesInput, zipInput, summaryEl) {
  const images = Array.from(imagesInput?.files || []);
  const zip = zipInput?.files?.[0];
  if (summaryEl) {
    if (zip) summaryEl.textContent = `已选 Zip：${zip.name}`;
    else if (images.length) summaryEl.textContent = `已选 ${images.length} 张图片`;
    else summaryEl.textContent = "选择文件后将随任务创建一并上传";
  }
  return { images, zip };
}

function updateTaskCreateAnnotSourcePanels() {
  const sourceType = $("taskCreateAnnotSourceType")?.value || "directory";
  $("taskCreateAnnotDirWrap")?.classList.toggle("hidden", sourceType !== "directory");
  $("taskCreateAnnotUploadWrap")?.classList.toggle("hidden", sourceType !== "upload");
  if (sourceType === "directory") updateTaskCreateAnnotScopePanels();
}

function updateTaskCreateTrainSourcePanels() {
  const sourceType = $("taskCreateTrainSourceType")?.value || "export";
  $("taskCreateTrainExportWrap")?.classList.toggle("hidden", sourceType !== "export");
  $("taskCreateTrainUploadWrap")?.classList.toggle("hidden", sourceType !== "upload");
}

async function uploadTaskCreateAnnotSource(meta, filePack = null) {
  const inputDir = ($("inputDir")?.value || "").trim();
  const subdir = meta.batch_prefix;
  if (!subdir) throw new Error("请填写上传批次子目录");
  const zip = filePack?.zip || $("taskCreateAnnotUploadZip")?.files?.[0];
  const images = filePack?.images || Array.from($("taskCreateAnnotUploadImages")?.files || []);
  if (zip) {
    const fd = new FormData();
    fd.append("file", zip);
    fd.append("subdir", subdir);
    if (inputDir) fd.append("input_dir", inputDir);
    const res = await fetch("/api/produce/import-zip", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Zip 上传失败");
    meta.upload_count = data.count;
    meta.source_label = `Zip「${zip.name}」→ ${subdir}（${data.count} 张）`;
    return data;
  }
  if (!images.length) throw new Error("请选择要上传的图片或 Zip");
  const fd = new FormData();
  fd.append("subdir", subdir);
  if (inputDir) fd.append("input_dir", inputDir);
  for (const f of images) fd.append("files", f);
  const res = await fetch("/api/produce/import-images", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "图片上传失败");
  meta.upload_count = data.count;
  meta.source_label = `${images.length} 张图片 → ${subdir}`;
  return data;
}

async function uploadTaskCreateProduceImport(meta, filePack = null) {
  const inputDir = ($("inputDir")?.value || "").trim();
  const subdir = meta.subdir;
  const zip = filePack?.zip || $("taskCreateImportZip")?.files?.[0];
  const images = filePack?.images || Array.from($("taskCreateImportImages")?.files || []);
  if (zip) {
    const fd = new FormData();
    fd.append("file", zip);
    fd.append("subdir", subdir);
    if (inputDir) fd.append("input_dir", inputDir);
    const res = await fetch("/api/produce/import-zip", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Zip 导入失败");
    meta.upload_count = data.count;
    meta.source_label = `Zip「${zip.name}」（${data.count} 张）`;
    return data;
  }
  if (!images.length) throw new Error("请选择要导入的图片或 Zip");
  const fd = new FormData();
  fd.append("subdir", subdir);
  if (inputDir) fd.append("input_dir", inputDir);
  for (const f of images) fd.append("files", f);
  const res = await fetch("/api/produce/import-images", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "图片导入失败");
  meta.upload_count = data.count;
  meta.source_label = `${images.length} 张图片`;
  return data;
}

function updateTaskCreateAnnotScopePanels() {
  const scope = $("taskCreateAnnotScope")?.value || "all";
  $("taskCreateAnnotBatchWrap")?.classList.toggle("hidden", scope !== "batch");
}

function updateTaskCreateInferPanels() {
  const mode = $("taskCreateInferMode")?.value === "video" ? "video" : "image";
  $("taskCreateInferImageWrap")?.classList.toggle("hidden", mode !== "image");
  $("taskCreateInferVideoWrap")?.classList.toggle("hidden", mode !== "video");
}

function updateTaskCreateAutoPanels() {
  const map = [
    ["taskCreateAutoStepProduce", "taskCreateAutoProducePanel"],
    ["taskCreateAutoStepAnnotate", "taskCreateAutoAnnotPanel"],
    ["taskCreateAutoStepTrain", "taskCreateAutoTrainPanel"],
    ["taskCreateAutoStepTest", "taskCreateAutoTestPanel"],
  ];
  map.forEach(([cbId, panelId]) => {
    const checked = !!$(cbId)?.checked;
    $(panelId)?.classList.toggle("is-disabled", !checked);
  });
}

async function loadTaskCreateAnnotBatches() {
  const dl = $("taskCreateAnnotBatchList");
  if (!dl) return;
  const prefixes = new Set();
  const inputDir = ($("inputDir")?.value || "").trim();
  const q = inputDir ? `?input_dir=${encodeURIComponent(inputDir)}` : "";
  try {
    const r = await api(`/api/images/queues${q}`);
    (r.pending || []).forEach((p) => {
      const slash = p.indexOf("/");
      if (slash > 0) prefixes.add(p.slice(0, slash));
    });
  } catch {
    /* ignore */
  }
  try {
    const b = await api(`/api/produce/batches${q}`);
    (b.batches || []).forEach((x) => {
      if (x.subdir) prefixes.add(x.subdir);
    });
  } catch {
    /* ignore */
  }
  dl.innerHTML = "";
  [...prefixes].sort().forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p;
    dl.appendChild(opt);
  });
}

function summarizeTaskCreateFolder() {
  const files = Array.from($("taskCreateVideoFolder")?.files || []);
  const videos = filterVideoFiles(files);
  const el = $("taskCreateFolderSummary");
  if (!el) return videos;
  if (!files.length) {
    el.textContent = "选择后将自动识别其中的视频文件";
    return videos;
  }
  const folderName = getFolderNameFromFiles(files);
  el.textContent = videos.length
    ? `文件夹「${folderName}」：共 ${videos.length} 个视频`
    : `文件夹「${folderName}」中未找到支持的视频格式`;
  return videos;
}

function readTaskCreateProduceMeta() {
  const sourceType = $("taskCreateSourceType")?.value || "file";
  const meta = {
    subdir: ($("taskCreateProduceSubdir")?.value || "").trim().replace(/^\/+|\/+$/g, ""),
    source_type: sourceType,
  };
  if (sourceType === "server") {
    meta.video_server_dir = ($("taskCreateServerDir")?.value || "").trim();
    meta.video_server_recursive = !!$("taskCreateServerRecursive")?.checked;
    meta.source_label = meta.video_server_dir || "";
  } else if (sourceType === "file") {
    const file = $("taskCreateVideoFile")?.files?.[0];
    meta.source_label = file?.name || "";
  } else if (sourceType === "folder") {
    const files = Array.from($("taskCreateVideoFolder")?.files || []);
    meta.source_label = files.length ? getFolderNameFromFiles(files) : "";
    meta.source_video_count = filterVideoFiles(files).length;
  } else if (sourceType === "import") {
    const { images, zip } = summarizeTaskCreateUploadFiles(
      $("taskCreateImportImages"),
      $("taskCreateImportZip"),
      $("taskCreateImportSummary")
    );
    meta.source_label = zip ? zip.name : images.length ? `${images.length} 张图片` : "导入图片";
  }
  return meta;
}

function readPendingTaskCreateLocalFiles(kind) {
  const pending = {};
  if (kind === "produce") {
    const sourceType = $("taskCreateSourceType")?.value || "file";
    pending.produceSourceType = sourceType;
    if (sourceType === "file") {
      const file = $("taskCreateVideoFile")?.files?.[0];
      if (file) pending.produce = { type: "file", file, label: file.name };
    } else if (sourceType === "folder") {
      const files = Array.from($("taskCreateVideoFolder")?.files || []);
      if (files.length) {
        pending.produce = {
          type: "folder",
          folderFiles: files,
          label: getFolderNameFromFiles(files),
          videoCount: filterVideoFiles(files).length,
        };
      }
    } else if (sourceType === "import") {
      pending.produceImport = summarizeTaskCreateUploadFiles(
        $("taskCreateImportImages"),
        $("taskCreateImportZip"),
        null
      );
    }
  }
  if (kind === "annotate" && ($("taskCreateAnnotSourceType")?.value || "directory") === "upload") {
    pending.annotateUpload = summarizeTaskCreateUploadFiles(
      $("taskCreateAnnotUploadImages"),
      $("taskCreateAnnotUploadZip"),
      null
    );
  }
  if (kind === "infer") {
    const mode = $("taskCreateInferMode")?.value === "video" ? "video" : "image";
    const file =
      mode === "video"
        ? $("taskCreateInferVideoFile")?.files?.[0]
        : $("taskCreateInferImageFile")?.files?.[0];
    if (file) pending.infer = { mode, file, label: file.name };
  }
  if (kind === "automation") {
    const draft = {};
    const video = $("taskCreateAutoVideoFile")?.files?.[0];
    const img = $("taskCreateAutoTestImage")?.files?.[0];
    if (video) draft.video = { file: video, label: video.name };
    if (img) draft.testImage = { file: img, label: img.name };
    if (Object.keys(draft).length) pending.automation = draft;
  }
  if (kind === "train" && ($("taskCreateTrainSourceType")?.value || "export") === "upload") {
    const zip = $("taskCreateTrainYoloZip")?.files?.[0];
    if (zip) pending.train = { file: zip, label: zip.name };
  }
  return pending;
}

function storeTaskCreateLocalFiles(taskId, kind, pending = {}) {
  if (!taskId) return;
  if (kind === "produce" && pending.produce) {
    produceState.draftSources[taskId] = pending.produce;
  } else if (kind === "produce") {
    delete produceState.draftSources[taskId];
  }
  if (kind === "infer") {
    if (pending.infer) taskDraftLocalFiles.infer[taskId] = pending.infer;
    else delete taskDraftLocalFiles.infer[taskId];
  }
  if (kind === "automation") {
    if (pending.automation) taskDraftLocalFiles.automation[taskId] = pending.automation;
    else delete taskDraftLocalFiles.automation[taskId];
  }
  if (kind === "train") {
    if (pending.train) taskDraftLocalFiles.train[taskId] = pending.train;
    else delete taskDraftLocalFiles.train[taskId];
  }
  persistDraftFilesToStore(kind, taskId);
}

function getDraftMemoryEntry(kind, taskId) {
  if (!taskId) return null;
  if (kind === "produce") return produceState.draftSources[taskId] || null;
  if (kind === "infer") return taskDraftLocalFiles.infer[taskId] || null;
  if (kind === "automation") return taskDraftLocalFiles.automation[taskId] || null;
  if (kind === "train") return taskDraftLocalFiles.train[taskId] || null;
  return null;
}

function persistDraftFilesToStore(kind, taskId) {
  if (!taskId || typeof DraftFileStore === "undefined") return;
  DraftFileStore.schedulePersist(kind, taskId, () => getDraftMemoryEntry(kind, taskId));
}

function captureProduceWorkspaceToDraft(taskId, taskMeta = {}) {
  if (!taskId) return;
  const sourceType =
    taskMeta.source_type === "import" ? "import" : taskMeta.source_type || getVideoSourceMode();
  if (sourceType === "import" || sourceType === "server") {
    delete produceState.draftSources[taskId];
    return;
  }
  if (sourceType === "file") {
    const file = $("videoFile")?.files?.[0] || produceState.selectedSourceFile;
    if (file) produceState.draftSources[taskId] = { type: "file", file, label: file.name };
    else delete produceState.draftSources[taskId];
    return;
  }
  if (sourceType === "folder") {
    const files = produceState.draftFolderFiles?.length
      ? produceState.draftFolderFiles
      : Array.from($("videoFolder")?.files || []);
    if (files.length) {
      produceState.draftSources[taskId] = {
        type: "folder",
        folderFiles: files,
        label: getFolderNameFromFiles(files),
        videoCount: filterVideoFiles(files).length,
      };
    } else delete produceState.draftSources[taskId];
  }
}

function captureInferWorkspaceToDraft(taskId) {
  if (!taskId) return;
  const mode = inferState.mode;
  const input = mode === "video" ? $("inferVideoFile") : $("inferImageFile");
  const file = input?.files?.[0];
  if (file) taskDraftLocalFiles.infer[taskId] = { mode, file, label: file.name };
  else delete taskDraftLocalFiles.infer[taskId];
}

function captureAutomationWorkspaceToDraft(taskId) {
  if (!taskId) return;
  const draft = {};
  const video = $("autoVideoFile")?.files?.[0];
  const img = $("autoTestImage")?.files?.[0];
  if (video) draft.video = { file: video, label: video.name };
  if (img) draft.testImage = { file: img, label: img.name };
  if (Object.keys(draft).length) taskDraftLocalFiles.automation[taskId] = draft;
  else delete taskDraftLocalFiles.automation[taskId];
}

function captureTrainWorkspaceToDraft(taskId, taskMeta = {}) {
  if (!taskId || taskMeta.train_source_type !== "upload") {
    if (taskId) delete taskDraftLocalFiles.train[taskId];
  }
}

function syncTaskMetaLabelsFromWorkspace(task, kind) {
  if (!task?.meta) return;
  if (kind === "produce") {
    const sourceType =
      task.meta.source_type === "import" ? "import" : task.meta.source_type || getVideoSourceMode();
    if (sourceType === "file") {
      const f = $("videoFile")?.files?.[0] || produceState.selectedSourceFile;
      if (f) task.meta.source_label = f.name;
    } else if (sourceType === "folder") {
      const local = produceState.draftSources[task.id];
      const files =
        local?.folderFiles || produceState.draftFolderFiles || Array.from($("videoFolder")?.files || []);
      if (files.length) {
        task.meta.source_label = getFolderNameFromFiles(files);
        task.meta.source_video_count = filterVideoFiles(files).length;
      }
    } else if (sourceType === "server") {
      task.meta.video_server_dir = ($("videoServerDir")?.value || task.meta.video_server_dir || "").trim();
      task.meta.video_server_recursive = !!$("videoServerRecursive")?.checked;
      task.meta.source_label = task.meta.video_server_dir;
    }
    task.meta.subdir = ($("produceSubdir")?.value || task.meta.subdir || "").trim();
  } else if (kind === "infer") {
    const file =
      (inferState.mode === "video" ? $("inferVideoFile") : $("inferImageFile"))?.files?.[0] ||
      taskDraftLocalFiles.infer[task.id]?.file;
    if (file) task.meta.source_label = file.name;
    task.meta.infer_mode = inferState.mode;
    task.meta.infer_model = ($("inferModel")?.value || task.meta.infer_model || "").trim();
  } else if (kind === "automation") {
    const files = resolveAutomationDraftFiles();
    const parts = [];
    if (files.video) parts.push(files.video.name);
    if (files.testImage) parts.push(files.testImage.name);
    if (parts.length) task.meta.source_label = parts.join(" · ");
  }
}

function captureAnnotWorkspaceToDraft(existingMeta = {}) {
  const prefix = ($("pendingBatchFilter")?.value || existingMeta.batch_prefix || "").trim();
  return {
    ...existingMeta,
    input_dir: $("inputDir")?.value?.trim() || existingMeta.input_dir || "",
    output_dir: $("outputDir")?.value?.trim() || existingMeta.output_dir || "",
    categories: $("categories")?.value?.split(/[,，]/).map((s) => s.trim()).filter(Boolean) || existingMeta.categories || [],
    custom_prompt: $("customPrompt")?.value ?? existingMeta.custom_prompt ?? "",
    batch_prefix: prefix,
    annotate_scope: prefix ? "batch" : existingMeta.annotate_scope || "all",
    source_label: prefix || existingMeta.source_label || "全部待标注",
  };
}

async function flushDraftWorkspaceToStore(kind, task) {
  if (!task?.id || !taskCanPersistSource(task.status)) return;
  switch (kind) {
    case "produce":
      captureProduceWorkspaceToDraft(task.id, task.meta);
      break;
    case "annotate":
      Object.assign(task.meta || {}, captureAnnotWorkspaceToDraft(task.meta || {}));
      break;
    case "infer":
      captureInferWorkspaceToDraft(task.id);
      break;
    case "automation":
      captureAutomationWorkspaceToDraft(task.id);
      break;
    case "train":
      captureTrainWorkspaceToDraft(task.id, task.meta);
      break;
    default:
      break;
  }
  syncTaskMetaLabelsFromWorkspace(task, kind);
  await persistDraftTaskMeta(kind, task.id).catch(() => {});
  if (typeof DraftFileStore !== "undefined") {
    await DraftFileStore.persistNow(kind, task.id, getDraftMemoryEntry(kind, task.id));
  }
}

function scheduleFlushCurrentDraft(kind) {
  const task = getSelectedTabTask(kind);
  if (!task || !taskCanPersistSource(task.status)) return;
  flushDraftWorkspaceToStore(kind, task).catch(() => {});
}

async function hydrateTaskLocalFiles(task) {
  if (!task?.id || typeof DraftFileStore === "undefined") return false;
  const kind = task.kind;
  if (!LOCAL_FILE_TASK_KINDS.includes(kind)) return false;
  if (getDraftMemoryEntry(kind, task.id)) return false;
  const restored = await DraftFileStore.restore(kind, task.id);
  if (!restored) return false;
  if (kind === "produce") produceState.draftSources[task.id] = restored;
  else if (kind === "infer") taskDraftLocalFiles.infer[task.id] = restored;
  else if (kind === "automation") taskDraftLocalFiles.automation[task.id] = restored;
  else if (kind === "train") taskDraftLocalFiles.train[task.id] = restored;
  return true;
}

async function hydrateDraftFileForTask(task) {
  return hydrateTaskLocalFiles(task);
}

async function hydrateAllTaskLocalFiles(tasks) {
  if (typeof DraftFileStore === "undefined") return;
  const withLocal = (tasks || []).filter((t) => LOCAL_FILE_TASK_KINDS.includes(t.kind));
  await DraftFileStore.prune(withLocal.map((t) => t.id));
  await Promise.all(withLocal.map((t) => hydrateTaskLocalFiles(t)));
}

async function hydrateAllDraftFiles(tasks) {
  return hydrateAllTaskLocalFiles(tasks);
}

async function removeDraftFilesFromStore(taskId, kind) {
  if (!taskId || typeof DraftFileStore === "undefined") return;
  await DraftFileStore.removeTask(taskId, kind);
}

function captureTaskCreateLocalSource(taskId, kind = "produce", pending = null) {
  if (pending) {
    storeTaskCreateLocalFiles(taskId, kind, pending);
    return;
  }
  storeTaskCreateLocalFiles(taskId, kind, readPendingTaskCreateLocalFiles(kind));
}

function readTaskCreateAnnotMeta() {
  const sourceType = $("taskCreateAnnotSourceType")?.value || "directory";
  const meta = { annotate_source_type: sourceType };
  if (sourceType === "upload") {
    const subdir = ($("taskCreateAnnotUploadSubdir")?.value || "").trim().replace(/^\/+|\/+$/g, "");
    meta.batch_prefix = subdir;
    meta.annotate_scope = "batch";
    const { images, zip } = summarizeTaskCreateUploadFiles(
      $("taskCreateAnnotUploadImages"),
      $("taskCreateAnnotUploadZip"),
      $("taskCreateAnnotUploadSummary")
    );
    meta.upload_kind = zip ? "zip" : "images";
    meta.source_label = zip ? zip.name : images.length ? `${images.length} 张图片` : "";
    return meta;
  }
  const scope = $("taskCreateAnnotScope")?.value || "all";
  meta.annotate_scope = scope;
  const prefix = ($("taskCreateAnnotPrefix")?.value || "").trim().replace(/^\/+|\/+$/g, "");
  if (scope === "batch" && prefix) {
    meta.batch_prefix = prefix;
    meta.source_label = prefix;
  } else if (scope === "all") {
    meta.source_label = "全部待标注";
  }
  return meta;
}

function readTaskCreateTrainMeta() {
  const sourceType = $("taskCreateTrainSourceType")?.value || "export";
  const dataset = ($("taskCreateTrainDataset")?.value || "example").trim() || "example";
  const meta = {
    train_source_type: sourceType,
    dataset_name: dataset,
    train_epochs: Number($("taskCreateTrainEpochs")?.value || 5),
    train_batch: Number($("taskCreateTrainBatch")?.value || 8),
    train_imgsz: Number($("taskCreateTrainImgsz")?.value || 640),
    source_label: sourceType === "upload" ? "上传 YOLO Zip" : `YOLO 导出 → ${dataset}`,
  };
  const yolo = ($("taskCreateTrainYoloName")?.value || "").trim();
  if (yolo) meta.yolo_name = yolo;
  const zip = $("taskCreateTrainYoloZip")?.files?.[0];
  if (sourceType === "upload" && zip) meta.source_label = `YOLO Zip「${zip.name}」`;
  return meta;
}

function readTaskCreateInferMeta() {
  const mode = $("taskCreateInferMode")?.value === "video" ? "video" : "image";
  const model = ($("taskCreateInferModel")?.value || "").trim();
  const meta = {
    infer_mode: mode,
    infer_model: model,
    infer_conf: Number($("taskCreateInferConf")?.value || 0.25),
    infer_imgsz: Number($("taskCreateInferImgsz")?.value || 640),
    infer_video_interval: Number($("taskCreateInferVideoInterval")?.value || 30),
    infer_video_max_frames: Number($("taskCreateInferVideoMaxFrames")?.value || 20),
  };
  const file =
    mode === "video"
      ? $("taskCreateInferVideoFile")?.files?.[0]
      : $("taskCreateInferImageFile")?.files?.[0];
  meta.source_label = file?.name || "";
  return meta;
}

function readTaskCreateAutomationMeta() {
  const steps = [];
  if ($("taskCreateAutoStepProduce")?.checked) steps.push("produce");
  if ($("taskCreateAutoStepAnnotate")?.checked) steps.push("annotate");
  if ($("taskCreateAutoStepTrain")?.checked) steps.push("train");
  if ($("taskCreateAutoStepTest")?.checked) steps.push("test");
  const video = $("taskCreateAutoVideoFile")?.files?.[0];
  const testImg = $("taskCreateAutoTestImage")?.files?.[0];
  const parts = [];
  if (steps.includes("produce") && video) parts.push(`视频「${video.name}」`);
  if (steps.includes("test") && testImg) parts.push(`测试图「${testImg.name}」`);
  return {
    steps,
    produce_subdir: ($("taskCreateAutoProduceSubdir")?.value || "").trim(),
    produce_interval: Number($("taskCreateAutoProduceInterval")?.value || 30),
    produce_max_frames: Number($("taskCreateAutoProduceMaxFrames")?.value || 0),
    annotate_batch_prefix: ($("taskCreateAutoAnnotPrefix")?.value || "").trim(),
    train_epochs: Number($("taskCreateAutoTrainEpochs")?.value || 5),
    train_batch: Number($("taskCreateAutoTrainBatch")?.value || 8),
    train_imgsz: Number($("taskCreateAutoTrainImgsz")?.value || 640),
    train_dataset_name: ($("taskCreateAutoTrainDataset")?.value || "example").trim() || "example",
    wait_train_complete: !!$("taskCreateAutoWaitTrain")?.checked,
    test_conf: Number($("taskCreateAutoTestConf")?.value || 0.25),
    test_imgsz: Number($("taskCreateAutoTestImgsz")?.value || 640),
    source_label: parts.length ? parts.join(" · ") : steps.join(" → "),
  };
}

function applyAutomationMetaToWorkspace(meta = {}) {
  const steps = meta.steps || ["produce", "annotate", "train"];
  if ($("autoStepProduce")) $("autoStepProduce").checked = steps.includes("produce");
  if ($("autoStepAnnotate")) $("autoStepAnnotate").checked = steps.includes("annotate");
  if ($("autoStepTrain")) $("autoStepTrain").checked = steps.includes("train");
  if ($("autoStepTest")) $("autoStepTest").checked = steps.includes("test");
  if ($("autoProduceSubdir")) $("autoProduceSubdir").value = meta.produce_subdir || "";
  if ($("autoProduceInterval")) $("autoProduceInterval").value = meta.produce_interval ?? 30;
  if ($("autoProduceMaxFrames")) $("autoProduceMaxFrames").value = meta.produce_max_frames ?? 0;
  if ($("autoAnnotBatchPrefix")) $("autoAnnotBatchPrefix").value = meta.annotate_batch_prefix || "";
  if ($("autoTrainEpochs")) $("autoTrainEpochs").value = meta.train_epochs ?? 5;
  if ($("autoTrainBatch")) $("autoTrainBatch").value = meta.train_batch ?? 8;
  if ($("autoTrainImgsz")) $("autoTrainImgsz").value = meta.train_imgsz ?? 640;
  if ($("autoTrainDataset")) $("autoTrainDataset").value = meta.train_dataset_name || "example";
  if ($("autoWaitTrain")) $("autoWaitTrain").checked = meta.wait_train_complete !== false;
  if ($("autoTestConf")) $("autoTestConf").value = meta.test_conf ?? 0.25;
  if ($("autoTestImgsz")) $("autoTestImgsz").value = meta.test_imgsz ?? 640;
  syncAutomationStepPanels();
}

function applyInferDraftToForm(task) {
  const meta = task?.meta || {};
  setInferMode(meta.infer_mode || "image");
  if ($("inferModel")) $("inferModel").value = meta.infer_model || meta.model || "";
  if ($("inferConf")) $("inferConf").value = meta.infer_conf ?? 0.25;
  if ($("inferImgsz")) $("inferImgsz").value = meta.infer_imgsz ?? 640;
  if ($("inferVideoInterval")) $("inferVideoInterval").value = meta.infer_video_interval ?? 30;
  if ($("inferVideoMaxFrames")) $("inferVideoMaxFrames").value = meta.infer_video_max_frames ?? 20;
  clearFileInput($("inferVideoFile"));
  clearFileInput($("inferImageFile"));
  const local = taskDraftLocalFiles.infer[task?.id];
  if (local?.file) {
    const input = local.mode === "video" ? $("inferVideoFile") : $("inferImageFile");
    assignFileToInput(input, local.file);
  }
}

function applyAutomationDraftToForm(task) {
  applyAutomationMetaToWorkspace(task?.meta || {});
  clearFileInput($("autoVideoFile"));
  clearFileInput($("autoTestImage"));
  const local = taskDraftLocalFiles.automation[task?.id];
  if (local?.video?.file) assignFileToInput($("autoVideoFile"), local.video.file);
  if (local?.testImage?.file) assignFileToInput($("autoTestImage"), local.testImage.file);
}

function applyProduceDraftSource(task) {
  const meta = task?.meta || {};
  const sourceType = meta.source_type || "file";
  clearFileInput($("videoFile"));
  clearFileInput($("videoFolder"));
  clearFileInput($("produceImportImages"));
  clearFileInput($("produceImportZip"));
  clearProduceVideoPreview();
  if ($("videoSourceMode")) $("videoSourceMode").value = sourceType === "import" ? "file" : sourceType;
  if ($("videoServerDir")) $("videoServerDir").value = meta.video_server_dir || "";
  if ($("videoServerRecursive")) $("videoServerRecursive").checked = meta.video_server_recursive !== false;

  produceState.draftFolderFiles = null;
  produceState.selectedSourceFile = null;
  produceState.selectedSourceRel = "";
  produceState.selectedSourceKey = "";

  const local = produceState.draftSources?.[task?.id];
  if (local?.type === "file" && local.file) {
    assignFileToInput($("videoFile"), local.file);
    produceState.selectedSourceFile = local.file;
    previewVideoFile(local.file);
    setProduceStep(2);
  } else if (local?.type === "folder" && local.folderFiles?.length) {
    produceState.draftFolderFiles = local.folderFiles;
    summarizeVideoFolder(local.folderFiles);
    setProduceStep(2);
  } else if (sourceType === "server" && meta.video_server_dir) {
    summarizeVideoFolder(null);
    setProduceStep(1);
  } else if (sourceType === "import") {
    summarizeVideoFolder(null);
    setProduceStep(meta.upload_count ? 3 : 2);
  } else {
    summarizeVideoFolder(null);
    setProduceStep(1);
  }
  updateVideoSourceMode();
  refreshProduceSourceList().catch(() => {});
}

function applyTaskDraftToForm(kind, task) {
  const meta = task?.meta || {};
  switch (kind) {
    case "produce":
      if ($("produceSubdir")) $("produceSubdir").value = meta.subdir || "";
      applyProduceDraftSource(task);
      break;
    case "annotate":
      if (meta.input_dir && $("inputDir")) $("inputDir").value = meta.input_dir;
      if (meta.output_dir && $("outputDir")) $("outputDir").value = meta.output_dir;
      if (meta.categories?.length && $("categories")) $("categories").value = meta.categories.join(", ");
      if (meta.custom_prompt != null && $("customPrompt")) $("customPrompt").value = meta.custom_prompt;
      if (meta.x_offset != null && $("xOffset")) $("xOffset").value = meta.x_offset;
      if (meta.y_offset != null && $("yOffset")) $("yOffset").value = meta.y_offset;
      if (meta.box_scale_x != null && $("boxScaleX")) $("boxScaleX").value = meta.box_scale_x;
      if (meta.box_scale_y != null && $("boxScaleY")) $("boxScaleY").value = meta.box_scale_y;
      if (meta.yolo_dataset_name && $("yoloName")) $("yoloName").value = meta.yolo_dataset_name;
      if (meta.yolo_val_ratio != null && $("yoloVal")) $("yoloVal").value = meta.yolo_val_ratio;
      if (meta.annotate_source_type === "upload" && meta.batch_prefix && $("pendingBatchFilter")) {
        populatePendingBatchFilter();
        const sel = $("pendingBatchFilter");
        if ([...sel.options].some((o) => o.value === meta.batch_prefix)) sel.value = meta.batch_prefix;
        else {
          const opt = document.createElement("option");
          opt.value = meta.batch_prefix;
          opt.textContent = meta.batch_prefix;
          sel.appendChild(opt);
          sel.value = meta.batch_prefix;
        }
      } else if (meta.annotate_scope === "batch" && meta.batch_prefix && $("pendingBatchFilter")) {
        populatePendingBatchFilter();
        const sel = $("pendingBatchFilter");
        if ([...sel.options].some((o) => o.value === meta.batch_prefix)) sel.value = meta.batch_prefix;
      } else if ($("pendingBatchFilter")) {
        $("pendingBatchFilter").value = "";
      }
      break;
    case "train": {
      const ds = meta.dataset_name || "example";
      if ($("newDsName")) $("newDsName").value = ds;
      if ($("jobEpochs")) $("jobEpochs").value = meta.train_epochs ?? 5;
      if ($("jobBatch")) $("jobBatch").value = meta.train_batch ?? 8;
      if ($("jobImgsz")) $("jobImgsz").value = meta.train_imgsz ?? 640;
      if ($("yoloName") && meta.yolo_name) $("yoloName").value = meta.yolo_name;
      const sel = $("datasetSelect");
      if (sel?.options?.length) {
        [...sel.options].forEach((opt) => {
          if (opt.text === ds || opt.value === ds) sel.value = opt.value;
        });
      }
      break;
    }
    case "infer":
      applyInferDraftToForm(task);
      break;
    case "automation":
      applyAutomationDraftToForm(task);
      break;
  }
}

function resolveTaskForDraft(kind, taskOrId = null) {
  if (typeof taskOrId === "string") return allTasksCache.find((t) => t.id === taskOrId) || null;
  if (taskOrId?.id) return taskOrId;
  return getSelectedTabTask(kind);
}

function readDraftMetaFromForm(kind, taskOrId = null) {
  const task = resolveTaskForDraft(kind, taskOrId);
  const meta = task?.meta || {};
  switch (kind) {
    case "produce": {
      const base = task?.meta || {};
      const sourceType = base.source_type === "import" ? "import" : getVideoSourceMode();
      return {
        subdir: normalizeProduceSubdir($("produceSubdir")?.value || base.subdir || "", {
          kind: base.source_type === "import" ? "produce_imports" : "video_frames",
          stem: base.source_label?.replace(/\.[^.]+$/, "") || "batch",
        }),
        source_type: sourceType,
        video_server_dir: ($("videoServerDir")?.value || base.video_server_dir || "").trim(),
        video_server_recursive: !!$("videoServerRecursive")?.checked,
        source_label: base.source_label || "",
      };
    }
    case "annotate": {
      const prefix = ($("pendingBatchFilter")?.value || meta.batch_prefix || "").trim();
      return {
        input_dir: $("inputDir")?.value?.trim() || meta.input_dir || "",
        output_dir: $("outputDir")?.value?.trim() || meta.output_dir || "",
        categories: $("categories")?.value?.split(/[,，]/).map((s) => s.trim()).filter(Boolean) || meta.categories || [],
        custom_prompt: $("customPrompt")?.value ?? meta.custom_prompt ?? "",
        x_offset: Number($("xOffset")?.value ?? meta.x_offset ?? 0),
        y_offset: Number($("yOffset")?.value ?? meta.y_offset ?? 0),
        box_scale_x: Number($("boxScaleX")?.value ?? meta.box_scale_x ?? 1),
        box_scale_y: Number($("boxScaleY")?.value ?? meta.box_scale_y ?? 1),
        output_formats: selectedFormats(),
        yolo_dataset_name: $("yoloName")?.value?.trim() || meta.yolo_dataset_name || "example",
        yolo_val_ratio: Number($("yoloVal")?.value ?? meta.yolo_val_ratio ?? 0.2),
        annotate_source_type: meta.annotate_source_type || (prefix ? "directory" : "directory"),
        annotate_scope: prefix ? "batch" : meta.annotate_scope || "all",
        batch_prefix: prefix,
        source_label: prefix || meta.source_label || "全部待标注",
      };
    }
    case "train":
      return {
        train_source_type: meta.train_source_type || "export",
        dataset_name: (
          $("datasetSelect")?.selectedOptions?.[0]?.text ||
          $("newDsName")?.value ||
          meta.dataset_name ||
          "example"
        ).trim(),
        train_epochs: Number($("jobEpochs")?.value || meta.train_epochs || 5),
        train_batch: Number($("jobBatch")?.value || meta.train_batch || 8),
        train_imgsz: Number($("jobImgsz")?.value || meta.train_imgsz || 640),
        yolo_name: ($("yoloName")?.value || meta.yolo_name || "").trim(),
        source_label: meta.source_label || `YOLO → ${meta.dataset_name || "example"}`,
      };
    case "infer":
      return {
        infer_mode: inferState.mode,
        infer_model: ($("inferModel")?.value || meta.infer_model || "").trim(),
        infer_conf: Number($("inferConf")?.value || meta.infer_conf || 0.25),
        infer_imgsz: Number($("inferImgsz")?.value || meta.infer_imgsz || 640),
        infer_video_interval: Number($("inferVideoInterval")?.value || meta.infer_video_interval || 30),
        infer_video_max_frames: Number($("inferVideoMaxFrames")?.value || meta.infer_video_max_frames || 20),
        source_label: meta.source_label || "",
      };
    case "automation":
      return { ...readAutomationPrefsPayload(), source_label: meta.source_label || "" };
    default:
      return {};
  }
}

async function persistDraftTaskMeta(kind, taskId) {
  const task = allTasksCache.find((t) => t.id === taskId);
  if (!task || !taskCanPersistSource(task.status)) return;
  const seq = (draftPersistSeq.get(taskId) || 0) + 1;
  draftPersistSeq.set(taskId, seq);
  const meta = { ...(task.meta || {}), ...readDraftMetaFromForm(kind, taskId) };
  if (task.meta?.display_title && !meta.display_title) meta.display_title = task.meta.display_title;
  try {
    const updated = await api(`/api/tasks/${encodeURIComponent(taskId)}`, {
      method: "PATCH",
      body: JSON.stringify({ meta }),
    });
    if (draftPersistSeq.get(taskId) !== seq) return;
    Object.assign(task, updated);
  } catch {
    if (draftPersistSeq.get(taskId) === seq) task.meta = meta;
  } finally {
    if (draftPersistSeq.get(taskId) === seq) draftPersistSeq.delete(taskId);
  }
}

function openTaskCreateModal(kind = getActiveTabKind()) {
  taskCreateKind = kind;
  const modal = $("taskCreateModal");
  if (!modal) return;
  const labels = {
    produce: "新建切帧任务",
    annotate: "新建标注任务",
    train: "新建训练任务",
    infer: "新建测试任务",
    automation: "新建流水线",
  };
  if ($("taskCreateModalHeading")) $("taskCreateModalHeading").textContent = labels[kind] || "新建任务";
  if ($("taskCreateHint")) $("taskCreateHint").textContent = TASK_CREATE_HINTS[kind] || "";
  if ($("taskCreateName")) $("taskCreateName").value = defaultTaskTitle(kind);
  ["Produce", "Annotate", "Train", "Infer", "Automation"].forEach((k) => {
    $(`taskCreateField${k}`)?.classList.add("hidden");
  });
  updateTaskCreateModalSize(kind);
  if (kind === "produce") {
    $("taskCreateFieldProduce")?.classList.remove("hidden");
    if ($("taskCreateProduceSubdir")) $("taskCreateProduceSubdir").value = "";
    if ($("taskCreateSourceType")) $("taskCreateSourceType").value = "file";
    if ($("taskCreateVideoFile")) $("taskCreateVideoFile").value = "";
    if ($("taskCreateVideoFolder")) $("taskCreateVideoFolder").value = "";
    if ($("taskCreateServerDir")) $("taskCreateServerDir").value = "";
    if ($("taskCreateServerRecursive")) $("taskCreateServerRecursive").checked = true;
    if ($("taskCreateImportImages")) $("taskCreateImportImages").value = "";
    if ($("taskCreateImportZip")) $("taskCreateImportZip").value = "";
    if ($("taskCreateImportSummary")) $("taskCreateImportSummary").textContent = "选择文件后将随任务创建一并上传到下方批次目录";
    summarizeTaskCreateFolder();
    updateTaskCreateSourcePanels();
  } else if (kind === "annotate") {
    $("taskCreateFieldAnnotate")?.classList.remove("hidden");
    if ($("taskCreateAnnotSourceType")) $("taskCreateAnnotSourceType").value = "directory";
    if ($("taskCreateAnnotScope")) $("taskCreateAnnotScope").value = "all";
    if ($("taskCreateAnnotPrefix")) $("taskCreateAnnotPrefix").value = "";
    if ($("taskCreateAnnotUploadSubdir")) $("taskCreateAnnotUploadSubdir").value = "";
    if ($("taskCreateAnnotUploadImages")) $("taskCreateAnnotUploadImages").value = "";
    if ($("taskCreateAnnotUploadZip")) $("taskCreateAnnotUploadZip").value = "";
    if ($("taskCreateAnnotUploadSummary")) $("taskCreateAnnotUploadSummary").textContent = "选择文件后将随任务创建一并上传";
    if ($("taskCreateInputDirHint")) {
      $("taskCreateInputDirHint").textContent = ($("inputDir")?.value || "").trim() || "未配置（请在目录配置中设置）";
    }
    updateTaskCreateAnnotSourcePanels();
    loadTaskCreateAnnotBatches().catch(() => {});
  } else if (kind === "train") {
    $("taskCreateFieldTrain")?.classList.remove("hidden");
    if ($("taskCreateTrainSourceType")) $("taskCreateTrainSourceType").value = "export";
    if ($("taskCreateTrainYoloZip")) $("taskCreateTrainYoloZip").value = "";
    updateTaskCreateTrainSourcePanels();
    if ($("taskCreateTrainDataset")) $("taskCreateTrainDataset").value = $("newDsName")?.value?.trim() || "example";
    if ($("taskCreateTrainEpochs")) $("taskCreateTrainEpochs").value = $("jobEpochs")?.value || 5;
    if ($("taskCreateTrainBatch")) $("taskCreateTrainBatch").value = $("jobBatch")?.value || 8;
    if ($("taskCreateTrainImgsz")) $("taskCreateTrainImgsz").value = $("jobImgsz")?.value || 640;
    if ($("taskCreateTrainYoloName")) $("taskCreateTrainYoloName").value = $("yoloName")?.value?.trim() || "";
  } else if (kind === "infer") {
    $("taskCreateFieldInfer")?.classList.remove("hidden");
    if ($("taskCreateInferMode")) $("taskCreateInferMode").value = inferState.mode || "image";
    if ($("taskCreateInferModel")) {
      $("taskCreateInferModel").value = ($("inferModel")?.value || $("jobModel")?.value || "").trim();
    }
    if ($("taskCreateInferConf")) $("taskCreateInferConf").value = $("inferConf")?.value || 0.25;
    if ($("taskCreateInferImgsz")) $("taskCreateInferImgsz").value = $("inferImgsz")?.value || 640;
    if ($("taskCreateInferVideoInterval")) $("taskCreateInferVideoInterval").value = $("inferVideoInterval")?.value || 30;
    if ($("taskCreateInferVideoMaxFrames")) $("taskCreateInferVideoMaxFrames").value = $("inferVideoMaxFrames")?.value || 20;
    if ($("taskCreateInferImageFile")) $("taskCreateInferImageFile").value = "";
    if ($("taskCreateInferVideoFile")) $("taskCreateInferVideoFile").value = "";
    updateTaskCreateInferPanels();
  } else if (kind === "automation") {
    $("taskCreateFieldAutomation")?.classList.remove("hidden");
    const prefs = readAutomationPrefsPayload();
    if ($("taskCreateAutoStepProduce")) $("taskCreateAutoStepProduce").checked = prefs.steps.includes("produce");
    if ($("taskCreateAutoStepAnnotate")) $("taskCreateAutoStepAnnotate").checked = prefs.steps.includes("annotate");
    if ($("taskCreateAutoStepTrain")) $("taskCreateAutoStepTrain").checked = prefs.steps.includes("train");
    if ($("taskCreateAutoStepTest")) $("taskCreateAutoStepTest").checked = prefs.steps.includes("test");
    if ($("taskCreateAutoProduceSubdir")) $("taskCreateAutoProduceSubdir").value = prefs.produce_subdir || "";
    if ($("taskCreateAutoProduceInterval")) $("taskCreateAutoProduceInterval").value = prefs.produce_interval ?? 30;
    if ($("taskCreateAutoProduceMaxFrames")) $("taskCreateAutoProduceMaxFrames").value = prefs.produce_max_frames ?? 0;
    if ($("taskCreateAutoAnnotPrefix")) $("taskCreateAutoAnnotPrefix").value = prefs.annotate_batch_prefix || "";
    if ($("taskCreateAutoTrainEpochs")) $("taskCreateAutoTrainEpochs").value = prefs.train_epochs ?? 5;
    if ($("taskCreateAutoTrainBatch")) $("taskCreateAutoTrainBatch").value = prefs.train_batch ?? 8;
    if ($("taskCreateAutoTrainImgsz")) $("taskCreateAutoTrainImgsz").value = prefs.train_imgsz ?? 640;
    if ($("taskCreateAutoTrainDataset")) $("taskCreateAutoTrainDataset").value = prefs.train_dataset_name || "example";
    if ($("taskCreateAutoWaitTrain")) $("taskCreateAutoWaitTrain").checked = prefs.wait_train_complete !== false;
    if ($("taskCreateAutoTestConf")) $("taskCreateAutoTestConf").value = prefs.test_conf ?? 0.25;
    if ($("taskCreateAutoTestImgsz")) $("taskCreateAutoTestImgsz").value = prefs.test_imgsz ?? 640;
    if ($("taskCreateAutoVideoFile")) $("taskCreateAutoVideoFile").value = "";
    if ($("taskCreateAutoTestImage")) $("taskCreateAutoTestImage").value = "";
    updateTaskCreateAutoPanels();
  }
  modal.classList.remove("hidden");
  modal.setAttribute("aria-hidden", "false");
  document.body.classList.add("modal-open");
  openModalWithFocus("taskCreateModal");
}

function closeTaskCreateModal() {
  const modal = $("taskCreateModal");
  if (!modal) return;
  modal.classList.add("hidden");
  modal.setAttribute("aria-hidden", "true");
  document.body.classList.remove("modal-open");
  closeModalFocus("taskCreateModal");
}

function buildTaskCreateMeta(kind) {
  switch (kind) {
    case "produce":
      return readTaskCreateProduceMeta();
    case "annotate":
      return readTaskCreateAnnotMeta();
    case "train":
      return readTaskCreateTrainMeta();
    case "infer":
      return readTaskCreateInferMeta();
    case "automation":
      return readTaskCreateAutomationMeta();
    default:
      return {};
  }
}

function validateTaskCreateForm(kind) {
  const title = ($("taskCreateName")?.value || "").trim();
  if (!title) {
    notify("请填写任务名称");
    return null;
  }
  if (kind === "produce") {
    const meta = readTaskCreateProduceMeta();
    if (!meta.subdir) {
      notify("请填写输出批次子目录");
      return null;
    }
    if ($("taskCreateProduceSubdir")) $("taskCreateProduceSubdir").value = meta.subdir;
    if (meta.source_type === "server" && !meta.video_server_dir) {
      notify("请填写服务器上的视频目录路径");
      return null;
    }
    if (meta.source_type === "file" && !$("taskCreateVideoFile")?.files?.length) {
      notify("请选择视频文件作为数据源");
      return null;
    }
    if (meta.source_type === "folder") {
      const videos = summarizeTaskCreateFolder();
      if (!videos.length) {
        notify("所选文件夹中未找到支持的视频文件");
        return null;
      }
    }
    if (meta.source_type === "import") {
      const { images, zip } = summarizeTaskCreateUploadFiles(
        $("taskCreateImportImages"),
        $("taskCreateImportZip"),
        null
      );
      if (!images.length && !zip) {
        notify("请选择要导入的图片或 Zip 文件");
        return null;
      }
    }
    return { title, meta };
  }
  if (kind === "annotate") {
    const meta = readTaskCreateAnnotMeta();
    if (meta.annotate_source_type === "upload") {
      if (!meta.batch_prefix) {
        notify("请填写上传批次子目录");
        return null;
      }
      const { images, zip } = summarizeTaskCreateUploadFiles(
        $("taskCreateAnnotUploadImages"),
        $("taskCreateAnnotUploadZip"),
        null
      );
      if (!images.length && !zip) {
        notify("请选择要上传的图片或 Zip 文件");
        return null;
      }
    } else if (meta.annotate_scope === "batch" && !meta.batch_prefix) {
      notify("请填写或选择批次前缀");
      return null;
    }
    return { title, meta };
  }
  if (kind === "train") {
    const meta = readTaskCreateTrainMeta();
    if (!meta.dataset_name) {
      notify("请填写 Dataset 名称");
      return null;
    }
    if (meta.train_source_type === "upload" && !$("taskCreateTrainYoloZip")?.files?.length) {
      notify("请选择 YOLO 数据集 Zip 文件");
      return null;
    }
    return { title, meta };
  }
  if (kind === "infer") {
    const meta = readTaskCreateInferMeta();
    if (!meta.infer_model) {
      notify("请填写模型路径");
      return null;
    }
    const fileInput =
      meta.infer_mode === "video" ? $("taskCreateInferVideoFile") : $("taskCreateInferImageFile");
    if (!fileInput?.files?.length) {
      notify(meta.infer_mode === "video" ? "请选择测试视频" : "请选择测试图片");
      return null;
    }
    return { title, meta };
  }
  if (kind === "automation") {
    const meta = readTaskCreateAutomationMeta();
    if (!meta.steps.length) {
      notify("请至少勾选一个流水线步骤");
      return null;
    }
    if (meta.steps.includes("produce") && !$("taskCreateAutoVideoFile")?.files?.length) {
      notify("已勾选「视频切帧」，请选择测试视频");
      return null;
    }
    if (meta.steps.includes("test") && !$("taskCreateAutoTestImage")?.files?.length) {
      notify("已勾选「模型测试」，请选择测试图片");
      return null;
    }
    return { title, meta };
  }
  return { title, meta: buildTaskCreateMeta(kind) };
}

async function submitTaskCreateModal() {
  const parsed = validateTaskCreateForm(taskCreateKind);
  if (!parsed) return;

  // 关闭弹窗前先捕获 File 引用（hidden 后部分浏览器会清空 file input）
  const pendingLocal = readPendingTaskCreateLocalFiles(taskCreateKind);

  try {
    if (taskCreateKind === "produce" && parsed.meta.source_type === "import") {
      await uploadTaskCreateProduceImport(parsed.meta, pendingLocal.produceImport);
    }
    if (taskCreateKind === "annotate" && parsed.meta.annotate_source_type === "upload") {
      await uploadTaskCreateAnnotSource(parsed.meta, pendingLocal.annotateUpload);
    }
  } catch (e) {
    notify(e.message || "数据源上传失败");
    return;
  }

  closeTaskCreateModal();
  const uniqueTitle = ensureUniqueDisplayTitle(taskCreateKind, parsed.title);
  const task = await api("/api/tasks/create", {
    method: "POST",
    body: JSON.stringify({
      kind: taskCreateKind,
      title: uniqueTitle,
      status: "draft",
      meta: { ...parsed.meta, display_title: uniqueTitle },
    }),
  });
  allTasksCache.unshift(task);

  try {
    if (taskCreateKind === "produce" && parsed.meta.source_type === "import") {
      const importMeta = { ...parsed.meta, display_title: uniqueTitle };
      await api(`/api/tasks/${encodeURIComponent(task.id)}`, {
        method: "PATCH",
        body: JSON.stringify({ meta: importMeta }),
      });
      Object.assign(task.meta || {}, importMeta);
      toast(`已导入 ${parsed.meta.upload_count ?? 0} 张图片`);
    }
    if (taskCreateKind === "annotate" && parsed.meta.annotate_source_type === "upload") {
      const uploadMeta = { ...parsed.meta, display_title: uniqueTitle };
      await api(`/api/tasks/${encodeURIComponent(task.id)}`, {
        method: "PATCH",
        body: JSON.stringify({ meta: uploadMeta }),
      });
      Object.assign(task.meta || {}, uploadMeta);
      toast(`已上传 ${parsed.meta.upload_count ?? 0} 张图片到待标注队列`);
    }
  } catch (e) {
    notify(e.message || "任务元数据保存失败");
  }

  if (taskCreateKind === "produce") captureTaskCreateLocalSource(task.id, "produce", pendingLocal);
  else if (taskCreateKind === "infer") captureTaskCreateLocalSource(task.id, "infer", pendingLocal);
  else if (taskCreateKind === "automation") captureTaskCreateLocalSource(task.id, "automation", pendingLocal);
  else if (taskCreateKind === "train") captureTaskCreateLocalSource(task.id, "train", pendingLocal);

  renderTaskSidebar();
  await selectTabTask(taskCreateKind, task);
  const uploaded =
    (taskCreateKind === "produce" && parsed.meta.source_type === "import") ||
    (taskCreateKind === "annotate" && parsed.meta.annotate_source_type === "upload");
  if (!uploaded) toast(uniqueTitle !== parsed.title ? `已创建任务「${uniqueTitle}」（名称已自动去重）` : "已创建空白草稿任务");
}

function initTaskCreateModal() {
  $("btnConfirmTaskCreate")?.addEventListener("click", () => submitTaskCreateModal().catch((e) => notify(e.message)));
  $("btnCancelTaskCreate")?.addEventListener("click", closeTaskCreateModal);
  $("btnCloseTaskCreate")?.addEventListener("click", closeTaskCreateModal);
  $("taskCreateBackdrop")?.addEventListener("click", closeTaskCreateModal);
  document.addEventListener("keydown", (e) => {
    const modal = $("taskCreateModal");
    if (e.key === "Escape" && modal && !modal.classList.contains("hidden")) closeTaskCreateModal();
    if (e.key === "Enter" && modal && !modal.classList.contains("hidden")) {
      if (document.activeElement?.closest("#taskCreateModal")) {
        e.preventDefault();
        submitTaskCreateModal().catch((err) => notify(err.message));
      }
    }
  });
  $("produceSubdir")?.addEventListener("change", () => scheduleFlushCurrentDraft("produce"));
  $("taskCreateSourceType")?.addEventListener("change", updateTaskCreateSourcePanels);
  $("taskCreateVideoFolder")?.addEventListener("change", summarizeTaskCreateFolder);
  $("taskCreateAnnotScope")?.addEventListener("change", updateTaskCreateAnnotScopePanels);
  $("taskCreateAnnotSourceType")?.addEventListener("change", updateTaskCreateAnnotSourcePanels);
  $("taskCreateTrainSourceType")?.addEventListener("change", updateTaskCreateTrainSourcePanels);
  $("taskCreateAnnotUploadImages")?.addEventListener("change", () => {
    summarizeTaskCreateUploadFiles(
      $("taskCreateAnnotUploadImages"),
      $("taskCreateAnnotUploadZip"),
      $("taskCreateAnnotUploadSummary")
    );
  });
  $("taskCreateAnnotUploadZip")?.addEventListener("change", () => {
    summarizeTaskCreateUploadFiles(
      $("taskCreateAnnotUploadImages"),
      $("taskCreateAnnotUploadZip"),
      $("taskCreateAnnotUploadSummary")
    );
  });
  $("taskCreateImportImages")?.addEventListener("change", () => {
    summarizeTaskCreateUploadFiles($("taskCreateImportImages"), $("taskCreateImportZip"), $("taskCreateImportSummary"));
  });
  $("taskCreateImportZip")?.addEventListener("change", () => {
    summarizeTaskCreateUploadFiles($("taskCreateImportImages"), $("taskCreateImportZip"), $("taskCreateImportSummary"));
  });
  $("btnTaskCreateRefreshBatches")?.addEventListener("click", () => {
    loadTaskCreateAnnotBatches().catch((e) => notify(e.message));
  });
  $("taskCreateInferMode")?.addEventListener("change", updateTaskCreateInferPanels);
  [
    "taskCreateAutoStepProduce",
    "taskCreateAutoStepAnnotate",
    "taskCreateAutoStepTrain",
    "taskCreateAutoStepTest",
  ].forEach((id) => {
    $(id)?.addEventListener("change", updateTaskCreateAutoPanels);
  });
  ["videoSourceMode", "videoServerDir", "videoServerRecursive"].forEach((id) => {
    $(id)?.addEventListener("change", () => scheduleFlushCurrentDraft("produce"));
  });
}

function tasksForKind(kind) {
  return allTasksCache
    .filter((t) => t.kind === kind)
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
}

function getTaskSidebarFilters() {
  return {
    q: ($("taskSidebarSearch")?.value || "").trim().toLowerCase(),
    status: ($("taskSidebarStatusFilter")?.value || "").trim(),
  };
}

function taskMatchesSidebarFilter(task, filters) {
  if (filters.status && task.status !== filters.status) return false;
  if (filters.q) {
    const hay = `${task.title || ""} ${task.message || ""} ${task.id} ${task.meta?.display_title || ""} ${task.meta?.subdir || ""} ${task.meta?.batch_prefix || ""}`.toLowerCase();
    if (!hay.includes(filters.q)) return false;
  }
  return true;
}

function scheduleTaskSidebarFilterRender() {
  clearTimeout(taskSidebarFilterTimer);
  taskSidebarFilterTimer = setTimeout(() => renderTaskSidebar(), 120);
}

function shortTaskTitle(task) {
  if (task?.meta?.display_title) return task.meta.display_title;
  return (task.title || task.id).replace(
    /^视频切帧 · |^批量标注 · |^训练 Job |^训练 · |^图像推理 · |^视频推理 · |^自动化 · /,
    ""
  );
}

const TASK_KIND_TITLE_PREFIX = {
  produce: "视频切帧",
  annotate: "批量标注",
  train: "训练",
  infer: "推理",
  automation: "自动化",
};

function getTaskDisplayTitle(kind, taskOrId, fallback = "") {
  const task =
    typeof taskOrId === "string" ? allTasksCache.find((t) => t.id === taskOrId) : taskOrId;
  if (task?.meta?.display_title) return task.meta.display_title;
  const stripped = (task?.title || "").replace(
    /^视频切帧 · |^批量标注 · |^训练 Job |^训练 · |^图像推理 · |^视频推理 · |^自动化 · /,
    ""
  ).trim();
  if (stripped && stripped !== task?.id) return stripped;
  if (fallback) return fallback.split("/").pop() || fallback;
  return task?.title || "任务";
}

function taskRunTitle(kind, taskOrId, fallback = "") {
  const display = getTaskDisplayTitle(kind, taskOrId, fallback);
  const prefix = TASK_KIND_TITLE_PREFIX[kind] || "任务";
  return `${prefix} · ${display}`;
}

function usedDisplayTitles(kind, excludeId = "") {
  return new Set(
    tasksForKind(kind)
      .filter((t) => t.id !== excludeId)
      .map((t) => shortTaskTitle(t).toLowerCase())
  );
}

function ensureUniqueDisplayTitle(kind, title, excludeId = "") {
  let candidate = (title || "").trim();
  if (!candidate) candidate = defaultTaskTitle(kind);
  const used = usedDisplayTitles(kind, excludeId);
  if (!used.has(candidate.toLowerCase())) return candidate;
  let n = 2;
  while (used.has(`${candidate} (${n})`.toLowerCase())) n += 1;
  return `${candidate} (${n})`;
}

function getProduceDisplayTitle(taskOrId, subdirFallback = "") {
  return getTaskDisplayTitle("produce", taskOrId, subdirFallback);
}

function defaultTaskTitle(kind) {
  const labels = {
    produce: "新切帧任务",
    annotate: "新标注任务",
    train: "新训练任务",
    infer: "新测试任务",
    automation: "新流水线",
  };
  const base = labels[kind] || "新任务";
  const used = usedDisplayTitles(kind);
  let n = 1;
  while (used.has(`${base} ${n}`.toLowerCase())) n += 1;
  return `${base} ${n}`;
}

function buildTaskSidebarItemEl(task, kind) {
  const li = document.createElement("li");
  li.className = "task-sidebar-item";
  if (tabTaskSelected[kind] === task.id) li.classList.add("active");
  const pct = Math.round(Number(task.progress || 0));
  const canStop = task.status === "running" || task.status === "pending";
  li.innerHTML = `
    <div class="task-sidebar-item-title-row">
      <span class="task-status-dot task-status-dot--${task.status || "unknown"}" aria-hidden="true"></span>
      <div class="task-sidebar-item-title">${escapeHtml(shortTaskTitle(task))}</div>
    </div>
    ${canStop ? '<button type="button" class="btn btn-secondary btn-xs task-sidebar-item-stop" title="停止" aria-label="停止任务">■</button>' : "<span></span>"}
    <button type="button" class="btn btn-secondary btn-xs task-sidebar-item-del" title="删除" aria-label="删除任务">✕</button>
    <div class="task-sidebar-item-meta ${task.status === "draft" ? "task-status-draft" : ""}">${escapeHtml(taskStatusLabel(task.status))}${task.message ? ` · ${escapeHtml(task.message)}` : ""}</div>
    <div class="task-sidebar-item-progress"><span style="width:${pct}%"></span></div>
  `;
  li.querySelector(".task-sidebar-item-stop")?.addEventListener("click", (e) => {
    e.stopPropagation();
    stopTaskById(task.id).catch((err) => toast(err.message, { type: "error", ms: 4000 }));
  });
  li.querySelector(".task-sidebar-item-del")?.addEventListener("click", (e) => {
    e.stopPropagation();
    deleteTaskById(task.id, kind).catch((err) => toast(err.message, { type: "error", ms: 4000 }));
  });
  li.addEventListener("click", () => {
    selectTabTask(kind, task).catch((err) => toast(err.message, { type: "error", ms: 4000 }));
  });
  return li;
}

function renderTaskSidebar() {
  const kind = getActiveTabKind();
  const tasks = tasksForKind(kind);
  const filters = getTaskSidebarFilters();
  const filtered = tasks.filter((t) => taskMatchesSidebarFilter(t, filters));
  const running = allTasksCache.filter((t) => t.status === "running" || t.status === "pending").length;

  if ($("taskSidebarTitle")) $("taskSidebarTitle").textContent = KIND_SIDEBAR_TITLE[kind] || "任务";
  if ($("taskSidebarSubtitle")) {
    const suffix = filtered.length !== tasks.length ? ` · 筛选 ${filtered.length}/${tasks.length}` : "";
    $("taskSidebarSubtitle").textContent = `${TASK_KIND_LABELS[kind] || kind} · 共 ${tasks.length} 项${suffix}`;
  }
  if ($("taskSidebarCount")) {
    $("taskSidebarCount").textContent = String(tasks.filter((t) => t.status === "running" || t.status === "pending").length);
  }

  const badge = $("taskRunningBadge");
  if (badge) {
    badge.textContent = `${running} 个任务运行中`;
    if (running > 0) {
      badge.className = "badge badge-ok";
      badge.classList.remove("hidden");
    } else {
      badge.className = "badge badge-muted hidden";
    }
  }

  const list = $("taskSidebarList");
  const empty = $("taskSidebarEmpty");
  if (!list || !empty) return;
  list.innerHTML = "";
  if (!tasks.length) {
    empty.classList.remove("hidden");
    empty.innerHTML = '暂无任务<br /><span class="sub">点击「＋ 新建」创建任务后，在右侧查看与操作数据</span>';
    return;
  }
  if (!filtered.length) {
    empty.classList.remove("hidden");
    empty.innerHTML = '无匹配任务<br /><span class="sub">试试调整搜索或状态筛选</span>';
    return;
  }
  empty.classList.add("hidden");
  filtered.forEach((task) => list.appendChild(buildTaskSidebarItemEl(task, kind)));
  syncTabWorkspace(kind);
}

function stopTabTaskPoll(taskId) {
  const timer = tabTaskPollers.get(taskId);
  if (timer) clearInterval(timer);
  tabTaskPollers.delete(taskId);
}

async function selectTabTask(kind, task) {
  const prevId = tabTaskSelected[kind];
  if (prevId && prevId !== task.id) {
    const prevTask = allTasksCache.find((t) => t.id === prevId);
    if (prevTask && taskCanPersistSource(prevTask.status)) {
      await flushDraftWorkspaceToStore(kind, prevTask);
    }
  }
  tabTaskSelected[kind] = task.id;
  saveTabState();
  setTabWorkspaceGated(kind, false);
  renderTaskSidebar();
  if (LOCAL_FILE_TASK_KINDS.includes(task.kind)) {
    await hydrateTaskLocalFiles(task);
  }
  if (task.status === "draft") {
    clearTabWorkspaceData(kind);
    applyTaskDraftToForm(kind, task);
    showDraftBanner(kind, getDraftBannerMessage(kind, task));
  } else {
    hideDraftBanner(kind);
    if (SOURCE_WORKSPACE_KINDS.includes(task.kind)) {
      applyTaskDraftToForm(kind, task);
    }
  }
  switch (kind) {
    case "produce":
      await focusProduceTask(task);
      syncProduceExtractUiForSelectedTask();
      break;
    case "annotate":
      await focusAnnotateTask(task);
      break;
    case "train":
      await focusTrainTask(task);
      break;
    case "infer":
      await focusInferTask(task);
      break;
    case "automation":
      await focusAutoTask(task);
      break;
    default:
      break;
  }
}

function getDraftBannerMessage(kind, task) {
  const title = task?.title || "草稿任务";
  const meta = task?.meta || {};
  const messages = {
    produce: (() => {
      const src = produceSourceTypeLabel(meta.source_type);
      const label = meta.source_label ? `「${meta.source_label}」` : "";
      const batch = meta.subdir || "—";
      const cached =
        task?.id && produceState.draftSources[task.id] ? " · 本地文件已缓存" : "";
      if (meta.source_type === "import") {
        return `草稿「${title}」：${src} · 批次 ${batch} · 已导入 ${meta.upload_count ?? "—"} 张。可在待标注队列中查看。`;
      }
      if (meta.source_type === "server") {
        return `草稿「${title}」：${src} ${label || meta.video_server_dir || ""} · 批次 ${batch}。可在左侧预览视频后点击「开始切帧」。`;
      }
      return `草稿「${title}」：${src} ${label} · 批次 ${batch}${cached}。确认数据源后点击「开始切帧」。`;
    })(),
    annotate:
      meta.annotate_source_type === "upload"
        ? `草稿「${title}」：已上传 ${meta.upload_count ?? "—"} 张 · 批次「${meta.batch_prefix || "—"}」。点击「批量 AI 标注」开始。`
        : meta.annotate_scope === "batch" && meta.batch_prefix
          ? `草稿「${title}」：数据源=输入目录 · 批次「${meta.batch_prefix}」。点击「批量 AI 标注」开始。`
          : `草稿「${title}」：数据源=输入目录 · 全部待标注。点击「批量 AI 标注」开始。`,
    train: (() => {
      const ds = meta.dataset_name || "example";
      const ep = meta.train_epochs ?? 5;
      const src =
        meta.train_source_type === "upload"
          ? `上传 Zip「${meta.source_label?.replace(/^YOLO Zip「|」$/g, "") || "—"}」`
          : `YOLO 导出`;
      const yolo = meta.yolo_name ? ` · 导出名「${meta.yolo_name}」` : "";
      return `草稿「${title}」：${src} → Dataset「${ds}」 · ${ep} epochs${yolo}。连接服务器后点击「导入 YOLO 并开始训练」。`;
    })(),
    infer: (() => {
      const mode = meta.infer_mode === "video" ? "视频" : "图片";
      const file = meta.source_label ? `「${meta.source_label}」` : "";
      const model = meta.infer_model ? ` · 模型 ${meta.infer_model}` : "";
      return `草稿「${title}」：${mode}测试 ${file}${model}。确认后点击「开始测试」。`;
    })(),
    automation: (() => {
      const steps = (meta.steps || []).join(" → ") || "未选步骤";
      const src = meta.source_label ? ` · ${meta.source_label}` : "";
      return `草稿「${title}」：${steps}${src}。确认参数后点击「启动自动化」。`;
    })(),
  };
  return messages[kind] || `草稿「${title}」：请配置参数后开始执行。`;
}

async function focusProduceTask(task) {
  if (task.status === "draft") {
    if ($("producePreviewMeta")) {
      const label = task.meta?.source_label ? ` · ${task.meta.source_label}` : "";
      $("producePreviewMeta").textContent = `草稿 · ${produceSourceTypeLabel(task.meta?.source_type)}${label}`;
    }
    if (task.meta?.source_type === "import" && task.meta?.subdir && task.meta?.upload_count) {
      if ($("produceSubdir")) $("produceSubdir").value = task.meta.subdir;
      await refreshProduceBatches(task.meta.subdir).catch(() => {});
      await loadProducePreview(task.meta.subdir, 0).catch(() => {});
      setProduceStep(3);
    }
    await refreshProduceSourceList().catch(() => {});
    return;
  }
  const subdir = task.meta?.subdir;
  if (!subdir) {
    if ($("producePreviewMeta")) $("producePreviewMeta").textContent = `任务：${task.title}`;
    return;
  }
  produceState.focusTaskId = task.id;
  if ($("produceSubdir")) $("produceSubdir").value = subdir;
  await refreshProduceBatches(subdir);
  if (task.status === "running" && task.meta?.latest_frame_url) {
    const img = { rel: task.meta.latest_frame, name: task.meta.latest_frame?.split("/").pop() || "", url: task.meta.latest_frame_url };
    if (img.url) {
      showProduceLargePreview(img);
      if ($("producePreviewMeta")) {
        $("producePreviewMeta").textContent = `任务进行中 · 批次 ${subdir}\n${task.message || ""}`;
      }
    }
  }
  await loadProducePreview(subdir, 0);
  stopTabTaskPoll(task.id);
  if (task.status === "running" || task.status === "pending") {
    tabTaskPollers.set(
      task.id,
      setInterval(() => {
        const latest = allTasksCache.find((t) => t.id === task.id);
        if (!latest || !["running", "pending"].includes(latest.status)) {
          stopTabTaskPoll(task.id);
          loadProducePreview(subdir, 0).catch(() => {});
          return;
        }
        if (latest.meta?.latest_frame_url) {
          showProduceLargePreview({
            rel: latest.meta.latest_frame,
            name: (latest.meta.latest_frame || "").split("/").pop(),
            url: latest.meta.latest_frame_url,
          });
        }
        loadProducePreview(subdir, 0).catch(() => {});
      }, 2500)
    );
  }
}

function getAnnotateFocusMeta() {
  if (!tabTaskSelected.annotate) return null;
  return allTasksCache.find((t) => t.id === tabTaskSelected.annotate)?.meta || null;
}

async function focusAnnotateTask(task) {
  if (task.status === "draft") {
    if ($("progressText")) $("progressText").textContent = "草稿 · 点击「批量 AI 标注」开始";
    setRunningUI(false, 0);
    await refreshQueues().catch(() => {});
    return;
  }
  const jobId = task.meta?.job_id || task.id.replace(/^annot_/, "");
  primaryAnnotJobId = jobId;
  activeAnnotJobIds.add(jobId);
  let snap;
  try {
    snap = await api(`/api/annotate/status?job_id=${encodeURIComponent(jobId)}`);
  } catch {
    snap = { running: task.status === "running", ...task.meta };
  }
  updateProgressForJob(snap, task);
  setRunningUI(!!snap.running, 1, !!snap.paused);
  renderQueueLists();
  const cur = snap.current_rel_path || task.meta?.current_rel_path;
  if (cur) {
    batchCurrentRelPath = cur;
    if (completedImages.includes(cur)) await selectFromCompleted(cur);
    else if (pendingImages.includes(cur) || allImages.includes(cur)) await selectFromPending(cur);
    else await loadEditorForImage(cur, null, false);
  }
  stopTabTaskPoll(task.id);
  if (task.status === "running" || task.status === "pending") {
    if (snap.running) startSSE(jobId);
    tabTaskPollers.set(
      task.id,
      setInterval(async () => {
        if (tabTaskSelected.annotate !== task.id) {
          stopTabTaskPoll(task.id);
          return;
        }
        try {
          const s = await api(`/api/annotate/status?job_id=${encodeURIComponent(jobId)}`);
          updateProgressForJob(s, allTasksCache.find((t) => t.id === task.id) || task);
          setRunningUI(!!s.running, 1, !!s.paused);
          renderQueueLists();
          if (s.current_rel_path && s.current_rel_path !== selectedImage) {
            batchCurrentRelPath = s.current_rel_path;
            if (pendingImages.includes(s.current_rel_path)) await selectFromPending(s.current_rel_path);
            else if (completedImages.includes(s.current_rel_path)) await selectFromCompleted(s.current_rel_path);
            scrollQueueItemIntoView(s.current_rel_path);
          }
          if (!s.running) stopTabTaskPoll(task.id);
        } catch {
          /* ignore */
        }
      }, 2000)
    );
  }
}

function updateProgressForJob(s, task) {
  batchCurrentRelPath = s.current_rel_path || s.meta?.current_rel_path || findRelByBasename(s.current_file);
  const total = s.total || task?.meta?.total || task?.meta?.images?.length || 0;
  const done = s.processed ?? task?.meta?.processed ?? 0;
  const pct = total ? Math.round((done / total) * 100) : 0;
  $("progressBar").style.width = pct + "%";
  updateStats({
    processed: done,
    success: s.success ?? task?.meta?.success ?? 0,
    skipped: s.skipped ?? task?.meta?.skipped ?? 0,
  });
  const cur = batchCurrentRelPath ? ` · 当前: ${batchCurrentRelPath.split("/").pop()}` : "";
  const title = task?.title ? shortTaskTitle(task) : "标注任务";
  $("progressText").textContent = s.running
    ? `${s.note || task?.message || "处理中"} — ${title} ${done}/${total} (${pct}%)${cur}`
    : `${s.note || task?.message || "完成"} — ${title} ${done}/${total}`;
  updateJumpCurrentBtn();
}

async function focusTrainTask(task) {
  if (task.status === "draft") {
    if ($("trainLog")) $("trainLog").textContent = "";
    const zipLabel = taskDraftLocalFiles.train[task.id]?.label;
    const zipHint = zipLabel && task.meta?.train_source_type === "upload" ? ` · 已选 Zip「${zipLabel}」` : "";
    if ($("trainJobStatus")) {
      $("trainJobStatus").textContent = `草稿 · 配置后点击「导入 YOLO 并开始训练」${zipHint}`;
    }
    if ($("trainJobStatusPill")) {
      $("trainJobStatusPill").textContent = "草稿";
      $("trainJobStatusPill").className = "pill muted-pill";
    }
    return;
  }
  const jobId = resolveTrainJobId(task);
  if (jobId && !jobId.startsWith("draft") && $("jobId")) $("jobId").value = jobId;
  if (jobId && jobId.length > 8) startTrainPolling(jobId, { focusUI: true });
  updateTrainJobStatus(task.message ? `Job 状态：${task.message}` : `Job 状态：${task.status}`);
  if (!jobId || jobId.startsWith("draft")) return;
  try {
    const r = await api(`/api/train/jobs/logs?offset=0`, {
      method: "POST",
      body: JSON.stringify(trainPayload({ job_id: jobId })),
    });
    if (r.text && $("trainLog")) {
      $("trainLog").textContent = r.text;
      $("trainLog").scrollTop = $("trainLog").scrollHeight;
    }
  } catch {
    /* ignore */
  }
}

async function focusInferTask(task) {
  if (task.status === "draft") {
    applyInferDraftToForm(task);
    const local = taskDraftLocalFiles.infer[task.id];
    if ($("inferTestStatus")) {
      const hint = local?.label ? `草稿 · 已选「${local.label}」` : "草稿 · 选择文件后点击「开始测试」";
      $("inferTestStatus").textContent = hint;
    }
    return;
  }
  const cached = inferResultsByTask.get(task.id);
  const meta = { ...task.meta, ...(cached || {}) };
  if (meta.mode === "video" && (meta.frames?.length || cached?.frames?.length)) {
    const frames = meta.frames || cached.frames;
    inferState.frames = frames;
    inferState.frameIndex = 0;
    inferState.mode = "video";
    setInferMode("video");
    $("inferVideoNav")?.classList.remove("hidden");
    renderInferVideoFrame();
    if ($("inferSummary")) $("inferSummary").textContent = task.message || `视频推理 · ${frames.length} 帧`;
  } else if (meta.preview_url) {
    inferState.mode = "image";
    setInferMode("image");
    $("inferVideoNav")?.classList.add("hidden");
    showInferPreview(meta.preview_url, task.message || `${meta.detection_count ?? 0} 个目标`);
    if ($("inferSummary")) $("inferSummary").textContent = task.message || "";
  }
  if ($("inferTestStatus")) $("inferTestStatus").textContent = `已切换到任务：${task.title || task.id}`;
}

async function focusAutoTask(task) {
  if (task.status === "draft") {
    applyAutomationDraftToForm(task);
    if ($("autoLog")) $("autoLog").textContent = "";
    $("autoPreviewWrap")?.classList.add("hidden");
    const local = taskDraftLocalFiles.automation[task.id];
    const parts = [];
    if (local?.video?.label) parts.push(`视频「${local.video.label}」`);
    if (local?.testImage?.label) parts.push(`测试图「${local.testImage.label}」`);
    if ($("autoRunHint")) {
      $("autoRunHint").textContent = parts.length
        ? `草稿 · 已配置 ${parts.join(" · ")}，确认后点击「启动自动化」`
        : "草稿 · 配置步骤后点击「启动自动化」";
    }
    return;
  }
  const runId = task.meta?.run_id || task.id.replace(/^auto_/, "");
  const log = autoLogsByRun.get(runId) || autoLogsByRun.get(task.id) || "";
  if ($("autoLog")) {
    $("autoLog").textContent = log || task.message || "";
    $("autoLog").scrollTop = $("autoLog").scrollHeight;
  }
  const preview = task.meta?.test_preview_url || task.meta?.preview_url;
  if (preview) showAutoPreview(preview);
  else $("autoPreviewWrap")?.classList.add("hidden");
  if (task.meta?.batch_subdir && $("autoRunHint")) {
    $("autoRunHint").textContent = `当前批次：${task.meta.batch_subdir} · ${task.message || ""}`;
  } else if ($("autoRunHint")) {
    $("autoRunHint").textContent = task.message || "查看该流水线任务日志";
  }
}

function renderTaskCenter(payload) {
  allTasksCache = payload?.tasks || allTasksCache;
  renderTaskSidebar();
}

async function stopTaskById(taskId) {
  const task = allTasksCache.find((t) => t.id === taskId);
  if (task?.kind === "produce") {
    abortLocalProduceExtract(taskId);
  }
  if (task?.kind === "automation") {
    const runId = task.meta?.run_id || task.id.replace(/^auto_/, "");
    const run = automationRuns.get(runId) || automationRuns.get(task.id);
    run?.abortController?.abort();
  }
  await api(`/api/tasks/${encodeURIComponent(taskId)}/stop`, { method: "POST" });
  toast("已请求停止任务");
  refreshAnnotJobUI().catch(() => {});
}

async function deleteTaskById(taskId, kind) {
  const task = allTasksCache.find((t) => t.id === taskId);
  const running = task && (task.status === "running" || task.status === "pending");
  if (running && !confirm("该任务正在运行，删除将先停止任务。确定继续？")) return;
  if (!running && !confirm("确定删除该任务？")) return;
  if (produceState.draftSources[taskId]) delete produceState.draftSources[taskId];
  if (taskDraftLocalFiles.infer[taskId]) delete taskDraftLocalFiles.infer[taskId];
  if (taskDraftLocalFiles.automation[taskId]) delete taskDraftLocalFiles.automation[taskId];
  if (taskDraftLocalFiles.train[taskId]) delete taskDraftLocalFiles.train[taskId];
  await removeDraftFilesFromStore(taskId);
  if (task?.kind === "produce") abortLocalProduceExtract(taskId);
  if (task?.kind === "automation") {
    const runId = task.meta?.run_id || task.id.replace(/^auto_/, "");
    const run = automationRuns.get(runId) || automationRuns.get(task.id);
    run?.abortController?.abort();
  }
  await api(`/api/tasks/${encodeURIComponent(taskId)}`, { method: "DELETE" });
  stopTabTaskPoll(taskId);
  if (tabTaskSelected[kind] === taskId) {
    tabTaskSelected[kind] = null;
    saveTabState();
  }
  toast("任务已删除");
  try {
    const data = await api("/api/tasks");
    renderTaskCenter(data);
  } catch {
    renderTaskSidebar();
  }
  syncTabWorkspace(kind);
}

async function addTaskForCurrentTab() {
  openTaskCreateModal(getActiveTabKind());
}

async function duplicateSelectedTask() {
  const kind = getActiveTabKind();
  const task = getSelectedTabTask(kind);
  if (!task) return notify("请先选择要复制的任务");
  const baseTitle = shortTaskTitle(task).replace(/ \(副本\)$/i, "");
  const copyTitle = ensureUniqueDisplayTitle(kind, `${baseTitle} (副本)`, task.id);
  const copy = await api("/api/tasks/create", {
    method: "POST",
    body: JSON.stringify({
      kind,
      title: copyTitle,
      status: "draft",
      meta: { ...(task.meta || {}), display_title: copyTitle },
    }),
  });
  allTasksCache.unshift(copy);
  cloneDraftLocalFiles(task.id, copy.id, kind);
  renderTaskSidebar();
  await selectTabTask(kind, copy);
  toast("已复制为草稿任务");
}

async function deleteSelectedTask() {
  const kind = getActiveTabKind();
  const id = tabTaskSelected[kind];
  if (!id) return notify("请先在左侧任务列表中选择要删除的任务");
  await deleteTaskById(id, kind);
}

function startTasksSSE() {
  if (tasksEventSource) return;
  tasksEventSource = new EventSource("/api/tasks/stream");
  tasksEventSource.onopen = () => setTasksStreamBadge(true);
  tasksEventSource.onmessage = (ev) => {
    setTasksStreamBadge(true);
    try {
      renderTaskCenter(JSON.parse(ev.data));
    } catch {
      /* ignore */
    }
  };
  tasksEventSource.onerror = () => {
    setTasksStreamBadge(false);
    if (tasksEventSource) {
      tasksEventSource.close();
      tasksEventSource = null;
    }
    setTimeout(startTasksSSE, 3000);
  };
}

async function initTaskSidebar() {
  $("btnTaskAdd")?.addEventListener("click", () => addTaskForCurrentTab().catch((e) => toast(e.message, { type: "error", ms: 4000 })));
  $("btnTaskDuplicate")?.addEventListener("click", () => duplicateSelectedTask().catch((e) => toast(e.message, { type: "error", ms: 4000 })));
  $("btnTaskDelete")?.addEventListener("click", () => deleteSelectedTask().catch((e) => toast(e.message, { type: "error", ms: 4000 })));
  $("taskSidebarSearch")?.addEventListener("input", () => {
    scheduleTaskSidebarFilterRender();
    saveTabState();
  });
  $("taskSidebarStatusFilter")?.addEventListener("change", () => {
    renderTaskSidebar();
    saveTabState();
  });
  $("btnTaskStopAll")?.addEventListener("click", () => {
    const kind = getActiveTabKind();
    if (kind === "produce") {
      for (const job of produceExtractJobs.values()) job.abortController?.abort();
    }
    if (kind === "automation") {
      automationRuns.forEach((run) => run.abortController?.abort());
    }
    api("/api/tasks/stop-all", { method: "POST", body: JSON.stringify({ kinds: [kind] }) })
      .then(() => {
        toast("已请求停止当前模块全部任务");
        refreshAnnotJobUI().catch(() => {});
      })
      .catch((e) => toast(e.message, { type: "error", ms: 4000 }));
  });
  try {
    const data = await api("/api/tasks");
    renderTaskCenter(data);
    resetLocalRuntimeStateFromServer();
    await hydrateAllDraftFiles(allTasksCache);
    restoreTabSelectionAfterLoad();
    await refreshAnnotJobUI().catch(() => {});
  } catch {
    syncTabWorkspace(getActiveTabKind());
  }
  startTasksSSE();
}

function getStoredTrainJobIds() {
  try {
    const raw = localStorage.getItem(TRAIN_JOBS_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(Boolean) : [];
  } catch {
    return [];
  }
}

function rememberTrainJobId(jobId) {
  if (!jobId) return;
  const ids = getStoredTrainJobIds();
  if (!ids.includes(jobId)) ids.unshift(jobId);
  localStorage.setItem(TRAIN_JOBS_STORAGE_KEY, JSON.stringify(ids.slice(0, 20)));
  localStorage.setItem(TRAIN_JOB_STORAGE_KEY, jobId);
}

function removeTrainJobId(jobId) {
  const ids = getStoredTrainJobIds().filter((id) => id !== jobId);
  localStorage.setItem(TRAIN_JOBS_STORAGE_KEY, JSON.stringify(ids));
  if (localStorage.getItem(TRAIN_JOB_STORAGE_KEY) === jobId) {
    localStorage.setItem(TRAIN_JOB_STORAGE_KEY, ids[0] || "");
  }
}

function updateStats(s) {
  $("statDone").textContent = s.processed || 0;
  $("statSuccess").textContent = s.success || 0;
  $("statSkipped").textContent = s.skipped || 0;
}

function findRelByBasename(name) {
  if (!name) return "";
  const hit = pendingImages.find((p) => p.endsWith("/" + name) || p === name);
  return hit || "";
}

async function handleBatchEvent(ev) {
  const rel = ev.rel_path || findRelByBasename(ev.file);
  if (ev.type === "success") {
    appendLog(`✓ ${rel || ev.file} — ${ev.objects} 个目标 → 已标注`);
    await refreshQueues();
    if (rel && selectedImage === rel) {
      selectionSource = "completed";
      renderQueueLists();
      await loadEditorForImage(rel, null, true);
    }
    if (batchSuccessToastCount < 2) {
      toast(`已标注: ${ev.file}`);
      batchSuccessToastCount += 1;
    }
  } else if (ev.type === "skip") {
    appendLog(`- 跳过 ${rel || ev.file}: ${ev.reason}`);
    if (rel && selectedImage === rel) {
      await loadEditorForImage(rel, [], false);
    }
  }
}

function updateProgress(s) {
  syncActiveAnnotJobIdsFromStatus(s);
  batchRunning = annotateJobsStillRunning(s);
  const selectedTask = tabTaskSelected.annotate
    ? allTasksCache.find((t) => t.id === tabTaskSelected.annotate)
    : null;
  const jobId = resolveAnnotJobId(selectedTask);

  if (s.jobs?.length) {
    const jobSnap = jobId ? s.jobs.find((j) => j.job_id === jobId) : s.jobs.find((j) => j.running);
    if (jobId && !jobSnap) {
      setRunningUI(batchRunning, s.running_count || activeAnnotJobIds.size || 0, false);
      return;
    }
    const snap = jobSnap || s.jobs.find((j) => j.running) || s;
    updateProgressForJob(snap, selectedTask);
    batchCurrentRelPath = snap.current_rel_path || batchCurrentRelPath;
    setRunningUI(batchRunning, s.running_count || activeAnnotJobIds.size || 1, !!snap.paused);
    renderQueueLists();
    (s.events || []).forEach((ev) => {
      if (!ev.job_id || !jobId || ev.job_id === jobId) handleBatchEvent(ev).catch(() => {});
    });
    return;
  }

  if (!tabTaskSelected.annotate && !batchRunning) return;

  batchCurrentRelPath = s.current_rel_path || findRelByBasename(s.current_file);
  const total = s.total || pendingImages.length || 0;
  const done = s.processed || 0;
  const pct = total ? Math.round((done / total) * 100) : 0;
  $("progressBar").style.width = pct + "%";
  updateStats(s);
  const cur = batchCurrentRelPath
    ? ` · 当前: ${batchCurrentRelPath.split("/").pop()}`
    : s.current_file
      ? ` · 当前: ${s.current_file}`
      : "";
  const mode = s.queue_mode === "pending" ? "待标注队列" : "全部图像";
  $("progressText").textContent =
    s.running
      ? `${s.note || "处理中"} — ${mode} ${done}/${total} (${pct}%)${cur}`
      : done
        ? `${s.note || "完成"} — ${mode} ${done}/${total}`
        : "就绪 · 仅处理待标注列表";
  setRunningUI(batchRunning, s.running_count || activeAnnotJobIds.size || 1, !!s.paused);
  renderQueueLists();

  (s.events || []).forEach((ev) => {
    handleBatchEvent(ev).catch(() => {});
  });
}

function startSSE(jobId = null) {
  if (sseSource) {
    try {
      sseSource.close();
    } catch {
      /* ignore */
    }
    sseSource = null;
  }
  const url = jobId ? `/api/annotate/stream?job_id=${encodeURIComponent(jobId)}` : "/api/annotate/stream";
  sseSource = new EventSource(url);
  sseSource.onmessage = (ev) => {
    const s = JSON.parse(ev.data);
    updateProgress(s);
    if (!annotateJobsStillRunning(s)) {
      sseSource.close();
      sseSource = null;
      activeAnnotJobIds.clear();
      primaryAnnotJobId = null;
      setRunningUI(false, 0);
      refreshQueues().catch(() => {});
    }
  };
  sseSource.onerror = () => {
    if (sseSource) {
      sseSource.close();
      sseSource = null;
    }
    refreshAnnotJobUI().catch(() => {});
  };
}

async function refreshAnnotJobUI() {
  try {
    const s = await api("/api/annotate/status");
    syncActiveAnnotJobIdsFromStatus(s);
    updateProgress(s);
    const runningJob = (s.jobs || []).find((j) => j.running);
    setRunningUI(
      annotateJobsStillRunning(s),
      s.running_count || (s.jobs || []).filter((j) => j.running).length,
      !!runningJob?.paused
    );
    if (annotateJobsStillRunning(s) && !sseSource) {
      const runningJob = (s.jobs || []).find((j) => j.running);
      startSSE(runningJob?.job_id || primaryAnnotJobId);
    }
  } catch {
    /* ignore */
  }
}

function setRunningUI(running, runningCount = running ? 1 : 0, paused = false) {
  batchRunning = !!running;
  const annotTask = getSelectedTabTask("annotate");
  const annotTaskRunning = annotTask && (annotTask.status === "running" || annotTask.status === "pending");
  $("btnStart").disabled = !!annotTaskRunning;
  $("btnStop").disabled = !running;
  $("btnPause").disabled = !running || paused;
  $("btnResume").disabled = !running || !paused;
  $("panelPending")?.classList.toggle("batch-running", running);
  if (running) setWorkflowStep(2);
  if (running && detectingOne) setDetectingUI(false);
  if (!running) {
    batchCurrentRelPath = "";
    renderQueueLists();
  }
  if ($("btnDetectOne") && !detectingOne) {
    $("btnDetectOne").disabled = false;
  }
  updateJumpCurrentBtn();
  const pt = $("progressText");
  if (pt && runningCount > 1 && batchRunning) {
    const base = pt.textContent.split(" · ")[0];
    pt.textContent = `${base} · 另有 ${runningCount - 1} 个并行标注任务（见左侧任务列表）`;
  }
}

function setDetectingUI(active, fileName = "") {
  detectingOne = active;
  const label = fileName || (selectedImage ? selectedImage.split("/").pop() : "");
  const baseMsg = label ? `正在检测 ${label}` : "AI 检测中";

  const btn = $("btnDetectOne");
  if (btn) {
    btn.disabled = active;
    btn.textContent = active ? "检测中…" : "AI 检测当前图";
    btn.classList.toggle("is-loading", active);
    btn.toggleAttribute("aria-busy", active);
  }

  ["btnEditorSave", "btnPrevImage", "btnNextImage"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    if (active) el.setAttribute("disabled", "disabled");
    else el.removeAttribute("disabled");
  });

  $("detectStatusBar")?.classList.toggle("hidden", !active);
  $("detectOverlay")?.classList.toggle("hidden", !active);
  if ($("detectOverlay")) {
    $("detectOverlay").setAttribute("aria-hidden", active ? "false" : "true");
  }

  clearInterval(detectElapsedTimer);
  detectElapsedTimer = null;

  const updateElapsed = (sec) => {
    const suffix = sec > 0 ? ` · 已等待 ${sec}s` : "";
    const statusText = `${baseMsg}…${suffix}`;
    if ($("detectStatusText")) $("detectStatusText").textContent = statusText;
    if ($("detectOverlayTitle")) $("detectOverlayTitle").textContent = baseMsg;
    if ($("detectOverlaySub")) {
      $("detectOverlaySub").textContent =
        sec > 0
          ? `视觉模型分析中，已等待 ${sec} 秒，请勿关闭页面`
          : "视觉模型分析可能需要数分钟，请耐心等待";
    }
  };

  if (active) {
    updateElapsed(0);
    const started = Date.now();
    detectElapsedTimer = setInterval(() => {
      updateElapsed(Math.floor((Date.now() - started) / 1000));
    }, 1000);
  }
}

async function detectOne() {
  const file = selectedImage;
  if (!file) return notify("请先从列表选择一张图片");
  if (detectingOne) return;

  setDetectingUI(true, file.split("/").pop());
  toast("AI 检测已开始，请耐心等待");
  appendLog(`检测单张: ${file} …`);
  setWorkflowStep(2);

  try {
    const r = await api("/api/detect/one", {
      method: "POST",
      body: JSON.stringify({ image: file, ...readAnnotPayload(getSelectedTabTask("annotate")) }),
    });
    if (r.skipped) {
      appendLog(`无有效目标: ${file}（可在编辑器手动添加框）`);
      toast("检测完成：未发现目标，可手动添加框");
      await loadEditorForImage(file, r.detection?.objects || [], false, { objectsAreFinal: true });
      setWorkflowStep(3);
    } else {
      const n = r.detection?.valid_object_count || 0;
      appendLog(`完成: ${file} — ${n} 个目标`);
      toast(`检测完成：${n} 个目标`);
      await loadEditorForImage(file, r.detection?.objects || [], false, { objectsAreFinal: true });
      setWorkflowStep(3);
    }
  } catch (e) {
    appendLog(`检测失败: ${file} — ${e.message}`);
    toast(`检测失败: ${e.message}`);
    throw e;
  } finally {
    setDetectingUI(false);
  }
}

async function startBatch() {
  await saveConfig(true);
  await refreshQueues();
  const draft = getSelectedTabTask("annotate");
  if (draft && (draft.status === "running" || draft.status === "pending")) {
    return notify("该任务正在标注中，请等待完成或先停止");
  }
  if (!(await confirmTaskRestartIfNeeded("annotate", draft))) return;
  if (draft && taskCanPersistSource(draft.status)) {
    await flushDraftWorkspaceToStore("annotate", draft);
    await persistDraftTaskMeta("annotate", draft.id).catch(() => {});
  }
  let targetImages = null;
  const prefix = (draft?.meta?.batch_prefix || "").trim();
  if (prefix) {
    targetImages = pendingImages.filter((p) => imageMatchesBatchPrefix(p, prefix));
    if (!targetImages.length) return notify(`批次前缀「${prefix}」下没有待标注图片`);
  }
  const batchCount = targetImages?.length ?? pendingImages.length;
  if (!batchCount) return notify("待标注列表为空，无需批量处理");
  const isFullPending = !targetImages;
  if (isFullPending && batchRunning) {
    return notify("已有批量标注正在处理全量待标注队列，请等待完成后再启动");
  }
  if (!confirm(`将对 ${batchCount} 张待标注图片执行 AI 批量标注，是否继续？`)) return;
  batchSuccessToastCount = 0;
  const parallel = batchRunning && !isFullPending;
  const clientTaskId = resolveClientTaskId("annotate", draft);
  if (!clientTaskId && draft) {
    return notify("当前任务状态不允许启动，请选择草稿或已结束的任务");
  }
  if (!parallel) {
    $("logBox").textContent = "";
    updateStats({ processed: 0, success: 0, skipped: 0 });
    $("progressBar").style.width = "0%";
  }
  const payloadBase = readAnnotPayload(draft);
  const body = { ...payloadBase, pending_only: !targetImages };
  if (targetImages) {
    body.images = targetImages;
    body.yolo_dataset_name = yoloDatasetForBatch(prefix, payloadBase.yolo_dataset_name);
  }
  if (clientTaskId) body.client_task_id = clientTaskId;
  const prevSnapshot = clientTaskId ? snapshotTaskForRollback(allTasksCache.find((t) => t.id === clientTaskId)) : null;
  if (clientTaskId) {
    promoteTaskToRunning("annotate", clientTaskId, {
      title: taskRunTitle("annotate", clientTaskId, `${batchCount} 张`),
      meta: { batch_prefix: prefix || undefined, display_title: getTaskDisplayTitle("annotate", clientTaskId, `${batchCount} 张`) },
      message: "启动中…",
    });
  }
  let r;
  try {
    r = await api("/api/annotate/start", {
      method: "POST",
      body: JSON.stringify(body),
    });
  } catch (e) {
    rollbackOptimisticRun("annotate", clientTaskId, prevSnapshot);
    throw e;
  }
  primaryAnnotJobId = r.job_id || primaryAnnotJobId;
  if (r.job_id) activeAnnotJobIds.add(r.job_id);
  appendLog(`开始批量标注 #${r.job_id || ""}: ${r.queue_total || pendingImages.length} 张`);
  setRunningUI(true, activeAnnotJobIds.size || 1);
  startSSE(r.job_id);
  toast(parallel ? "已启动新的并行标注任务" : "批量标注已开始");
  const annotTaskId =
    reconcileTaskIdAfterRun("annotate", clientTaskId, r.task_id) || (r.job_id ? `annot_${r.job_id}` : null);
  if (annotTaskId) {
    promoteTaskToRunning("annotate", annotTaskId, {
      title: taskRunTitle("annotate", annotTaskId, `${r.queue_total || batchCount} 张`),
      meta: {
        job_id: r.job_id,
        total: r.queue_total,
        batch_prefix: prefix || undefined,
        display_title: getTaskDisplayTitle("annotate", annotTaskId, `${r.queue_total || batchCount} 张`),
      },
      message: "运行中…",
    });
  }
}

async function restoreJobState() {
  try {
    const s = await api("/api/annotate/status");
    syncActiveAnnotJobIdsFromStatus(s);
    updateProgress(s);
    if (annotateJobsStillRunning(s) && !tabTaskSelected.annotate) {
      const runningTask = allTasksCache.find(
        (t) => t.kind === "annotate" && (t.status === "running" || t.status === "pending")
      );
      if (runningTask) await selectTabTask("annotate", runningTask).catch(() => {});
    }
    if (annotateJobsStillRunning(s)) {
      const runningJobs = (s.jobs || []).filter((j) => j.running);
      const runningJob = runningJobs[0];
      setRunningUI(true, s.running_count || activeAnnotJobIds.size || 1, !!runningJob?.paused);
      startSSE(runningJob?.job_id || primaryAnnotJobId);
    }
  } catch { /* ignore */ }
}

async function uploadFiles() {
  const input = $("uploadFiles");
  if (!input.files?.length) return notify("请选择文件");
  const fd = new FormData();
  for (const f of input.files) fd.append("files", f);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "上传失败");
  appendLog(`已上传 ${data.count} 个文件`);
  await refreshImages();
}

let videoExtracting = false;
let activeExtractCount = 0;
/** @type {Map<string, { abortController: AbortController, label: string, subdir: string }>} */
const produceExtractJobs = new Map();
let videoExtractElapsedTimer = null;
let produceNavRapid = false;
const VIDEO_FILE_RE = /\.(mp4|avi|mov|mkv|webm|m4v|flv|wmv)$/i;
const produceState = {
  subdir: "",
  offset: 0,
  limit: 48,
  total: 0,
  selectedRel: "",
  videoObjectUrl: null,
  images: [],
  imageIndex: -1,
  sources: [],
  selectedSourceKey: "",
  selectedSourceFile: null,
  selectedSourceRel: "",
  sourceScanError: "",
  allBatches: [],
  liveExtracting: false,
  liveExtractTaskId: null,
  liveFrameCount: 0,
  liveVideo: null,
  extractStartedAt: 0,
  extractAbortController: null,
  draftSources: {},
  draftFolderFiles: null,
};

function isProduceTabActive() {
  return !!document.querySelector("#tab-produce.panel.active");
}

function setProduceStep(step) {
  document.querySelectorAll(".produce-steps .step").forEach((el) => {
    const n = Number(el.dataset.step);
    el.classList.toggle("active", n === step);
    el.classList.toggle("done", n < step);
  });
}

function sourceItemKey(item, index) {
  return `${item.type}:${item.rel || item.name}:${index}`;
}

function showProduceSourceScanError(msg) {
  produceState.sourceScanError = msg || "";
  const el = $("produceSourceScanError");
  if (!el) return;
  if (msg) {
    el.textContent = msg;
    el.classList.remove("hidden");
  } else {
    el.textContent = "";
    el.classList.add("hidden");
  }
}

function defaultProduceSubdir(prefix, stem) {
  const ts = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  const safe = (stem || "batch").replace(/[^\w.-]/g, "_").replace(/_+/g, "_") || "batch";
  return `${prefix}/${safe}_${ts}`;
}

/** 批次路径统一写入 video_frames/ 或 produce_imports/，避免落在 input 根目录导致无法列表/删除 */
function normalizeProduceSubdir(subdir, { kind = "video_frames", stem = "batch" } = {}) {
  let s = (subdir || "").trim().replace(/^\/+|\/+$/g, "");
  const root = kind === "produce_imports" ? "produce_imports" : "video_frames";
  if (!s) return defaultProduceSubdir(root, stem);
  if (s === "video_frames" || s === "produce_imports") return defaultProduceSubdir(root, stem);
  if (s.startsWith("video_frames/") || s.startsWith("produce_imports/")) return s;
  const safe = s.replace(/[^\w\u4e00-\u9fff.-]/g, "_").replace(/_+/g, "_").replace(/^_|_$/g, "") || stem;
  return `${root}/${safe}`;
}

function ensureProduceSubdir(kind = "produce_imports", stem = "import") {
  let sub = ($("produceSubdir")?.value || "").trim();
  if (sub) return sub;
  sub = defaultProduceSubdir(kind, stem);
  if ($("produceSubdir")) $("produceSubdir").value = sub;
  return sub;
}

function updateVideoModeFields() {
  const mode = $("videoMode")?.value || "interval";
  $("videoIntervalWrap")?.classList.toggle("hidden", mode !== "interval");
  $("videoSecondsWrap")?.classList.toggle("hidden", mode !== "seconds");
}

function getVideoSourceMode() {
  return $("videoSourceMode")?.value || "file";
}

function updateVideoSourceMode() {
  const mode = getVideoSourceMode();
  $("videoFileWrap")?.classList.toggle("hidden", mode !== "file");
  $("videoFolderWrap")?.classList.toggle("hidden", mode !== "folder");
  $("videoServerDirWrap")?.classList.toggle("hidden", mode !== "server");
  if (mode !== "file") {
    clearProduceVideoPreview();
    if (!$("producePreviewStage")?.classList.contains("has-image")) {
      $("producePreviewEmpty")?.classList.remove("hidden");
    }
  } else {
    previewVideoFile($("videoFile")?.files?.[0]);
  }
  refreshProduceSourceList().catch(() => {});
}

function filterVideoFiles(fileList) {
  return Array.from(fileList || []).filter((f) => VIDEO_FILE_RE.test(f.name));
}

function getFolderNameFromFiles(files) {
  if (!files?.length) return "folder";
  const rel = files[0].webkitRelativePath || files[0].name;
  const parts = rel.split(/[/\\]/);
  return parts.length > 1 ? parts[0] : "folder";
}

function summarizeVideoFolder(files) {
  const videos = filterVideoFiles(files);
  const el = $("videoFolderSummary");
  if (!el) return videos;
  if (!files?.length) {
    el.textContent = "选择文件夹后将自动识别其中的视频文件";
    return videos;
  }
  const folderName = getFolderNameFromFiles(files);
  el.textContent = videos.length
    ? `文件夹「${folderName}」：共 ${videos.length} 个视频`
    : `文件夹「${folderName}」中未找到支持的视频格式`;
  return videos;
}

function getVideoExtractParams() {
  return {
    mode: $("videoMode")?.value || "interval",
    interval: String(Number($("videoInterval")?.value || 30)),
    seconds: String(Number($("videoSeconds")?.value || 1)),
    max_frames: String(Number($("videoMaxFrames")?.value || 0)),
    prefix: ($("videoPrefix")?.value || "frame").trim() || "frame",
    input_dir: ($("inputDir")?.value || "").trim(),
  };
}

function syncProduceExtractUiForSelectedTask() {
  const task = getSelectedTabTask("produce");
  const tid = task?.id;
  const job = tid ? produceExtractJobs.get(tid) : null;
  const bgCount = produceExtractJobs.size;

  if (job && produceState.liveExtractTaskId === tid) {
    setVideoExtractUI(true, job.label, { live: true, parallelMode: true });
    return;
  }
  if (bgCount > 0) {
    setVideoExtractUI(false, "", { backgroundExtractCount: bgCount });
    return;
  }
  setVideoExtractUI(false);
}

function setVideoExtractUI(active, message = "", options = {}) {
  const baseMsg = message || "正在切帧";
  const live = options.live ?? produceState.liveExtracting;
  const bgCount = options.backgroundExtractCount || 0;
  const btn = $("btnVideoExtract");
  const previewCard = document.querySelector(".produce-preview-viewer");
  const produceWorkspace = document.querySelector(".produce-workspace-main");

  if (btn) {
    btn.disabled = false;
    if (active) {
      btn.textContent = "切帧中… (可并行)";
      btn.classList.remove("is-loading");
      btn.classList.add("is-extract-active");
    } else {
      btn.textContent = "开始切帧";
      btn.classList.remove("is-loading", "is-extract-active");
    }
  }

  const showProgress = active || bgCount > 0;
  $("btnVideoExtractStop")?.classList.toggle("hidden", !active);

  ["btnProduceImportImages", "btnProduceImportZip", "btnProduceExport", "btnProduceExportCurrent", "btnProduceRefreshBatches", "btnProduceClearBatch", "btnProduceClearAll"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    if (active) el.setAttribute("disabled", "disabled");
    else el.removeAttribute("disabled");
  });

  $("videoExtractProgress")?.classList.toggle("hidden", !showProgress);
  $("videoExtractOverlay")?.classList.toggle("hidden", !active || live);
  previewCard?.classList.toggle("is-extracting", active && !live);
  previewCard?.classList.toggle("is-live-extracting", active && live);
  produceWorkspace?.classList.toggle("is-live-extracting", active && live);
  if ($("videoExtractOverlay")) {
    $("videoExtractOverlay").setAttribute("aria-hidden", active && !live ? "false" : "true");
  }

  if (!active && bgCount > 0 && $("videoExtractStatus")) {
    $("videoExtractStatus").textContent =
      bgCount === 1 ? "另有 1 个任务正在后台切帧，可在此任务继续点击「开始切帧」" : `${bgCount} 个任务正在后台切帧，可继续点击「开始切帧」`;
  }

  clearInterval(videoExtractElapsedTimer);
  videoExtractElapsedTimer = null;

  const updateElapsed = (sec) => {
    if (live) {
      updateVideoExtractLiveCount(
        produceState.liveFrameCount,
        produceState.liveVideo?.name,
        produceState.liveVideo?.index,
        produceState.liveVideo?.total,
        sec
      );
      return;
    }
    const suffix = sec > 0 ? ` · 已等待 ${sec}s` : "";
    const statusText = `${baseMsg}${baseMsg.endsWith("…") ? "" : "…"}${suffix}`;
    if ($("videoExtractStatus")) $("videoExtractStatus").textContent = statusText;
    if ($("videoExtractOverlayTitle")) $("videoExtractOverlayTitle").textContent = baseMsg.replace(/…$/, "");
    if ($("videoExtractOverlaySub")) {
      $("videoExtractOverlaySub").textContent =
        sec > 0
          ? `${baseMsg.replace(/…$/, "")}，已等待 ${sec} 秒，请勿关闭页面`
          : `${baseMsg.replace(/…$/, "")}，请耐心等待`;
    }
  };

  if (active) {
    if (options.live) produceState.extractStartedAt = Date.now();
    updateElapsed(0);
    $("videoExtractProgress")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    const started = produceState.extractStartedAt || Date.now();
    videoExtractElapsedTimer = setInterval(() => {
      updateElapsed(Math.floor((Date.now() - started) / 1000));
    }, 1000);
  } else {
    produceState.extractStartedAt = 0;
  }
}

function updateVideoExtractLiveCount(total, videoName, videoIndex, videoTotal, elapsedSec) {
  const count = total || 0;
  const sec =
    elapsedSec ?? (produceState.extractStartedAt ? Math.floor((Date.now() - produceState.extractStartedAt) / 1000) : 0);
  let msg = `已切出 ${count} 张`;
  if (videoName && videoTotal > 1) {
    msg += ` · 视频 ${videoIndex}/${videoTotal}：${videoName}`;
  } else if (videoName) {
    msg += ` · ${videoName}`;
  }
  if (sec > 0) msg += ` · 已等待 ${sec}s`;
  if ($("videoExtractStatus")) $("videoExtractStatus").textContent = msg;
  if ($("videoExtractOverlaySub")) $("videoExtractOverlaySub").textContent = msg;
}

function setVideoExtractProgress(active, text) {
  if (active) setVideoExtractUI(true, text || "正在切帧");
  else setVideoExtractUI(false);
}

function defaultBatchSubdir(folderName) {
  return defaultProduceSubdir("video_frames", `batch_${folderName}`);
}

function formatFileSize(bytes) {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function sourceTypeBadge(type) {
  if (type === "video") return "视频";
  if (type === "images") return "图片";
  if (type === "zip") return "Zip";
  return "文件";
}

function renderProduceListItem(ul, { name, path, meta, active, onClick, extraClass = "" }) {
  const li = document.createElement("li");
  li.title = [path, meta, name].filter(Boolean).join(" · ");
  if (extraClass) li.classList.add(extraClass);
  const pathLine = path ? `<span class="path">${escapeHtml(path)}</span>` : "";
  const metaLine = meta ? `<span class="path path-meta">${escapeHtml(meta)}</span>` : "";
  li.innerHTML = `<span class="name">${escapeHtml(name)}</span>${pathLine}${metaLine}`;
  if (active) li.classList.add("active");
  li.addEventListener("click", onClick);
  ul.appendChild(li);
  return li;
}

function renderProduceSourceList(items) {
  const ul = $("produceSourceList");
  if (!ul) return;
  const q = ($("produceSourceSearch")?.value || "").trim().toLowerCase();
  ul.innerHTML = "";
  const filtered = (items || []).filter((item) => {
    if (!q) return true;
    return `${item.name} ${item.meta || ""} ${item.type || ""} ${item.rel || ""}`.toLowerCase().includes(q);
  });
  const total = items?.length || 0;
  if ($("produceSourceCount")) {
    $("produceSourceCount").textContent = q && total ? `${filtered.length}/${total}` : String(total);
  }
  if (!filtered.length) {
    const empty = document.createElement("li");
    empty.className = "list-empty";
    empty.textContent = q ? "无匹配数据源" : "暂无数据源，请在顶栏选择视频或图片";
    ul.appendChild(empty);
    if (!total) setProduceStep(1);
    return;
  }
  filtered.forEach((item, index) => {
    const key = sourceItemKey(item, index);
    renderProduceListItem(ul, {
      name: item.name,
      path: item.rel || item.meta,
      meta: item.meta || sourceTypeBadge(item.type),
      active: produceState.selectedSourceKey === key,
      onClick: () => selectProduceSourceItem(item, key),
    });
  });
  if (total && !produceState.subdir && !produceState.liveExtracting) setProduceStep(1);
}

function selectProduceSourceItem(item, key) {
  produceState.selectedSourceKey = key;
  produceState.selectedSourceFile = item.file || null;
  produceState.selectedSourceRel = item.rel || "";
  renderProduceSourceList(produceState.sources);
  setProduceStep(1);
  if (item.type === "video") {
    if (item.file) {
      previewVideoFile(item.file);
      return;
    }
    if (item.rel) {
      previewVideoUrl(
        withQuery(`/files/input/${encodePathSegments(item.rel)}`, { input_dir: ($("inputDir")?.value || "").trim() }),
        item.name || item.rel
      );
      return;
    }
    previewVideoFile($("videoFile")?.files?.[0]);
    return;
  }
  if ($("producePreviewMeta")) {
    $("producePreviewMeta").textContent =
      item.type === "zip"
        ? `已选 Zip：${item.name} · 点击「导入 Zip」确认导入`
        : `已选 ${item.name} · 点击「导入图片」确认导入`;
  }
}

function previewVideoUrl(url, label = "视频预览") {
  const stage = $("producePreviewStage");
  const wrap = $("videoPreviewWrap");
  const video = $("videoPreview");
  const large = $("producePreviewLarge");
  if (!video || !stage || !url) return;
  clearProduceVideoPreview();
  if (produceState.videoObjectUrl) {
    URL.revokeObjectURL(produceState.videoObjectUrl);
    produceState.videoObjectUrl = null;
  }
  video.src = url;
  stage.classList.remove("has-image");
  stage.classList.add("has-video");
  $("producePreviewEmpty")?.classList.add("hidden");
  large?.classList.add("hidden");
  if (large) large.removeAttribute("src");
  wrap?.classList.remove("hidden");
  if ($("producePreviewLabel")) $("producePreviewLabel").textContent = label;
  if ($("producePreviewCount")) $("producePreviewCount").textContent = "视频";
  if ($("producePreviewMeta")) $("producePreviewMeta").textContent = `待切帧 · ${label}`;
  updateProduceNavButtons();
}

function renderProduceProcessedList(batches, activeSubdir = "") {
  const ul = $("produceProcessedList");
  if (!ul) return;
  const q = ($("produceProcessedSearch")?.value || "").trim().toLowerCase();
  ul.innerHTML = "";
  const filtered = (batches || []).filter((b) => {
    if (!q) return true;
    return b.subdir.toLowerCase().includes(q);
  });
  if ($("produceProcessedCount")) {
    const total = batches?.length || 0;
    $("produceProcessedCount").textContent = q && total ? `${filtered.length}/${total}` : String(total);
  }
  const inputRoot = ($("inputDir")?.value || "").trim();
  if (!filtered.length) {
    const empty = document.createElement("li");
    empty.className = "list-empty";
    empty.textContent = q ? "无匹配批次" : "暂无已处理数据";
    ul.appendChild(empty);
    return;
  }
  filtered.forEach((b) => {
    const fullPath = joinPath(inputRoot, b.subdir);
    renderProduceListItem(ul, {
      name: b.subdir,
      path: fullPath,
      meta: `${b.count} 张 · ${b.modified}`,
      active: b.subdir === activeSubdir,
      extraClass: "done-item",
      onClick: () => {
        document.querySelectorAll("#produceProcessedList li").forEach((el) => el.classList.remove("active"));
        loadProducePreview(b.subdir, 0).catch((e) => notify(e.message));
        setProduceStep(3);
      },
    });
  });
}

async function refreshProduceSourceList() {
  const mode = getVideoSourceMode();
  const items = [];
  const draft = getSelectedTabTask("produce");
  const localDraft = draft?.id ? produceState.draftSources[draft.id] : null;

  if (mode === "file") {
    const f =
      $("videoFile")?.files?.[0] ||
      produceState.selectedSourceFile ||
      (localDraft?.type === "file" ? localDraft.file : null);
    if (f) {
      items.push({
        type: "video",
        name: f.name,
        meta: formatFileSize(f.size),
        file: f,
      });
    }
  } else if (mode === "folder") {
    const allFiles =
      produceState.draftFolderFiles ||
      (localDraft?.type === "folder" ? localDraft.folderFiles : null) ||
      Array.from($("videoFolder")?.files || []);
    filterVideoFiles(allFiles).forEach((f) => {
      items.push({
        type: "video",
        name: f.webkitRelativePath || f.name,
        meta: formatFileSize(f.size),
        file: f,
      });
    });
  } else if (mode === "server") {
    const folderPath = ($("videoServerDir")?.value || "").trim();
    const params = new URLSearchParams({
      recursive: $("videoServerRecursive")?.checked ? "true" : "false",
    });
    const inputDir = ($("inputDir")?.value || "").trim();
    if (inputDir) params.set("input_dir", inputDir);
    if (folderPath) params.set("folder_path", folderPath);
    showProduceSourceScanError("");
    if (!folderPath) {
      showProduceSourceScanError("请填写服务器视频目录后刷新");
    } else {
      try {
        const r = await api(`/api/produce/sources?${params}`);
        (r.sources || []).forEach((s) => {
          items.push({ type: "video", name: s.name, meta: s.rel, rel: s.rel });
        });
      } catch (e) {
        showProduceSourceScanError(`扫描失败：${e.message}`);
      }
    }
  }

  const imgInput = $("produceImportImages");
  if (imgInput?.files?.length) {
    items.push({ type: "images", name: `已选 ${imgInput.files.length} 张图片`, meta: "待导入" });
  }
  const zipInput = $("produceImportZip");
  if (zipInput?.files?.[0]) {
    items.push({ type: "zip", name: zipInput.files[0].name, meta: formatFileSize(zipInput.files[0].size) });
  }

  if (draft?.meta?.source_type === "import" && draft.meta?.upload_count) {
    items.push({
      type: "images",
      name: `已导入 ${draft.meta.upload_count} 张图片`,
      meta: draft.meta.subdir || draft.meta.source_label || "批次",
    });
  } else if (localDraft?.type === "file" && !items.length) {
    items.push({
      type: "video",
      name: localDraft.label || localDraft.file?.name || "已选视频",
      meta: localDraft.file ? formatFileSize(localDraft.file.size) : "草稿",
      file: localDraft.file,
    });
  } else if (localDraft?.type === "folder" && !items.length && localDraft.videoCount) {
    items.push({
      type: "video",
      name: `文件夹「${localDraft.label}」`,
      meta: `${localDraft.videoCount} 个视频`,
    });
  }

  produceState.sources = items;
  if (!tabTaskSelected.produce) return;
  renderProduceSourceList(items);
}

function clearProduceVideoPreview() {
  const stage = $("producePreviewStage");
  const wrap = $("videoPreviewWrap");
  const video = $("videoPreview");
  stage?.classList.remove("has-video");
  wrap?.classList.add("hidden");
  if (video) {
    video.pause();
    video.removeAttribute("src");
  }
  if (produceState.videoObjectUrl) {
    URL.revokeObjectURL(produceState.videoObjectUrl);
    produceState.videoObjectUrl = null;
  }
}

function previewVideoFile(file) {
  const stage = $("producePreviewStage");
  const wrap = $("videoPreviewWrap");
  const video = $("videoPreview");
  const large = $("producePreviewLarge");
  if (!file || !video || !stage) {
    clearProduceVideoPreview();
    return;
  }
  if (produceState.videoObjectUrl) URL.revokeObjectURL(produceState.videoObjectUrl);
  produceState.videoObjectUrl = URL.createObjectURL(file);
  video.src = produceState.videoObjectUrl;
  stage.classList.remove("has-image");
  stage.classList.add("has-video");
  $("producePreviewEmpty")?.classList.add("hidden");
  large?.classList.add("hidden");
  if (large) large.removeAttribute("src");
  wrap?.classList.remove("hidden");
  if ($("producePreviewLabel")) {
    $("producePreviewLabel").textContent = file.name || "视频预览";
  }
  if ($("producePreviewCount")) {
    $("producePreviewCount").textContent = "视频";
  }
  if ($("producePreviewMeta")) {
    $("producePreviewMeta").textContent = `待切帧 · ${file.name || "视频"}`;
  }
  updateProduceNavButtons();
}

function showProduceLargePreview(img) {
  if (!img?.url) return;
  clearProduceVideoPreview();
  const large = $("producePreviewLarge");
  const stage = $("producePreviewStage");
  if (large) {
    large.src = cacheBust(img.url);
    large.classList.remove("hidden");
  }
  stage?.classList.add("has-image");
  $("producePreviewEmpty")?.classList.add("hidden");
  if ($("producePreviewLabel")) $("producePreviewLabel").textContent = img.name || "预览";
}

function selectProduceThumb(img, index) {
  produceState.selectedRel = img.rel;
  if (typeof index === "number") {
    produceState.imageIndex = index;
  } else {
    produceState.imageIndex = produceState.images.findIndex((i) => i.rel === img.rel);
  }
  document.querySelectorAll(".produce-thumb").forEach((el) => {
    el.classList.toggle("active", el.dataset.rel === img.rel);
  });
  clearProduceVideoPreview();
  const large = $("producePreviewLarge");
  const stage = $("producePreviewStage");
  if (large) {
    large.src = cacheBust(img.url);
    large.classList.remove("hidden");
  }
  stage?.classList.add("has-image");
  $("producePreviewEmpty")?.classList.add("hidden");
  if ($("producePreviewLabel")) {
    $("producePreviewLabel").textContent = img.name || "预览";
  }
  updateProduceNavButtons();
  setProduceStep(3);
  document.querySelector(`.produce-thumb[data-rel="${CSS.escape(img.rel)}"]`)?.scrollIntoView({
    behavior: produceNavRapid ? "auto" : "smooth",
    block: "nearest",
  });
}

function updateProduceNavButtons() {
  if ($("producePreviewStage")?.classList.contains("has-video")) {
    $("btnProducePrevImage")?.setAttribute("disabled", "disabled");
    $("btnProduceNextImage")?.setAttribute("disabled", "disabled");
    if ($("producePreviewNavHint")) {
      $("producePreviewNavHint").textContent = "视频";
    }
    return;
  }

  const total = produceState.liveExtracting
    ? produceState.liveFrameCount || produceState.images.length
    : produceState.total;
  const localIdx = produceState.imageIndex >= 0 ? produceState.imageIndex : 0;
  const globalIdx = produceState.liveExtracting ? localIdx : produceState.offset + localIdx;

  $("btnProducePrevImage")?.toggleAttribute("disabled", !total || globalIdx <= 0);
  $("btnProduceNextImage")?.toggleAttribute("disabled", !total || globalIdx >= total - 1);
  if ($("producePreviewNavHint")) {
    $("producePreviewNavHint").textContent = total ? `${globalIdx + 1} / ${total}` : "";
  }
}

async function navigateProduceImage(delta) {
  if (!produceState.images?.length) return;

  const total = produceState.liveExtracting
    ? produceState.liveFrameCount || produceState.images.length
    : produceState.total;
  if (!total) return;

  const localIdx = produceState.imageIndex >= 0 ? produceState.imageIndex : 0;
  const globalIdx = produceState.liveExtracting ? localIdx : produceState.offset + localIdx;
  const newGlobal = globalIdx + delta;
  if (newGlobal < 0 || newGlobal >= total) return;

  if (produceState.liveExtracting || (newGlobal >= produceState.offset && newGlobal < produceState.offset + produceState.images.length)) {
    const newLocal = produceState.liveExtracting ? newGlobal : newGlobal - produceState.offset;
    const img = produceState.images[newLocal];
    if (img) selectProduceThumb(img, newLocal);
    return;
  }

  const newOffset =
    delta > 0
      ? produceState.offset + produceState.limit
      : Math.max(0, produceState.offset - produceState.limit);
  await loadProducePreview(produceState.subdir, newOffset);
  if (!produceState.images.length) return;
  if (delta > 0) {
    selectProduceThumb(produceState.images[0], 0);
  } else {
    const last = produceState.images.length - 1;
    selectProduceThumb(produceState.images[last], last);
  }
}

function bindProduceNavHold(btn, delta) {
  if (!btn) return;
  const HOLD_DELAY = 400;
  const REPEAT_MS = 130;
  let holdTimer = null;
  let repeatTimer = null;
  let busy = false;
  let activePointer = null;

  const stop = () => {
    clearTimeout(holdTimer);
    clearInterval(repeatTimer);
    holdTimer = null;
    repeatTimer = null;
    produceNavRapid = false;
    btn.classList.remove("is-holding");
    activePointer = null;
  };

  const step = () => {
    if (btn.disabled) {
      stop();
      return;
    }
    if (busy) return;
    busy = true;
    navigateProduceImage(delta)
      .catch((e) => {
        stop();
        notify(e.message);
      })
      .finally(() => {
        busy = false;
      });
  };

  btn.addEventListener("pointerdown", (e) => {
    if (btn.disabled || e.button > 0) return;
    e.preventDefault();
    activePointer = e.pointerId;
    btn.setPointerCapture?.(e.pointerId);
    stop();
    btn.classList.add("is-holding");
    step();
    holdTimer = setTimeout(() => {
      produceNavRapid = true;
      repeatTimer = setInterval(step, REPEAT_MS);
    }, HOLD_DELAY);
  });

  const onRelease = (e) => {
    if (activePointer !== null && e.pointerId !== activePointer) return;
    try {
      btn.releasePointerCapture?.(e.pointerId);
    } catch {
      /* ignore */
    }
    stop();
  };

  btn.addEventListener("pointerup", onRelease);
  btn.addEventListener("pointercancel", onRelease);
  btn.addEventListener("lostpointercapture", stop);
}

function beginProduceLiveExtract(subdir, label = "") {
  produceState.liveExtracting = true;
  produceState.liveFrameCount = 0;
  produceState.liveVideo = null;
  produceState.subdir = subdir;
  produceState.selectedRel = "";
  produceState.images = [];
  produceState.imageIndex = -1;
  produceState.offset = 0;
  if ($("produceSubdir")) $("produceSubdir").value = subdir;

  const grid = $("producePreviewGrid");
  if (grid) {
    grid.innerHTML = '<div class="produce-preview-empty produce-preview-wait">等待首帧…</div>';
  }
  $("producePreviewStage")?.classList.remove("has-image", "has-video");
  $("producePreviewEmpty")?.classList.remove("hidden");
  if ($("producePreviewLarge")) $("producePreviewLarge").classList.add("hidden");
  clearProduceVideoPreview();

  $("producePreviewPager")?.classList.add("hidden");
  $("btnGoAnnot")?.classList.remove("hidden");
  setProduceStep(2);

  if ($("producePreviewLabel")) {
    $("producePreviewLabel").textContent = label ? `切帧中 · ${label}` : "切帧中…";
  }
  const meta = $("producePreviewMeta");
  if (meta) {
    meta.textContent = label
      ? `正在切帧 · 批次 ${subdir} · ${label}`
      : `正在切帧 · 批次 ${subdir} · 等待首帧…`;
  }
}

function appendProduceLiveFrame(ev) {
  const grid = $("producePreviewGrid");
  if (!grid) return;

  const waiting = grid.querySelector(".produce-preview-wait");
  if (waiting) waiting.remove();

  const img = { rel: ev.rel, name: ev.name, url: ev.url };
  produceState.images.push(img);
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "produce-thumb produce-thumb-new";
  btn.dataset.rel = img.rel;
  btn.innerHTML = `<img src="${escapeHtml(cacheBust(img.url))}" alt="${escapeHtml(img.name)}" /><span>${escapeHtml(img.name)}</span>`;
  btn.onclick = () => selectProduceThumb(img, produceState.images.length - 1);
  grid.appendChild(btn);
  requestAnimationFrame(() => btn.classList.remove("produce-thumb-new"));
  selectProduceThumb(img, produceState.images.length - 1);
  btn.scrollIntoView({ behavior: "smooth", block: "nearest" });

  produceState.liveFrameCount = ev.total || produceState.liveFrameCount + 1;
  produceState.subdir = ev.batch_subdir || ev.subdir || produceState.subdir;
  if ($("produceSubdir")) $("produceSubdir").value = produceState.subdir;

  const meta = $("producePreviewMeta");
  if (meta) {
    const videoPart = ev.video ? ` · 当前 ${ev.video}` : "";
    meta.textContent = `正在切帧 · 批次 ${produceState.subdir} · 已生成 ${produceState.liveFrameCount} 张${videoPart}`;
  }
  if ($("producePreviewCount")) {
    $("producePreviewCount").textContent = `${produceState.liveFrameCount} 张`;
  }

  updateVideoExtractLiveCount(
    produceState.liveFrameCount,
    produceState.liveVideo?.name || ev.video,
    produceState.liveVideo?.index,
    produceState.liveVideo?.total
  );
}

function finishProduceLiveExtract() {
  produceState.liveExtracting = false;
  document.querySelector(".produce-preview-viewer")?.classList.remove("is-live-extracting");
  document.querySelector(".produce-workspace-main")?.classList.remove("is-live-extracting");
}

function handleVideoExtractStreamEvent(ev, extractTaskId = null) {
  const isLiveJob = extractTaskId && extractTaskId === produceState.liveExtractTaskId;
  if (ev.type === "batch_start") {
    if (isLiveJob && !produceState.liveExtracting) {
      beginProduceLiveExtract(ev.subdir);
    } else if (isLiveJob) {
      produceState.subdir = ev.subdir;
      if ($("produceSubdir")) $("produceSubdir").value = ev.subdir;
    }
    return;
  }
  if (ev.type === "video_start") {
    if (isLiveJob && !produceState.liveExtracting) {
      beginProduceLiveExtract(ev.batch_subdir || ev.subdir, ev.video);
    }
    if (isLiveJob) {
      produceState.liveVideo = {
        name: ev.video,
        index: ev.video_index,
        total: ev.video_total,
      };
    }
    return;
  }
  if (ev.type === "frame") {
    if (isLiveJob) appendProduceLiveFrame(ev);
    return;
  }
  if (ev.type === "video_error") {
    toast(`视频 ${ev.video} 切帧失败：${ev.error}`);
  }
}

async function consumeVideoExtractStream(fd, signal, extractTaskId = null) {
  let activeTaskId = extractTaskId;
  const res = await fetch("/api/video/extract-stream", { method: "POST", body: fd, signal });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail || err);
    } catch {
      /* ignore */
    }
    throw new Error(detail || "切帧请求失败");
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error("浏览器不支持流式响应");

  const decoder = new TextDecoder();
  let buffer = "";
  let finalData = null;

  while (true) {
    if (signal?.aborted) {
      await reader.cancel().catch(() => {});
      throw new DOMException("切帧已取消", "AbortError");
    }
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";
    for (const chunk of chunks) {
      const line = chunk.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      const ev = JSON.parse(line.slice(5).trim());
      if (ev.type === "started" && ev.task_id) {
        const taskId = reconcileTaskIdAfterRun("produce", activeTaskId, ev.task_id) || ev.task_id;
        remapProduceExtractJob(activeTaskId, taskId);
        activeTaskId = taskId;
        promoteProduceTaskToRunning(taskId, ev.subdir);
        saveTabState();
      }
      if (ev.type === "error") throw new Error(ev.message || "切帧失败");
      handleVideoExtractStreamEvent(ev, activeTaskId);
      if (ev.type === "done") finalData = ev;
    }
  }

  if (!finalData) throw new Error("切帧未完成");
  return { data: finalData, taskId: activeTaskId };
}

function buildVideoExtractFormData(sourceMode, batchSubdir, extras = {}) {
  const params = getVideoExtractParams();
  const fd = new FormData();
  fd.append("source_mode", sourceMode);
  fd.append("subdir", batchSubdir);
  Object.entries(params).forEach(([k, v]) => fd.append(k, v));
  if (extras.clientTaskId) fd.append("client_task_id", extras.clientTaskId);

  if (sourceMode === "file" && extras.file) {
    fd.append("file", extras.file);
  } else if (sourceMode === "batch" && extras.videos?.length) {
    extras.videos.forEach((f) => fd.append("files", f, f.webkitRelativePath || f.name));
    fd.append("folder_name", extras.folderName || "batch");
  } else if (sourceMode === "server") {
    fd.append("folder_path", extras.folderPath || "");
    fd.append("recursive", extras.recursive ? "true" : "false");
    if (extras.videoRel) fd.append("video_rel", extras.videoRel);
  }
  return fd;
}

function resolveClientTaskId(kind, draft) {
  const task = draft || getSelectedTabTask(kind);
  if (!task || task.kind !== kind) return "";
  if (taskCanStartRun(task)) return task.id;
  return "";
}

function resolveProduceClientTaskId(draft) {
  const task = draft || getSelectedTabTask("produce");
  if (!task || task.kind !== "produce") return "";
  if (taskCanStartRun(task)) return task.id;
  return "";
}

function taskNeedsRestartConfirm(task) {
  if (!task?.id) return false;
  return ["completed", "failed", "stopped"].includes(task.status);
}

async function confirmTaskRestartIfNeeded(kind, task = getSelectedTabTask(kind)) {
  if (!taskNeedsRestartConfirm(task)) return true;
  const title = (task.title || "当前任务").slice(0, 48);
  const lastNote = task.message ? `\n上次记录：${task.message}` : "";
  return confirm(
    `任务「${title}」已有执行结果（${taskStatusLabel(task.status)}）。${lastNote}\n\n重新开始将覆盖该任务的状态与结果摘要，是否继续？`
  );
}

function resolveProduceExtractClientTaskId(draft) {
  return resolveProduceClientTaskId(draft);
}

function remapProduceExtractJob(fromId, toId) {
  if (!fromId || !toId || fromId === toId) return toId;
  const job = produceExtractJobs.get(fromId);
  if (job) {
    produceExtractJobs.delete(fromId);
    produceExtractJobs.set(toId, job);
  }
  if (produceState.liveExtractTaskId === fromId) {
    produceState.liveExtractTaskId = toId;
  }
  return toId;
}

function abortLocalProduceExtract(taskId) {
  if (!taskId) return false;
  const job = produceExtractJobs.get(taskId);
  if (job) {
    job.abortController.abort();
    return true;
  }
  for (const [key, entry] of produceExtractJobs.entries()) {
    if (key === taskId) {
      entry.abortController.abort();
      return true;
    }
  }
  return false;
}

function promoteTaskToRunning(kind, taskId, { title, meta = {}, message = "运行中…", progress = 0, status = "running" } = {}) {
  let task = allTasksCache.find((t) => t.id === taskId);
  const displayTitle = meta.display_title || task?.meta?.display_title || getTaskDisplayTitle(kind, task, "");
  if (displayTitle) meta = { ...meta, display_title: displayTitle };
  if (title && displayTitle && !title.includes(displayTitle)) {
    title = taskRunTitle(kind, { meta: { display_title: displayTitle }, title }, "");
  }
  if (task) {
    task.status = status;
    if (title) task.title = title;
    task.meta = { ...(task.meta || {}), ...meta };
    task.message = message;
    task.progress = progress;
  } else {
    task = {
      id: taskId,
      kind,
      status,
      title: title || taskId,
      meta,
      message,
      progress,
    };
    allTasksCache.unshift(task);
  }
  tabTaskSelected[kind] = taskId;
  hideDraftBanner(kind);
  renderTaskSidebar();
  return task;
}

/** 后端返回的 task_id 与客户端草稿 id 不一致时，移除多余的侧边栏条目 */
function reconcileTaskIdAfterRun(kind, clientTaskId, serverTaskId) {
  const taskId = serverTaskId || clientTaskId;
  if (!taskId) return null;
  if (clientTaskId && serverTaskId && clientTaskId !== serverTaskId) {
    const idx = allTasksCache.findIndex((t) => t.id === clientTaskId);
    if (idx >= 0) {
      allTasksCache.splice(idx, 1);
      if (tabTaskSelected[kind] === clientTaskId) tabTaskSelected[kind] = serverTaskId;
    }
  }
  return taskId;
}

function promoteProduceTaskToRunning(taskId, subdir) {
  const displayTitle = getProduceDisplayTitle(taskId, subdir);
  return promoteTaskToRunning("produce", taskId, {
    title: taskRunTitle("produce", taskId, subdir),
    meta: { subdir, display_title: displayTitle },
    message: "切帧中…",
  });
}

async function cancelVideoExtract() {
  const task = getSelectedTabTask("produce");
  const taskId = task?.id || produceState.liveExtractTaskId;
  if (!taskId) return;
  if (
    task?.status === "running" ||
    task?.status === "pending" ||
    produceExtractJobs.has(taskId)
  ) {
    await stopTaskById(taskId);
    return;
  }
  abortLocalProduceExtract(taskId);
  toast("切帧已取消");
}

async function loadProducePreview(subdir, offset = 0) {
  if (!subdir) return;
  produceState.subdir = subdir;
  produceState.offset = offset;
  if ($("produceSubdir")) $("produceSubdir").value = subdir;
  document.querySelectorAll("#produceProcessedList li").forEach((el) => {
    el.classList.toggle("active", el.title === subdir || el.querySelector(".path")?.textContent === subdir);
  });

  const params = new URLSearchParams({
    subdir,
    limit: String(produceState.limit),
    offset: String(offset),
  });
  const inputDir = ($("inputDir")?.value || "").trim();
  if (inputDir) params.set("input_dir", inputDir);

  const r = await api(`/api/produce/preview?${params}`);
  produceState.total = r.total || 0;
  produceState.images = r.images || [];

  const meta = $("producePreviewMeta");
  if (meta) {
    const from = r.total ? offset + 1 : 0;
    const to = Math.min(offset + (r.images?.length || 0), r.total);
    meta.textContent = r.total
      ? `批次 ${r.subdir}\n共 ${r.total} 张 · 显示 ${from}-${to}`
      : `批次 ${r.subdir} · 暂无图片`;
  }
  if ($("producePreviewLabel")) {
    const shortName = subdir.split("/").pop() || subdir;
    $("producePreviewLabel").textContent = r.total ? shortName : "未选择批次";
  }
  if ($("producePreviewCount")) {
    $("producePreviewCount").textContent = `${r.total || 0} 张`;
  }
  $("btnGoAnnot")?.classList.toggle("hidden", !r.total);
  $("btnProduceExport")?.toggleAttribute("disabled", !r.total);
  $("btnProduceExportCurrent")?.toggleAttribute("disabled", !r.total);
  if (r.total) setProduceStep(3);

  const grid = $("producePreviewGrid");
  if (!grid) return;
  grid.innerHTML = "";
  if (!r.images?.length) {
    grid.innerHTML = '<div class="produce-preview-empty">该批次暂无图片，请先导入或切帧</div>';
    $("producePreviewStage")?.classList.remove("has-image", "has-video");
    $("producePreviewEmpty")?.classList.remove("hidden");
    if ($("producePreviewLarge")) $("producePreviewLarge").classList.add("hidden");
    clearProduceVideoPreview();
    $("producePreviewPager")?.classList.add("hidden");
    return;
  }

  let first = true;
  produceState.images.forEach((img, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "produce-thumb";
    btn.dataset.rel = img.rel;
    btn.innerHTML = `<img src="${escapeHtml(cacheBust(img.url))}" alt="${escapeHtml(img.name)}" loading="lazy" /><span>${escapeHtml(img.name)}</span>`;
    btn.onclick = () => selectProduceThumb(img, idx);
    if (first || img.rel === produceState.selectedRel) {
      selectProduceThumb(img, idx);
      first = false;
    }
    grid.appendChild(btn);
  });

  const pages = Math.max(1, Math.ceil(r.total / produceState.limit));
  const page = Math.floor(offset / produceState.limit) + 1;
  const pager = $("producePreviewPager");
  if (r.total > produceState.limit) {
    pager?.classList.remove("hidden");
    if ($("producePreviewPagerText")) $("producePreviewPagerText").textContent = `${page} / ${pages}`;
    if ($("btnProducePrevPage")) $("btnProducePrevPage").disabled = offset <= 0;
    if ($("btnProduceNextPage")) $("btnProduceNextPage").disabled = offset + produceState.limit >= r.total;
  } else {
    pager?.classList.add("hidden");
  }
}

async function refreshProduceBatches(selectSubdir = "") {
  const inputDir = ($("inputDir")?.value || "").trim();
  const q = inputDir ? `?input_dir=${encodeURIComponent(inputDir)}` : "";
  const r = await api(`/api/produce/batches${q}`);
  const batches = r.batches || [];
  produceState.allBatches = batches;
  populateProduceBatchForTrain(batches);
  const produceTask = getSelectedTabTask("produce");
  const target = selectSubdir || produceState.subdir;
  renderProduceProcessedList(batches, target);
  if (!tabTaskSelected.produce || produceTask?.status === "draft") return;
  if (target && batches.some((b) => b.subdir === target)) {
    await loadProducePreview(target, 0);
  } else if (!batches.length) {
    produceState.subdir = "";
    if ($("producePreviewMeta")) $("producePreviewMeta").textContent = "";
    if ($("producePreviewLabel")) $("producePreviewLabel").textContent = "未选择批次";
    if ($("producePreviewCount")) $("producePreviewCount").textContent = "0 张";
    if ($("producePreviewGrid")) {
      $("producePreviewGrid").innerHTML = '<div class="produce-preview-empty">暂无已处理数据</div>';
    }
    $("producePreviewStage")?.classList.remove("has-image", "has-video");
    $("producePreviewEmpty")?.classList.remove("hidden");
    if ($("producePreviewLarge")) $("producePreviewLarge").classList.add("hidden");
    clearProduceVideoPreview();
    $("producePreviewPager")?.classList.add("hidden");
    $("btnGoAnnot")?.classList.add("hidden");
  }
}

async function syncProduceDraftAfterImport(subdir, count, importKind = "images") {
  const task = getSelectedTabTask("produce");
  if (!task || !taskCanPersistSource(task.status)) return;
  Object.assign(task.meta || {}, {
    subdir,
    source_type: "import",
    upload_count: count,
    source_label: importKind === "zip" ? `Zip 导入 · ${count} 张` : `${count} 张图片`,
  });
  if ($("produceSubdir")) $("produceSubdir").value = subdir;
  await persistDraftTaskMeta("produce", task.id).catch(() => {});
}

async function importProduceImages() {
  const input = $("produceImportImages");
  if (!input?.files?.length) {
    input?.click();
    return;
  }
  const subdir = ensureProduceSubdir("produce_imports", "images");
  const fd = new FormData();
  fd.append("subdir", subdir);
  for (const f of input.files) fd.append("files", f);
  fd.append("input_dir", ($("inputDir")?.value || "").trim());
  const res = await fetch("/api/produce/import-images", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : "导入失败");
  }
  input.value = "";
  await syncProduceDraftAfterImport(subdir, data.count, "images");
  toast(`已导入 ${data.count} 张图片到 ${subdir}，可在待标注队列中搜索该批次`);
  setProduceStep(3);
  await refreshProduceSourceList();
  await refreshProduceBatches(subdir);
  await loadProducePreview(subdir, 0);
}

async function importProduceZip() {
  const input = $("produceImportZip");
  if (!input?.files?.length) {
    input?.click();
    return;
  }
  const stem = input.files[0].name.replace(/\.zip$/i, "") || "zip_import";
  const subdir = ensureProduceSubdir("produce_imports", stem);
  const fd = new FormData();
  fd.append("file", input.files[0]);
  fd.append("subdir", subdir);
  fd.append("input_dir", ($("inputDir")?.value || "").trim());
  const res = await fetch("/api/produce/import-zip", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : "导入失败");
  }
  input.value = "";
  await syncProduceDraftAfterImport(subdir, data.count, "zip");
  toast(`已从 Zip 导入 ${data.count} 张图片到 ${subdir}，可在待标注队列中搜索该批次`);
  setProduceStep(3);
  await refreshProduceSourceList();
  await refreshProduceBatches(subdir);
  await loadProducePreview(subdir, 0);
}

async function exportProduceBatch() {
  const subdir = produceState.subdir;
  if (!subdir) return notify("请先选择要导出的批次");
  const r = await api("/api/produce/export", {
    method: "POST",
    body: JSON.stringify({
      subdir,
      input_dir: ($("inputDir")?.value || "").trim() || undefined,
    }),
  });
  if (r.download_url) {
    const a = document.createElement("a");
    a.href = r.download_url;
    a.download = r.filename || "produce_export.zip";
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    toast(`已导出 ${r.count} 张图片`);
  } else {
    notify("导出文件生成失败，请检查输出目录权限");
  }
}

function exportProduceCurrent() {
  const idx = produceState.imageIndex >= 0 ? produceState.imageIndex : 0;
  const img = produceState.images[idx];
  if (!img?.url) return notify("请先在右侧选择一张图片");
  const a = document.createElement("a");
  a.href = `${img.url}${img.url.includes("?") ? "&" : "?"}t=${Date.now()}`;
  a.download = img.name || "frame.jpg";
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

async function goToAnnotWithBatch(subdir) {
  const batch = subdir || produceState.subdir;
  if (!batch) return notify("请先选择批次");

  document.querySelector('.tab[data-tab="annot"]')?.click();

  let task = getSelectedTabTask("annotate");
  if (!task) {
    task = allTasksCache.find((t) => t.kind === "annotate" && t.status === "draft");
    if (task) {
      await selectTabTask("annotate", task);
    } else {
      const uniqueTitle = ensureUniqueDisplayTitle("annotate", defaultTaskTitle("annotate"));
      const created = await api("/api/tasks/create", {
        method: "POST",
        body: JSON.stringify({
          kind: "annotate",
          title: uniqueTitle,
          status: "draft",
          meta: {
            annotate_scope: "batch",
            batch_prefix: batch.replace(/\\/g, "/").replace(/\/$/, ""),
            source_label: batch.split("/").pop() || batch,
            display_title: uniqueTitle,
          },
        }),
      });
      allTasksCache.unshift(created);
      await selectTabTask("annotate", created);
      task = created;
    }
  } else if (task && taskCanPersistSource(task.status)) {
    setTabWorkspaceGated("annotate", false);
    task.meta = { ...(task.meta || {}), annotate_scope: "batch", batch_prefix: batch.replace(/\\/g, "/").replace(/\/$/, "") };
    await persistDraftTaskMeta("annotate", task.id).catch(() => {});
  } else if (task && !taskCanStartRun(task)) {
    const uniqueTitle = ensureUniqueDisplayTitle("annotate", defaultTaskTitle("annotate"));
    const created = await api("/api/tasks/create", {
      method: "POST",
      body: JSON.stringify({
        kind: "annotate",
        title: uniqueTitle,
        status: "draft",
        meta: {
          annotate_scope: "batch",
          batch_prefix: batch.replace(/\\/g, "/").replace(/\/$/, ""),
          source_label: batch.split("/").pop() || batch,
          display_title: uniqueTitle,
        },
      }),
    });
    allTasksCache.unshift(created);
    await selectTabTask("annotate", created);
    task = created;
  }

  const batchPrefix = batch.replace(/\\/g, "/").replace(/\/$/, "");
  populatePendingBatchFilter();
  if ($("pendingBatchFilter")) {
    const sel = $("pendingBatchFilter");
    if ([...sel.options].some((o) => o.value === batchPrefix)) {
      sel.value = batchPrefix;
    } else if (batchPrefix) {
      const opt = document.createElement("option");
      opt.value = batchPrefix;
      opt.textContent = `${batchPrefix.split("/").pop() || batchPrefix}`;
      sel.appendChild(opt);
      sel.value = batchPrefix;
    }
    if (task?.status === "draft") {
      task.meta = { ...(task.meta || {}), annotate_scope: "batch", batch_prefix: batchPrefix };
      persistDraftTaskMeta("annotate", task.id).catch(() => {});
    }
  }
  if ($("pendingSearch")) $("pendingSearch").value = "";

  await refreshQueues();
  const match = pendingImages.find((p) => p.startsWith(batch + "/") || p === batch || p.startsWith(batchPrefix + "/"));
  if (match) {
    selectFromPending(match);
    toast(`已定位到批次 ${batch.split("/").pop()} 的待标注图片`);
  } else {
    renderQueueLists();
    notify(`批次「${batchPrefix.split("/").pop() || batchPrefix}」在待标注列表中暂无图片，请确认切帧已完成且路径正确`);
  }
}

function populateProduceBatchForTrain(batches) {
  const sel = $("produceBatchForTrain");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML = "";
  const empty = document.createElement("option");
  empty.value = "";
  empty.textContent = batches?.length ? "选择制作批次…" : "暂无制作批次";
  sel.appendChild(empty);
  (batches || []).forEach((b) => {
    const opt = document.createElement("option");
    opt.value = b.subdir;
    const shortName = b.subdir.split("/").pop() || b.subdir;
    opt.textContent = `${shortName} (${b.count} 张)`;
    sel.appendChild(opt);
  });
  if (prev && batches?.some((b) => b.subdir === prev)) sel.value = prev;
}

async function clearProduceBatch(all = false) {
  if (isProduceTaskExtracting(getSelectedTabTask("produce")?.id)) {
    return notify("当前任务正在切帧中，请稍候或先停止");
  }
  if (produceExtractJobs.size > 0 && !all) {
    return notify("有切帧任务正在后台运行，请先停止或等待完成");
  }
  const inputDir = ($("inputDir")?.value || "").trim() || undefined;
  if (all) {
    const count = produceState.allBatches?.length || 0;
    if (!count) return notify("暂无已处理批次");
    if (!confirm(`将永久删除全部 ${count} 个批次及其图片（不可恢复）。\n\n确定继续？`)) return;
    const r = await api("/api/produce/clear-batches", {
      method: "POST",
      body: JSON.stringify({ input_dir: inputDir }),
    });
    if (r.errors?.length) {
      notify(`部分批次删除失败：${r.errors.map((e) => e.error).join("；")}`);
    }
    toast(`已删除 ${r.count} 个批次`);
    await refreshProduceBatches("");
    return;
  }
  const subdir = produceState.subdir;
  if (!subdir) return notify("请先在列表中选择要清空的批次");
  const shortName = subdir.split("/").pop() || subdir;
  if (!confirm(`将永久删除批次「${shortName}」及其全部图片（不可恢复）。\n\n确定继续？`)) return;
  const r = await api("/api/produce/clear-batches", {
    method: "POST",
    body: JSON.stringify({ input_dir: inputDir, subdir }),
  });
  toast(`已删除批次 ${shortName}（${r.image_count || 0} 张）`);
  await refreshProduceBatches("");
}

function initVideoProduce() {
  $("videoMode")?.addEventListener("change", updateVideoModeFields);
  $("videoSourceMode")?.addEventListener("change", updateVideoSourceMode);
  $("videoFile")?.addEventListener("change", () => {
    const f = $("videoFile")?.files?.[0];
    previewVideoFile(f);
    if (f) produceState.selectedSourceFile = f;
    if (f && !($("produceSubdir")?.value || "").trim()) {
      const stem = f.name.replace(/\.[^.]+$/, "");
      $("produceSubdir").value = normalizeProduceSubdir("", { stem });
    }
    scheduleFlushCurrentDraft("produce");
    refreshProduceSourceList().catch(() => {});
  });
  $("videoFolder")?.addEventListener("change", () => {
    const files = $("videoFolder")?.files;
    const videos = summarizeVideoFolder(files);
    if (files?.length) produceState.draftFolderFiles = Array.from(files);
    if (videos.length && !($("produceSubdir")?.value || "").trim()) {
      const folderName = getFolderNameFromFiles(Array.from(files || []));
      $("produceSubdir").value = normalizeProduceSubdir("", { stem: `batch_${folderName}` });
    }
    scheduleFlushCurrentDraft("produce");
    refreshProduceSourceList().catch(() => {});
  });
  $("videoServerDir")?.addEventListener("change", () => {
    scheduleFlushCurrentDraft("produce");
    refreshProduceSourceList().catch(() => {});
  });
  $("videoServerRecursive")?.addEventListener("change", () => {
    scheduleFlushCurrentDraft("produce");
    refreshProduceSourceList().catch(() => {});
  });
  $("btnProduceRefreshSources")?.addEventListener("click", () =>
    refreshProduceSourceList().catch((e) => notify(e.message))
  );
  $("btnVideoExtract")?.addEventListener("click", () => extractVideo().catch((e) => notify(e.message)));
  $("btnVideoExtractStop")?.addEventListener("click", () => cancelVideoExtract().catch((e) => toast(e.message, { type: "error", ms: 4000 })));
  bindProduceNavHold($("btnProducePrevImage"), -1);
  bindProduceNavHold($("btnProduceNextImage"), 1);
  $("btnProduceImportImages")?.addEventListener("click", () =>
    importProduceImages().catch((e) => notify(e.message))
  );
  $("produceImportImages")?.addEventListener("change", () => {
    refreshProduceSourceList().catch((e) => notify(e.message));
  });
  $("btnProduceImportZip")?.addEventListener("click", () =>
    importProduceZip().catch((e) => notify(e.message))
  );
  $("produceImportZip")?.addEventListener("change", () => {
    refreshProduceSourceList().catch((e) => notify(e.message));
  });
  $("produceSourceSearch")?.addEventListener("input", () => renderProduceSourceList(produceState.sources || []));
  $("produceProcessedSearch")?.addEventListener("input", () => {
    refreshProduceBatches(produceState.subdir).catch(() => {});
  });
  $("btnProduceRefreshBatches")?.addEventListener("click", () => {
    refreshProduceBatches().catch((e) => notify(e.message));
    refreshProduceSourceList().catch(() => {});
  });
  $("btnProduceExport")?.addEventListener("click", () =>
    exportProduceBatch().catch((e) => notify(e.message))
  );
  $("btnProduceExportCurrent")?.addEventListener("click", () => exportProduceCurrent());
  $("btnProduceClearBatch")?.addEventListener("click", () =>
    clearProduceBatch(false).catch((e) => notify(e.message))
  );
  $("btnProduceClearAll")?.addEventListener("click", () =>
    clearProduceBatch(true).catch((e) => notify(e.message))
  );
  $("btnProducePrevPage")?.addEventListener("click", () => {
    if (!produceState.subdir || produceState.offset <= 0) return;
    loadProducePreview(produceState.subdir, Math.max(0, produceState.offset - produceState.limit)).catch(
      (e) => notify(e.message)
    );
  });
  $("btnProduceNextPage")?.addEventListener("click", () => {
    if (!produceState.subdir || produceState.offset + produceState.limit >= produceState.total) return;
    loadProducePreview(produceState.subdir, produceState.offset + produceState.limit).catch((e) =>
      notify(e.message)
    );
  });
  $("btnGoAnnot")?.addEventListener("click", () => {
    goToAnnotWithBatch(produceState.subdir).catch((e) => notify(e.message));
  });
  document.querySelector('.tab[data-tab="produce"]')?.addEventListener("click", () => {
    syncTabWorkspace("produce");
    syncProduceExtractUiForSelectedTask();
    const task = getSelectedTabTask("produce");
    if (!task || task.status === "draft") {
      if (task?.status === "draft") refreshProduceSourceList().catch(() => {});
      return;
    }
    refreshProduceBatches().catch(() => {});
    refreshProduceSourceList().catch(() => {});
  });
  document.querySelector('.tab[data-tab="train"]')?.addEventListener("click", () => {
    syncTabWorkspace("train");
    const task = getSelectedTabTask("train");
    if (!task || task.status === "draft") return;
    refreshProduceBatches().catch(() => {});
    trainConnectAndPrepare({ silent: true }).catch(() => {});
  });
  updateVideoModeFields();
  updateVideoSourceMode();
  refreshProduceSourceList().catch(() => {});
  bindConfigAutoSave();
}

async function extractVideo() {
  const draft = getSelectedTabTask("produce");
  if (!draft) return notify("请先在左侧「＋ 新建」并选择切帧任务");
  if (!(await confirmTaskRestartIfNeeded("produce", draft))) return;
  if (draft && taskCanPersistSource(draft.status)) {
    await flushDraftWorkspaceToStore("produce", draft);
    await persistDraftTaskMeta("produce", draft.id).catch(() => {});
  }
  if (draft?.meta?.source_type === "import") {
    return notify("当前任务为「导入图片」类型，请使用右侧「导入图片」或「导入 Zip」按钮");
  }
  const clientTaskId = resolveProduceClientTaskId(draft);
  if (clientTaskId && produceExtractJobs.has(clientTaskId)) {
    return notify("该任务正在切帧中，请等待完成或点击「停止切帧」");
  }
  if (draft && (draft.status === "running" || draft.status === "pending") && !produceExtractJobs.has(draft.id)) {
    return notify("该任务显示为运行中，请先停止或等待完成后再启动");
  }
  const sourceMode = getVideoSourceMode();
  const localDraft = draft?.id ? produceState.draftSources[draft.id] : null;
  let batchSubdir = normalizeProduceSubdir(draft?.meta?.subdir || $("produceSubdir")?.value || "", {
    stem: draft?.meta?.source_label?.replace(/\.[^.]+$/, "") || "batch",
  });
  if ($("produceSubdir")) $("produceSubdir").value = batchSubdir;
  let fd;
  let startLabel = "正在切帧";

  if (sourceMode === "file") {
    const file =
      $("videoFile")?.files?.[0] ||
      produceState.selectedSourceFile ||
      (localDraft?.type === "file" ? localDraft.file : null);
    if (!file) return notify("请选择视频文件");
    batchSubdir = batchSubdir || defaultProduceSubdir("video_frames", file.name.replace(/\.[^.]+$/, ""));
    startLabel = `正在切帧：${file.name}`;
    fd = buildVideoExtractFormData("file", batchSubdir, { file, clientTaskId });
  } else if (sourceMode === "folder") {
    const allFiles =
      produceState.draftFolderFiles ||
      (localDraft?.type === "folder" ? localDraft.folderFiles : null) ||
      Array.from($("videoFolder")?.files || []);
    let videos = filterVideoFiles(allFiles);
    if (produceState.selectedSourceFile) videos = [produceState.selectedSourceFile];
    if (!videos.length) return notify("所选文件夹中未找到支持的视频文件");
    const folderName = getFolderNameFromFiles(allFiles);
    batchSubdir = batchSubdir || defaultBatchSubdir(folderName);
    startLabel =
      videos.length === 1
        ? `正在切帧：${videos[0].webkitRelativePath || videos[0].name}`
        : `正在批量切帧：${videos.length} 个视频`;
    fd = buildVideoExtractFormData("batch", batchSubdir, { videos, folderName, clientTaskId });
  } else {
    const folderPath = ($("videoServerDir")?.value || "").trim();
    if (!folderPath) return notify("请填写服务器上的视频文件夹路径");
    const folderLabel = folderPath.split(/[/\\]/).filter(Boolean).pop() || "folder";
    batchSubdir = batchSubdir || defaultBatchSubdir(folderLabel);
    startLabel = produceState.selectedSourceRel
      ? `正在切帧：${produceState.selectedSourceRel.split("/").pop()}`
      : `正在扫描并切帧：${folderPath}`;
    fd = buildVideoExtractFormData("server", batchSubdir, {
      folderPath,
      recursive: $("videoServerRecursive")?.checked,
      videoRel: produceState.selectedSourceRel || "",
      clientTaskId,
    });
  }

  videoExtracting = true;
  activeExtractCount += 1;
  let extractTaskId = clientTaskId || `produce_run_${Date.now()}`;
  if (clientTaskId) {
    promoteProduceTaskToRunning(clientTaskId, batchSubdir);
  }
  const abortController = new AbortController();
  produceExtractJobs.set(extractTaskId, {
    abortController,
    label: startLabel,
    subdir: batchSubdir,
  });
  const useLivePreview = !produceState.liveExtractTaskId || produceState.liveExtractTaskId === extractTaskId;

  try {
    if (useLivePreview) {
      produceState.liveExtractTaskId = extractTaskId;
      beginProduceLiveExtract(batchSubdir, startLabel);
      setVideoExtractUI(true, startLabel, { live: true, parallelMode: true });
      toast("视频切帧已开始，可在左侧任务列表查看进度");
    } else {
      syncProduceExtractUiForSelectedTask();
      toast(`已在后台开始切帧：${startLabel.replace(/^正在切帧：?/, "")}`);
    }

    const streamResult = await consumeVideoExtractStream(fd, abortController.signal, extractTaskId);
    extractTaskId = streamResult.taskId || extractTaskId;
    const data = streamResult.data;
    const errHint = data.errors?.length ? `，${data.errors.length} 个失败` : "";
    if (data.video_count > 1) {
      toast(`批量切帧完成：${data.video_count} 个视频，共 ${data.total_frames} 张${errHint} · 已加入待标注`);
    } else {
      toast(`切帧完成：${data.total_frames || data.count} 张${errHint} · 已加入待标注`);
    }
    if (useLivePreview && produceState.liveExtractTaskId === extractTaskId) {
      if ($("produceSubdir")) $("produceSubdir").value = data.subdir || data.batch_subdir;
      finishProduceLiveExtract();
      setProduceStep(3);
      await refreshProduceBatches(data.subdir || data.batch_subdir);
      await loadProducePreview(data.subdir || data.batch_subdir, 0);
    } else if (getSelectedTabTask("produce")?.id === extractTaskId) {
      if ($("produceSubdir")) $("produceSubdir").value = data.subdir || data.batch_subdir;
      await refreshProduceBatches(data.subdir || data.batch_subdir);
    }
  } catch (e) {
    if (e.name === "AbortError" || String(e.message || "").includes("取消")) {
      toast("切帧已取消");
      if (extractTaskId) {
        promoteTaskToRunning("produce", extractTaskId, {
          message: "已停止",
          status: "stopped",
        });
      }
      return;
    }
    if (extractTaskId) {
      promoteTaskToRunning("produce", extractTaskId, {
        message: e.message || "切帧失败",
        status: "failed",
      });
    }
    throw e;
  } finally {
    videoExtracting = false;
    produceExtractJobs.delete(extractTaskId);
    activeExtractCount = Math.max(0, activeExtractCount - 1);
    if (produceState.liveExtractTaskId === extractTaskId) {
      produceState.liveExtractTaskId = null;
      finishProduceLiveExtract();
    }
    syncProduceExtractUiForSelectedTask();
  }
}

function formatTrainError(msg) {
  if (!msg) return "未知错误";
  const server = $("trainServer")?.value?.trim() || "未配置";
  if (/ConnectTimeout|timed out|Connection refused|Failed to establish|Max retries exceeded/i.test(msg)) {
    return `无法连接训练服务器 ${server}。请确认：① 训练服务已启动 ② IP/端口正确 ③ 运行 AIDOR 的机器能访问该地址（当前可能与训练机不在同一网段）`;
  }
  return msg;
}

function stopTrainPolling(jobId, reason) {
  if (jobId) {
    const st = trainPollTimers.get(jobId);
    if (st?.timer) clearInterval(st.timer);
    trainPollTimers.delete(jobId);
    if (reason && $("jobId")?.value?.trim() === jobId) {
      const log = $("trainLog");
      if (log) log.textContent += `\n${reason}\n`;
    }
    return;
  }
  trainPollTimers.forEach((st) => {
    if (st.timer) clearInterval(st.timer);
  });
  trainPollTimers.clear();
  if (reason) {
    const log = $("trainLog");
    if (log) log.textContent += `\n${reason}\n`;
  }
}

function updateTrainRunningUIFromPolls() {
  const anyRunning = trainPollTimers.size > 0;
  $("btnStopJob")?.classList.toggle("hidden", !anyRunning);
  $("btnTrainQuickStart")?.toggleAttribute("disabled", false);
  $("btnStartJob")?.toggleAttribute("disabled", false);
}

async function pollTrainLogsForJob(jobId, { focusUI = false } = {}) {
  if (!jobId) return;
  const state = trainPollTimers.get(jobId) || { offset: 0, failCount: 0, timer: null };
  try {
    const r = await api(`/api/train/jobs/logs?offset=${state.offset}`, {
      method: "POST",
      body: JSON.stringify(trainPayload({ job_id: jobId })),
    });
    state.failCount = 0;
    if (r.text && focusUI) {
      $("trainLog").textContent += r.text;
      $("trainLog").scrollTop = $("trainLog").scrollHeight;
    }
    if (typeof r.offset === "number") state.offset = r.offset;
    const st = await api("/api/train/jobs/status", {
      method: "POST",
      body: JSON.stringify(trainPayload({ job_id: jobId })),
    });
    if (focusUI) {
      updateTrainJobStatus(`Job 状态：${st.status || "unknown"}${st.progress != null ? ` · ${st.progress}%` : ""}`);
    }
    if (["completed", "succeeded", "failed", "cancelled", "stopped"].includes((st.status || "").toLowerCase())) {
      stopTrainPolling(jobId);
      removeTrainJobId(jobId);
      updateTrainRunningUIFromPolls();
    }
    trainPollTimers.set(jobId, state);
  } catch (e) {
    state.failCount = (state.failCount || 0) + 1;
    if (focusUI) {
      updateTrainConnBadge(false, "连接中断");
      updateTrainJobStatus("Job 状态：无法连接训练服务");
      const msg = formatTrainError(e.message);
      if (state.failCount === 1) {
        $("trainLog").textContent += `\n[错误] ${msg}\n`;
      }
      if (state.failCount >= TRAIN_POLL_MAX_FAIL) {
        stopTrainPolling(jobId, `[已停止轮询 ${jobId}] 连续 ${TRAIN_POLL_MAX_FAIL} 次连接失败`);
        updateTrainRunningUIFromPolls();
      }
    }
    trainPollTimers.set(jobId, state);
  }
}

function startTrainPolling(jobId, { focusUI = false } = {}) {
  if (!jobId || trainPollTimers.has(jobId)) return;
  rememberTrainJobId(jobId);
  if (focusUI) {
    if ($("jobId")) $("jobId").value = jobId;
    trainLogOffset = 0;
    trainPollFailCount = 0;
  }
  const state = { offset: 0, failCount: 0, timer: null };
  state.timer = setInterval(() => pollTrainLogsForJob(jobId, { focusUI }), 3000);
  trainPollTimers.set(jobId, state);
  pollTrainLogsForJob(jobId, { focusUI });
  updateTrainRunningUIFromPolls();
}

function setTrainStep(step) {
  document.querySelectorAll(".train-steps .step").forEach((el) => {
    const n = Number(el.dataset.step);
    el.classList.toggle("active", n === step);
    el.classList.toggle("done", n < step);
  });
}

function updateTrainRunningUI(isRunning) {
  if (trainPollTimers.size > 0) isRunning = true;
  $("btnStopJob")?.classList.toggle("hidden", !isRunning);
  $("btnTrainQuickStart")?.toggleAttribute("disabled", false);
  $("btnStartJob")?.toggleAttribute("disabled", false);
}

function isTrainStatusRunning(statusText) {
  const s = (statusText || "").toLowerCase();
  return ["running", "training", "启动中", "started", "pending", "queued"].some((k) => s.includes(k));
}

function updateTrainConnBadge(ok, text) {
  const el = $("trainConnBadge");
  if (!el) return;
  el.textContent = text || (ok ? "已连接" : "未检测连接");
  el.className = ok ? "pill pill-ok" : text ? "pill pill-warn" : "pill muted-pill";
}

function trainStatusPillClass(statusText) {
  const s = (statusText || "").toLowerCase();
  if (["running", "training", "启动中", "started", "pending"].some((k) => s.includes(k))) return "pill pill-warn";
  if (["completed", "success", "done", "已完成"].some((k) => s.includes(k))) return "pill pill-ok";
  if (["failed", "error", "cancelled", "stopped", "已删除", "无法"].some((k) => s.includes(k))) return "pill pill-danger";
  if (["已创建", "created"].some((k) => s.includes(k))) return "pill muted-pill";
  return "pill pill-warn";
}

function updateTrainJobStatus(text) {
  const el = $("trainJobStatus");
  if (el) el.textContent = text || "Job 状态：未知";
  const pill = $("trainJobStatusPill");
  if (pill) {
    const label = (text || "未启动").replace(/^Job 状态：/, "").split("·")[0].trim();
    pill.textContent = label || "未启动";
    pill.className = trainStatusPillClass(label);
  }
  updateTrainRunningUI(isTrainStatusRunning(text));
}

async function restoreTrainJobState() {
  if (!tabTaskSelected.train) {
    const runningTask = allTasksCache.find(
      (t) => t.kind === "train" && (t.status === "running" || t.status === "pending")
    );
    if (runningTask) await selectTabTask("train", runningTask).catch(() => {});
  }
  const stored = getStoredTrainJobIds();
  const selected = getSelectedTabTask("train");
  const focusId = resolveTrainJobId(selected) || localStorage.getItem(TRAIN_JOB_STORAGE_KEY) || "";
  const ids = [...new Set([focusId, ...stored].filter(Boolean))];
  if (!ids.length) return;
  if (focusId && $("jobId")) $("jobId").value = focusId;
  for (const jobId of ids) {
    const selected = getSelectedTabTask("train");
    const selectedJobId = resolveTrainJobId(selected);
    const isFocused = selectedJobId === jobId;
    try {
      const st = await api("/api/train/jobs/status", {
        method: "POST",
        body: JSON.stringify(trainPayload({ job_id: jobId })),
      });
      const status = (st.status || "unknown").toLowerCase();
      if (isFocused) {
        updateTrainJobStatus(`Job 状态：${st.status || "unknown"}${st.progress != null ? ` · ${st.progress}%` : ""}`);
      }
      if (!["completed", "succeeded", "failed", "cancelled", "stopped"].includes(status)) {
        if (isFocused) setTrainStep(3);
        startTrainPolling(jobId, { focusUI: isFocused });
      } else {
        removeTrainJobId(jobId);
      }
    } catch {
      if (isFocused) {
        updateTrainConnBadge(false, "连接失败");
        updateTrainJobStatus("Job 状态：无法连接训练服务（请检查服务器地址与网络）");
      }
    }
  }
}

async function deleteTrainJob() {
  const jobId = $("jobId").value.trim();
  if (!jobId) return notify("请填写 Job ID");
  if (!confirm(`确定删除 Job ${jobId}？`)) return;
  await api("/api/train/jobs/delete", { method: "POST", body: JSON.stringify(trainPayload({ job_id: jobId })) });
  stopTrainPolling(jobId);
  removeTrainJobId(jobId);
  allTasksCache.forEach((task) => {
    if (task.kind === "train" && (task.meta?.job_id === jobId || task.id === `train_${jobId}`)) {
      task.status = "stopped";
      task.message = "训练 Job 已删除";
    }
  });
  renderTaskSidebar();
  $("jobId").value = "";
  updateTrainJobStatus("Job 状态：已删除");
  if ($("datasetSelect")?.options?.length) setTrainStep(2);
  else setTrainStep(1);
  toast("训练 Job 已删除");
}

async function trainConnectAndPrepare({ silent = false, log = false } = {}) {
  const server = $("trainServer")?.value?.trim();
  if (!server) {
    const msg = "请先在「连接与高级设置」中填写训练服务器地址";
    if (!silent) notifyWarn(msg);
    throw new Error(msg);
  }
  try {
    const pingRes = await api("/api/train/ping", { method: "POST", body: JSON.stringify(trainPayload()) });
    if (log) $("trainLog").textContent = JSON.stringify(pingRes, null, 2);
    updateTrainConnBadge(true, "已连接");
    try {
      await api("/api/train/verify", { method: "POST", body: JSON.stringify(trainPayload()) });
      updateTrainConnBadge(true, "Key 已验证");
    } catch {
      updateTrainConnBadge(true, "已连接");
    }
    await refreshDatasets();
    if (!silent) toast("训练服务已连接");
  } catch (e) {
    updateTrainConnBadge(false, "连接失败");
    if (!silent) toast(formatTrainError(e.message), 5000);
    throw e;
  }
}

async function ensureTrainDataset() {
  if ($("datasetSelect")?.options?.length) return;
  toast("未找到 Dataset，正在自动创建…");
  await createDataset();
  if (!$("datasetSelect")?.options?.length) throw new Error("创建 Dataset 失败");
}

async function trainImportAndStart() {
  const btn = $("btnTrainQuickStart");
  if (btn?.disabled) return;
  setTrainQuickLoading(true, "正在连接并导入 YOLO…");
  try {
    await trainConnectAndPrepare();
    setTrainStep(2);
    await ensureTrainDataset();
    await importYolo();
    $("jobId").value = "";
    localStorage.removeItem(TRAIN_JOB_STORAGE_KEY);
    await startJob();
    setTrainStep(3);
    toast("已导入 YOLO 并开始训练");
  } finally {
    setTrainQuickLoading(false);
  }
}

async function trainPing() {
  await trainConnectAndPrepare({ log: true });
}

async function trainVerify() {
  await trainConnectAndPrepare({ log: true });
}

async function refreshDatasets() {
  const list = await api("/api/train/datasets", { method: "POST", body: JSON.stringify(trainPayload()) });
  const sel = $("datasetSelect");
  sel.innerHTML = "";
  (list || []).forEach(d => {
    const opt = document.createElement("option");
    opt.value = d.id;
    opt.textContent = `${d.name} (${d.id.slice(0, 8)}…)`;
    sel.appendChild(opt);
  });
  if ((list || []).length) setTrainStep(2);
}

async function createDataset() {
  const namesRaw = $("newDsNames").value.trim();
  const names = namesRaw ? namesRaw.split(/[,，]/).map(s => s.trim()).filter(Boolean) : undefined;
  const r = await api("/api/train/datasets/create", {
    method: "POST",
    body: JSON.stringify(trainPayload({
      name: $("newDsName").value.trim() || "example",
      task: "detect",
      names: names || readAnnotPayload(getSelectedTabTask("annotate")).categories,
    })),
  });
  $("trainLog").textContent = JSON.stringify(r, null, 2);
  await refreshDatasets();
  setTrainStep(2);
}

async function importYolo() {
  const dsId = $("datasetSelect").value;
  if (!dsId) return notify("请选择 dataset");
  const trainTask = getSelectedTabTask("train");
  const draftZip = trainTask?.id ? taskDraftLocalFiles.train[trainTask.id]?.file : null;
  if (draftZip && trainTask?.meta?.train_source_type === "upload") {
    const fd = new FormData();
    fd.append("file", draftZip);
    fd.append("dataset_id", dsId);
    fd.append("server", $("trainServer")?.value?.trim() || "");
    fd.append("token", $("trainToken")?.value || "");
    const res = await fetch("/api/train/datasets/import-yolo-upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "YOLO Zip 导入失败");
    $("trainLog").textContent = JSON.stringify(data, null, 2);
    setTrainStep(2);
    return;
  }
  const r = await api("/api/train/datasets/import-yolo", {
    method: "POST",
    body: JSON.stringify(trainPayload({ dataset_id: dsId, dataset_name: $("yoloName").value.trim() || "example" })),
  });
  $("trainLog").textContent = JSON.stringify(r, null, 2);
  setTrainStep(2);
}

async function createJob() {
  const dsId = $("datasetSelect").value;
  if (!dsId) return notify("请选择 dataset");
  const r = await api("/api/train/jobs/create", {
    method: "POST",
    body: JSON.stringify(trainPayload({
      dataset_id: dsId,
      model: $("jobModel").value.trim(),
      output_dir: $("jobOut").value.trim(),
      epochs: Number($("jobEpochs").value || 5),
      batch: Number($("jobBatch").value || 8),
      imgsz: Number($("jobImgsz").value || 640),
      yolo: { workers: 0, patience: 50 },
    })),
  });
  $("jobId").value = r.id || "";
  if (r.id) rememberTrainJobId(r.id);
  updateTrainJobStatus("Job 状态：已创建");
  $("trainLog").textContent = JSON.stringify(r, null, 2);
  setTrainStep(3);
}

async function startJob() {
  await trainConnectAndPrepare({ silent: true });
  if (!$("datasetSelect")?.value) await ensureTrainDataset();
  let jobId = $("jobId").value.trim();
  if (!jobId) {
    await createJob();
    jobId = $("jobId").value.trim();
  }
  if (!jobId) return;
  const draft = getSelectedTabTask("train");
  if (!(await confirmTaskRestartIfNeeded("train", draft))) return;
  if (draft && taskCanPersistSource(draft.status)) {
    await flushDraftWorkspaceToStore("train", draft);
    await persistDraftTaskMeta("train", draft.id).catch(() => {});
  }
  const clientTaskId = resolveClientTaskId("train", draft);
  const prevSnapshot = clientTaskId ? snapshotTaskForRollback(allTasksCache.find((t) => t.id === clientTaskId)) : null;
  if (clientTaskId) {
    promoteTaskToRunning("train", clientTaskId, {
      title: taskRunTitle("train", clientTaskId, `Job ${jobId.slice(0, 8)}…`),
      meta: { job_id: jobId, display_title: getTaskDisplayTitle("train", clientTaskId, `Job ${jobId.slice(0, 8)}…`) },
      message: "启动中…",
    });
  }
  if (!trainPollTimers.has(jobId)) {
    $("trainLog").textContent = "";
  }
  let result;
  try {
    result = await api("/api/train/jobs/start", {
      method: "POST",
      body: JSON.stringify(trainPayload({ job_id: jobId, client_task_id: clientTaskId || undefined })),
    });
  } catch (e) {
    rollbackOptimisticRun("train", clientTaskId, prevSnapshot);
    throw e;
  }
  const taskId = reconcileTaskIdAfterRun("train", clientTaskId, result.task_id) || `train_${jobId}`;
  updateTrainJobStatus("Job 状态：启动中…");
  startTrainPolling(jobId, { focusUI: true });
  promoteTaskToRunning("train", taskId, {
    title: taskRunTitle("train", taskId, `Job ${jobId.slice(0, 8)}…`),
    meta: { job_id: jobId, display_title: getTaskDisplayTitle("train", taskId, `Job ${jobId.slice(0, 8)}…`) },
    message: "启动中…",
  });
  toast(trainPollTimers.size > 1 ? "已启动新的并行训练任务" : "训练已开始");
}

async function stopJob() {
  const task = getSelectedTabTask("train");
  const jobId = resolveTrainJobId(task);
  if (!jobId) return notify("没有可停止的训练 Job");
  await api("/api/train/jobs/stop", { method: "POST", body: JSON.stringify(trainPayload({ job_id: jobId })) });
  if (task?.id) {
    const local = allTasksCache.find((t) => t.id === task.id);
    if (local) {
      local.status = "stopped";
      local.message = "已请求停止训练";
      renderTaskSidebar();
    }
  }
  stopTrainPolling(jobId);
  updateTrainJobStatus("Job 状态：已停止");
  updateTrainRunningUIFromPolls();
  toast("已请求停止训练");
}

function inferFormPayload() {
  const model = ($("inferModel")?.value || $("jobModel")?.value || "").trim();
  return {
    model,
    server: $("trainServer")?.value?.trim() || "",
    token: $("trainToken")?.value || "",
    imgsz: Number($("inferImgsz")?.value || 640),
    conf: Number($("inferConf")?.value || 0.25),
  };
}

function setInferMode(mode) {
  inferState.mode = mode === "video" ? "video" : "image";
  document.querySelectorAll(".test-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.inferMode === inferState.mode);
  });
  $("inferImageWrap")?.classList.toggle("hidden", inferState.mode !== "image");
  $("inferVideoWrap")?.classList.toggle("hidden", inferState.mode !== "video");
  if (inferState.mode !== "video" || !inferState.frames.length) {
    $("inferVideoNav")?.classList.add("hidden");
  }
  scheduleFlushCurrentDraft("infer");
}

function showInferPreview(url, metaText) {
  const img = $("inferPreviewImage");
  const empty = $("inferPreviewEmpty");
  if (!img) return;
  if (url) {
    img.src = cacheBust(url);
    img.classList.remove("hidden");
    empty?.classList.add("hidden");
  } else {
    img.src = "";
    img.classList.add("hidden");
    empty?.classList.remove("hidden");
  }
  if ($("inferPreviewMeta") && metaText) $("inferPreviewMeta").textContent = metaText;
}

function renderInferVideoFrame() {
  const fr = inferState.frames[inferState.frameIndex];
  if (!fr?.preview_url) return;
  showInferPreview(
    fr.preview_url,
    `帧 ${fr.frame_index} · ${fr.time_sec}s · ${fr.detection_count} 个目标`
  );
}

async function runInferTest() {
  const p = inferFormPayload();
  if (!p.model) return notify("请填写模型路径（远端 .pt 文件）");
  if (!p.server) return notify("请先在「模型训练 → 连接与高级设置」中配置训练服务器与 API Key");

  const isVideo = inferState.mode === "video";
  const draft = getSelectedTabTask("infer");
  if (!(await confirmTaskRestartIfNeeded("infer", draft))) return;
  if (draft && taskCanPersistSource(draft.status)) {
    await flushDraftWorkspaceToStore("infer", draft);
    await persistDraftTaskMeta("infer", draft.id).catch(() => {});
  }
  const clientTaskId = resolveClientTaskId("infer", draft);
  const testFile = resolveInferTestFile();
  if (!testFile) return notify(isVideo ? "请选择视频文件" : "请选择图片");

  if (clientTaskId) {
    promoteTaskToRunning("infer", clientTaskId, {
      title: taskRunTitle("infer", clientTaskId, testFile.name),
      meta: { infer_mode: isVideo ? "video" : "image", source_label: testFile.name },
      message: "推理中…",
    });
  }

  const btn = $("btnRunInferTest");
  if (btn) btn.disabled = true;
  const pill = $("inferStatusPill");
  if (pill) {
    pill.textContent = "推理中…";
    pill.className = "pill pill-warn";
  }
  if ($("inferTestStatus")) {
    $("inferTestStatus").textContent = isVideo ? "正在抽帧并逐帧推理，请稍候…" : "正在调用远端模型推理…";
  }
  setInferTestOverlay(true, isVideo ? "视频推理中…" : "图片推理中…");

  const fd = new FormData();
  fd.append("file", testFile);
  fd.append("model", p.model);
  fd.append("server", p.server);
  fd.append("token", p.token);
  fd.append("imgsz", String(p.imgsz));
  fd.append("conf", String(p.conf));
  if (clientTaskId) fd.append("client_task_id", clientTaskId);

  try {
    let data;
    if (isVideo) {
      fd.append("interval", String($("inferVideoInterval")?.value || 30));
      fd.append("max_frames", String($("inferVideoMaxFrames")?.value || 20));
      const res = await fetch("/api/infer/test-video", { method: "POST", body: fd });
      data = await res.json();
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "视频推理失败");
      inferState.frames = data.frames || [];
      inferState.frameIndex = 0;
      if (inferState.frames.length) {
        $("inferVideoNav")?.classList.remove("hidden");
        renderInferVideoFrame();
      } else {
        showInferPreview("", "");
      }
      const avg = data.sampled_frames ? (data.total_detections / data.sampled_frames).toFixed(1) : "0";
      if ($("inferSummary")) {
        $("inferSummary").textContent =
          `视频 ${data.video_name} · 采样 ${data.sampled_frames} 帧 · 共 ${data.total_detections} 个检测 · 平均 ${avg} 个/帧`;
      }
      if (pill) {
        pill.textContent = data.total_detections > 0 ? "有检出" : "无检出";
        pill.className = data.total_detections > 0 ? "pill pill-ok" : "pill pill-warn";
      }
      if ($("inferTestStatus")) $("inferTestStatus").textContent = "测试完成，用 ‹ › 浏览各帧";
    } else {
      const res = await fetch("/api/infer/test-image", { method: "POST", body: fd });
      data = await res.json();
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "推理失败");
      inferState.frames = [];
      $("inferVideoNav")?.classList.add("hidden");
      showInferPreview(data.preview_url, `${data.detection_count} 个目标`);
      const labels = (data.objects || []).map((o) => o.label).filter(Boolean);
      if ($("inferSummary")) {
        $("inferSummary").textContent = data.detection_count
          ? `检出 ${data.detection_count} 个：${labels.join("、")}`
          : "未检出目标，可尝试降低 conf 或确认模型路径";
      }
      if (pill) {
        pill.textContent = data.detection_count > 0 ? "有检出" : "无检出";
        pill.className = data.detection_count > 0 ? "pill pill-ok" : "pill pill-warn";
      }
      if ($("inferTestStatus")) $("inferTestStatus").textContent = "测试完成";
    }
    toast("模型测试完成");
    const inferTaskId = reconcileTaskIdAfterRun("infer", clientTaskId, data?.task_id);
    if (inferTaskId) {
      inferResultsByTask.set(inferTaskId, data);
      const inferMeta = {
        mode: isVideo ? "video" : "image",
        infer_mode: isVideo ? "video" : "image",
        preview_url: data.preview_url || data.frames?.[0]?.preview_url,
        frames: data.frames,
        detection_count: data.detection_count,
        run_id: data.run_id,
        source_label: testFile.name,
      };
      const inferFallback = isVideo ? data.video_name || testFile.name : testFile.name;
      const inferMessage = isVideo
        ? `采样 ${data.sampled_frames} 帧 · ${data.total_detections} 个检测`
        : `${data.detection_count} 个目标`;
      promoteTaskToRunning("infer", inferTaskId, {
        title: taskRunTitle("infer", inferTaskId, inferFallback),
        meta: inferMeta,
        message: inferMessage,
        progress: 100,
        status: "completed",
      });
    }
  } catch (e) {
    if (clientTaskId) {
      promoteTaskToRunning("infer", clientTaskId, {
        message: e.message || "推理失败",
        status: "failed",
      });
    }
    if (pill) {
      pill.textContent = "失败";
      pill.className = "pill pill-danger";
    }
    if ($("inferTestStatus")) $("inferTestStatus").textContent = e.message;
    toast(formatTrainError(e.message), { type: "error", ms: 5000 });
  } finally {
    setInferTestOverlay(false);
    if (btn) btn.disabled = false;
  }
}

function initInferTest() {
  document.querySelectorAll(".test-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setInferMode(btn.dataset.inferMode || "image"));
  });
  $("inferVideoFile")?.addEventListener("change", () => scheduleFlushCurrentDraft("infer"));
  $("inferImageFile")?.addEventListener("change", () => scheduleFlushCurrentDraft("infer"));
  $("btnRunInferTest")?.addEventListener("click", () => runInferTest().catch(() => {}));
  $("btnInferPrevFrame")?.addEventListener("click", () => {
    if (!inferState.frames.length) return;
    inferState.frameIndex = (inferState.frameIndex - 1 + inferState.frames.length) % inferState.frames.length;
    renderInferVideoFrame();
  });
  $("btnInferNextFrame")?.addEventListener("click", () => {
    if (!inferState.frames.length) return;
    inferState.frameIndex = (inferState.frameIndex + 1) % inferState.frames.length;
    renderInferVideoFrame();
  });
  document.querySelector('.tab[data-tab="test"]')?.addEventListener("click", () => {
    if ($("inferModel") && !$("inferModel").value.trim() && $("jobModel")?.value) {
      $("inferModel").value = $("jobModel").value;
    }
  });
}

function readAutomationPrefsPayload() {
  const steps = [];
  if ($("autoStepProduce")?.checked) steps.push("produce");
  if ($("autoStepAnnotate")?.checked) steps.push("annotate");
  if ($("autoStepTrain")?.checked) steps.push("train");
  if ($("autoStepTest")?.checked) steps.push("test");
  return {
    steps,
    produce_subdir: ($("autoProduceSubdir")?.value || "").trim(),
    produce_interval: Number($("autoProduceInterval")?.value || 30),
    produce_max_frames: Number($("autoProduceMaxFrames")?.value || 0),
    annotate_batch_prefix: ($("autoAnnotBatchPrefix")?.value || "").trim(),
    train_epochs: Number($("autoTrainEpochs")?.value || 5),
    train_batch: Number($("autoTrainBatch")?.value || 8),
    train_imgsz: Number($("autoTrainImgsz")?.value || 640),
    train_dataset_name: ($("autoTrainDataset")?.value || "example").trim(),
    wait_train_complete: !!$("autoWaitTrain")?.checked,
    test_conf: Number($("autoTestConf")?.value || 0.25),
    test_imgsz: Number($("autoTestImgsz")?.value || 640),
  };
}

function readAutomationRunConfig() {
  const prefs = readAutomationPrefsPayload();
  return {
    ...prefs,
    input_dir: ($("inputDir")?.value || "").trim(),
    output_dir: ($("outputDir")?.value || "").trim(),
    produce_mode: "interval",
    yolo_dataset_name: ($("yoloName")?.value || "example").trim(),
    train_server: ($("trainServer")?.value || "").trim(),
    train_token: $("trainToken")?.value || "",
    train_model: ($("inferModel")?.value || $("jobModel")?.value || "").trim(),
    train_out: ($("jobOut")?.value || "").trim(),
  };
}

function loadAutomationPrefs() {
  let ls = {};
  try {
    ls = JSON.parse(localStorage.getItem(AUTO_STORAGE_KEY) || "{}");
  } catch {
    ls = {};
  }
  const a = { ...(config.app?.automation || {}), ...ls };
  const steps = a.steps || ["produce", "annotate", "train"];
  if ($("autoStepProduce")) $("autoStepProduce").checked = steps.includes("produce");
  if ($("autoStepAnnotate")) $("autoStepAnnotate").checked = steps.includes("annotate");
  if ($("autoStepTrain")) $("autoStepTrain").checked = steps.includes("train");
  if ($("autoStepTest")) $("autoStepTest").checked = steps.includes("test");
  if ($("autoProduceSubdir")) $("autoProduceSubdir").value = a.produce_subdir || "";
  if ($("autoProduceInterval")) $("autoProduceInterval").value = a.produce_interval ?? 30;
  if ($("autoProduceMaxFrames")) $("autoProduceMaxFrames").value = a.produce_max_frames ?? 0;
  if ($("autoAnnotBatchPrefix")) $("autoAnnotBatchPrefix").value = a.annotate_batch_prefix || "";
  if ($("autoTrainEpochs")) $("autoTrainEpochs").value = a.train_epochs ?? 5;
  if ($("autoTrainBatch")) $("autoTrainBatch").value = a.train_batch ?? 8;
  if ($("autoTrainImgsz")) $("autoTrainImgsz").value = a.train_imgsz ?? 640;
  if ($("autoTrainDataset")) $("autoTrainDataset").value = a.train_dataset_name || "example";
  if ($("autoWaitTrain")) $("autoWaitTrain").checked = a.wait_train_complete !== false;
  if ($("autoTestConf")) $("autoTestConf").value = a.test_conf ?? 0.25;
  if ($("autoTestImgsz")) $("autoTestImgsz").value = a.test_imgsz ?? 640;
  syncAutomationStepPanels();
}

function syncAutomationStepPanels() {
  document.querySelectorAll(".auto-step-params").forEach((panel) => {
    const id = panel.dataset.for;
    const cb = id ? $(id) : null;
    panel.classList.toggle("is-disabled", !cb?.checked);
  });
}

function appendAutoLog(msg, level = "info") {
  const box = $("autoLog");
  if (!box) return;
  const prefix = level === "error" ? "❌ " : level === "warn" ? "⚠ " : level === "done" ? "✓ " : "· ";
  box.textContent += `${prefix}${msg}\n`;
  box.scrollTop = box.scrollHeight;
}

function showAutoPreview(url) {
  const wrap = $("autoPreviewWrap");
  const img = $("autoPreviewImage");
  if (!wrap || !img || !url) return;
  img.src = cacheBust(url);
  wrap.classList.remove("hidden");
}

function handleAutomationEvent(ev, runKey) {
  if (!ev) return;
  const run = runKey ? automationRuns.get(runKey) : null;
  const runId = ev.run_id || run?.runId;
  if (runId || runKey) {
    const key = runId || runKey;
    const prev = autoLogsByRun.get(key) || "";
    let line = "";
    if (ev.type === "log" || ev.type === "progress") line = ev.message || "";
    if (ev.type === "step") line = `[${ev.step}] ${ev.message || ""}`;
    if (ev.type === "done") line = ev.message || "流水线完成";
    if (ev.type === "error") line = ev.message || "未知错误";
    if (line) autoLogsByRun.set(key, `${prev}${prev ? "\n" : ""}${line}`);
    const autoTask = getSelectedTabTask("automation");
    if (automationTaskMatchesRun(autoTask, runId) && $("autoLog")) {
      $("autoLog").textContent = autoLogsByRun.get(key) || "";
      $("autoLog").scrollTop = $("autoLog").scrollHeight;
    }
  }
  if (ev.type === "log" || ev.type === "progress") appendAutoLog(ev.message || "");
  if (ev.type === "step") appendAutoLog(`[${ev.step}] ${ev.message || ""}`, ev.status === "done" ? "done" : "info");
  if (ev.type === "done") {
    appendAutoLog(ev.message || "流水线完成", "done");
    const pill = $("autoStatusPill");
    if (pill) {
      pill.textContent = "完成";
      pill.className = "pill pill-ok";
    }
    toast("自动化流水线已完成");
    if (ev.summary?.test?.preview_url) showAutoPreview(ev.summary.test.preview_url);
    const autoTask = getSelectedTabTask("automation");
    if (autoTask && automationTaskMatchesRun(autoTask, runId)) {
      promoteTaskToRunning("automation", autoTask.id, {
        message: ev.message || "流水线完成",
        status: "completed",
        progress: 100,
        meta: ev.summary ? { summary: ev.summary } : {},
      });
    }
  }
  if (ev.type === "error") {
    appendAutoLog(ev.message || "未知错误", "error");
    const pill = $("autoStatusPill");
    if (pill) {
      pill.textContent = "失败";
      pill.className = "pill pill-danger";
    }
    const autoTask = getSelectedTabTask("automation");
    if (autoTask && automationTaskMatchesRun(autoTask, runId)) {
      promoteTaskToRunning("automation", autoTask.id, {
        message: ev.message || "流水线失败",
        status: "failed",
      });
    }
  }
  if (ev.preview_url) showAutoPreview(ev.preview_url);
}

function saveAutomationPrefs() {
  try {
    localStorage.setItem(AUTO_STORAGE_KEY, JSON.stringify(readAutomationPrefsPayload()));
  } catch {
    /* ignore */
  }
}

async function runAutomation() {
  const cfg = readAutomationRunConfig();
  if (!cfg.steps.length) return notify("请至少勾选一个自动化步骤");
  const draft = getSelectedTabTask("automation");
  if (!(await confirmTaskRestartIfNeeded("automation", draft))) return;
  if (draft && taskCanPersistSource(draft.status)) {
    await flushDraftWorkspaceToStore("automation", draft);
    await persistDraftTaskMeta("automation", draft.id).catch(() => {});
  }
  const clientTaskId = resolveClientTaskId("automation", draft);
  const autoFiles = resolveAutomationDraftFiles();
  if (cfg.steps.includes("produce") && !autoFiles.video) {
    return notify("已勾选「视频切帧」，请选择测试视频");
  }
  if (cfg.steps.includes("test") && !autoFiles.testImage) {
    return notify("已勾选「模型测试」，请选择测试图片");
  }
  if ((cfg.steps.includes("train") || cfg.steps.includes("test")) && !cfg.train_server) {
    return notify("训练/测试步骤需先在「模型训练 → 连接与高级设置」中配置服务器与 Key");
  }
  if ((cfg.steps.includes("train") || cfg.steps.includes("test")) && !cfg.train_model) {
    return notify("请填写模型路径（模型训练/测试页或高级设置）");
  }

  const runKey = `run_${Date.now()}`;
  const abortController = new AbortController();
  automationRuns.set(runKey, { abortController, runId: null });

  const btn = $("btnRunAutomation");
  const parallel = automationRuns.size > 1;
  if ($("autoLog") && !parallel) $("autoLog").textContent = "";
  $("autoPreviewWrap")?.classList.add("hidden");
  appendAutoLog(`启动流水线${parallel ? "（并行）" : ""}：${cfg.steps.join(" → ")}`);
  saveAutomationPrefs();
  scheduleAppConfigSave();

  const pill = $("autoStatusPill");
  if (pill) {
    pill.textContent = automationRuns.size > 1 ? `${automationRuns.size} 个运行中` : "运行中";
    pill.className = "pill pill-warn";
  }
  $("btnAutoStop")?.classList.remove("hidden");

  if (clientTaskId) {
    promoteTaskToRunning("automation", clientTaskId, {
      title: taskRunTitle("automation", clientTaskId, cfg.steps.join("→")),
      meta: { steps: cfg.steps },
      message: "启动中…",
    });
  }
  const autoPrevSnapshot = clientTaskId ? snapshotTaskForRollback(allTasksCache.find((t) => t.id === clientTaskId)) : null;

  const fd = new FormData();
  fd.append("config", JSON.stringify(cfg));
  if (clientTaskId) fd.append("client_task_id", clientTaskId);
  if (autoFiles.video) fd.append("video", autoFiles.video);
  if (autoFiles.testImage) fd.append("test_image", autoFiles.testImage);

  try {
    const res = await fetch("/api/automation/run-stream", {
      method: "POST",
      body: fd,
      signal: abortController.signal,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const data = await res.json();
        detail = data.detail || detail;
      } catch {
        /* ignore */
      }
      rollbackOptimisticRun("automation", clientTaskId, autoPrevSnapshot);
      throw new Error(typeof detail === "string" ? detail : "自动化启动失败");
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const chunk of parts) {
        const line = chunk.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        try {
          const ev = JSON.parse(line.slice(5).trim());
          if (ev.type === "started" && ev.task_id) {
            const run = automationRuns.get(runKey);
            if (run) run.runId = ev.run_id;
            autoLogsByRun.set(ev.run_id, `启动流水线：${cfg.steps.join(" → ")}\n`);
            const taskId = reconcileTaskIdAfterRun("automation", clientTaskId, ev.task_id);
            promoteTaskToRunning("automation", taskId, {
              title: taskRunTitle("automation", taskId, cfg.steps.join("→")),
              meta: { run_id: ev.run_id, steps: cfg.steps },
              message: "运行中…",
            });
            saveTabState();
          }
          handleAutomationEvent(ev, runKey);
        } catch {
          /* ignore parse errors */
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      appendAutoLog(e.message, "error");
      if (pill && automationRuns.size <= 1) {
        pill.textContent = "失败";
        pill.className = "pill pill-danger";
      }
      if (clientTaskId) {
        promoteTaskToRunning("automation", clientTaskId, {
          message: e.message || "自动化启动失败",
          status: "failed",
        });
      }
      toast(e.message, { type: "error", ms: 5000 });
    }
  } finally {
    automationRuns.delete(runKey);
    if (pill) {
      if (automationRuns.size > 0) {
        pill.textContent = `${automationRuns.size} 个运行中`;
        pill.className = "pill pill-warn";
      } else {
        pill.textContent = "就绪";
        pill.className = "pill muted-pill";
        $("btnAutoStop")?.classList.add("hidden");
      }
    }
    await refreshQueues().catch(() => {});
    await refreshProduceBatches(cfg.produce_subdir).catch(() => {});
  }
}

async function stopAutomation() {
  const runIds = [];
  automationRuns.forEach((run) => {
    run.abortController?.abort();
    if (run.runId) runIds.push(run.runId);
  });
  for (const runId of runIds) {
    await api(`/api/automation/stop?run_id=${encodeURIComponent(runId)}`, { method: "POST" }).catch(() => {});
  }
  if (!runIds.length) {
    await api("/api/automation/stop", { method: "POST" }).catch(() => {});
  }
  appendAutoLog("已发送停止请求", "warn");
  const pill = $("autoStatusPill");
  if (pill) {
    pill.textContent = "已停止";
    pill.className = "pill pill-warn";
  }
  automationRuns.clear();
  $("btnAutoStop")?.classList.add("hidden");
}

function initAutomation() {
  ["autoStepProduce", "autoStepAnnotate", "autoStepTrain", "autoStepTest"].forEach((id) => {
    $(id)?.addEventListener("change", syncAutomationStepPanels);
  });
  $("autoVideoFile")?.addEventListener("change", () => scheduleFlushCurrentDraft("automation"));
  $("autoTestImage")?.addEventListener("change", () => scheduleFlushCurrentDraft("automation"));
  $("btnRunAutomation")?.addEventListener("click", () => runAutomation().catch(() => {}));
  $("btnAutoStop")?.addEventListener("click", () => stopAutomation().catch(() => {}));
  $("btnClearAutoLog")?.addEventListener("click", () => {
    if ($("autoLog")) $("autoLog").textContent = "";
    $("autoPreviewWrap")?.classList.add("hidden");
  });
  syncAutomationStepPanels();
}

function tryCloseAnnotConfigModal() {
  if (isConfigFormDirty() && !confirm("有未保存的配置修改，确定关闭？")) return;
  closeAnnotConfigModal();
}

function closeAnnotConfigModal() {
  const modal = $("annotConfigModal");
  if (!modal) return;
  modal.classList.add("hidden");
  modal.setAttribute("aria-hidden", "true");
  document.body.classList.remove("modal-open");
  closeModalFocus("annotConfigModal");
  configFormSnapshot = null;
}

function openAnnotConfigModal() {
  const modal = $("annotConfigModal");
  if (!modal) return;
  snapshotConfigForm();
  modal.classList.remove("hidden");
  modal.setAttribute("aria-hidden", "false");
  document.body.classList.add("modal-open");
  openModalWithFocus("annotConfigModal");
}

function initAnnotConfigModal() {
  $("btnOpenAnnotConfig")?.addEventListener("click", openAnnotConfigModal);
  $("btnOpenProduceConfig")?.addEventListener("click", openAnnotConfigModal);
  $("btnCloseAnnotConfig")?.addEventListener("click", tryCloseAnnotConfigModal);
  $("btnCancelAnnotConfig")?.addEventListener("click", tryCloseAnnotConfigModal);
  $("annotConfigBackdrop")?.addEventListener("click", tryCloseAnnotConfigModal);
  document.addEventListener("keydown", (e) => {
    const modal = $("annotConfigModal");
    if (e.key === "Escape" && modal && !modal.classList.contains("hidden")) {
      tryCloseAnnotConfigModal();
    }
  });
  ["#fmtYolo", "#fmtAnnotated", "#fmtJson", "#fmtVoc"].forEach((sel) => {
    document.querySelector(sel)?.addEventListener("change", () => {
      syncExportFormatFromModal();
      scheduleAppConfigSave();
    });
  });
  $("exportFormat")?.addEventListener("change", () => {
    syncExportFormatToModal($("exportFormat").value);
    scheduleAppConfigSave();
  });
}

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    saveTabState();
    renderTaskSidebar();
    const tabKindMap = { produce: "produce", annot: "annotate", train: "train", test: "infer", auto: "automation" };
    const kind = tabKindMap[btn.dataset.tab];
    const task = kind ? getSelectedTabTask(kind) : null;
    if (kind && task) focusTabTaskOnActivate(kind, task).catch(() => {});
  });
});

async function focusTabTaskOnActivate(kind, task) {
  if (!task) return;
  switch (kind) {
    case "produce":
      await focusProduceTask(task);
      syncProduceExtractUiForSelectedTask();
      break;
    case "annotate":
      await focusAnnotateTask(task);
      break;
    case "train":
      await focusTrainTask(task);
      break;
    case "infer":
      await focusInferTask(task);
      break;
    case "automation":
      await focusAutoTask(task);
      break;
    default:
      break;
  }
}

$("pendingSearch")?.addEventListener("input", () => renderQueueLists());
$("pendingBatchFilter")?.addEventListener("change", () => {
  scheduleFlushCurrentDraft("annotate");
  renderQueueLists();
});
$("btnJumpCurrent")?.addEventListener("click", jumpToCurrentBatchItem);
$("completedSearch")?.addEventListener("input", () => renderQueueLists());
$("btnSaveConfig").onclick = () =>
  saveConfig()
    .then(() => {
      configFormSnapshot = null;
      closeAnnotConfigModal();
      return refreshQueues();
    })
    .catch((e) => notify(e.message));
$("btnRefreshImages").onclick = () => refreshQueues().catch(e => notify(e.message));
$("btnClearPending").onclick = () => clearPendingQueue().catch((e) => notify(e.message));
$("btnClearCompleted").onclick = () => clearCompletedQueue().catch((e) => notify(e.message));
$("btnExportCompleted").onclick = () => exportCompleted().catch((e) => notify(e.message));
$("btnExportCurrent").onclick = () => exportCurrentCompleted().catch((e) => notify(e.message));
$("btnDetectOne").onclick = () => detectOne().catch((e) => notify(e.message));
$("btnUpload").onclick = () => uploadFiles().catch(e => notify(e.message));
$("btnStart").onclick = () => startBatch().catch(e => notify(e.message));
$("btnStop").onclick = () => {
  const task = getSelectedTabTask("annotate");
  const jobId = resolveAnnotJobId(task);
  if (!jobId) return notify("请先选择正在运行的标注任务");
  api("/api/annotate/stop", { method: "POST", body: JSON.stringify({ job_id: jobId }) }).then(() => {
    if (jobId) activeAnnotJobIds.delete(jobId);
    refreshAnnotJobUI().catch(() => {});
    refreshQueues().catch(() => {});
  }).catch((e) => notify(e.message));
};
$("btnPause").onclick = () => {
  const task = getSelectedTabTask("annotate");
  const jobId = resolveAnnotJobId(task);
  if (!jobId) return notify("请先选择正在运行的标注任务");
  api("/api/annotate/pause", {
    method: "POST",
    body: JSON.stringify({ job_id: jobId }),
  }).then(() => refreshAnnotJobUI().catch(() => {})).catch((e) => notify(e.message));
};
$("btnResume").onclick = () => {
  const task = getSelectedTabTask("annotate");
  const jobId = resolveAnnotJobId(task);
  if (!jobId) return notify("请先选择正在运行的标注任务");
  api("/api/annotate/resume", {
    method: "POST",
    body: JSON.stringify({ job_id: jobId }),
  }).then(() => refreshAnnotJobUI().catch(() => {})).catch((e) => notify(e.message));
};
$("btnTrainConnect")?.addEventListener("click", () => trainConnectAndPrepare({ log: true }).catch(() => {}));
$("btnTrainPing").onclick = () => trainPing().catch((e) => toast(formatTrainError(e.message), 5000));
$("btnTrainVerify").onclick = () => trainVerify().catch((e) => toast(formatTrainError(e.message), 5000));
$("btnRefreshDs").onclick = () => refreshDatasets().catch((e) => toast(formatTrainError(e.message), 5000));
$("btnTrainQuickStart")?.addEventListener("click", () =>
  trainImportAndStart().catch((e) => toast(formatTrainError(e.message), 5000)));
$("btnCreateDs").onclick = () => createDataset().catch(e => notify(e.message));
$("btnImportYolo").onclick = () => importYolo().catch(e => notify(e.message));
$("btnCreateJob").onclick = () => createJob().catch(e => notify(e.message));
$("btnStartJob").onclick = () => startJob().catch((e) => toast(formatTrainError(e.message), 5000));
$("btnStopJob").onclick = () => stopJob().catch(e => notify(e.message));
$("btnDeleteJob")?.addEventListener("click", () => deleteTrainJob().catch((e) => notify(e.message)));
$("btnGoAnnotFromTrain")?.addEventListener("click", () => {
  const subdir = $("produceBatchForTrain")?.value;
  if (!subdir) return notify("请选择制作批次");
  goToAnnotWithBatch(subdir).catch((e) => notify(e.message));
});
$("btnClearTrainLog").onclick = () => { $("trainLog").textContent = ""; };

$("btnPrevImage").onclick = () => navigateImage(-1);
$("btnNextImage").onclick = () => navigateImage(1);

$("btnEditorAdd").onclick = () => {
  const active = editor.mode === "create";
  editor.setMode(active ? "select" : "create");
  $("btnEditorAdd").classList.toggle("active", !active);
  $("editorHint").textContent = active
    ? "拖拽框体移动 · 角点缩放"
    : "在图上拖拽绘制新框…";
};
$("btnEditorDel").onclick = () => {
  if (!editor.deleteSelected()) toast("请先选中一个框");
};
$("btnEditorSave").onclick = () => saveEditorAnnotation().catch((e) => notify(e.message));

document.addEventListener("keydown", (e) => {
  const inInput = document.activeElement?.tagName === "INPUT" || document.activeElement?.tagName === "TEXTAREA" || document.activeElement?.tagName === "SELECT";
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    if (selectedImage && editor) saveEditorAnnotation().catch((err) => notify(err.message));
    return;
  }
  if (e.key === "Delete" || e.key === "Backspace") {
    if (inInput) return;
    editor?.deleteSelected();
  }
  if (inInput) return;
  if (e.key === "Escape" && editor?.mode === "create") {
    editor.setMode("select");
    $("btnEditorAdd")?.classList.remove("active");
    if ($("editorHint")) $("editorHint").textContent = "拖拽框体移动 · 角点缩放 · Del 删除";
    return;
  }
  if (e.key.toLowerCase() === "a" && editor && !isProduceTabActive()) {
    const active = editor.mode === "create";
    editor.setMode(active ? "select" : "create");
    $("btnEditorAdd")?.classList.toggle("active", !active);
    if ($("editorHint")) {
      $("editorHint").textContent = active ? "拖拽框体移动 · 角点缩放 · Del 删除" : "在图上拖拽绘制新框…";
    }
    return;
  }
  if (isProduceTabActive()) {
    if (e.key === "ArrowLeft") navigateProduceImage(-1).catch(() => {});
    if (e.key === "ArrowRight") navigateProduceImage(1).catch(() => {});
    return;
  }
  if (e.key === "ArrowLeft") navigateImage(-1);
  if (e.key === "ArrowRight") navigateImage(1);
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") {
    flushGlobalTweakSave();
    flushAppConfigSave();
  }
});
window.addEventListener("pagehide", () => {
  flushGlobalTweakSave();
  flushAppConfigSave();
});

initEditor();
initAnnotConfigModal();
initTaskCreateModal();
initVideoProduce();
initInferTest();
initAutomation();
initTaskSidebar();
if (typeof initTooltips === "function") initTooltips();
bindTweakControls();
loadConfig()
  .then(() => Promise.all([restoreJobState(), restoreTrainJobState()]))
  .catch(e => notify("加载配置失败: " + e.message));
