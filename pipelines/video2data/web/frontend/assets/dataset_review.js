// Managed dataset review page. All reads are package-relative; no CDN or bundler.
const STAGES = ["register", "quality", "duplicates", "analysis", "source_pose",
  "vipe", "qwen", "semantic_gate", "segments", "publish", "geometry", "sampling"];
const state = {dataset: null, view: null, clip: null, sample: null, imageUrls: {}};

const $ = (id) => document.getElementById(id);

async function getJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function setStatus(text) { $("status").textContent = text; }
function setDecisionStatus(text) { $("decision-status").textContent = text; }

function fillSelect(select, rows, valueKey, labelKey, placeholder) {
  select.innerHTML = "";
  if (placeholder) select.append(new Option(placeholder, ""));
  for (const row of rows) select.append(new Option(labelKey(row), valueKey(row)));
}

function clipsForVideo(videoId) {
  const clips = (state.view && state.view.clips) || [];
  return clips.filter((clip) => clip.video_id === videoId);
}

function selectedClip() {
  const clipId = $("clip-select").value;
  return clipsForVideo($("video-select").value).find((clip) => clip.clip_id === clipId);
}

function dataView() {
  const dataset = state.dataset;
  if (dataset.data) return dataset.data;
  const training = dataset.training || {};
  return {kind: "training", root: "training",
          sources: training.sources || [], clips: training.clips || [],
          counts: training.counts || {}};
}

function renderDataset() {
  const dataset = state.dataset;
  const manifest = dataset.manifest;
  const view = state.view = dataView();
  const counts = view.counts || {};
  const sequenceMode = view.kind === "sequence";
  const stats = sequenceMode
    ? `videos ${counts.videos ?? "?"} · sequences ${counts.sequences ?? "?"} · frames ${counts.frames ?? "?"}`
    : `videos ${counts.videos ?? "?"} · clips ${counts.clips ?? "?"} · samples ${counts.samples ?? "?"}`;
  $("dataset-meta").textContent =
    `${manifest.dataset_id} · ${stats} · training_eligible=${manifest.training_eligible}`;
  $("sequence-note").hidden = !sequenceMode;
  $("sample-field").hidden = sequenceMode;
  $("state-goal-panel").hidden = sequenceMode;
  $("decisions-json").textContent = JSON.stringify(dataset.decisions || [], null, 2);
  const sources = view.sources || [];
  fillSelect($("video-select"), sources, (row) => row.video_id,
    (row) => `${row.video_id.slice(0, 12)}… (${row.aliases.length} 输入)`, "选择源视频");
  const clips = view.clips || [];
  fillSelect($("clip-select"), clips, (row) => row.clip_id,
    (row) => `${row.clip_id} · ${row.analysis_window_id || row.coordinate_domain}`, "选择 clip");
  if (sources.length) $("video-select").value = sources[0].video_id;
  const firstClips = clipsForVideo($("video-select").value);
  if (firstClips.length) $("clip-select").value = firstClips[0].clip_id;
  refreshClip();
  fillSelect($("stage-select"), STAGES.map((stage) => ({stage})),
    (row) => row.stage, (row) => row.stage, null);
  if (STAGES.length) $("stage-select").value = "segments";
}

function refreshClip() {
  const clip = selectedClip();
  state.clip = clip || null;
  state.sample = null;
  const sequenceMode = state.view && state.view.kind === "sequence";
  const derivation = Boolean(clip && !sequenceMode
    && clip.sample_derivation_available !== false);
  $("sample-field").hidden = sequenceMode || !derivation;
  if (!clip) {
    fillSelect($("sample-select"), [], (row) => row, (row) => row, "无样本");
    $("sample-json").textContent = "{}";
    return;
  }
  $("frame-index").max = String(Math.max(0, clip.frames - 1));
  if (!derivation) {
    fillSelect($("sample-select"), [], (row) => row, (row) => row, "无样本");
    $("sample-json").textContent = "{}";
    return;
  }
  const sampleIds = clip.sample_ids || [];
  fillSelect($("sample-select"), sampleIds, (value) => value,
    (value) => value, sampleIds.length ? "选择样本" : "该 clip 无窗口");
  if (sampleIds.length) {
    $("sample-select").value = sampleIds[0];
    loadSample();
  }
}

async function loadSample() {
  const clip = state.clip;
  const sampleId = $("sample-select").value;
  if (!clip || !sampleId || !state.view || state.view.kind === "sequence"
      || clip.sample_derivation_available === false) {
    state.sample = null;
    $("sample-json").textContent = "{}";
    return;
  }
  try {
    const payload = await getJson(`/api/sample?clip_id=${encodeURIComponent(clip.clip_id)}&sample_id=${encodeURIComponent(sampleId)}`);
    state.sample = payload;
    $("sample-json").textContent = JSON.stringify(payload, null, 2);
    if (payload.frame_indices && payload.frame_indices.length) {
      $("frame-index").value = String(payload.frame_indices[0]);
    }
  } catch (error) {
    state.sample = null;
    $("sample-json").textContent = String(error);
  }
}

async function loadFrame(kind) {
  if (!state.clip) return;
  const index = Number($("frame-index").value);
  setStatus(`读取 ${kind} 帧 ${index}…`);
  try {
    const response = await fetch(`/api/frame?clip_id=${encodeURIComponent(state.clip.clip_id)}&index=${index}&kind=${kind}`);
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `HTTP ${response.status}`);
    }
    const blob = await response.blob();
    const target = kind === "depth" ? $("depth-image") : $("color-image");
    if (state.imageUrls[kind]) URL.revokeObjectURL(state.imageUrls[kind]);
    state.imageUrls[kind] = URL.createObjectURL(blob);
    target.src = state.imageUrls[kind];
    setStatus(`${kind} 帧 ${index} 已加载`);
  } catch (error) {
    setStatus(`${kind}: ${error.message}`);
  }
}

async function loadTrajectory() {
  if (!state.clip) return;
  try {
    const payload = await getJson(`/api/trajectory?clip_id=${encodeURIComponent(state.clip.clip_id)}`);
    const positions = payload.camera_to_world.map((matrix) => matrix.slice(0, 3).map((row) => row[3]));
    const summary = {
      clip_id: payload.clip_id,
      frames: payload.timestamps.length,
      first_timestamp: payload.timestamps[0],
      last_timestamp: payload.timestamps[payload.timestamps.length - 1],
      first_positions: positions.slice(0, 5),
      last_positions: positions.slice(-5),
      intrinsics_available: Boolean(payload.intrinsics),
    };
    if (payload.pose_subject) summary.pose_subject = payload.pose_subject;
    if (payload.state_frame) summary.state_frame = payload.state_frame;
    if (payload.coordinate_domain) summary.coordinate_domain = payload.coordinate_domain;
    $("trajectory-json").textContent = JSON.stringify(summary, null, 2);
  } catch (error) {
    $("trajectory-json").textContent = String(error);
  }
}

async function loadReport() {
  try {
    const stage = $("stage-select").value;
    const report = await getJson(`/api/reports?stage=${encodeURIComponent(stage)}`);
    $("report-json").textContent = JSON.stringify(report, null, 2);
  } catch (error) {
    $("report-json").textContent = String(error);
  }
}

async function submitDecision(decision) {
  if (!state.clip) { setDecisionStatus("请先选择 clip"); return; }
  const sampleAvailable = Boolean(state.sample && state.view
    && state.view.kind !== "sequence");
  const target = sampleAvailable
    ? {target_kind: "sample", clip_id: state.clip.clip_id, sample_id: state.sample.sample_id}
    : {target_kind: "clip", clip_id: state.clip.clip_id};
  const record = {
    request_id: (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random()),
    dataset_id: state.dataset.manifest.dataset_id,
    ...target,
    decision,
    reviewer: $("reviewer").value || "anonymous",
    comment: $("comment").value || "",
  };
  try {
    const saved = await getJson("/api/decisions", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Review-Request": "1"},
      body: JSON.stringify(record),
    });
    setDecisionStatus(`已记录 ${saved.review_id} · ${saved.decision}`);
    state.dataset.decisions.push(saved);
    $("decisions-json").textContent = JSON.stringify(state.dataset.decisions, null, 2);
  } catch (error) {
    setDecisionStatus(String(error));
  }
}

function wire() {
  $("video-select").addEventListener("change", () => {
    const clips = clipsForVideo($("video-select").value);
    fillSelect($("clip-select"), clips, (row) => row.clip_id,
      (row) => `${row.clip_id} · ${row.analysis_window_id || row.coordinate_domain}`, "选择 clip");
    if (clips.length) $("clip-select").value = clips[0].clip_id;
    refreshClip();
  });
  $("clip-select").addEventListener("change", refreshClip);
  $("sample-select").addEventListener("change", loadSample);
  $("load-depth").addEventListener("click", () => loadFrame("depth"));
  $("load-color").addEventListener("click", () => loadFrame("color"));
  $("load-trajectory").addEventListener("click", loadTrajectory);
  $("stage-select").addEventListener("change", loadReport);
  for (const button of document.querySelectorAll("[data-decision]")) {
    button.addEventListener("click", () => submitDecision(button.dataset.decision));
  }
}

async function main() {
  try {
    state.dataset = await getJson("/api/dataset");
    renderDataset();
    loadReport();
    wire();
  } catch (error) {
    $("dataset-meta").textContent = `读取失败：${error.message}`;
  }
}

main();
