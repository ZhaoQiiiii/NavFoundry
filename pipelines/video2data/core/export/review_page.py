"""Generate the single self-contained review page for a sequence dataset."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from video2data.core.shared.storage.local import atomic_bytes, read_json, safe_child
from video2data.core.shared.lineage.package import build_package_lineage

PREVIEW_BUDGET_BYTES = 16 * 1024 * 1024
PREVIEW_MAX_EDGE = 256
PREVIEW_JPEG_QUALITY = 80
PREVIEW_SAMPLE_POSITIONS = 64
REVIEW_DECISIONS_SCHEMA = "zero-foundry/sequence-review-decisions"
REVIEW_PAGE_SCHEMA = "zero-foundry/sequence-review-page"


def read_staged_json(staging_root, relative):
    return read_json(safe_child(staging_root, relative))


def portable_source_text(value):
    if isinstance(value, str) and value.strip() and Path(value).is_absolute():
        return Path(value).name or value
    return value


def portable_source_document(document):
    if not isinstance(document, dict):
        return document
    portable = dict(document)
    if isinstance(portable.get("aliases"), list):
        portable["aliases"] = [portable_source_text(alias)
                               for alias in portable["aliases"]]
    if "origin_name" in portable:
        portable["origin_name"] = portable_source_text(
            portable["origin_name"])
    return portable


def source_display_name(source):
    origin_name = portable_source_text(source.get("origin_name"))
    if isinstance(origin_name, str) and origin_name.strip():
        return origin_name
    aliases = [portable_source_text(alias)
               for alias in (source.get("aliases") or [])]
    if aliases:
        return Path(str(aliases[0])).name
    return "video_" + str(source.get("video_id", ""))[:12]


def frame_indices(frame_count):
    if frame_count <= 0:
        return []
    return sorted({0, frame_count // 2, frame_count - 1})


def resize_preview(image):
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= PREVIEW_MAX_EDGE:
        return image
    scale = PREVIEW_MAX_EDGE / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height),
                      interpolation=cv2.INTER_AREA)


def encode_preview(image):
    contiguous = np.ascontiguousarray(image)
    resized = resize_preview(contiguous)
    ok, buffer = cv2.imencode(
        ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
    if not ok:
        raise ValueError("preview_encode_failed")
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def depth_preview_image(depth, index):
    values = np.clip(
        np.nan_to_num(np.asarray(depth[index], dtype=np.float64) / 20.0,
                      nan=0.0),
        0.0, 1.0)
    return (values * 255.0).astype(np.uint8)


def rgb_preview_image(rgb, index):
    color = np.asarray(rgb[index])
    if color.ndim != 3 or color.shape[2] != 3:
        raise ValueError("preview_rgb_shape_invalid")
    return np.ascontiguousarray(color[..., ::-1])


def validate_sequence_files(staging_root, sequence):
    frames = int(sequence["frames"])
    files = sequence["files"]
    for name in ("depth", "trajectory", "timestamps", "meta", "record"):
        relative = files.get(name)
        if not isinstance(relative, str) or not relative:
            raise ValueError("preview_file_missing: " + name)
        if not safe_child(staging_root, relative).is_file():
            raise FileNotFoundError("preview_file_missing: " + relative)
    depth = np.load(safe_child(staging_root, files["depth"]), mmap_mode="r")
    if depth.ndim != 3 or depth.shape[0] != frames:
        raise ValueError("preview_depth_shape_mismatch")
    if sequence.get("record_color"):
        rgb_path = files.get("rgb")
        if not isinstance(rgb_path, str) or not rgb_path:
            raise ValueError("preview_file_missing: rgb")
        if not safe_child(staging_root, rgb_path).is_file():
            raise FileNotFoundError("preview_file_missing: " + rgb_path)
        rgb = np.load(safe_child(staging_root, rgb_path), mmap_mode="r")
        if rgb.ndim != 4 or rgb.shape[0] != frames:
            raise ValueError("preview_rgb_shape_mismatch")
    read_json(safe_child(staging_root, files["meta"]))
    read_json(safe_child(staging_root, files["record"]))


def render_sequence_previews(staging_root, sequence):
    frames = int(sequence["frames"])
    depth_path = safe_child(staging_root, sequence["files"]["depth"])
    depth = np.load(depth_path, mmap_mode="r")
    if depth.ndim != 3 or depth.shape[0] != frames:
        raise ValueError("preview_depth_shape_mismatch")
    rgb = None
    rgb_path = sequence["files"].get("rgb")
    if sequence.get("record_color") and rgb_path:
        rgb = np.load(safe_child(staging_root, rgb_path), mmap_mode="r")
        if rgb.ndim != 4 or rgb.shape[0] != frames:
            raise ValueError("preview_rgb_shape_mismatch")
    previews = []
    for index in frame_indices(frames):
        row = {"frame_index": int(index),
               "depth": encode_preview(depth_preview_image(depth, index))}
        if rgb is not None:
            row["rgb"] = encode_preview(rgb_preview_image(rgb, index))
        previews.append(row)
    return previews


def project_trajectory_points(positions):
    count = min(len(positions), PREVIEW_SAMPLE_POSITIONS)
    if count == 0:
        return [], []
    indices = sorted(set(
        int(round(value)) for value in np.linspace(0, len(positions) - 1, count)))
    points = np.asarray(positions, dtype=np.float64)[indices, :2]
    return points, indices


def trajectory_svg(positions):
    if len(positions) == 0:
        return ""
    points, _ = project_trajectory_points(positions)
    x_min = float(points[:, 0].min())
    x_max = float(points[:, 0].max())
    y_min = float(points[:, 1].min())
    y_max = float(points[:, 1].max())
    scale = max(x_max - x_min, y_max - y_min, 1e-9)

    def map_point(x_value, y_value):
        x_coord = 10.0 + (x_value - x_min) / scale * 80.0
        y_coord = 90.0 - (y_value - y_min) / scale * 80.0
        return x_coord, y_coord

    projected = [map_point(float(x), float(y)) for x, y in points]
    coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in projected)
    start_x, start_y = projected[0]
    end_x, end_y = projected[-1]
    return (
        '<svg viewBox="0 0 100 100" width="160" height="160" '
        'role="img" aria-label="二维轨迹">'
        f'<polyline points="{coordinates}" fill="none" '
        'stroke="#2563eb" stroke-width="2"/>'
        f'<circle cx="{start_x:.2f}" cy="{start_y:.2f}" r="3" fill="#2e7d32"/>'
        f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="3" fill="#b3261e"/>'
        '</svg>')


def sequence_trajectory_summary(staging_root, sequence):
    trajectory_path = safe_child(staging_root, sequence["files"]["trajectory"])
    timestamps_path = safe_child(staging_root, sequence["files"]["timestamps"])
    with np.load(trajectory_path, allow_pickle=False) as trajectory:
        positions = np.asarray(trajectory["p"], dtype=np.float64)
        intrinsics_available = "intrinsics" in trajectory.files
    timestamps = np.asarray(np.load(timestamps_path), dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 \
            or not np.isfinite(positions).all() \
            or not np.isfinite(timestamps).all():
        raise ValueError("preview_trajectory_invalid")
    displacement = 0.0
    if len(positions) > 1:
        displacement = float(
            np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    return {
        "frames": len(positions),
        "start_timestamp": float(timestamps[0]) if len(timestamps) else None,
        "end_timestamp": float(timestamps[-1]) if len(timestamps) else None,
        "start_position": positions[0].tolist() if len(positions) else None,
        "end_position": positions[-1].tolist() if len(positions) else None,
        "displacement": displacement,
        "coordinate_domain": sequence.get("coordinate_domain"),
        "intrinsics_available": bool(intrinsics_available),
        "svg": trajectory_svg(positions),
    }


def build_review_data(staging_root, index, snapshot):
    staging_root = Path(staging_root)
    root_summary = read_staged_json(staging_root, "reports/summary.json")
    root_duplicates = read_staged_json(staging_root, "reports/duplicates.json")
    remaining_budget = PREVIEW_BUDGET_BYTES
    budget_exhausted = False
    source_payloads = []
    for source in index.get("sources") or []:
        video_id = source["video_id"]
        source_document = portable_source_document(
            read_staged_json(staging_root, source["source_path"]))
        report_summary = read_staged_json(
            staging_root, source["reports"]["summary"])
        stage_reports = {}
        for stage_path in source["reports"].get("stages") or []:
            stage_name = Path(stage_path).stem
            stage_reports[stage_name] = read_staged_json(
                staging_root, stage_path)
        sequence_payloads = []
        for sequence in (row for row in index.get("sequences") or []
                         if row["video_id"] == video_id):
            validate_sequence_files(staging_root, sequence)
            trajectory = sequence_trajectory_summary(staging_root, sequence)
            previews = []
            preview_omitted = False
            preview_omitted_reason = None
            if not budget_exhausted:
                generated = render_sequence_previews(staging_root, sequence)
                generated_bytes = sum(
                    len(row["depth"]) + len(row.get("rgb", ""))
                    for row in generated)
                if generated_bytes <= remaining_budget:
                    previews = generated
                    remaining_budget -= generated_bytes
                else:
                    budget_exhausted = True
            if budget_exhausted and not previews:
                preview_omitted = True
                preview_omitted_reason = "page_size_budget"
            sequence_payloads.append({
                "sequence_id": sequence["sequence_id"],
                "video_id": sequence["video_id"],
                "relative_path": sequence["relative_path"],
                "source_frame_range": list(sequence["source_frame_range"]),
                "analysis_window_id": sequence["analysis_window_id"],
                "coordinate_domain": sequence["coordinate_domain"],
                "split": sequence["split"],
                "frames": sequence["frames"],
                "scale_status": sequence["scale_status"],
                "geometry_status": sequence.get("geometry_status"),
                "shot_start": sequence.get("shot_start"),
                "start_reason": sequence.get("start_reason"),
                "end_reason": sequence.get("end_reason"),
                "time_gap_threshold_seconds": sequence.get(
                    "time_gap_threshold_seconds"),
                "record_color": bool(sequence.get("record_color")),
                "intrinsics_source": sequence.get("intrinsics_source"),
                "native_intrinsics": bool(sequence.get("native_intrinsics")),
                "previews": previews,
                "preview_omitted": preview_omitted,
                "preview_omitted_reason": preview_omitted_reason,
                "trajectory": trajectory,
            })
        source_payloads.append({
            "video_id": video_id,
            "name": source_display_name(source),
            "aliases": [portable_source_text(alias)
                        for alias in (source.get("aliases") or [])],
            "origin_name": portable_source_text(source.get("origin_name")),
            "split": source.get("split"),
            "status": source.get("status") or "unknown",
            "reasons": list(source.get("reasons") or []),
            "counts": dict(source.get("counts") or {}),
            "source": source_document,
            "report_summary": report_summary,
            "stage_reports": stage_reports,
            "sequences": sequence_payloads,
        })
    counts = dict(index.get("counts") or {})
    return {
        "schema": REVIEW_PAGE_SCHEMA,
        "dataset_id": index["dataset_id"],
        "counts": counts,
        "processing_complete": bool(snapshot.get("processing_complete", False)),
        "sequence_available": bool(int(counts.get("sequences", 0) or 0) > 0),
        "training_eligible": False,
        "decisions_schema": REVIEW_DECISIONS_SCHEMA,
        "root_reports": {"summary": root_summary,
                         "duplicates": root_duplicates},
        "sources": source_payloads,
        "lineage": build_package_lineage(snapshot, index),
    }


def json_for_script(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)
    return (text.replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("&", "\\u0026"))


PAGE_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ZeroFoundry 数据集复核</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #1b1f24;
      --muted: #5d6673;
      --border: #d7dce2;
      --accent: #2563eb;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #11151b;
        --panel: #1a2028;
        --text: #e8edf3;
        --muted: #9aa6b4;
        --border: #303945;
        --accent: #7aa7ff;
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px; background: var(--bg); color: var(--text);
      font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
    header { max-width: 1440px; margin: 0 auto 16px; }
    h1 { font-size: 20px; margin: 0 0 4px; }
    h2 { font-size: 17px; margin: 0 0 8px; }
    h3 { font-size: 15px; margin: 18px 0 8px; }
    main { max-width: 1440px; margin: 0 auto; display: grid;
      grid-template-columns: minmax(250px, 320px) 1fr; gap: 16px; }
    .panel { background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 16px; min-width: 0; }
    label { display: block; margin-bottom: 12px; color: var(--muted); }
    select, input, textarea, button {
      display: block; width: 100%; margin-top: 4px; padding: 7px 9px;
      border: 1px solid var(--border); border-radius: 7px;
      background: var(--bg); color: var(--text); font: inherit;
    }
    button { cursor: pointer; }
    button.active { border-color: var(--accent); color: var(--accent); font-weight: 600; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 12px; }
    .toolbar label { flex: 1 1 130px; margin-bottom: 8px; }
    .sources { list-style: none; margin: 8px 0 0; padding: 0; }
    .sources li { margin-bottom: 8px; }
    .source-button { text-align: left; margin: 0; }
    .sequence-row { border: 1px solid var(--border); border-radius: 8px;
      padding: 10px; margin-bottom: 8px; }
    .sequence-row.active { border-color: var(--accent); }
    .sequence-button { text-align: left; margin: 0 0 4px; }
    .muted { color: var(--muted); }
    .frames { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
    figure { margin: 0; }
    figcaption { color: var(--muted); margin-bottom: 4px; }
    img { width: 100%; image-rendering: pixelated; border: 1px solid var(--border);
      border-radius: 8px; background: #0002; }
    pre { margin: 0; padding: 10px; max-height: 320px; overflow: auto;
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      font-size: 12px; white-space: pre-wrap; word-break: break-word; }
    .buttons { display: flex; flex-wrap: wrap; gap: 8px; }
    .buttons button, .file-button { width: auto; cursor: pointer; }
    .file-button { display: inline-block; padding: 7px 9px; margin: 0;
      border: 1px solid var(--border); border-radius: 7px; color: var(--text); }
    .file-button input { display: none; }
    .decision-panel { border-top: 1px solid var(--border); margin-top: 16px; padding-top: 8px; }
    .trajectory { margin-top: 8px; }
    .lineage-stage, .lineage-edge { padding: 6px 9px; margin: 4px 0;
      border: 1px solid var(--border); border-radius: 7px; font-size: 12px;
      white-space: pre-wrap; word-break: break-word; }
    @media (max-width: 900px) {
      body { padding: 12px; }
      main { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>ZeroFoundry 数据集复核</h1>
    <p id="dataset-meta" class="muted">正在读取内嵌清单…</p>
  </header>
  <main>
    <section class="panel">
      <h2>来源视频</h2>
      <div class="toolbar">
        <label>搜索<input id="source-search" type="search" placeholder="名称或状态"></label>
        <label>状态<select id="status-filter"><option value="">全部</option></select></label>
      </div>
      <p id="source-status" class="muted"></p>
      <ul id="source-list" class="sources"></ul>
    </section>
    <section class="panel">
      <h2 id="source-title">请选择来源</h2>
      <p id="source-meta" class="muted"></p>
      <p id="source-reasons" class="muted"></p>
      <h3>阶段报告</h3>
      <label>报告<select id="report-select"></select></label>
      <pre id="report-json">{}</pre>
      <h3>序列</h3>
      <div id="sequence-list"></div>
      <section id="sequence-detail" hidden>
        <h3 id="sequence-title"></h3>
        <p id="sequence-meta" class="muted"></p>
        <p id="preview-notice" class="muted"></p>
        <div id="preview-frames" class="frames"></div>
        <h3>轨迹摘要</h3>
        <pre id="trajectory-json">{}</pre>
        <div id="trajectory-svg" class="trajectory"></div>
        <div class="decision-panel">
          <h3>复核意见</h3>
          <div class="buttons">
            <button type="button" data-decision="keep">保留</button>
            <button type="button" data-decision="reject">拒绝</button>
            <button type="button" data-decision="pending">待定</button>
            <button type="button" id="decision-clear">清除</button>
          </div>
          <p id="decision-status" class="muted"></p>
          <label>复核人<input id="reviewer" maxlength="128"></label>
          <label>备注<textarea id="comment" maxlength="4000" rows="3"></textarea></label>
        </div>
        <div class="buttons">
          <button type="button" id="export-decisions">导出复核 JSON</button>
          <label class="file-button">导入复核 JSON<input id="import-decisions" type="file" accept=".json,application/json"></label>
        </div>
        <p id="decision-message" class="muted"></p>
      </section>
      <section id="lineage-panel">
        <h3>执行血缘</h3>
        <p id="lineage-meta" class="muted"></p>
        <div id="lineage-stages"></div>
        <h3>Marquez 血缘关系（离线快照）</h3>
        <div id="lineage-graph"></div>
      </section>
      <details>
        <summary>数据集报告</summary>
        <pre id="root-report-json">{}</pre>
      </details>
    </section>
  </main>
  <script id="review-data" type="application/json">__REVIEW_DATA__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("review-data").textContent);
    const STORAGE_KEY = "zero-foundry/review:" + DATA.dataset_id;
    const state = {
      filter: "",
      status: "",
      sourceIndex: 0,
      sequenceIndex: 0,
      decisions: loadDecisions(),
    };

    function loadDecisions() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return {};
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
        const clean = {};
        for (const record of Object.values(parsed)) {
          try {
            const valid = validateDecision(record);
            clean[decisionKey(valid.video_id, valid.sequence_id)] = valid;
          } catch (error) {
            // Drop malformed local records instead of breaking the page.
          }
        }
        return clean;
      } catch (error) {
        return {};
      }
    }

    function saveDecisions() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state.decisions));
        return true;
      } catch (error) {
        return false;
      }
    }

    function decisionKey(videoId, sequenceId) {
      return videoId + "::" + sequenceId;
    }

    function setMessage(text) {
      document.getElementById("decision-message").textContent = text || "";
    }

    function renderLineage() {
      const lineage = DATA.lineage || {};
      const dataset = lineage.dataset || {};
      document.getElementById("lineage-meta").textContent =
        `Run ${lineage.run_id || "未记录"} · namespace ${lineage.namespace || "未记录"} · wire_namespace ${lineage.wire_namespace || "未记录"} · code ${lineage.code_sha256 || "未记录"} · execution ${lineage.execution || "未记录"} · dataset ${dataset.dataset_id || "未记录"}`;
      const stagesBox = document.getElementById("lineage-stages");
      stagesBox.replaceChildren();
      for (const stage of lineage.stages || []) {
        const row = document.createElement("div");
        row.className = "lineage-stage";
        const parts = [
          `阶段：${stage.stage}`,
          `状态：${stage.execution || "not_executed"}`,
          `Run：${stage.run_id || "无记录"}`,
          `输入：${stage.input_dataset || "无记录"}`,
          `输出：${stage.output_dataset || "无记录"}`,
        ];
        if (stage.reason) parts.push(`原因：${stage.reason}`);
        if (stage.error_code) parts.push(`错误码：${stage.error_code}`);
        row.textContent = parts.join(" · ");
        stagesBox.append(row);
      }
      const graphBox = document.getElementById("lineage-graph");
      graphBox.replaceChildren();
      const graph = lineage.graph || {};
      const nodes = Array.isArray(graph.nodes) ? graph.nodes : [];
      const edges = Array.isArray(graph.edges) ? graph.edges : [];
      const byId = Object.fromEntries(nodes.map((node) => [node.id, node]));
      const jobs = nodes.filter((node) => node.kind === "job");
      if (!jobs.length) {
        graphBox.textContent = "无可展示的阶段关系";
        return;
      }
      for (const job of jobs) {
        const incoming = edges
          .filter((edge) => edge.to === job.id && edge.relation === "input")
          .map((edge) => (byId[edge.from] || {}).name || edge.from);
        const outgoing = edges
          .filter((edge) => edge.from === job.id && edge.relation === "output")
          .map((edge) => (byId[edge.to] || {}).name || edge.to);
        const row = document.createElement("div");
        row.className = "lineage-edge";
        row.textContent = `${incoming.join(", ") || "无输入"} → ${job.name} [${job.execution || "not_executed"}] → ${outgoing.join(", ") || "无输出"}`;
        graphBox.append(row);
      }
    }

    function renderMeta() {
      const counts = DATA.counts || {};
      document.getElementById("dataset-meta").textContent =
        `${DATA.dataset_id} · videos ${counts.videos ?? "?"} · sequences ${counts.sequences ?? "?"} · frames ${counts.frames ?? "?"} · processing_complete=${DATA.processing_complete} · sequence_available=${DATA.sequence_available} · training_eligible=${DATA.training_eligible}`;
      document.getElementById("root-report-json").textContent =
        JSON.stringify(DATA.root_reports, null, 2);
    }

    function filteredSources() {
      const needle = state.filter.trim().toLowerCase();
      return DATA.sources.filter((source) => {
        if (state.status && source.status !== state.status) return false;
        if (!needle) return true;
        return [source.name, source.video_id, source.status, ...(source.reasons || []), ...(source.aliases || [])]
          .join(" ").toLowerCase().includes(needle);
      });
    }

    function renderStatusFilter() {
      const select = document.getElementById("status-filter");
      const statuses = [...new Set(DATA.sources.map((source) => source.status))].sort();
      for (const status of statuses) select.append(new Option(status, status));
    }

    function renderSources() {
      const list = document.getElementById("source-list");
      list.innerHTML = "";
      const rows = filteredSources();
      for (const source of rows) {
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "source-button" + (DATA.sources[state.sourceIndex] === source ? " active" : "");
        const details = [];
        if ((source.reasons || []).length) details.push("原因：" + source.reasons.join(", "));
        if ((source.aliases || []).length) details.push("别名：" + source.aliases.join(", "));
        button.textContent = `${source.name} · ${source.status} · ${source.counts.sequences ?? 0}/${source.counts.frames ?? 0}` +
          (details.length ? " · " + details.join(" · ") : "");
        button.addEventListener("click", () => {
          state.sourceIndex = DATA.sources.indexOf(source);
          state.sequenceIndex = 0;
          renderSources();
          renderSource();
        });
        item.append(button);
        list.append(item);
      }
      document.getElementById("source-status").textContent =
        `显示 ${rows.length}/${DATA.sources.length} 个来源`;
    }

    function selectedSource() {
      return DATA.sources[state.sourceIndex] || null;
    }

    function selectedSequence() {
      const source = selectedSource();
      return source && source.sequences ? source.sequences[state.sequenceIndex] || null : null;
    }

    function currentDecision() {
      const source = selectedSource();
      const sequence = selectedSequence();
      if (!source || !sequence) return null;
      return state.decisions[decisionKey(source.video_id, sequence.sequence_id)] || null;
    }

    function renderReportOptions() {
      const source = selectedSource();
      const select = document.getElementById("report-select");
      select.innerHTML = "";
      if (!source) return;
      select.append(new Option("summary", "summary"));
      for (const stage of Object.keys(source.stage_reports || {})) {
        select.append(new Option(stage, stage));
      }
      renderReport();
    }

    function renderReport() {
      const source = selectedSource();
      if (!source) return;
      const selected = document.getElementById("report-select").value || "summary";
      const payload = selected === "summary"
        ? source.report_summary
        : (source.stage_reports || {})[selected];
      document.getElementById("report-json").textContent =
        JSON.stringify(payload, null, 2);
    }

    function renderSource() {
      const source = selectedSource();
      if (!source) {
        document.getElementById("source-title").textContent = "请选择来源";
        document.getElementById("sequence-list").innerHTML = "";
        document.getElementById("sequence-detail").hidden = true;
        return;
      }
      document.getElementById("source-title").textContent = source.name;
      document.getElementById("source-meta").textContent =
        `${source.video_id} · split=${source.split || ""} · status=${source.status} · 别名：${(source.aliases || []).join(", ")}`;
      document.getElementById("source-reasons").textContent =
        (source.reasons || []).length ? "原因：" + source.reasons.join(", ") : "";
      renderReportOptions();
      renderSequences();
    }

    function renderSequences() {
      const source = selectedSource();
      const list = document.getElementById("sequence-list");
      list.innerHTML = "";
      if (!source) return;
      source.sequences.forEach((sequence, index) => {
        const block = document.createElement("div");
        block.className = "sequence-row" + (index === state.sequenceIndex ? " active" : "");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "sequence-button";
        button.textContent = `${sequence.sequence_id} · 帧 ${sequence.source_frame_range[0]}..${sequence.source_frame_range[1] - 1} · ${sequence.frames} 帧`;
        button.addEventListener("click", () => {
          state.sequenceIndex = index;
          renderSequences();
        });
        block.append(button);
        list.append(block);
      });
      renderSequence();
    }

    function renderSequence() {
      const source = selectedSource();
      const sequence = selectedSequence();
      const detail = document.getElementById("sequence-detail");
      if (!source || !sequence) {
        detail.hidden = true;
        return;
      }
      detail.hidden = false;
      document.getElementById("sequence-title").textContent = sequence.sequence_id;
      document.getElementById("sequence-meta").textContent =
        `来源 ${source.name} · ${sequence.frames} 帧 · split=${sequence.split} · ${sequence.analysis_window_id} · ${sequence.coordinate_domain} · scale=${sequence.scale_status} · geometry=${sequence.geometry_status ?? "null"} · record_color=${sequence.record_color} · start_reason=${sequence.start_reason ?? "null"} · end_reason=${sequence.end_reason ?? "null"}`;
      document.getElementById("preview-notice").textContent =
        sequence.preview_omitted ? "缩略图已省略（页面体积预算）" : "";
      const frames = document.getElementById("preview-frames");
      frames.innerHTML = "";
      for (const preview of sequence.previews || []) {
        for (const kind of ["depth", "rgb"]) {
          if (!preview[kind]) continue;
          const figure = document.createElement("figure");
          const caption = document.createElement("figcaption");
          caption.textContent = `帧 ${preview.frame_index} · ${kind === "depth" ? "深度" : "RGB"}`;
          const image = document.createElement("img");
          image.alt = caption.textContent;
          image.src = preview[kind];
          figure.append(caption, image);
          frames.append(figure);
        }
      }
      const trajectory = sequence.trajectory || {};
      document.getElementById("trajectory-json").textContent =
        JSON.stringify(Object.fromEntries(
          Object.entries(trajectory).filter(([key]) => key !== "svg")), null, 2);
      document.getElementById("trajectory-svg").innerHTML = trajectory.svg || "";
      renderDecisionFields();
    }

    function renderDecisionFields() {
      const decision = currentDecision();
      document.getElementById("reviewer").value = decision ? decision.reviewer : "";
      document.getElementById("comment").value = decision ? decision.comment : "";
      document.getElementById("decision-status").textContent =
        decision ? `当前意见：${decision.decision}` : "当前意见：未记录";
      for (const button of document.querySelectorAll("[data-decision]")) {
        button.classList.toggle("active", Boolean(decision && decision.decision === button.dataset.decision));
      }
    }

    function recordDecision(decision) {
      const source = selectedSource();
      const sequence = selectedSequence();
      if (!source || !sequence) return;
      state.decisions[decisionKey(source.video_id, sequence.sequence_id)] = {
        video_id: source.video_id,
        sequence_id: sequence.sequence_id,
        decision,
        reviewer: document.getElementById("reviewer").value,
        comment: document.getElementById("comment").value,
      };
      const saved = saveDecisions();
      renderDecisionFields();
      setMessage(saved
        ? "复核意见已保存到浏览器本地。"
        : "复核意见仅保存在当前页面内存，未写入浏览器本地存储；请导出 JSON 保存。");
    }

    function updateDecisionText() {
      const decision = currentDecision();
      if (!decision) return;
      decision.reviewer = document.getElementById("reviewer").value;
      decision.comment = document.getElementById("comment").value;
      if (!saveDecisions()) {
        setMessage("复核意见仅保存在当前页面内存，未写入浏览器本地存储；请导出 JSON 保存。");
      }
    }

    function clearDecision() {
      const source = selectedSource();
      const sequence = selectedSequence();
      if (!source || !sequence) return;
      delete state.decisions[decisionKey(source.video_id, sequence.sequence_id)];
      const saved = saveDecisions();
      renderDecisionFields();
      setMessage(saved
        ? "已清除当前序列的本地意见。"
        : "已清除当前页面内存记录，但浏览器本地存储写入失败，原记录可能仍保留在本地存储中。");
    }

    function exportDecisions() {
      const records = Object.values(state.decisions).sort((left, right) =>
        left.video_id.localeCompare(right.video_id) ||
        left.sequence_id.localeCompare(right.sequence_id));
      const payload = {
        schema_version: DATA.decisions_schema,
        dataset_id: DATA.dataset_id,
        decisions: records,
      };
      const blob = new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"});
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "review-decisions-" + DATA.dataset_id + ".json";
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
      setMessage(`已导出 ${records.length} 条复核意见。`);
    }

    function validateDecision(record) {
      if (!record || typeof record !== "object") throw new Error("invalid_decision_record");
      const source = DATA.sources.find((row) => row.video_id === record.video_id);
      if (!source) throw new Error("unknown_video_id");
      const sequence = (source.sequences || []).find((row) => row.sequence_id === record.sequence_id);
      if (!sequence) throw new Error("unknown_sequence_id");
      if (!["keep", "reject", "pending"].includes(record.decision)) throw new Error("invalid_decision");
      if (typeof record.reviewer !== "string" || typeof record.comment !== "string") {
        throw new Error("invalid_decision_text");
      }
      return {
        video_id: record.video_id,
        sequence_id: record.sequence_id,
        decision: record.decision,
        reviewer: record.reviewer,
        comment: record.comment,
      };
    }

    async function importDecisions(file) {
      try {
        const payload = JSON.parse(await file.text());
        if (!payload || payload.schema_version !== DATA.decisions_schema) {
          throw new Error("schema_mismatch");
        }
        if (payload.dataset_id !== DATA.dataset_id) throw new Error("dataset_id_mismatch");
        if (!Array.isArray(payload.decisions)) throw new Error("decisions_missing");
        const imported = {};
        for (const record of payload.decisions) {
          const clean = validateDecision(record);
          imported[decisionKey(clean.video_id, clean.sequence_id)] = clean;
        }
        state.decisions = Object.assign({}, state.decisions, imported);
        const saved = saveDecisions();
        renderDecisionFields();
        const importedCount = Object.keys(imported).length;
        setMessage(saved
          ? `已导入 ${importedCount} 条复核意见。`
          : `已导入 ${importedCount} 条到当前页面内存，但浏览器本地存储写入失败，请导出 JSON 保存。`);
      } catch (error) {
        setMessage("导入失败：" + error.message);
      }
    }

    function wireEvents() {
      document.getElementById("source-search").addEventListener("input", (event) => {
        state.filter = event.target.value;
        renderSources();
      });
      document.getElementById("status-filter").addEventListener("change", (event) => {
        state.status = event.target.value;
        renderSources();
      });
      document.getElementById("report-select").addEventListener("change", renderReport);
      for (const button of document.querySelectorAll("[data-decision]")) {
        button.addEventListener("click", () => recordDecision(button.dataset.decision));
      }
      document.getElementById("decision-clear").addEventListener("click", clearDecision);
      document.getElementById("reviewer").addEventListener("input", updateDecisionText);
      document.getElementById("comment").addEventListener("input", updateDecisionText);
      document.getElementById("export-decisions").addEventListener("click", exportDecisions);
      document.getElementById("import-decisions").addEventListener("change", (event) => {
        const file = event.target.files && event.target.files[0];
        if (file) importDecisions(file);
        event.target.value = "";
      });
    }

    renderMeta();
    renderLineage();
    renderStatusFilter();
    renderSources();
    renderSource();
    wireEvents();
  </script>
</body>
</html>
"""


def write_review_page(staging_root, index, snapshot):
    staging_root = Path(staging_root)
    data = build_review_data(staging_root, index, snapshot)
    html = PAGE_TEMPLATE.replace("__REVIEW_DATA__", json_for_script(data))
    output_path = staging_root / "index.html"
    atomic_bytes(output_path, html.encode("utf-8"))
    return output_path
