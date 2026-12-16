// Frozen dataset overview. Names and reasons are rendered with textContent.
const $ = (id) => document.getElementById(id);

function overviewData() {
  try {
    return JSON.parse($("overview-data").textContent);
  } catch (error) {
    return {sources: [], counts: {}};
  }
}

const data = overviewData();
const state = {filter: "", status: ""};

function sourceLabel(source) {
  return source.name || source.video_id.slice(0, 12);
}

function renderMeta() {
  const counts = data.counts || {};
  $("overview-meta").textContent =
    `${data.dataset_id || "dataset"} · videos ${counts.videos ?? "?"} · sequences ${counts.sequences ?? "?"} · frames ${counts.frames ?? "?"} · 导出快照 ${data.generated_at || ""}`;
  const statuses = [...new Set((data.sources || []).map((source) => source.status))];
  for (const status of statuses.sort()) {
    $("status-filter").append(new Option(status, status));
  }
}

function renderSources() {
  const list = $("source-list");
  list.innerHTML = "";
  const needle = state.filter.trim().toLowerCase();
  const sources = (data.sources || []).filter((source) => {
    if (state.status && source.status !== state.status) return false;
    if (!needle) return true;
    return [sourceLabel(source), source.status, ...(source.reasons || [])]
      .join(" ").toLowerCase().includes(needle);
  });
  for (const source of sources) {
    const item = document.createElement("li");
    item.className = "source-row";
    const title = document.createElement("span");
    title.className = "source-name";
    title.textContent = sourceLabel(source);
    const status = document.createElement("span");
    status.className = `badge status-${source.status}`;
    status.textContent = source.status;
    const counts = document.createElement("span");
    counts.className = "muted";
    counts.textContent = `sequences ${source.sequences} · frames ${source.frames}`;
    const reasons = document.createElement("span");
    reasons.className = "muted source-reasons";
    reasons.textContent = (source.reasons || []).join(", ");
    const link = document.createElement("a");
    link.textContent = "复核";
    link.href = source.review_path;
    item.append(title, status, counts, reasons, link);
    list.append(item);
  }
  $("status").textContent = `显示 ${sources.length}/${(data.sources || []).length} 个来源`;
}

function wire() {
  $("source-search").addEventListener("input", (event) => {
    state.filter = event.target.value;
    renderSources();
  });
  $("status-filter").addEventListener("change", (event) => {
    state.status = event.target.value;
    renderSources();
  });
}

renderMeta();
renderSources();
wire();
