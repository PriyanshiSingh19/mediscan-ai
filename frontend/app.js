// MediScan AI — dashboard client (vanilla ES module, no build step)

const API = "/api/v1";
const $ = (id) => document.getElementById(id);

const state = { result: null, active: null, filter: "" };

const els = {
  dropzone: $("dropzone"), fileInput: $("file-input"), samples: $("samples"),
  viewer: $("viewer"), baseImg: $("base-img"), overlayImg: $("overlay-img"), caption: $("viewer-caption"),
  scanning: $("scanning"), tools: $("viewer-tools"), overlayToggle: $("overlay-toggle"), opacity: $("opacity"),
  error: $("error"), empty: $("results-empty"), results: $("results"), legend: $("legend"),
  priority: $("priority"), priorityValue: $("priority-value"), priorityReason: $("priority-reason"),
  findings: $("findings"), timingBar: $("timing-bar"), timingLegend: $("timing-legend"), timingsTotal: $("timings-total"),
  meta: $("result-meta"), worklist: $("worklist"), stats: $("stats"), filters: $("filters"),
  status: $("status"), modelChip: $("model-chip"),
};

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const png = (b64) => `data:image/png;base64,${b64}`;
const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const pretty = (p) => p.replaceAll("_", " ");

async function api(path, opts) {
  const res = await fetch(API + path, opts);
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

// ------------------------------------------------------------ boot
async function boot() {
  try {
    const card = await api("/model");
    els.modelChip.textContent = `DenseNet-121 · ${card.pathologies.length} findings · ${card.backend.toUpperCase()}`;
    setStatus("ok", "model ready");
  } catch {
    setStatus("down", "API unreachable");
  }
  try {
    const samples = await api("/samples");
    els.samples.innerHTML = samples
      .map((s, i) => `<button class="sample-btn" data-name="${esc(s)}" title="${esc(s)}"><img src="/samples/${encodeURIComponent(s)}" alt="" loading="lazy" />Sample ${i + 1}</button>`)
      .join("");
  } catch { /* samples are optional */ }
  refreshWorklist();
}

function setStatus(kind, text) {
  els.status.className = `status ${kind}`;
  els.status.querySelector("span").textContent = text;
}

// ------------------------------------------------------------ upload
els.dropzone.addEventListener("click", (e) => {
  const btn = e.target.closest(".sample-btn");
  if (btn) { e.stopPropagation(); loadSample(btn.dataset.name); return; }
  els.fileInput.click();
});
els.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); } });
els.fileInput.addEventListener("change", () => els.fileInput.files[0] && analyze(els.fileInput.files[0]));
["dragenter", "dragover"].forEach((t) => els.dropzone.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) => els.dropzone.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.remove("drag"); }));
els.dropzone.addEventListener("drop", (e) => e.dataTransfer.files[0] && analyze(e.dataTransfer.files[0]));
$("new-study").addEventListener("click", resetStudy);

async function loadSample(name) {
  const blob = await (await fetch(`/samples/${encodeURIComponent(name)}`)).blob();
  analyze(new File([blob], name, { type: blob.type || "image/png" }));
}

async function analyze(file) {
  hideError();
  // Show the raw upload immediately while the model runs.
  els.dropzone.hidden = true;
  els.viewer.hidden = false;
  els.overlayImg.removeAttribute("src");
  els.baseImg.src = URL.createObjectURL(file);
  els.caption.textContent = file.name;
  els.scanning.hidden = false;
  els.tools.hidden = true;

  const form = new FormData();
  form.append("file", file);
  try {
    const result = await api("/analyze", { method: "POST", body: form });
    state.result = result;
    renderResult(result, file.name);
    refreshWorklist();
  } catch (err) {
    showError(err.message);
    resetStudy(false);
  } finally {
    els.scanning.hidden = true;
    els.fileInput.value = "";
  }
}

function resetStudy(clearError = true) {
  els.viewer.hidden = true;
  els.dropzone.hidden = false;
  els.tools.hidden = true;
  els.results.hidden = true;
  els.legend.hidden = true;
  els.empty.hidden = false;
  if (clearError) hideError();
}

const showError = (msg) => { els.error.textContent = msg; els.error.hidden = false; };
const hideError = () => { els.error.hidden = true; };

// ------------------------------------------------------------ render
function renderResult(r, filename) {
  els.baseImg.src = png(r.image_png);
  els.tools.hidden = false;
  els.empty.hidden = true;
  els.results.hidden = false;
  els.legend.hidden = false;

  els.priority.className = `priority ${r.priority}`;
  els.priorityValue.textContent = r.priority;
  els.priorityReason.textContent = r.reason.replaceAll("_", " ");

  els.findings.innerHTML = r.findings.map((f, i) => `
    <li class="finding ${f.flagged ? "flagged" : ""} ${f.heatmap_png ? "explainable" : ""}" data-i="${i}" ${f.heatmap_png ? 'tabindex="0" title="Show where the model looked"' : ""}>
      <span class="name">${esc(pretty(f.pathology))}</span>
      <span class="bar"><span style="width:0" data-w="${(f.score * 100).toFixed(1)}"></span></span>
      <span class="val">${f.score.toFixed(3)}</span>
      <svg class="eye" viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Z" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="12" r="3" fill="currentColor"/></svg>
    </li>`).join("");
  requestAnimationFrame(() => els.findings.querySelectorAll(".bar > span").forEach((s) => (s.style.width = `${s.dataset.w}%`)));

  const first = r.findings.findIndex((f) => f.heatmap_png);
  selectFinding(first);

  renderTimings(r.timings_ms);
  els.meta.textContent = `${r.source_format.toUpperCase()} · ${r.original_size[0]}×${r.original_size[1]} · OOD score ${r.ood_score ?? "n/a"} · sha256 ${r.sha256.slice(0, 16)}…${r.cached ? " · served from cache" : ""}`;
  els.caption.textContent = filename;
}

function selectFinding(i) {
  const f = state.result?.findings[i];
  if (!f || !f.heatmap_png) return;
  state.active = i;
  els.findings.querySelectorAll(".finding").forEach((li) => li.classList.toggle("active", Number(li.dataset.i) === i));
  els.overlayImg.src = png(f.heatmap_png);
  els.caption.textContent = `Grad-CAM · ${pretty(f.pathology)} (${f.score.toFixed(3)})`;
  applyOverlay();
}

els.findings.addEventListener("click", (e) => { const li = e.target.closest(".finding.explainable"); if (li) selectFinding(Number(li.dataset.i)); });
els.findings.addEventListener("keydown", (e) => { if (e.key === "Enter") { const li = e.target.closest(".finding.explainable"); if (li) selectFinding(Number(li.dataset.i)); } });

function applyOverlay() {
  els.overlayImg.style.opacity = els.overlayToggle.checked ? els.opacity.value / 100 : 0;
}
els.overlayToggle.addEventListener("change", applyOverlay);
els.opacity.addEventListener("input", applyOverlay);

const STAGE_COLORS = { preprocess: "#8b9bab", ood_check: "#a78bfa", inference: "#5cc8ff", gradcam: "#ffb547" };
function renderTimings(t) {
  const stages = Object.keys(STAGE_COLORS).filter((k) => k in t);
  const total = t.total || stages.reduce((a, k) => a + t[k], 0);
  els.timingsTotal.textContent = fmtMs(total);
  els.timingBar.innerHTML = stages.map((k) => `<span style="width:${(t[k] / total) * 100}%;background:${STAGE_COLORS[k]}"></span>`).join("");
  els.timingLegend.innerHTML = stages.map((k) => `<span><i style="background:${STAGE_COLORS[k]}"></i>${k.replace("_", " ")} ${fmtMs(t[k])}</span>`).join("");
}

// ------------------------------------------------------------ worklist
els.filters.addEventListener("click", (e) => {
  const b = e.target.closest(".pill"); if (!b) return;
  state.filter = b.dataset.p;
  els.filters.querySelectorAll(".pill").forEach((p) => p.classList.toggle("active", p === b));
  refreshWorklist();
});

els.worklist.addEventListener("click", async (e) => {
  const b = e.target.closest(".del"); if (!b) return;
  await api(`/scans/${b.dataset.id}`, { method: "DELETE" });
  refreshWorklist();
});

async function refreshWorklist() {
  try {
    const q = new URLSearchParams({ limit: "25" });
    if (state.filter) q.set("priority", state.filter);
    const [page, stats] = await Promise.all([api(`/scans?${q}`), api("/stats")]);
    els.worklist.innerHTML = page.items.length
      ? page.items.map((s) => `
        <tr>
          <td class="muted">${new Date(s.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td>
          <td class="file" title="${esc(s.filename)}">${esc(s.filename || "—")}</td>
          <td><span class="badge ${s.priority}">${s.priority}</span></td>
          <td>${esc(pretty(s.top_finding || "—"))}</td>
          <td class="num">${s.top_score?.toFixed(3) ?? "—"}</td>
          <td class="num">${fmtMs(s.latency_ms)}</td>
          <td><button class="del" data-id="${s.id}" title="Delete record" aria-label="Delete record">✕</button></td>
        </tr>`).join("")
      : `<tr><td colspan="7" class="muted">No studies${state.filter ? " with this priority" : " yet"}.</td></tr>`;

    const p = stats.by_priority;
    els.stats.innerHTML = [
      ["Studies", stats.total_scans, ""], ["High", p.HIGH, "HIGH"], ["Medium", p.MEDIUM, "MEDIUM"], ["Low", p.LOW, "LOW"],
      ["p95 latency", stats.latency_ms.p95 == null ? "—" : fmtMs(stats.latency_ms.p95), ""],
    ].map(([label, value, cls]) => `<div class="stat ${cls}"><span>${label}</span><strong>${value}</strong></div>`).join("");
  } catch { /* worklist is non-critical */ }
}

boot();
