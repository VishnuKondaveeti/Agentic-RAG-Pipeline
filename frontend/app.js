/* ==========================================================
   Agentic RAG Pipeline – Frontend JS
   ========================================================== */
const API = "";  // same origin

// ---- Tab switching ----
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-content").forEach(s => s.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// ===========================================================
// TAB 1 — Document Upload & Chunk Details
// ===========================================================
const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const uploadStatus = document.getElementById("uploadStatus");
const chunkSourceFilter = document.getElementById("chunkSourceFilter");

function setUploadStatus(msg, isError = false) {
  uploadStatus.textContent = msg;
  uploadStatus.className = "status-msg " + (isError ? "error" : "ok");
}

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    setUploadStatus("Please select a .pdf, .md, or .txt file first.", true);
    return;
  }
  const fd = new FormData();
  fd.append("file", file);
  uploadBtn.disabled = true;
  setUploadStatus("Uploading and ingesting…");
  try {
    const r = await fetch(API + "/upload", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) {
      setUploadStatus("Error: " + (d.detail || r.statusText), true);
      return;
    }
    setUploadStatus(`✓ ${d.filename} ingested (${d.chunks_created} chunks)`);
    fileInput.value = "";
    await loadFiles();
    await loadChunks();
  } catch (e) {
    setUploadStatus("Connection error while uploading.", true);
  } finally {
    uploadBtn.disabled = false;
  }
});

async function loadFiles() {
  try {
    const r = await fetch(API + "/files");
    const d = await r.json();
    const ul = document.getElementById("fileList");
    const currentFilter = chunkSourceFilter.value;
    ul.innerHTML = "";
    chunkSourceFilter.innerHTML = '<option value="">All files</option>';

    const details = d.file_details || (d.files || []).map(f => ({ filename: f, chunks: "?" }));
    if (details.length === 0) {
      ul.innerHTML = '<li class="hint">No documents uploaded yet.</li>';
      return;
    }

    details.forEach(item => {
      const opt = document.createElement("option");
      opt.value = item.filename;
      opt.textContent = `${item.filename} (${item.chunks} chunks)`;
      chunkSourceFilter.appendChild(opt);

      const li = document.createElement("li");
      const left = document.createElement("div");
      const nameSpan = document.createElement("span");
      nameSpan.className = "file-name";
      nameSpan.textContent = item.filename;
      nameSpan.title = "Filter chunks by this file";
      nameSpan.addEventListener("click", () => {
        chunkSourceFilter.value = item.filename;
        loadChunks();
      });

      const metaSpan = document.createElement("span");
      metaSpan.className = "file-meta";
      metaSpan.textContent = `(${item.chunks} chunks)`;
      left.appendChild(nameSpan);
      left.appendChild(metaSpan);

      const delBtn = document.createElement("button");
      delBtn.className = "btn-danger";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await fetch(API + `/files/${encodeURIComponent(item.filename)}`, { method: "DELETE" });
        if (chunkSourceFilter.value === item.filename) chunkSourceFilter.value = "";
        await loadFiles();
        await loadChunks();
      });

      li.appendChild(left);
      li.appendChild(delBtn);
      ul.appendChild(li);
    });

    if ([...chunkSourceFilter.options].some(o => o.value === currentFilter)) {
      chunkSourceFilter.value = currentFilter;
    }
  } catch {}
}

async function loadChunks() {
  try {
    const src = chunkSourceFilter.value;
    const url = src ? `${API}/chunks?source=${encodeURIComponent(src)}` : `${API}/chunks`;
    const r = await fetch(url);
    const d = await r.json();
    const wrap = document.getElementById("chunkTable");
    if (!d.chunks || d.chunks.length === 0) {
      wrap.innerHTML = '<p class="hint">No indexed chunks yet.</p>';
      return;
    }
    let html = '<div class="chunk-table-wrap"><table><thead><tr><th>Chunk ID</th><th>Source</th><th>Page</th><th>Chars</th><th>Content (click to expand)</th></tr></thead><tbody>';
    d.chunks.forEach(c => {
      html += `<tr>
        <td><code>${esc(c.chunk_id)}</code></td>
        <td>${esc(c.source)}</td>
        <td>${esc(String(c.page))}</td>
        <td>${c.char_count ?? (c.text ? c.text.length : "—")}</td>
        <td class="chunk-preview">
          <details>
            <summary>${esc(c.preview)}${(c.text && c.text.length > (c.preview || "").length) ? "…" : ""}</summary>
            <div class="chunk-full">${esc(c.text || c.preview)}</div>
          </details>
        </td>
      </tr>`;
    });
    html += "</tbody></table></div>";
    wrap.innerHTML = html;
  } catch {}
}

chunkSourceFilter.addEventListener("change", loadChunks);
document.getElementById("refreshFilesBtn").addEventListener("click", loadFiles);
document.getElementById("refreshChunksBtn").addEventListener("click", loadChunks);
loadFiles();
loadChunks();

// ===========================================================
// TAB 2 — Grounded Q&A
// ===========================================================
const queryBtn = document.getElementById("queryBtn");
const queryInput = document.getElementById("queryInput");
const qaLoading = document.getElementById("qaLoading");
const qaResult = document.getElementById("qaResult");
const qaError = document.getElementById("qaError");

queryBtn.addEventListener("click", ask);
queryInput.addEventListener("keydown", e => { if (e.key === "Enter") ask(); });

async function ask() {
  const q = queryInput.value.trim();
  if (!q) {
    qaError.textContent = "Please enter a question.";
    qaError.classList.remove("hidden");
    return;
  }
  qaError.classList.add("hidden");
  qaLoading.classList.remove("hidden");
  qaResult.classList.add("hidden");
  queryBtn.disabled = true;
  try {
    const r = await fetch(API + "/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q })
    });
    const d = await r.json();
    if (!r.ok) {
      qaError.textContent = d.detail || "Query failed.";
      qaError.classList.remove("hidden");
      return;
    }
    renderQA(d);
  } catch {
    qaError.textContent = "Connection error while querying backend.";
    qaError.classList.remove("hidden");
  } finally {
    qaLoading.classList.add("hidden");
    queryBtn.disabled = false;
  }
}

function renderQA(d) {
  qaResult.classList.remove("hidden");
  const card = document.getElementById("answerCard");
  card.className = "answer-card" + (d.abstained ? " abstained-card" : "");
  document.getElementById("answerText").textContent = d.answer;

  const badge = document.getElementById("abstainBadge");
  badge.textContent = d.abstained ? "Abstained" : "Grounded Answer";
  badge.className = "badge " + (d.abstained ? "abstained" : "answered");
  document.getElementById("latencyDisplay").textContent = `Latency: ${d.latency_ms} ms`;

  const passageMap = {};
  (d.retrieved_passages || []).forEach(p => { passageMap[p.chunk_id] = p; });

  const cl = document.getElementById("citationsList");
  cl.innerHTML = "";
  (d.citations || []).forEach(c => {
    const p = passageMap[c.chunk_id];
    const meta = p ? `<span class="cite-meta">(${esc(p.source)}, p.${esc(String(p.page))})</span>` : "";
    const li = document.createElement("li");
    li.innerHTML = `<strong>${esc(c.chunk_id)}</strong>${meta}: "${esc(c.snippet)}"`;
    cl.appendChild(li);
  });
  document.getElementById("citationsBox").style.display =
    d.citations && d.citations.length ? "" : "none";

  const pl = document.getElementById("passagesList");
  pl.innerHTML = "";
  document.getElementById("passageCount").textContent = (d.retrieved_passages || []).length;
  (d.retrieved_passages || []).forEach(p => {
    const div = document.createElement("div");
    div.className = "passage-card";
    div.innerHTML = `<div class="meta">${esc(p.chunk_id)} | ${esc(p.source)} p.${esc(String(p.page))}</div>${esc(p.text)}`;
    pl.appendChild(div);
  });
}

// ===========================================================
// TAB 3 — Evaluation Comparison + Question-Level Inspection
// ===========================================================
const runEvalBtn = document.getElementById("runEvalBtn");
const evalError = document.getElementById("evalError");

runEvalBtn.addEventListener("click", async () => {
  const loading = document.getElementById("evalLoading");
  const results = document.getElementById("evalResults");
  evalError.classList.add("hidden");
  loading.classList.remove("hidden");
  results.classList.add("hidden");
  runEvalBtn.disabled = true;
  try {
    const r = await fetch(API + "/evaluate", { method: "POST" });
    const d = await r.json();
    if (!r.ok || d.error) {
      evalError.textContent = d.detail || d.error || "Evaluation failed.";
      evalError.classList.remove("hidden");
      return;
    }
    renderEval(d);
  } catch {
    evalError.textContent = "Connection error during evaluation.";
    evalError.classList.remove("hidden");
  } finally {
    loading.classList.add("hidden");
    runEvalBtn.disabled = false;
  }
});

function fmtScore(v) {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(1)}% (${v})`;
}

function renderEval(d) {
  const wrap = document.getElementById("evalResults");
  wrap.classList.remove("hidden");

  const corpusInfo = document.getElementById("evalCorpusInfo");
  corpusInfo.textContent = d.corpus_files && d.corpus_files.length
    ? `Evaluated corpus: ${d.corpus_files.join(", ")}`
    : "";

  const grid = document.getElementById("evalSummary");
  grid.innerHTML = "";
  (d.configs || []).forEach(cfg => {
    const card = document.createElement("div");
    card.className = "eval-card";
    card.innerHTML = `
      <h4>${esc(cfg.config)}</h4>
      <div class="metric"><span>Indexed Chunks</span><span class="val">${cfg.num_chunks ?? "—"}</span></div>
      <div class="metric"><span>Questions</span><span class="val">${cfg.num_questions}</span></div>
      <div class="metric"><span>Recall@3</span><span class="val">${fmtScore(cfg.recall_at_3 ?? cfg.recall_at_k)}</span></div>
      <div class="metric"><span>Citation Validity</span><span class="val">${fmtScore(cfg.citation_validity)}</span></div>
      <div class="metric"><span>Abstention Accuracy</span><span class="val">${fmtScore(cfg.abstention_accuracy)}</span></div>
      <div class="metric"><span>Avg Latency</span><span class="val">${cfg.average_latency_ms} ms</span></div>`;
    grid.appendChild(card);
  });

  const details = document.getElementById("evalDetails");
  details.innerHTML = "";
  (d.configs || []).forEach(cfg => {
    const h = document.createElement("h4");
    h.textContent = cfg.config;
    details.appendChild(h);

    (cfg.per_question || []).forEach(pq => {
      const c = document.createElement("div");
      c.className = "eq-card";
      const abstainOk = pq.abstention_correct !== undefined
        ? pq.abstention_correct
        : (pq.expected_answerable !== pq.abstained);

      let tags = `<span class="tag ${pq.abstained ? "warn" : "ok"}">${pq.abstained ? "abstained" : "answered"}</span>`;
      tags += `<span class="tag ${abstainOk ? "ok" : "err"}">${pq.expected_answerable ? "expected answerable" : "expected unanswerable"} (${abstainOk ? "✓" : "✗"})</span>`;
      if (pq.recall_at_3 !== null && pq.recall_at_3 !== undefined) {
        tags += `<span class="tag info">Recall@3: ${(pq.recall_at_3 * 100).toFixed(0)}%</span>`;
      }
      tags += `<span class="tag info">${pq.latency_ms} ms</span>`;

      const cites = (pq.citations || []).map(x => x.chunk_id).join(", ") || "none";
      const ret = (pq.retrieved_ids || []).join(", ") || "none";

      const citationItems = (pq.citations || []).length
        ? (pq.citations || [])
            .map(x => `<li><strong>${esc(x.chunk_id)}</strong>: "${esc(x.snippet)}"</li>`)
            .join("")
        : '<li class="hint">No citations (abstained or none returned).</li>';

      const passageItems = (pq.retrieved_passages || []).length
        ? (pq.retrieved_passages || [])
            .map(p => `<div class="passage-card"><div class="meta">${esc(p.chunk_id)} | ${esc(p.source)} p.${esc(String(p.page))}</div>${esc(p.text)}</div>`)
            .join("")
        : '<p class="hint">No passages retrieved.</p>';

      c.innerHTML = `
        <div class="q">Q: ${esc(pq.question)}</div>
        <div class="a">${esc(pq.answer)}</div>
        <div class="tags">${tags}</div>
        <div class="eq-meta"><strong>Citations:</strong> ${esc(cites)} | <strong>Retrieved:</strong> ${esc(ret)}</div>
        <details>
          <summary>Inspect citations &amp; retrieved passages (${(pq.retrieved_passages || []).length})</summary>
          <ul>${citationItems}</ul>
          ${passageItems}
        </details>`;
      details.appendChild(c);
    });
  });
}

// ---- util ----
function esc(s) {
  const d = document.createElement("div");
  d.textContent = s ?? "";
  return d.innerHTML;
}
