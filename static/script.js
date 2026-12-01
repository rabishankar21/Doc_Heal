const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const level = (c) => (c >= 85 ? "high" : c >= 65 ? "mid" : "low");

const HISTORY_KEY = "docHeal_history";
const loadHistory = () => { try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; } };
const saveHistory = (h) => localStorage.setItem(HISTORY_KEY, JSON.stringify(h.slice(0, 500)));

function toast(msg) {
    const t = $("#toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast.t);
    toast.t = setTimeout(() => (t.hidden = true), 2200);
}

/* =========================================================
   NAVIGATION  (Dashboard / Document Analysis / History)
========================================================= */
function showView(name) {
    if (!$("#view-" + name)) name = "dashboard";
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
    $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === name));
    if (name === "dashboard") renderDashboard();
    if (name === "history") renderHistory();
}
$$("#nav a").forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault();
    history.replaceState(null, "", "#" + a.dataset.view);
    showView(a.dataset.view);
}));
$$("[data-goto]").forEach((b) => b.addEventListener("click", () => showView(b.dataset.goto)));

/* =========================================================
   STATE  — every uploaded image / PDF page is one "page"
========================================================= */
const state = {
    pages: [],      // { name, url, docId, fields, status }
    current: -1,
    zoom: 100,
    exported: false,
};
let docCounter = 0;

const uploadBox = $("#uploadBox");
const documentInput = $("#documentInput");
const doc = $("#doc");
const fileToolbar = $("#fileToolbar");
const processingOverlay = $("#processingOverlay");
let processingTimer = null;
function setProcessing(active, filename = "") {
    processingOverlay.hidden = !active;
    if (active) {
        $("#processingTitle").textContent = "Analysing your document";
        const stages = ["Preparing image and detecting text…", "Running fast OCR and checking document layout…", "Comparing text candidates and verifying evidence…", "Finishing extraction and preparing results…"];
        let index = 0;
        $("#processingMessage").textContent = filename ? `${filename} · ${stages[0]}` : stages[0];
        clearInterval(processingTimer);
        processingTimer = setInterval(() => {
            index = (index + 1) % stages.length;
            $("#processingMessage").textContent = filename ? `${filename} · ${stages[index]}` : stages[index];
        }, 2400);
    } else { clearInterval(processingTimer); processingTimer = null; }
}

/* =========================================================
   UPLOAD  (browse + drag & drop, multiple files)
========================================================= */
$("#browseBtn").addEventListener("click", () => documentInput.click());
$("#addMore").addEventListener("click", () => documentInput.click());
documentInput.addEventListener("change", () => {
    if (documentInput.files.length) handleFiles([...documentInput.files]);
    documentInput.value = "";
});

const canvas = $("#documentCanvas");
["dragenter", "dragover"].forEach((ev) => canvas.addEventListener(ev, (e) => { e.preventDefault(); uploadBox.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) => canvas.addEventListener(ev, (e) => { e.preventDefault(); uploadBox.classList.remove("dragover"); }));
canvas.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) handleFiles([...e.dataTransfer.files]); });

async function pdfToPages(file, docId) {
    pdfjsLib.GlobalWorkerOptions.workerSrc = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
    const pdf = await pdfjsLib.getDocument({ data: await file.arrayBuffer() }).promise;
    const out = [];
    for (let i = 1; i <= pdf.numPages; i++) {
        const page = await pdf.getPage(i);
        const vp = page.getViewport({ scale: 1.5 });
        const c = document.createElement("canvas");
        c.width = vp.width; c.height = vp.height;
        await page.render({ canvasContext: c.getContext("2d"), viewport: vp }).promise;
        out.push({ name: `${file.name} (page ${i})`, url: c.toDataURL("image/png"), docId });
    }
    return out;
}

async function handleFiles(files) {
    const first = state.pages.length;
    for (const file of files) {
        const isPDF = file.type === "application/pdf" || /\.pdf$/i.test(file.name);
        const isImage = file.type.startsWith("image/") || /\.(jpe?g|png|webp|tiff?|bmp)$/i.test(file.name);
        if (!isPDF && !isImage) { toast(`${file.name}: unsupported file type`); continue; }
        const form = new FormData(); form.append("file", file);
        toast(`Uploading ${file.name}…`);
        setProcessing(true, file.name);
        try {
            const response = await fetch("/api/documents/upload", { method: "POST", body: form });
            const payload = await response.json();
            if (!response.ok) throw new Error(payload.error || "Processing failed");
            const localDocId = ++docCounter;
            payload.pages.forEach((sp) => state.pages.push({
                name: payload.pages.length > 1 ? `${file.name} (page ${sp.page_number})` : file.name,
                url: sp.original_url, originalUrl: sp.original_url, enhancedUrl: sp.enhanced_url,
                serverPageId: sp.page_id, serverDocumentId: payload.document_id,
                quality: sp.quality, ocr: sp.ocr, docId: localDocId,
                fields: sp.fields || [],
                final_extraction: sp.final_extraction || sp.ocr?.final_extraction || {},
                status: "done"
            }));
            toast(`${file.name}: ${payload.pages.length} page(s) processed`);
        } catch (error) { console.error(error); toast(`${file.name}: ${error.message}`); }
        finally { setProcessing(false); }
    }
    if (state.pages.length === first) return;
    state.exported = false; selectPage(first); recordHistory(); updateSteps();
}

/* =========================================================
   PAGES PANEL  — Page 1, Page 2 ... click to switch
========================================================= */
function renderThumbs() {
    $("#pageCount").textContent = state.pages.length;
    $("#thumbs").innerHTML = state.pages.map((p, i) => `
        <div class="thumb ${i === state.current ? "active" : ""}" data-i="${i}" title="${esc(p.name)}">
            <img src="${p.url}" alt="Page ${i + 1}"><em>Page ${i + 1}</em>
        </div>`).join("");
    $$("#thumbs .thumb").forEach((t) => t.addEventListener("click", () => selectPage(+t.dataset.i)));
}

function selectPage(i) {
    state.current = i;
    renderThumbs();
    renderViewer();
    render();
    renderLow();
}

function renderViewer() {
    const has = state.current >= 0 && state.pages[state.current];
    uploadBox.hidden = !!has;
    doc.hidden = !has;
    fileToolbar.hidden = !has;
    if (!has) { doc.replaceChildren(); return; }

    const p = state.pages[state.current];
    const img = document.createElement("img");
    const enhancedMode = $(".seg button.on")?.dataset.mode === "enhanced";
    img.src = enhancedMode ? (p.enhancedUrl || p.url) : (p.originalUrl || p.url);
    img.alt = `Page ${state.current + 1}`; img.className = "uploaded-document";
    doc.replaceChildren(img);

    $("#pageLabel").textContent = `Page ${state.current + 1} of ${state.pages.length}`;
    $("#fileName").textContent = p.name;
    $("#fileName").title = p.name;
    setZoom(state.zoom);
}

/* =========================================================
   REMOVE (current page) — name sits beside the button
========================================================= */
$("#removeFile").addEventListener("click", () => {
    if (state.current < 0) return;
    const [gone] = state.pages.splice(state.current, 1);
    if (gone.url.startsWith("blob:")) URL.revokeObjectURL(gone.url);

    if (!state.pages.length) state.current = -1;
    else state.current = Math.min(state.current, state.pages.length - 1);
    selectPage(state.current);
    updateSteps();
});

/* =========================================================
   ANALYSIS  (calls Flask /api/analysis)
========================================================= */
async function analyse(from) {
    // OCR is performed by Flask during upload; keep this hook for UI compatibility.
    for (let i = from; i < state.pages.length; i++) {
        if (!state.pages[i].fields) state.pages[i].fields = [];
        state.pages[i].status = "done";
    }
    if (state.current >= 0) { render(); renderLow(); }
    updateSteps();
}

// One history entry per uploaded document (a PDF counts once)
function recordHistory() {
    const h = loadHistory();
    const byDoc = {};
    state.pages.forEach((p) => { if (p.fields && !p.saved) (byDoc[p.docId] ||= []).push(p); });
    Object.values(byDoc).forEach((pages) => {
        const all = pages.flatMap((p) => p.fields);
        const avg = all.length ? Math.round(all.reduce((a, f) => a + f.confidence, 0) / all.length) : null;
        const high = all.filter((f) => f.confidence >= 85).length;
        const mid = all.filter((f) => f.confidence >= 65 && f.confidence < 85).length;
        const low = all.filter((f) => f.confidence < 65).length;
        const name = pages[0].name.replace(/ \(page \d+\)$/, "");
        h.unshift({ id: Date.now() + Math.random(), name, pages: pages.length, avg, high, mid, low, date: new Date().toISOString() });
        pages.forEach((p) => (p.saved = true));
    });
    saveHistory(h);
}

/* =========================================================
   STEPS
========================================================= */
function updateSteps() {
    let step = 1;
    if (state.pages.length) {
        const busy = state.pages.some((p) => p.status === "processing");
        step = busy ? 2 : state.exported ? 5 : 3;
    }
    $$("#steps li").forEach((li) => {
        const n = +li.dataset.step;
        li.classList.toggle("done", n < step);
        li.classList.toggle("current", n === step);
        li.querySelector("span").textContent = n < step ? "✓" : n;
    });
}

/* =========================================================
   RESULTS PANEL (Universal Final Extraction Output)
========================================================= */
const currentFields = () => (state.pages[state.current]?.final_extraction?.fields) || (state.pages[state.current]?.fields) || [];

function savePageFields(page) {
    if (!page?.serverPageId || !page.final_extraction?.fields) return;
    fetch(`/api/pages/${encodeURIComponent(page.serverPageId)}/fields/update`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fields: page.final_extraction.fields })
    }).catch((err) => console.error("Field save error:", err));
}

function render() {
    const page = state.pages[state.current];
    const box = $("#fields");
    const docTypeBadge = $("#docTypeBadge");
    const engineBadge = $("#engineBadge");
    const summaryBox = $("#docSummaryBox");
    const summaryText = $("#docSummaryText");
    const fieldsCountBadge = $("#fieldsCountBadge");
    const tablesCountBadge = $("#tablesCountBadge");
    const tablesList = $("#tablesList");
    const fullTextDisplay = $("#fullTextDisplay");
    const textWordCount = $("#textWordCount");
    const qualityDetails = $("#qualityDetails");

    if (!page) {
        if (box) box.innerHTML = `<p class="empty">Upload a document to see extracted output.</p>`;
        if (docTypeBadge) docTypeBadge.textContent = "📄 Document";
        if (engineBadge) engineBadge.textContent = "⚡ Ready";
        if (summaryBox) summaryBox.hidden = true;
        if (fieldsCountBadge) fieldsCountBadge.textContent = "0";
        if (tablesCountBadge) tablesCountBadge.textContent = "0";
        if (tablesList) tablesList.innerHTML = `<p class="empty">No tables detected in this document.</p>`;
        if (fullTextDisplay) fullTextDisplay.textContent = "No text extracted yet.";
        if (textWordCount) textWordCount.textContent = "0 words";
        if (qualityDetails) qualityDetails.innerHTML = `<p class="empty">Quality metrics will appear after document analysis.</p>`;
        return;
    }

    if (page.status === "processing") {
        if (box) box.innerHTML = `<p class="empty">Analysing and extracting document data…</p>`;
        return;
    }

    const final = page.final_extraction || page.ocr?.final_extraction || {};
    const vision = page.ocr?.vision_extraction || {};

    // 1. Badges & Summary
    if (docTypeBadge) {
        docTypeBadge.textContent = "📄 " + (final.document_type || vision.document_type || "Document");
    }
    if (engineBadge) {
        engineBadge.textContent = (vision.status === "completed") ? "✨ AI Vision + OCR" : "⚡ Local OCR";
    }
    if (summaryBox && summaryText) {
        const sum = final.summary || (vision.status === "completed" ? "Successfully processed with Gemini Vision AI." : "");
        if (sum && sum.trim()) {
            summaryBox.hidden = false;
            summaryText.textContent = sum;
        } else {
            summaryBox.hidden = true;
        }
    }

    // 2. Structured Fields
    let fields = final.fields;
    if (!Array.isArray(fields) || fields.length === 0) {
        fields = [];
        const sf = page.ocr?.structured_fields || {};
        for (const [k, v] of Object.entries(sf)) {
            if (v && v.value && !/not_detected|unreadable/i.test(String(v.value))) {
                fields.push({
                    field: k.charAt(0).toUpperCase() + k.slice(1),
                    value: String(v.value),
                    status: (v.confidence >= 80) ? "Extracted" : "Needs review",
                    source: "Local OCR",
                    confidence: v.confidence || 75
                });
            }
        }
        if (!fields.length && page.ocr?.verification_report?.unverified_suggestions?.length) {
            page.ocr.verification_report.unverified_suggestions.forEach(s => {
                fields.push({
                    field: s.field || s.visible_context || "Field",
                    value: s.suggested_reading || "",
                    status: "Needs review",
                    source: "Model Suggestion",
                    confidence: 70
                });
            });
        }
        final.fields = fields;
    }

    if (fieldsCountBadge) fieldsCountBadge.textContent = fields.length;

    if (box) {
        if (!fields.length) {
            box.innerHTML = `<p class="empty">No key-value fields detected. Check the <b>Full Text</b> tab for complete transcription.</p>`;
        } else {
            box.innerHTML = fields.map((f, idx) => {
                const st = (f.status || "Needs review").toLowerCase();
                const badgeClass = st === "verified" ? "verified" : (st === "extracted" ? "extracted" : "needs-review");
                const badgeLabel = st === "verified" ? "Verified" : (st === "extracted" ? "Extracted" : "Needs review");
                return `
                <div class="field-item" data-idx="${idx}">
                    <div class="field-item-top">
                        <span class="field-key-name">${esc(f.field || "Field")}</span>
                        <div class="field-badges">
                            <span class="badge ${badgeClass}">${esc(badgeLabel)}</span>
                        </div>
                    </div>
                    <div class="field-val-row" id="fieldValRow-${idx}">
                        <span class="field-val-text" id="fieldText-${idx}">${esc(f.value || "—")}</span>
                        <div class="field-actions">
                            <button type="button" class="action-btn verify-btn" title="Mark as Verified" data-verify="${idx}">✓</button>
                            <button type="button" class="action-btn" title="Edit value" data-edit="${idx}">✏️</button>
                            <button type="button" class="action-btn" title="Copy value" data-copy="${idx}">📋</button>
                            <button type="button" class="action-btn" title="Remove field" data-delete="${idx}">🗑️</button>
                        </div>
                    </div>
                </div>`;
            }).join("");

            box.querySelectorAll("[data-verify]").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const idx = +btn.dataset.verify;
                    fields[idx].status = "Verified";
                    savePageFields(page);
                    render();
                    toast(`Marked verified: ${fields[idx].field}`);
                });
            });

            box.querySelectorAll("[data-edit]").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const idx = +btn.dataset.edit;
                    const row = $(`#fieldValRow-${idx}`);
                    if (!row) return;
                    const currentVal = fields[idx].value || "";
                    row.innerHTML = `
                        <div class="field-edit-box">
                            <input type="text" class="field-edit-input" id="editInp-${idx}" value="${esc(currentVal)}">
                            <button type="button" class="btn-sm primary" id="saveEdit-${idx}">Save</button>
                            <button type="button" class="btn-sm" id="cancelEdit-${idx}">Cancel</button>
                        </div>`;
                    const inp = $(`#editInp-${idx}`);
                    inp?.focus();
                    inp?.select();
                    $(`#saveEdit-${idx}`)?.addEventListener("click", () => {
                        fields[idx].value = inp.value.trim();
                        fields[idx].status = "Verified";
                        savePageFields(page);
                        render();
                        toast(`Saved: ${fields[idx].field}`);
                    });
                    $(`#cancelEdit-${idx}`)?.addEventListener("click", () => render());
                });
            });

            box.querySelectorAll("[data-copy]").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const idx = +btn.dataset.copy;
                    navigator.clipboard.writeText(fields[idx].value || "").then(() => {
                        toast(`Copied: ${fields[idx].field}`);
                    });
                });
            });

            box.querySelectorAll("[data-delete]").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const idx = +btn.dataset.delete;
                    const removed = fields.splice(idx, 1);
                    savePageFields(page);
                    render();
                    toast(`Removed: ${removed[0]?.field || "field"}`);
                });
            });
        }
    }

    // 3. Structured Tables
    const tables = final.tables || vision.tables || [];
    if (tablesCountBadge) tablesCountBadge.textContent = tables.length;
    if (tablesList) {
        if (!tables.length) {
            tablesList.innerHTML = `<p class="empty">No tables detected in this document.</p>`;
        } else {
            tablesList.innerHTML = tables.map((tbl, tIdx) => {
                const headers = tbl.headers || [];
                const rows = tbl.rows || [];
                return `
                <div class="table-wrapper">
                    <div class="table-header-title">
                        <span>📊 ${esc(tbl.title || `Table ${tIdx + 1}`)}</span>
                        <button type="button" class="btn-icon" data-copy-table="${tIdx}">📋 Copy Table</button>
                    </div>
                    <div style="overflow-x: auto;">
                        <table class="extracted-html-table">
                            ${headers.length ? `<thead><tr>${headers.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead>` : ""}
                            <tbody>
                                ${rows.map(r => `<tr>${r.map(cell => `<td>${esc(cell)}</td>`).join("")}</tr>`).join("")}
                            </tbody>
                        </table>
                    </div>
                </div>`;
            }).join("");

            tablesList.querySelectorAll("[data-copy-table]").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const tIdx = +btn.dataset.copyTable;
                    const tbl = tables[tIdx];
                    const rows = [tbl.headers || []].concat(tbl.rows || []);
                    const tsv = rows.map(r => r.join("\t")).join("\n");
                    navigator.clipboard.writeText(tsv).then(() => toast("Table copied as TSV!"));
                });
            });
        }
    }

    // 4. Full Text
    const fullText = (final.full_text || page.ocr?.full_text || page.ocr?.text || "").trim();
    if (fullTextDisplay) {
        fullTextDisplay.textContent = fullText || "No text extracted for this document.";
    }
    if (textWordCount) {
        const words = fullText ? fullText.split(/\s+/).filter(Boolean).length : 0;
        textWordCount.textContent = `${words} words`;
    }

    // 5. Quality Details
    if (qualityDetails) {
        const q = page.quality || {};
        const perf = page.ocr?.performance || {};
        qualityDetails.innerHTML = `
            <div class="quality-grid">
                <div class="quality-card">
                    <small>Sharpness (Laplacian)</small>
                    <strong>${q.laplacian_variance != null ? q.laplacian_variance : "–"}</strong>
                </div>
                <div class="quality-card">
                    <small>Contrast &amp; Brightness</small>
                    <strong>${q.contrast != null ? `${q.contrast} / ${q.brightness}` : "–"}</strong>
                </div>
                <div class="quality-card">
                    <small>Blur Risk Screen</small>
                    <strong style="color: ${q.possible_blur ? 'var(--bad)' : 'var(--ok)'}">
                        ${q.possible_blur ? "⚠️ Blurry" : "✓ Clear"}
                    </strong>
                </div>
                <div class="quality-card">
                    <small>Processing Time</small>
                    <strong>${perf.page_total ? `${perf.page_total} ms` : "–"}</strong>
                </div>
                <div class="quality-card">
                    <small>Local OCR Engine</small>
                    <strong>${esc(page.ocr?.engine || "Tesseract")}</strong>
                </div>
                <div class="quality-card">
                    <small>AI Vision Status</small>
                    <strong>${esc(vision.status || "not_configured")}</strong>
                </div>
            </div>`;
    }
}

function renderLow() { /* Preserved for compatibility */ }

/* Results Tabs */
$$("#resultsTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        $$("#resultsTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const target = btn.dataset.tab;
        $$(".tab-pane").forEach((pane) => {
            pane.hidden = (pane.id !== "pane-" + target);
        });
    });
});

$("#fieldSearchInput")?.addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase().trim();
    $$(".field-item").forEach((el) => {
        const text = el.textContent.toLowerCase();
        el.style.display = (!q || text.includes(q)) ? "flex" : "none";
    });
});

function copyCurrentText() {
    const page = state.pages[state.current];
    if (!page) return toast("No document loaded");
    const final = page.final_extraction || page.ocr?.final_extraction || {};
    const text = final.full_text || page.ocr?.full_text || page.ocr?.text || "";
    if (!text.trim()) return toast("No text available to copy");
    navigator.clipboard.writeText(text).then(() => toast("Full text copied to clipboard!")).catch(() => toast("Copy failed"));
}

$("#btnCopyText")?.addEventListener("click", copyCurrentText);
$("#btnCopyFullText")?.addEventListener("click", copyCurrentText);

$("#btnCopyJson")?.addEventListener("click", () => {
    const page = state.pages[state.current];
    if (!page) return toast("No document loaded");
    const final = page.final_extraction || page.ocr?.final_extraction || {};
    const jsonStr = JSON.stringify(final, null, 2);
    navigator.clipboard.writeText(jsonStr).then(() => toast("Extraction copied as JSON!")).catch(() => toast("Copy failed"));
});

$("#btnAddField")?.addEventListener("click", () => {
    const page = state.pages[state.current];
    if (!page) return toast("Upload a document first");
    const fieldName = prompt("Enter Field Name (e.g. Doctor Name, Total Amount, Date):");
    if (!fieldName || !fieldName.trim()) return;
    const fieldValue = prompt(`Enter value for "${fieldName.trim()}":`);
    if (fieldValue === null) return;
    
    if (!page.final_extraction) page.final_extraction = {};
    if (!Array.isArray(page.final_extraction.fields)) page.final_extraction.fields = [];
    
    page.final_extraction.fields.unshift({
        field: fieldName.trim(),
        value: fieldValue.trim(),
        status: "Verified",
        source: "User Added",
        confidence: 100.0,
        category: "General"
    });
    
    savePageFields(page);
    render();
    toast(`Added field: ${fieldName.trim()}`);
});


/* =========================================================
   ZOOM + ORIGINAL / ENHANCED
========================================================= */
function setZoom(z) {
    state.zoom = Math.min(200, Math.max(50, z));
    doc.style.transform = `scale(${state.zoom / 100})`;
    $("#zoomVal").textContent = state.zoom + "%";
}
$("#zoomIn").onclick = () => setZoom(state.zoom + 10);
$("#zoomOut").onclick = () => setZoom(state.zoom - 10);

function pick(sel, cls, cb) {
    $$(sel).forEach((el) => el.addEventListener("click", () => {
        $$(sel).forEach((x) => x.classList.toggle(cls, x === el));
        if (cb) cb(el);
    }));
}
pick(".seg button", "on", (b) => {
    const page = state.pages[state.current]; if (!page) return;
    const img = doc.querySelector("img");
    if (img) img.src = b.dataset.mode === "enhanced" ? (page.enhancedUrl || page.url) : (page.originalUrl || page.url);
});
pick(".tabs button", "on");

/* =========================================================
   HEADER BUTTONS
========================================================= */
$("#btnExport").addEventListener("click", () => {
    const p = state.pages[state.current];
    const finalFields = p?.final_extraction?.fields || p?.fields || [];
    if (!p || (!finalFields.length && !p.ocr?.text)) return toast("Nothing to export yet");
    if (p.serverPageId) {
        const a = document.createElement("a");
        a.href = `/api/pages/${encodeURIComponent(p.serverPageId)}/export?format=csv`;
        a.download = `page-${state.current + 1}-fields.csv`;
        document.body.appendChild(a); a.click(); a.remove();
    } else {
        const csv = ["Field,Value,Status,Confidence"].concat(finalFields.map((f) => [f.field || f.label || "Field", f.value || "", f.status || "Extracted", (f.confidence || 90) + "%"].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","))).join("\n");
        const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
        a.download = `page-${state.current + 1}-fields.csv`; a.click(); URL.revokeObjectURL(a.href);
    }
    state.exported = true; updateSteps();
});
$("#btnShare").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(location.href); toast("Link copied"); }
    catch { toast("Could not copy the link"); }
});
$("#btnReport").addEventListener("click", () => showView("history"));

/* =========================================================
   DASHBOARD  (built from History)
========================================================= */
function renderDashboard() {
    const h = loadHistory();
    const pages = h.reduce((a, x) => a + x.pages, 0);
    const confs = h.filter((x) => x.avg != null);
    const high = h.reduce((a, x) => a + (x.high || 0), 0);
    const mid = h.reduce((a, x) => a + (x.mid || 0), 0);
    const low = h.reduce((a, x) => a + (x.low || 0), 0);

    $("#stDocs").textContent = h.length;
    $("#stPages").textContent = pages;
    $("#stConf").textContent = confs.length ? Math.round(confs.reduce((a, x) => a + x.avg, 0) / confs.length) + "%" : "–";
    $("#stLow").textContent = mid + low;

    // last 7 days chart
    const days = [...Array(7)].map((_, i) => { const d = new Date(); d.setHours(0, 0, 0, 0); d.setDate(d.getDate() - (6 - i)); return d; });
    const counts = days.map((d) => h.filter((x) => new Date(x.date).toDateString() === d.toDateString()).length);
    const max = Math.max(1, ...counts);
    $("#chart").innerHTML = days.map((d, i) => `
        <div class="bar-col"><span>${counts[i]}</span>
        <div class="bar ${counts[i] ? "" : "zero"}" style="height:${counts[i] ? (counts[i] / max) * 82 : 2}%"></div>
        <span>${d.toLocaleDateString(undefined, { weekday: "short" })}</span></div>`).join("");

    // confidence mix
    const total = high + mid + low;
    const pct = (n) => (total ? Math.round((n / total) * 100) : 0);
    $("#mix").innerHTML = total ? [["High (85%+)", high, "high"], ["Medium (65–84%)", mid, "mid"], ["Low (under 65%)", low, "low"]]
        .map(([l, n, c]) => `<div class="mix-row"><div><span>${l}</span><span>${pct(n)}%</span></div>
            <div class="track"><i class="${c}" style="width:${pct(n)}%"></i></div></div>`).join("")
        : `<p class="empty">No data yet.</p>`;

    // recent
    $("#recent").innerHTML = h.length ? h.slice(0, 5).map((x) => `
        <li><div class="ico">📄</div>
        <div class="info"><b>${esc(x.name)}</b><small>${x.pages} page${x.pages > 1 ? "s" : ""} · ${new Date(x.date).toLocaleString()}</small></div>
        ${x.avg != null ? `<em class="badge ${level(x.avg)}">${x.avg}%</em>` : ""}</li>`).join("")
        : `<li><p class="empty" style="width:100%">No documents yet. Start with a new analysis.</p></li>`;
}

/* =========================================================
   HISTORY
========================================================= */
let historyFilter = "";
function renderHistory() {
    const rows = loadHistory().filter((x) => x.name.toLowerCase().includes(historyFilter));
    $("#historyEmpty").hidden = rows.length > 0;
    $("#historyBody").innerHTML = rows.map((x) => `
        <tr><td><b>${esc(x.name)}</b></td><td>${x.pages}</td>
        <td>${x.avg != null ? `<em class="badge ${level(x.avg)}">${x.avg}%</em>` : "–"}</td>
        <td>${new Date(x.date).toLocaleString()}</td>
        <td><button class="del" data-id="${x.id}">Delete</button></td></tr>`).join("");
    $$(".del").forEach((b) => b.addEventListener("click", () => {
        saveHistory(loadHistory().filter((x) => String(x.id) !== b.dataset.id));
        renderHistory();
    }));
}
$("#clearHistory").addEventListener("click", () => {
    if (confirm("Delete all history?")) { localStorage.removeItem(HISTORY_KEY); renderHistory(); }
});
$("#globalSearch").addEventListener("input", (e) => {
    historyFilter = e.target.value.trim().toLowerCase();
    if (historyFilter) { showView("history"); }
    else renderHistory();
});

/* =========================================================
   INIT
========================================================= */
setZoom(100);
updateSteps();
showView((location.hash || "#dashboard").slice(1));