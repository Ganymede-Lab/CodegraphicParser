"""Generate the multi-folio, page-by-page interactive Rohonc Codex Workbench
at docs/folio1r.html (lazy-loading any of the 447 folios from docs/folios/)."""

from __future__ import annotations

from pathlib import Path
from src.build_gh_pages import THEME_STYLE_BLOCK, THEME_TOGGLE_SCRIPT, make_site_nav

WORKBENCH_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Rohonc Codex — 447-Folio Interactive Workbench</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    canvas.pixelated { image-rendering: pixelated; }
    .tab-active {
      background: var(--primary);
      color: var(--primary-foreground);
      border-color: var(--primary);
    }
    .row-selected { background: color-mix(in srgb, var(--primary) 16%, transparent); }
    .row-group-match { background: color-mix(in srgb, var(--accent) 12%, transparent); }
    .badge-high { background: color-mix(in srgb, var(--success) 16%, transparent); color: var(--success); border-color: color-mix(in srgb, var(--success) 40%, transparent); }
    .badge-med { background: color-mix(in srgb, var(--primary) 16%, transparent); color: var(--primary); border-color: color-mix(in srgb, var(--primary) 40%, transparent); }
    .badge-nh { background: color-mix(in srgb, var(--warning) 18%, transparent); color: var(--warning); border-color: color-mix(in srgb, var(--warning) 45%, transparent); }
    .badge-side { background: color-mix(in srgb, var(--muted-foreground) 14%, transparent); color: var(--muted-foreground); border-color: var(--border); }
  </style>
__THEME_STYLE__</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-[1440px] mx-auto px-3 sm:px-5 py-4 space-y-4 min-w-0">

__SITE_NAV__
    <!-- Header + Page-by-Page Flipper -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div class="min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <h1 id="folioHeading" class="text-base sm:text-lg font-semibold tracking-tight">Rohonc Codex — Folio 1r</h1>
            <span id="folioMetaBadge" class="text-xs px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] font-mono">Loading 447 folios…</span>
          </div>
          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
            Flip page by page across all 447 folios (<span class="font-mono">←</span> / <span class="font-mono">→</span> keys or Prev/Next). Tap any box on the manuscript or row in the table to inspect and annotate.
          </p>
        </div>

        <!-- Compact Page Flipper Bar -->
        <div class="flex flex-wrap items-center gap-1.5 text-xs">
          <button id="btnPrev" type="button" class="px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-semibold cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed">◀ Prev</button>
          <select id="selFolio" class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 text-xs font-mono font-medium text-[var(--foreground)] max-w-[190px]" aria-label="Select folio"></select>
          <button id="btnNext" type="button" class="px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-semibold cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed">Next ▶</button>
          <input id="inpJump" type="text" placeholder="Jump (93r)…" class="w-24 bg-[var(--background)] border border-[var(--border)] rounded-lg px-2 py-1.5 text-xs font-mono text-[var(--foreground)] placeholder:text-[var(--muted-foreground)]" title="Type a folio name like 93r or 125r and press Enter" />
        </div>
      </div>

      <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border)] text-xs">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-[var(--muted-foreground)]">Quick jump:</span>
          <button type="button" data-jump="1r" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">1r</button>
          <button type="button" data-jump="2v" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">2v</button>
          <button type="button" data-jump="5v" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">5v</button>
          <button type="button" data-jump="93r" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">93r</button>
          <button type="button" data-jump="125r" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">125r</button>
          <button type="button" data-jump="186r" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">186r</button>
          <button type="button" data-jump="195r" class="qjump-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-mono cursor-pointer">195r</button>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <button id="btnOrder" type="button" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-medium cursor-pointer">Order: RTL (R1 → Rn)</button>
          <button id="btnExportCsv" type="button" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-medium cursor-pointer">Export CSV</button>
          <button id="btnExportJson" type="button" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] font-medium cursor-pointer">Export JSON</button>
        </div>
      </div>
    </header>

    <!-- Folio KPI strip -->
    <section class="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2.5">
        <div class="text-[var(--muted-foreground)]">Main Tokens / Lines</div>
        <div id="statTotal" class="text-lg font-semibold tabular-nums mt-0.5">—</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2.5">
        <div class="text-[var(--muted-foreground)]">Confirmed (High + Med)</div>
        <div id="statConfirmed" class="text-lg font-semibold tabular-nums mt-0.5">—</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2.5">
        <div class="text-[var(--muted-foreground)]">Needs Human / Sidecar</div>
        <div id="statUnseen" class="text-lg font-semibold tabular-nums mt-0.5">—</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2.5">
        <div class="text-[var(--muted-foreground)]">Labeled by You (Page)</div>
        <div id="statLabeled" class="text-lg font-semibold tabular-nums mt-0.5">0</div>
      </div>
    </section>

    <!-- Main two-column workbench -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start min-w-0">

      <!-- Left: Interactive Manuscript Folio Viewer -->
      <aside class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-3 min-w-0 lg:sticky lg:top-3">
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span id="mapTitle" class="font-semibold">Segmentation Map</span>
          <div class="flex flex-wrap items-center gap-2">
            <label class="flex items-center gap-1.5 text-[var(--muted-foreground)]">
              Boxes
              <select id="selOverlay" class="bg-[var(--background)] border border-[var(--border)] rounded px-1.5 py-1 text-xs text-[var(--foreground)]">
                <option value="conf">Color by Confidence</option>
                <option value="line">Color by Line</option>
                <option value="group">Highlight Selected Sign</option>
                <option value="labeled">Highlight Labeled</option>
                <option value="none">Clean Scan</option>
              </select>
            </label>
            <label class="flex items-center gap-1 text-[var(--muted-foreground)] cursor-pointer">
              <input id="chkIndex" type="checkbox" class="accent-[var(--primary)]" />
              IDs
            </label>
            <label class="flex items-center gap-1 text-[var(--muted-foreground)] cursor-pointer">
              <input id="chkSidecar" type="checkbox" checked class="accent-[var(--primary)]" />
              Sidecar
            </label>
          </div>
        </div>

        <div class="relative w-full overflow-hidden rounded-lg border border-[var(--border)] bg-black/5 min-h-[240px] flex items-center justify-center">
          <canvas id="pageCanvas" class="w-full h-auto block cursor-crosshair"></canvas>
          <div id="loadingOverlay" class="hidden absolute inset-0 bg-[var(--card)]/75 flex items-center justify-center text-xs font-mono">Loading folio…</div>
          <div id="hoverTip" class="hidden pointer-events-none absolute z-10 px-2 py-1 rounded text-xs font-mono bg-[var(--card)] border border-[var(--border)] shadow-sm"></div>
        </div>

        <!-- Legend -->
        <div class="flex flex-wrap items-center gap-3 text-xs text-[var(--muted-foreground)]">
          <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:#16a34a;"></span>High</span>
          <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:#2563eb;"></span>Medium</span>
          <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:#d97706;"></span>Needs Human</span>
          <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:#94a3b8;"></span>Sidecar</span>
        </div>

        <!-- Selected Glyph Inspector -->
        <div id="detailPanel" class="border-t border-[var(--border)] pt-3 space-y-2.5 text-xs">
          <div class="flex items-start gap-3">
            <div class="shrink-0 w-20 h-20 rounded-lg border border-[var(--border)] bg-white flex items-center justify-center overflow-hidden">
              <canvas id="detailCanvas" width="76" height="76" class="pixelated"></canvas>
            </div>
            <div class="min-w-0 flex-1 space-y-1">
              <div class="flex flex-wrap items-center gap-1.5">
                <span id="detId" class="font-mono font-semibold text-sm">Select a glyph</span>
                <span id="detConf" class="px-1.5 py-0.5 rounded border font-mono text-xs hidden"></span>
                <button id="detGroupBtn" type="button" class="px-1.5 py-0.5 rounded border border-[var(--border)] font-mono font-semibold cursor-pointer hidden" style="color:var(--link);" title="Filter this folio to all matching signs"></button>
                <a id="detCatalogLink" href="./index.html" class="px-1.5 py-0.5 rounded border border-[var(--primary)] font-mono text-xs hidden hover:opacity-90" style="color:var(--link);" title="Inspect this sign in the Sign Catalog">Catalog ↗</a>
              </div>
              <div id="detBelongs" class="font-semibold text-xs hidden"></div>
              <div id="detName" class="font-medium text-xs text-[var(--muted-foreground)]"></div>
              <div id="detMeta" class="text-[var(--muted-foreground)] font-mono leading-relaxed">Click any bounding box on the scan or row in the table.</div>
              <div class="flex flex-wrap items-center gap-1.5 pt-1">
                <input id="detLabelInput" type="text" placeholder="Assign draft label…" class="flex-1 min-w-[120px] bg-[var(--background)] border border-[var(--border)] rounded px-2 py-1 text-xs text-[var(--foreground)]" />
                <button id="btnApplyGroup" type="button" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)] cursor-pointer" title="Apply label to all matching signs on this folio">
                  Apply to sign
                </button>
              </div>
            </div>
          </div>
          <div id="sameGroupWrap" class="hidden space-y-1">
            <div class="text-[var(--muted-foreground)] flex items-center justify-between">
              <span id="sameGroupTitle">Other occurrences on this folio</span>
              <button id="btnClearGroupFilter" type="button" class="hover:underline cursor-pointer hidden" style="color:var(--link);">Clear filter</button>
            </div>
            <div id="sameGroupStrip" class="flex flex-wrap gap-1.5"></div>
          </div>
        </div>
      </aside>

      <!-- Right: Tabs (Character Table / Line Strips / Sign Frequencies) -->
      <main class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-3 min-w-0">

        <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border)]">
          <div class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap text-xs">
            <button data-tab="table" class="tab-btn tab-active px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium cursor-pointer">Character Table</button>
            <button data-tab="grid" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium cursor-pointer">Line Strips</button>
            <button data-tab="freq" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium cursor-pointer">Folio Sign Counts</button>
          </div>
          <span id="filterCount" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums"></span>
        </div>

        <!-- Filter Bar -->
        <div id="filterBar" class="flex flex-wrap items-center gap-2 text-xs">
          <input id="inpSearch" type="search" placeholder="Filter ID, sign (G17, eye, wedge), or label…" class="flex-1 min-w-[150px] bg-[var(--background)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 text-xs text-[var(--foreground)]" />
          <select id="selLine" class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-2 py-1.5 text-xs text-[var(--foreground)]">
            <option value="all">All Lines</option>
          </select>
          <select id="selConf" class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-2 py-1.5 text-xs text-[var(--foreground)]">
            <option value="all">All Statuses</option>
            <option value="confirmed">Confirmed (High+Med)</option>
            <option value="high">High only</option>
            <option value="medium">Medium only</option>
            <option value="needs_human">Needs Human</option>
            <option value="sidecar">Sidecar only</option>
          </select>
          <select id="selGroup" class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-2 py-1.5 text-xs text-[var(--foreground)]">
            <option value="all">All Signs</option>
          </select>
          <button id="btnResetFilters" type="button" class="px-2 py-1.5 rounded-lg border border-[var(--border)] text-[var(--muted-foreground)] hover:text-[var(--foreground)] cursor-pointer hidden">Reset</button>
        </div>

        <!-- View 1: Structured Character Table -->
        <div id="view-table" class="overflow-x-auto border border-[var(--border)] rounded-lg max-h-[680px] overflow-y-auto">
          <table class="w-full text-left border-collapse text-xs">
            <thead class="bg-[var(--background)] border-b border-[var(--border)] text-[var(--muted-foreground)] sticky top-0 z-10">
              <tr>
                <th class="py-2 px-2 font-medium">Crop</th>
                <th class="py-2 px-2 font-medium">Sign</th>
                <th class="py-2 px-2 font-medium">Line</th>
                <th class="py-2 px-2 font-medium" id="thPos">Pos (RTL)</th>
                <th class="py-2 px-2 font-medium">Status</th>
                <th class="py-2 px-2 font-medium">Size</th>
                <th class="py-2 px-2 font-medium">Your Label</th>
              </tr>
            </thead>
            <tbody id="tableBody" class="divide-y divide-[var(--border)]"></tbody>
          </table>
        </div>

        <!-- View 2: Visual Line Strips -->
        <div id="view-grid" class="hidden space-y-2.5 max-h-[680px] overflow-y-auto pr-1"></div>

        <!-- View 3: Folio Sign Frequency Inventory -->
        <div id="view-freq" class="hidden grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2 max-h-[680px] overflow-y-auto pr-1"></div>
      </main>
    </div>
  </div>

  <script>
    const LABELS_KEY = "cgp_folio_labels_v1";
    let userLabels = {};
    try { userLabels = JSON.parse(localStorage.getItem(LABELS_KEY) || "{}") || {}; } catch (_) {}
    function saveLabels() { try { localStorage.setItem(LABELS_KEY, JSON.stringify(userLabels)); } catch (_) {} }

    let MANIFEST = null;
    let SIGN_CAT = {};
    let currentIdx = 0;
    let currentFolioData = null;
    let currentImg = null;
    let allItems = [];
    let selectedId = null;
    let hoverId = null;
    let readingOrder = "rtl";
    let currentTab = "table";
    let filterSearch = "";
    let filterLine = "all";
    let filterConf = "all";
    let filterGroup = "all";

    const LINE_COLORS = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#db2777", "#0284c7", "#16a34a", "#ea580c", "#4f46e5", "#0891b2", "#b91c1c", "#65a30d"];

    function escHtml(s) {
      return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }

    function signShortName(cid) {
      if (SIGN_CAT[cid]) return SIGN_CAT[cid].short_name;
      if (cid && cid.startsWith("CAND_")) return `Candidate near ${cid.slice(5)}`;
      if (cid === "ILLUS") return "Framed Illustration";
      if (cid === "DOT_C") return "Dot Cluster";
      if (cid === "UNDER") return "Horizontal Rule / Underline";
      if (cid === "ORNAM") return "Colophon Ornament";
      return cid || "";
    }

    function signDesc(cid) {
      return (SIGN_CAT[cid] && SIGN_CAT[cid].description) || "";
    }

    function confBadgeHtml(conf) {
      if (conf === "high") return `<span class="px-1.5 py-0.5 rounded border font-mono text-xs badge-high">high</span>`;
      if (conf === "medium") return `<span class="px-1.5 py-0.5 rounded border font-mono text-xs badge-med">med</span>`;
      if (conf === "needs_human") return `<span class="px-1.5 py-0.5 rounded border font-mono text-xs badge-nh">unseen</span>`;
      return `<span class="px-1.5 py-0.5 rounded border font-mono text-xs badge-side">sidecar</span>`;
    }

    function confStrokeColor(item) {
      if (item.conf === "high") return "#16a34a";
      if (item.conf === "medium") return "#2563eb";
      if (item.conf === "needs_human") return "#d97706";
      return "#94a3b8";
    }

    function drawCropToCanvas(canvas, item, size = 34) {
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, size, size);
      if (!currentImg || !item || item.w <= 0 || item.h <= 0) return;
      const pad = 2;
      const sx = Math.max(0, item.x - pad);
      const sy = Math.max(0, item.y - pad);
      const sw = Math.min(currentImg.naturalWidth - sx, item.w + pad * 2);
      const sh = Math.min(currentImg.naturalHeight - sy, item.h + pad * 2);
      const scale = Math.min((size - 4) / Math.max(1, sw), (size - 4) / Math.max(1, sh));
      const dw = Math.max(1, Math.round(sw * scale));
      const dh = Math.max(1, Math.round(sh * scale));
      const dx = Math.floor((size - dw) / 2);
      const dy = Math.floor((size - dh) / 2);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(currentImg, sx, sy, sw, sh, dx, dy, dw, dh);
    }

    function getVisibleItems() {
      const showSide = document.getElementById("chkSidecar").checked;
      return allItems.filter(it => showSide || it.conf !== "sidecar");
    }

    function getFilteredItems() {
      const q = filterSearch.trim().toLowerCase();
      const signM = q.match(/^g0*(\d+)([ab])?$/i);
      const normG = signM ? (parseInt(signM[1], 10) < 10 ? `g0${parseInt(signM[1], 10)}${(signM[2] || "").toLowerCase()}` : `g${parseInt(signM[1], 10)}${(signM[2] || "").toLowerCase()}`) : null;
      const lrM = q.match(/^l0*(\d+)\s*r0*(\d+)$/i);
      const base = getVisibleItems().filter(it => {
        if (filterLine !== "all" && String(it.line) !== filterLine) return false;
        if (filterConf === "confirmed" && it.conf !== "high" && it.conf !== "medium") return false;
        else if (filterConf !== "all" && filterConf !== "confirmed" && it.conf !== filterConf) return false;
        if (filterGroup !== "all" && it.cid !== filterGroup) return false;
        if (q) {
          if (normG) {
            const cidL = it.cid.toLowerCase();
            if (cidL !== normG && cidL !== `cand_${normG}` && !( !signM[2] && cidL.startsWith(normG) && /^g\d+[ab]$/.test(cidL) )) return false;
          } else if (lrM) {
            if (it.line !== parseInt(lrM[1], 10) || it.rtl !== parseInt(lrM[2], 10)) return false;
          } else {
            const hay = `${it.id} ${it.cid} ${signShortName(it.cid)} ${it.conf} L${it.line} R${it.rtl} ${userLabels[it.id] || ""}`.toLowerCase();
            if (!hay.includes(q)) return false;
          }
        }
        return true;
      });
      return base.slice().sort((a, b) => {
        if (a.line !== b.line) return a.line - b.line;
        return readingOrder === "rtl" ? (a.rtl - b.rtl) : (b.rtl - a.rtl);
      });
    }

    function drawPageCanvas() {
      const canvas = document.getElementById("pageCanvas");
      if (!currentImg || !currentFolioData) return;
      const W = currentFolioData.w;
      const H = currentFolioData.h;
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, W, H);
      ctx.drawImage(currentImg, 0, 0, W, H);

      const mode = document.getElementById("selOverlay").value;
      if (mode === "none") return;
      const showIds = document.getElementById("chkIndex").checked;
      const selItem = allItems.find(x => x.id === selectedId) || null;
      const items = getVisibleItems();

      ctx.font = "bold 9px ui-monospace, SFMono-Regular, monospace";
      for (const it of items) {
        const isSel = it.id === selectedId;
        const isHov = it.id === hoverId;
        const sameCid = selItem && it.cid === selItem.cid;
        const hasLbl = Boolean((userLabels[it.id] || "").trim());

        let color = confStrokeColor(it);
        let alpha = 0.85;
        let lw = 1.4;

        if (mode === "line") {
          color = it.conf === "sidecar" ? "#94a3b8" : LINE_COLORS[Math.max(0, it.line - 1) % LINE_COLORS.length];
        } else if (mode === "group") {
          if (sameCid) { color = "#2563eb"; lw = 2.2; alpha = 1.0; }
          else { color = "#94a3b8"; alpha = 0.25; lw = 1.0; }
        } else if (mode === "labeled") {
          if (hasLbl) { color = "#16a34a"; lw = 2.2; alpha = 1.0; }
          else { color = "#94a3b8"; alpha = 0.25; lw = 1.0; }
        }

        if (isSel) { color = "#ef4444"; lw = 2.6; alpha = 1.0; }
        else if (isHov) { lw = 2.2; alpha = 1.0; }

        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.strokeRect(it.x - 0.5, it.y - 0.5, it.w + 1, it.h + 1);
        if (isSel) {
          ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
          ctx.fillRect(it.x, it.y, it.w, it.h);
        }
        if (showIds && it.conf !== "sidecar") {
          ctx.fillStyle = color;
          ctx.fillText(it.cid.replace("CAND_", "?"), it.x, Math.max(9, it.y - 2));
        }
        ctx.restore();
      }
    }

    function renderInspector() {
      const it = allItems.find(x => x.id === selectedId);
      const detCanvas = document.getElementById("detailCanvas");
      const detId = document.getElementById("detId");
      const detConf = document.getElementById("detConf");
      const detGroupBtn = document.getElementById("detGroupBtn");
      const detCatalogLink = document.getElementById("detCatalogLink");
      const detBelongs = document.getElementById("detBelongs");
      const detName = document.getElementById("detName");
      const detMeta = document.getElementById("detMeta");
      const detInp = document.getElementById("detLabelInput");
      const wrap = document.getElementById("sameGroupWrap");

      if (!it) {
        const ctx = detCanvas.getContext("2d");
        ctx.clearRect(0, 0, detCanvas.width, detCanvas.height);
        detId.textContent = "Select a glyph";
        detConf.classList.add("hidden");
        detGroupBtn.classList.add("hidden");
        detCatalogLink.classList.add("hidden");
        detBelongs.classList.add("hidden");
        detName.textContent = "";
        detMeta.textContent = "Click any bounding box on the scan or row in the table.";
        detInp.value = "";
        wrap.classList.add("hidden");
        return;
      }

      drawCropToCanvas(detCanvas, it, 76);
      detId.textContent = it.line > 0 ? `L${it.line} R${it.rtl}` : it.id;
      detConf.className = `px-1.5 py-0.5 rounded border font-mono text-xs ${it.conf === 'high' ? 'badge-high' : it.conf === 'medium' ? 'badge-med' : it.conf === 'needs_human' ? 'badge-nh' : 'badge-side'}`;
      detConf.textContent = it.conf;
      detGroupBtn.textContent = it.cid;
      detGroupBtn.classList.remove("hidden");

      const isCand = it.cid && it.cid.startsWith("CAND_");
      const targetG = isCand ? it.cid.slice(5) : (SIGN_CAT[it.cid] ? it.cid : null);
      if (targetG && SIGN_CAT[targetG]) {
        detCatalogLink.href = `./index.html?sign=${encodeURIComponent(targetG)}`;
        detCatalogLink.textContent = isCand ? `Nearest ${targetG} ↗` : `View ${targetG} ↗`;
        detCatalogLink.classList.remove("hidden");
        detBelongs.textContent = isCand
          ? `Unseen (needs_human) • Nearest sign: ${targetG} — ${SIGN_CAT[targetG].short_name}`
          : `Belongs to ${targetG} — ${SIGN_CAT[targetG].short_name}`;
        detBelongs.classList.remove("hidden");
        detName.textContent = SIGN_CAT[targetG].description || "";
      } else {
        detCatalogLink.classList.add("hidden");
        detBelongs.textContent = `Class: ${it.cid} — ${signShortName(it.cid)}`;
        detBelongs.classList.remove("hidden");
        detName.textContent = signDesc(it.cid) || "";
      }
      detMeta.textContent = `${it.id} • ${it.w}×${it.h}px • area ${it.area}${it.dist !== null ? ` • dist ${it.dist}` : ""}`;
      detInp.value = userLabels[it.id] || "";

      const peers = allItems.filter(x => x.cid === it.cid && x.id !== it.id);
      const strip = document.getElementById("sameGroupStrip");
      const clearBtn = document.getElementById("btnClearGroupFilter");
      clearBtn.classList.toggle("hidden", filterGroup === "all");
      if (peers.length > 0) {
        wrap.classList.remove("hidden");
        document.getElementById("sameGroupTitle").textContent = `${peers.length} other ${it.cid} on Folio ${currentFolioData.folio}`;
        strip.innerHTML = "";
        peers.slice(0, 14).forEach(p => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "rounded border border-[var(--border)] bg-white p-0.5 hover:border-[var(--primary)] cursor-pointer flex flex-col items-center";
          btn.title = `${p.cid} L${p.line} R${p.rtl}`;
          const c = document.createElement("canvas");
          c.className = "pixelated block";
          drawCropToCanvas(c, p, 30);
          btn.appendChild(c);
          const lbl = document.createElement("span");
          lbl.className = "text-[10px] font-mono text-slate-600";
          lbl.textContent = `L${p.line}`;
          btn.appendChild(lbl);
          btn.onclick = () => selectItem(p.id);
          strip.appendChild(btn);
        });
      } else {
        wrap.classList.add("hidden");
      }
    }

    function selectItem(id) {
      selectedId = id;
      drawPageCanvas();
      renderInspector();
      renderActiveView();
    }

    function renderActiveView() {
      const rows = getFilteredItems();
      const visTotal = getVisibleItems().length;
      document.getElementById("filterCount").textContent = `${rows.length} / ${visTotal} shown`;
      const hasF = filterSearch || filterLine !== "all" || filterConf !== "all" || filterGroup !== "all";
      document.getElementById("btnResetFilters").classList.toggle("hidden", !hasF);
      document.getElementById("thPos").textContent = readingOrder === "rtl" ? "Pos (RTL)" : "Pos (LTR)";

      // Update labeled KPI
      const pageLabeled = allItems.filter(it => (userLabels[it.id] || "").trim().length > 0).length;
      document.getElementById("statLabeled").textContent = String(pageLabeled);

      const selItem = allItems.find(x => x.id === selectedId);

      if (currentTab === "table") {
        const tbody = document.getElementById("tableBody");
        tbody.innerHTML = "";
        const frag = document.createDocumentFragment();
        rows.forEach(it => {
          const tr = document.createElement("tr");
          tr.className = "cursor-pointer hover:bg-[var(--background)]/60 " + (it.id === selectedId ? "row-selected" : (selItem && it.cid === selItem.cid ? "row-group-match" : ""));
          tr.onclick = (e) => { if (e.target.tagName !== "INPUT") selectItem(it.id); };

          const tdCrop = document.createElement("td");
          tdCrop.className = "py-1 px-2";
          const c = document.createElement("canvas");
          c.className = "pixelated rounded border border-[var(--border)] bg-white block";
          drawCropToCanvas(c, it, 30);
          tdCrop.appendChild(c);
          tr.appendChild(tdCrop);

          const tdSign = document.createElement("td");
          tdSign.className = "py-1 px-2 whitespace-nowrap";
          tdSign.innerHTML = `<div class="font-mono font-semibold">${escHtml(it.cid)}</div><div class="text-[var(--muted-foreground)] truncate max-w-[140px]">${escHtml(signShortName(it.cid))}</div>`;
          tr.appendChild(tdSign);

          const tdLine = document.createElement("td");
          tdLine.className = "py-1 px-2 font-mono";
          tdLine.textContent = it.line > 0 ? `L${it.line}` : "—";
          tr.appendChild(tdLine);

          const tdPos = document.createElement("td");
          tdPos.className = "py-1 px-2 font-mono text-[var(--muted-foreground)]";
          tdPos.textContent = it.rtl > 0 ? `R${it.rtl}` : "—";
          tr.appendChild(tdPos);

          const tdSt = document.createElement("td");
          tdSt.className = "py-1 px-2 whitespace-nowrap";
          tdSt.innerHTML = confBadgeHtml(it.conf);
          tr.appendChild(tdSt);

          const tdSz = document.createElement("td");
          tdSz.className = "py-1 px-2 font-mono text-[var(--muted-foreground)] whitespace-nowrap";
          tdSz.textContent = `${it.w}×${it.h}`;
          tr.appendChild(tdSz);

          const tdLbl = document.createElement("td");
          tdLbl.className = "py-1 px-2";
          const inp = document.createElement("input");
          inp.type = "text";
          inp.value = userLabels[it.id] || "";
          inp.placeholder = "…";
          inp.className = "w-24 bg-[var(--background)] border border-[var(--border)] rounded px-1.5 py-0.5 text-xs text-[var(--foreground)]";
          inp.oninput = () => {
            userLabels[it.id] = inp.value;
            saveLabels();
            if (it.id === selectedId) document.getElementById("detLabelInput").value = inp.value;
            document.getElementById("statLabeled").textContent = String(allItems.filter(x => (userLabels[x.id] || "").trim().length > 0).length);
            drawPageCanvas();
          };
          tdLbl.appendChild(inp);
          tr.appendChild(tdLbl);

          frag.appendChild(tr);
        });
        tbody.appendChild(frag);
      } else if (currentTab === "grid") {
        const container = document.getElementById("view-grid");
        container.innerHTML = "";
        const byLine = new Map();
        rows.forEach(it => {
          const k = it.line;
          if (!byLine.has(k)) byLine.set(k, []);
          byLine.get(k).push(it);
        });
        for (const [ln, list] of [...byLine.entries()].sort((a, b) => a[0] - b[0])) {
          const card = document.createElement("div");
          card.className = "rounded-lg border border-[var(--border)] bg-[var(--background)] p-2.5 space-y-2";
          card.innerHTML = `<div class="flex items-center justify-between text-xs"><span class="font-mono font-semibold">${ln > 0 ? `Line ${ln}` : "Page Sidecar / Illustrations"}</span><span class="font-mono text-[var(--muted-foreground)]">${list.length} items (${readingOrder.toUpperCase()})</span></div>`;
          const strip = document.createElement("div");
          strip.className = "flex flex-wrap gap-1.5";
          list.forEach(it => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `rounded-lg border p-1 bg-[var(--card)] hover:border-[var(--primary)] cursor-pointer flex flex-col items-center gap-0.5 ${it.id === selectedId ? 'border-[var(--error)]' : 'border-[var(--border)]'}`;
            const c = document.createElement("canvas");
            c.className = "pixelated rounded bg-white block";
            drawCropToCanvas(c, it, 36);
            btn.appendChild(c);
            const tag = document.createElement("span");
            tag.className = "font-mono text-xs font-semibold";
            tag.style.color = confStrokeColor(it);
            tag.textContent = it.cid.replace("CAND_", "?");
            btn.appendChild(tag);
            btn.onclick = () => selectItem(it.id);
            strip.appendChild(btn);
          });
          card.appendChild(strip);
          container.appendChild(card);
        }
      } else if (currentTab === "freq") {
        const container = document.getElementById("view-freq");
        container.innerHTML = "";
        const counts = new Map();
        getVisibleItems().forEach(it => {
          if (!counts.has(it.cid)) counts.set(it.cid, []);
          counts.get(it.cid).push(it);
        });
        const sorted = [...counts.entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]));
        sorted.forEach(([cid, list]) => {
          const rep = list[0];
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `rounded-lg border p-2 text-left bg-[var(--background)] hover:border-[var(--primary)] cursor-pointer flex items-center gap-2 min-w-0 ${filterGroup === cid ? 'border-[var(--primary)]' : 'border-[var(--border)]'}`;
          const c = document.createElement("canvas");
          c.className = "pixelated rounded border border-[var(--border)] bg-white shrink-0";
          drawCropToCanvas(c, rep, 34);
          btn.appendChild(c);
          const info = document.createElement("div");
          info.className = "min-w-0 flex-1";
          info.innerHTML = `<div class="flex items-center justify-between gap-1 text-xs font-mono"><span class="font-bold truncate">${escHtml(cid)}</span><span class="font-semibold">${list.length}×</span></div><div class="text-xs text-[var(--muted-foreground)] truncate">${escHtml(signShortName(cid))}</div>`;
          btn.appendChild(info);
          btn.onclick = () => {
            filterGroup = filterGroup === cid ? "all" : cid;
            document.getElementById("selGroup").value = filterGroup;
            selectedId = rep.id;
            document.getElementById("selOverlay").value = filterGroup === "all" ? "conf" : "group";
            drawPageCanvas();
            renderInspector();
            renderActiveView();
          };
          container.appendChild(btn);
        });
      }
    }

    function populateFolioFilters() {
      const lines = [...new Set(allItems.map(x => x.line).filter(n => n > 0))].sort((a, b) => a - b);
      const selLine = document.getElementById("selLine");
      selLine.innerHTML = `<option value="all">All ${lines.length} Lines</option>` + lines.map(l => `<option value="${l}">Line ${l}</option>`).join("");

      const groups = [...new Set(allItems.map(x => x.cid))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
      const selGroup = document.getElementById("selGroup");
      selGroup.innerHTML = `<option value="all">All Signs (${groups.length})</option>` + groups.map(g => `<option value="${escHtml(g)}">${escHtml(g)} — ${escHtml(signShortName(g))}</option>`).join("");
    }

    function prefetchFolio(idx) {
      if (!MANIFEST || idx < 0 || idx >= MANIFEST.folios.length) return;
      const fol = MANIFEST.folios[idx].folio;
      const img = new Image();
      img.src = `./folios/img/${fol}.webp`;
    }

    async function loadFolioByIndex(idx, initialTarget = null) {
      if (!MANIFEST || !MANIFEST.folios.length) return;
      idx = Math.max(0, Math.min(MANIFEST.folios.length - 1, idx));
      currentIdx = idx;
      const entry = MANIFEST.folios[idx];
      const fol = entry.folio;

      // Sync UI chrome & URL query param
      document.getElementById("loadingOverlay").classList.remove("hidden");
      document.getElementById("selFolio").value = String(idx);
      document.getElementById("btnPrev").disabled = idx === 0;
      document.getElementById("btnNext").disabled = idx === MANIFEST.folios.length - 1;
      document.getElementById("folioHeading").textContent = `Rohonc Codex — Folio ${fol}`;
      document.getElementById("folioMetaBadge").textContent = `Page ${idx + 1} / ${MANIFEST.total_folios} • PDF p.${entry.pdf_page} (${entry.side})`;
      document.getElementById("mapTitle").textContent = `Folio ${fol} Segmentation Map`;
      try {
        const u = new URL(window.location.href);
        u.searchParams.set("folio", fol);
        if (!initialTarget) {
          u.searchParams.delete("token");
          u.searchParams.delete("line");
          u.searchParams.delete("rtl");
        }
        history.replaceState(null, "", u.toString());
      } catch (_) {}

      // Reset page-scoped filters
      selectedId = null;
      hoverId = null;
      filterLine = "all";
      filterGroup = "all";

      const [dataResp, imgLoaded] = await Promise.all([
        fetch(`./folios/data/${fol}.json`).then(r => r.json()),
        new Promise((resolve, reject) => {
          const im = new Image();
          im.onload = () => resolve(im);
          im.onerror = reject;
          im.src = `./folios/img/${fol}.webp`;
        }),
      ]);

      currentFolioData = dataResp;
      currentImg = imgLoaded;
      allItems = [...(dataResp.tokens || []), ...(dataResp.sidecar || [])];

      if (initialTarget) {
        let hit = null;
        if (initialTarget.token) {
          hit = allItems.find(x => x.id.toUpperCase() === initialTarget.token.toUpperCase());
        }
        if (!hit && initialTarget.line) {
          hit = allItems.find(x => x.line === initialTarget.line && (!initialTarget.rtl || x.rtl === initialTarget.rtl));
        }
        if (hit) selectedId = hit.id;
      }

      const nMain = (dataResp.tokens || []).length;
      const nConf = (dataResp.tokens || []).filter(t => t.conf === "high" || t.conf === "medium").length;
      const nNh = (dataResp.tokens || []).filter(t => t.conf === "needs_human").length;
      const nSide = (dataResp.sidecar || []).length;
      const pctConf = nMain ? (100 * nConf / nMain).toFixed(1) : "0.0";

      document.getElementById("statTotal").textContent = `${nMain} / ${entry.lines}L`;
      document.getElementById("statConfirmed").textContent = `${nConf} (${pctConf}%)`;
      document.getElementById("statUnseen").textContent = `${nNh} / ${nSide}`;

      populateFolioFilters();
      document.getElementById("loadingOverlay").classList.add("hidden");
      drawPageCanvas();
      renderInspector();
      renderActiveView();

      // Quietly prefetch next page for instant Next click
      prefetchFolio(idx + 1);
    }

    function jumpToFolioName(name) {
      if (!MANIFEST) return;
      const q = name.trim().toLowerCase();
      if (!q) return;
      const idx = MANIFEST.folios.findIndex(f => f.folio.toLowerCase() === q);
      if (idx >= 0) {
        loadFolioByIndex(idx);
      } else {
        // Also allow 1-indexed page number jump
        const n = parseInt(q, 10);
        if (!isNaN(n) && n >= 1 && n <= MANIFEST.folios.length) {
          loadFolioByIndex(n - 1);
        }
      }
    }

    // Canvas hover & click hit-testing
    const pageCanvas = document.getElementById("pageCanvas");
    const hoverTip = document.getElementById("hoverTip");
    function hitTestCanvas(ev) {
      if (!currentFolioData) return null;
      const rect = pageCanvas.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * currentFolioData.w;
      const y = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * currentFolioData.h;
      const vis = getVisibleItems();
      // Prefer smallest enclosing box
      let best = null;
      let bestArea = 1e12;
      for (const it of vis) {
        if (x >= it.x - 2 && x <= it.x + it.w + 2 && y >= it.y - 2 && y <= it.y + it.h + 2) {
          const a = it.w * it.h;
          if (a < bestArea) { bestArea = a; best = it; }
        }
      }
      return best;
    }

    pageCanvas.addEventListener("mousemove", (ev) => {
      const hit = hitTestCanvas(ev);
      const nextId = hit ? hit.id : null;
      if (nextId !== hoverId) {
        hoverId = nextId;
        drawPageCanvas();
      }
      if (hit) {
        const rect = pageCanvas.getBoundingClientRect();
        hoverTip.textContent = `${hit.cid} · ${signShortName(hit.cid)} (${hit.line > 0 ? `L${hit.line} R${hit.rtl}` : hit.conf})`;
        hoverTip.style.left = `${Math.min(rect.width - 180, Math.max(6, ev.clientX - rect.left + 10))}px`;
        hoverTip.style.top = `${Math.max(6, ev.clientY - rect.top - 26)}px`;
        hoverTip.classList.remove("hidden");
      } else {
        hoverTip.classList.add("hidden");
      }
    });
    pageCanvas.addEventListener("mouseleave", () => {
      hoverId = null;
      hoverTip.classList.add("hidden");
      drawPageCanvas();
    });
    pageCanvas.addEventListener("click", (ev) => {
      const hit = hitTestCanvas(ev);
      if (hit) selectItem(hit.id);
    });

    // Controls
    document.getElementById("btnPrev").onclick = () => loadFolioByIndex(currentIdx - 1);
    document.getElementById("btnNext").onclick = () => loadFolioByIndex(currentIdx + 1);
    document.getElementById("selFolio").onchange = (e) => loadFolioByIndex(parseInt(e.target.value, 10));
    document.getElementById("inpJump").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        jumpToFolioName(e.target.value);
        e.target.value = "";
      }
    });
    document.querySelectorAll(".qjump-btn").forEach(b => {
      b.onclick = () => jumpToFolioName(b.dataset.jump);
    });

    window.addEventListener("keydown", (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      if (e.key === "ArrowLeft") loadFolioByIndex(currentIdx - 1);
      else if (e.key === "ArrowRight") loadFolioByIndex(currentIdx + 1);
    });

    document.getElementById("selOverlay").onchange = () => drawPageCanvas();
    document.getElementById("chkIndex").onchange = () => drawPageCanvas();
    document.getElementById("chkSidecar").onchange = () => { drawPageCanvas(); renderActiveView(); };

    document.getElementById("inpSearch").oninput = (e) => { filterSearch = e.target.value; renderActiveView(); };
    document.getElementById("selLine").onchange = (e) => { filterLine = e.target.value; renderActiveView(); };
    document.getElementById("selConf").onchange = (e) => { filterConf = e.target.value; renderActiveView(); };
    document.getElementById("selGroup").onchange = (e) => { filterGroup = e.target.value; renderActiveView(); };
    document.getElementById("btnResetFilters").onclick = () => {
      filterSearch = ""; filterLine = "all"; filterConf = "all"; filterGroup = "all";
      document.getElementById("inpSearch").value = "";
      document.getElementById("selLine").value = "all";
      document.getElementById("selConf").value = "all";
      document.getElementById("selGroup").value = "all";
      renderActiveView();
    };
    document.getElementById("detGroupBtn").onclick = () => {
      const it = allItems.find(x => x.id === selectedId);
      if (!it) return;
      filterGroup = filterGroup === it.cid ? "all" : it.cid;
      document.getElementById("selGroup").value = filterGroup;
      document.getElementById("selOverlay").value = filterGroup === "all" ? "conf" : "group";
      drawPageCanvas();
      renderInspector();
      renderActiveView();
    };
    document.getElementById("btnClearGroupFilter").onclick = () => {
      filterGroup = "all";
      document.getElementById("selGroup").value = "all";
      document.getElementById("selOverlay").value = "conf";
      drawPageCanvas();
      renderInspector();
      renderActiveView();
    };

    document.getElementById("detLabelInput").oninput = (e) => {
      if (!selectedId) return;
      userLabels[selectedId] = e.target.value;
      saveLabels();
      drawPageCanvas();
      renderActiveView();
    };
    document.getElementById("btnApplyGroup").onclick = () => {
      const it = allItems.find(x => x.id === selectedId);
      if (!it) return;
      const val = document.getElementById("detLabelInput").value;
      allItems.filter(x => x.cid === it.cid).forEach(x => { userLabels[x.id] = val; });
      saveLabels();
      drawPageCanvas();
      renderActiveView();
    };

    document.getElementById("btnOrder").onclick = (e) => {
      readingOrder = readingOrder === "rtl" ? "ltr" : "rtl";
      e.currentTarget.textContent = readingOrder === "rtl" ? "Order: RTL (R1 → Rn)" : "Order: LTR (Ln → L1)";
      renderActiveView();
    };

    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.onclick = () => {
        currentTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("tab-active", b.dataset.tab === currentTab));
        ["table", "grid", "freq"].forEach(t => document.getElementById(`view-${t}`).classList.toggle("hidden", t !== currentTab));
        renderActiveView();
      };
    });

    function downloadText(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = filename; a.click();
      URL.revokeObjectURL(url);
    }

    document.getElementById("btnExportCsv").onclick = () => {
      if (!currentFolioData) return;
      const hdr = ["raw_id", "folio", "line", "rtl_idx", "canonical_id", "short_name", "confidence", "x", "y", "w", "h", "user_label"];
      const lines = [hdr.join(",")];
      getFilteredItems().forEach(it => {
        const row = [it.id, currentFolioData.folio, it.line, it.rtl, it.cid, signShortName(it.cid), it.conf, it.x, it.y, it.w, it.h, userLabels[it.id] || ""];
        lines.push(row.map(v => `"${String(v).replace(/"/g, '""')}"`).join(","));
      });
      downloadText(`rohonc_folio_${currentFolioData.folio}.csv`, lines.join("\n"), "text/csv;charset=utf-8");
    };

    document.getElementById("btnExportJson").onclick = () => {
      if (!currentFolioData) return;
      const out = {
        folio: currentFolioData.folio,
        pdf_page: currentFolioData.pdf_page,
        items: getFilteredItems().map(it => ({ ...it, short_name: signShortName(it.cid), user_label: userLabels[it.id] || "" })),
      };
      downloadText(`rohonc_folio_${currentFolioData.folio}.json`, JSON.stringify(out, null, 2), "application/json");
    };

    // Bootstrap manifest
    (async function init() {
      try {
        const resp = await fetch("./folios/manifest.json");
        MANIFEST = await resp.json();
        SIGN_CAT = MANIFEST.sign_catalog || {};
        const sel = document.getElementById("selFolio");
        sel.innerHTML = MANIFEST.folios.map((f, i) =>
          `<option value="${i}">${escHtml(f.folio)} — ${f.tokens} tok (p.${f.pdf_page})</option>`
        ).join("");
        const params = new URLSearchParams(window.location.search);
        const startFol = params.get("folio");
        const startTok = params.get("token");
        const startLine = params.get("line") ? parseInt(params.get("line"), 10) : null;
        const startRtl = params.get("rtl") ? parseInt(params.get("rtl"), 10) : null;
        let startIdx = 0;
        if (startFol) {
          const found = MANIFEST.folios.findIndex(f => f.folio.toLowerCase() === startFol.toLowerCase());
          if (found >= 0) startIdx = found;
        }
        const initialTarget = (startTok || startLine) ? { token: startTok, line: startLine, rtl: startRtl } : null;
        await loadFolioByIndex(startIdx, initialTarget);
      } catch (err) {
        document.getElementById("folioMetaBadge").textContent = "Failed to load folio manifest (serve via HTTP / GitHub Pages)";
        console.error(err);
      }
    })();
  </script>
__THEME_TOGGLE__</body>
</html>
"""


def build_folio_workbench_pages() -> None:
    docs = Path(__file__).resolve().parent.parent / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    html = (
        WORKBENCH_HTML
        .replace("__THEME_STYLE__", THEME_STYLE_BLOCK)
        .replace("__SITE_NAV__", make_site_nav("folio1r"))
        .replace("__THEME_TOGGLE__", THEME_TOGGLE_SCRIPT)
    )
    out = docs / "folio1r.html"
    out.write_text(html, encoding="utf-8")
    print(f"Built multi-folio workbench docs/folio1r.html ({len(html):,} bytes)")


if __name__ == "__main__":
    build_folio_workbench_pages()
