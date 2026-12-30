# CodegraphicParser — Rohonc Codex CV & Statistical Cryptanalysis Pipeline

An auditable, human-in-the-loop computer vision and statistical cryptanalysis pipeline for isolating, cataloging, and analyzing signs in undeciphered historical manuscripts, starting with the **Rohonc Codex** (Library of the Hungarian Academy of Sciences, MS K 114).

> **Live Interactive Site:** [Corpus Dashboard & 61-Sign Catalog](https://ganymede-lab.github.io/CodegraphicParser/) · [447-Folio Page-by-Page Workbench](https://ganymede-lab.github.io/CodegraphicParser/folio1r.html)
> **Source Manuscript:** [Rohonci Codex K 114 (MTA REAL-MS PDF)](https://real-ms.mtak.hu/80/6/Rohonci_Codex_K_114cs.pdf) (227 PDF pages: 1 cover, Folio 1r single page, 223 double-page spreads, 2 single end pages — **447 segmented folios**).

---

## Key Current Metrics (61 Verified Sign Exemplars — Post Batch 1)

| Metric | Atomic Ligatures | Split Ligatures |
|---|---:|---:|
| **Total Main Tokens (447 folios)** | 36,455 | 36,455 |
| **Confirmed Signs (`high` + `medium`)** | **28,030 (76.9%)** | 28,496 |
| **Held-Out Unseen (`needs_human`)** | 8,425 | — |
| **Sidecar Items (rules, ornaments, illustrations)** | 1,866 | 1,866 |
| **Unigram Entropy $H(X)$** | 4.9995 bits | 4.9547 bits |
| **Conditional Bigram Entropy $H(X_t \mid X_{t-1})$** | 4.3985 bits | 4.3354 bits |
| **Mutual Information (adjacent RTL pairs)** | 0.5743 bits | 0.5893 bits |
| **Entropy Drop vs. Shuffled-Within-Line Null** | **$z = -98.33$** | **$z = -98.49$** |
| **Positional Boundary Bias ($G$-test)** | **$G = 728.22$ ($p = 4.4\times 10^{-96}$)** | **$G = 714.20$ ($p = 3.5\times 10^{-95}$)** |
| **Zipf Slope ($\beta$ / KS)** | $-1.592$ (KS `0.437`) | $-1.587$ (KS `0.436`) |
| **Short-Line Alignment (2–5 tokens, $n=330$)** | **Mean $x_{\text{norm}} = 0.620$ (56.1% flush-right)** | Confirms RTL writing direction |

---

## Architecture (3 Stages)

1. **Stage 1 — Folio 1r Edge-Case Resolution & Canonical Exemplars (`src/segment_page.py`, `src/wide_split_guard.py`, `src/stage1_resolve.py`)**
   - Isolates text lines and components on Folio 1r with bleed-through suppression, underline/ornament separation, enclosed-dot `( · )` eye merging, and wide-cut guardrails (`cc > 1` closed-knot protection, `[0.25W, 0.75W]` interior margin guard, and child-similarity threshold `sim >= 0.65`).
   - Resolves wide crops deterministically into `KEEP_LIGATURE`, `SPLIT_COMPOUND`, or `QUARANTINE` (`output/stage1/folio1r_audit_table.csv`).
   - Builds dual stroke + HOG + log-aspect visual embeddings (`output/stage1/exemplars.npz`) and maintains neutral visual descriptions in `output/stage1/sign_catalog.json`.

2. **Stage 2 — 300-DPI Double-Page Spread Splitter & Multi-Folio Corpus (`src/stage2_split_spreads.py`, `src/stage2_segment_corpus.py`, `src/stage2_suspicious_pairs.py`, `src/stage2_cluster_unseen.py`)**
   - Splits all 223 double-page spreads at 300 DPI grayscale via vertical spine/ink-density gutter detection across the 35–65% band, generating a full QA contact sheet (`output/stage2/spread_gutter_qa.png`).
   - Masks framed illustrations cleanly, normalizes every folio to Folio 1r scale in right-to-left (`rtl_idx`) reading order, routes rules/dot-rosettes/marginalia to `corpus_sidecar.csv`, matches against verified exemplars (`high <= 0.16`, `medium <= 0.23`, else `needs_human`), and clusters recurring unseen signs (`NEW_01`–`NEW_20`) for human-in-the-loop review.

3. **Stage 3 — Baseline Corpus Statistics, Interactive Dashboard & 447-Folio Workbench (`src/stage3_corpus_stats.py`, `src/build_folio_assets.py`, `src/build_stage3_dashboard.py`)**
   - Computes unigrams, strict adjacent RTL bigrams (enforcing `dx <= 14 px` and sidecar barriers), PMI/NPMI, Shannon & conditional bigram entropy vs. Monte Carlo shuffled baselines, Zipf OLS + KS diagnostics, and line-initial/interior/final positional bias ($\chi^2$ and $G$-test).
   - Builds the live GitHub Pages site (`docs/`) and standalone HTML artifacts:
     - `docs/index.html` (`output/stage3/rohonc_corpus_dashboard.html`) — Stage 1–3 audit, entropy/Zipf/PMI/positional charts, High-Priority Human Token Queue, Daily Decipherment Quest Board (`Q1`–`Q5`), and searchable **61-sign catalog** with RTL neighbor inspector and **expandable visual occurrences explorer** (lazy-loaded `<canvas>` crops across all 28,030 confirmed occurrences).
     - `docs/folio1r.html` + `docs/folios/` — Lazy-loaded **447-Folio Page-by-Page Workbench** with WebP folio scans, per-folio JSON overlays, and per-sign occurrence indexes (`docs/folios/signs/*.json`).

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download source manuscript PDF into data/
mkdir -p data
curl -L -o data/Rohonci_Codex_K_114cs.pdf "https://real-ms.mtak.hu/80/6/Rohonci_Codex_K_114cs.pdf"

# 2. Run Stage 1 + human-verified exemplar splits/promotions (G01–G63)
PYTHONPATH=. python src/segment_page.py
PYTHONPATH=. python src/stage1_resolve.py
PYTHONPATH=. python src/stage1_split_g20.py
PYTHONPATH=. python src/stage1_split_g46.py
PYTHONPATH=. python src/stage1_promote_g56.py
PYTHONPATH=. python src/stage1_promote_batch1.py

# 3. Run Stage 2 (300-DPI spread splitter + 447-folio segmentation + watchlist + unseen clustering)
PYTHONPATH=. python src/stage2_split_spreads.py
PYTHONPATH=. python src/stage2_segment_corpus.py
PYTHONPATH=. python src/stage2_suspicious_pairs.py
PYTHONPATH=. python src/stage2_variant_watchlist.py
PYTHONPATH=. python src/stage2_cluster_unseen.py

# 4. Run Stage 3 statistics, 447-folio/sign assets & rebuild GitHub Pages dashboard
PYTHONPATH=. python src/stage3_corpus_stats.py
PYTHONPATH=. python src/build_folio_assets.py
PYTHONPATH=. python src/build_stage3_dashboard.py
```

---

## Repository Map

- [`DEV_NOTES.md`](DEV_NOTES.md) — Full chronological engineering log, paleographic discoveries, bug fixes, human-in-the-loop audit decisions, and queued next steps.
- `src/` — All Stage 1–3 segmentation, matching, clustering, statistics, folio-asset, and HTML bundling scripts.
- `docs/` — Deployed GitHub Pages site (`index.html`, `folio1r.html`, `folios/img/*.webp`, `folios/data/*.json`, `folios/signs/*.json`).
- `output/stage1/` — Folio 1r deterministic audit tables, `sign_catalog.json`, `exemplars.npz`, promoted exemplar crops, and wide-crop audit sheets.
- `output/stage2/` — Spread manifest, 447-folio token table (`corpus_tokens.csv`), sidecar & variant watchlist tables, and human-review visual galleries (`needs_human_candidates_sheet.png`, 300-DPI zooms, etc.).
- `output/stage3/` — Statistical JSON/CSV reports (`stage3_stats.json`, PMI bigrams, positional lifts, communicative pairs) and standalone `rohonc_corpus_dashboard.html`.
- `output/page_001/` — Folio 1r crops, annotated overlay, contact sheet, and interactive `rohonc_page1_table.html`.

> **Methodological Note:** All sign IDs (`G01`–`G63`, `G20A`/`G20B`, `G46A`/`G46B`) are strictly neutral visual identifiers. Any Unicode lookalikes (`∇`, `乙`, `Я`, `୨`, `( · )`, `·)`) appearing in notes or UI labels are visual shorthand only — never phonetic or linguistic claims.
