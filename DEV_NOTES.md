# CodegraphicParser — Development & Paleographic Audit Notes

Chronological engineering log, paleographic observations, bug fixes, human-in-the-loop sign audit decisions, and active roadmap for the **Rohonc Codex** (`MS K 114`, Library of the Hungarian Academy of Sciences) computer vision and statistical cryptanalysis pipeline.

---

## 1. Guiding Principles & Guardrails

1. **Neutral Sign IDs Only:** Every canonical token carries a neutral label (`G01`–`G63`, `G20A`/`G20B`, `G46A`/`G46B`). Unicode lookalikes (`∇`, `乙`, `Я`, `୨`, `( · )`, `·)`) are strictly casual visual shorthand for human review — never phonetic or linguistic assumptions.
2. **Human-in-the-Loop Promotion:** Unseen clusters (`needs_human`) are never auto-promoted into the confirmed corpus without visual inspection across multiple folios.
3. **Clean Separation of Concerns:** Non-textual elements (`UNDER` underlines, `DOT_C` multi-dot rosettes, `ORNAM` colophon ornaments, `ILLUS` framed illustrations, `NOISE`) are routed to sidecar tables and act as hard adjacency barriers for bigram statistics.
4. **Wide-Cut Guardrails (`src/wide_split_guard.py`):**
   - **Rule 1 (Closed-Knot & Similarity Gate):** Protect `cc == 1` continuous strokes / closed knots (via `cv2.RETR_CCOMP` contour hierarchy) against automatic vertical projection cuts unless explicitly human-flagged; reject any automatic split where both child similarities fall below `sim >= 0.65` (`dist <= 0.35`).
   - **Rule 2 (Interior Cut Margin Guard):** Every automatic horizontal split coordinate `cut_x` must sit inside `[0.25 * W, 0.75 * W]` so edge valleys never strand tiny tail fragments (e.g., Folio 1r `L03 R06`).

---

## 2. Stage 1 — Folio 1r Segmentation & Deterministic Edge-Case Audit

### Scripts & Outputs
- `src/inspect_pdf.py` → Verified 227-page PDF layout: p.1 cover, p.2 single Folio 1r (`451×543` physical reference scale, 11 text lines), p.3–225 double-page spreads (`223` spreads), p.226–227 single end pages.
- `src/segment_page.py` → Reusable Folio 1r & multi-folio segmentation engine:
  - Page boundary masking & local-background ink extraction (`ink_thresh=74`, `max_ink_gray=138`).
  - Underline detachment requiring `bw >= 42`, `bw/bh >= 5.0`, `min(att_above, att_below) < 0.30`, `max < 0.55` (preventing false cuts through pretzel crossbars).
  - Line detection & RTL (`R01, R02, …`) ordering.
  - Component grouping: dot-cluster separation (`≥ 3` dots → `dot_cluster`), stacked/broken-hairline endpoint rejoining (`min_pixel_distance <= 2.6 px`), Step 3b enclosed-dot `( · )` eye merger, and Step 3c detached right vertical leg merger (`G34`).
- `src/stage1_resolve.py` & `src/stage1_inspect_wide.py` → Deterministically audited 19 wide crops, ligatures, and quarantined elements on Folio 1r (`output/stage1/folio1r_audit_table.csv`, `wide_crops_audit_sheet.png`).
- `src/build_workbench.py` → Generated standalone interactive Folio 1r character table & overlay (`output/page_001/rohonc_page1_table.html`).

### Key Stage 1 Engineering Fixes
- **Abandoned Hysteresis Binarization:** Testing 3-iteration geodesic dilation (`grow_thresh=58`) re-bridged adjacent glyphs and re-introduced bleed specks; reverted to crisp local-background thresholding + exact endpoint rejoining.
- **Explicit Similarity vs. Distance Reporting:** Updated `wide_split_guard.py` and `stage1_inspect_wide.py` to print both `sim` (`0–1`, higher = closer) and `dist = 1 - sim` so audit metrics are unambiguous.
- **Protected Ligatures on Folio 1r:** Confirmed `G14` (pretzel knot), `G25` (sweeping cross-loop), `G34` (3/4-legged top-bar), `G35` (sweeping double-wave), `G41` (left-margin diagonal sweep), and `G55` (overarching canopy) as `KEEP_LIGATURE`, while preserving constituent `base_family_guesses` for Stage 3 split-ligature sensitivity passes.

---

## 3. Stage 2 — 300-DPI Spread Splitter & 447-Folio Corpus

### Spread Splitting (`src/stage2_split_spreads.py`)
- Rendered all 223 double-page spreads (`PDF p.3–225`) at 300 DPI grayscale.
- Computed vertical ink-density / spine profiles across the middle 35–65% band to locate the gutter valley (with midpoint fallback).
- Exported 446 split folio crops + 3 single pages (`447` active text folios), `spreads_manifest.csv/.json`, and `spread_gutter_qa.png`.
- **QA Result:** Median single-page aspect ratio `0.817 ± 0.032`. Only **3 spreads flagged** (`p.75`, `p.95`, `p.225` due to slight L/R aspect asymmetry), all visually verified dead-center in the gutter spine.

### Multi-Folio Segmentation & Stable ID Matching (`src/stage2_segment_corpus.py`)
- Normalized every folio to `target_h = 543` to match Folio 1r physical scale.
- **Illustration Masking Fix:** Early `(5,5)` morphological dilation fused dense text lines on `1v`, `4v`, `5r`. Fixed by detecting framed drawings directly on the undilated ink mask (`bh >= 60, bw >= 60, area >= 700`), cleanly routing illustrations to `corpus_sidecar.csv`.
- **Dual Visual Embedding:** 784-D stroke grid (`0.55` weight) + 288-D HOG (`0.35` weight) + log-aspect delta (`0.10` weight). Confidence thresholds: `high <= 0.16`, `medium <= 0.23`, else held out as `needs_human` (`UNMATCHED_CANDIDATE`).
- **Topological Tie-Breaker:** Added `G03` (closed-bowl `9`) vs. `G05` (open crescent `)`) hole check to prevent confusion between visually close curves.
- **Sidecar & Gap Adjacency Barriers (`dx <= 14 px`):** After catching an artificial `G23 → G05` bigram on `77r L3` bridged across a 9-dot rosette routed to sidecar (`+22 px` gap), added strict sidecar-span interception checks and `dx <= 14 px` caps in both `stage3_corpus_stats.py` and `stage2_suspicious_pairs.py`.

---

## 4. Human-in-the-Loop Paleographic Audits & Corpus Refinements

### A. Unified Closed Eye `( · )` (`G17`) & Priority 1/2 Merges
- **Finding:** Initial tight-gap high-PMI scan (`suspicious_pairs_pre_fix.png`) revealed that Step 4 dot attachment was splitting the `( · )` eye symbol into left `(·` + right `)` across four artificial PMI pairs, and detaching the rightmost leg of `G34`.
- **Fix:**
  - Implemented **Step 3b** in `segment_page.py`: both 3-component `( · )` and 2-component kissing-dot 5-zone pupil geometry (`left_wall >= 0.35`, `right_wall >= 0.35`, `pupil >= 0.25`, `top_gap <= 0.15`, `bot_gap <= 0.15`, plus `compact_eye` bounds `comb_w <= 21` to prevent false merges on Folio 1r `L04 R16+R17`). Merged **764** split eye halves into unified `G17` (`715+` confirmed).
  - Implemented **Step 3c** (Priority 1): merges detached rightmost vertical leg back under tall top-barred `G34` signs.
  - Added Priority 2 post-match merge for `G02 → G19` → `G17`.

### B. Splitting Overloaded Exemplars (`G20` → `G20A`/`G20B`, `G46` → `G46A`/`G46B`)
- **`G20` Split (`src/stage1_split_g20.py`):** Human audit of `G20 → G20` pairs spotted two distinct glyphs mixed inside `G20`:
  - **`G20A` (`乙` / clean 2-stroke Z-foot):** `981` confirmed tokens; forms striking repeating runs **strictly capped at length 1–3** (`410` singles, `228` pairs, `39` triples, **`0` runs of 4+**; see `g20a_runs_gallery.png`). Confirmed as separate repeating tokens, not a single multi-Z ligature.
  - **`G20B` (`Я` / branched K-hook):** `640` confirmed tokens; pairs strongly after `G20A` and before `G08`.
- **`G46` Split (`src/stage1_split_g46.py`):** Human audit of `G46 → G03` (`g46_g03_all_zoom.png`) separated:
  - **`G46A` (`୨` / tall 7-hook):** `296` confirmed tokens; strongly pairs before `G05` (`+1.70` PMI) and `G03` (`+0.96` PMI), line-final lift `1.72×`.
  - **`G46B` (`5` / compact S-sign):** `732` confirmed tokens; chance-level pairing before `G03`/`G05`.
  - Quarantined singular anomaly `72r L8` (plus `77r L3` and `13v L2`) into `output/stage2/isolated_watchlist.csv`.
  - Logged `G46A → G05`, `G46A → G03`, `G46B → G03`, `G20A → G20A`, and `G20A → G20B` as confirmed **communicative pairs** (separate tokens, NOT merged) in `output/stage3/communicative_pairs.csv`.

### C. Promoting `G56` (Curved Dotted-`i` Lead-In) (`src/stage1_promote_g56.py`)
- **Finding:** Examining `g20a_runs_gallery.png` revealed a recurring curved dotted-`i` sign consistently preceding `G20A` runs (not present on Folio 1r).
- **Promotion:** Seeded from 16 verified occurrences (`medoid: 93r L4`, verified 16/16 spotless in `g56_seed_verify.png`) and promoted into `exemplars.npz` (bringing verified inventory to **54 centroids**).
- **Result:** `427` confirmed occurrences across 447 folios; **78% followed by `G20A`** (`0×: 94`, `1×: 152`, `2×: 178`, `3×: 3`), instantly becoming the **#1 PMI bigram in the entire corpus** (`G56 → G20A`: `333×`, PMI `+4.265`, NPMI `+0.744`) with a strong line-initial lift (`2.06×`).

### D. Top-20 Unseen Candidate Review (`src/stage2_cluster_unseen.py`, `NEW_01`–`NEW_20`)
Clustered `7,891` clean `UNMATCHED_CANDIDATE` tokens into 119 recurring families (`≥ 20` tokens each) and rendered Top 20 (`NEW_01`–`NEW_20`, covering `2,107` tokens / `26.7%` of the unseen pool) in `output/stage2/needs_human_candidates_sheet.png`.

**Human Review Decisions Completed (`NEW_01`–`NEW_09`):**
- **`NEW_01`–`NEW_06` — Approved for Promotion (`G57`–`G62`):** All 6 rows verified internally consistent across diverse folios:
  - `NEW_01` (`182×`, reversed `F`) → `G57`
  - `NEW_02` (`159×`, `B`/double-triangle — check overlap with `NEW_13` [`85×`] when reviewing `NEW_10`–`NEW_20`) → `G58`
  - `NEW_03` (`145×`, flat right-angled wedge) → `G59`
  - `NEW_04` (`133×`, wide twin-loop) → `G60`
  - `NEW_05` (`124×`, `o`+wedge compound) → `G61`
  - `NEW_06` (`110×`, `Y`/hook) → `G62`
- **`NEW_07` (`110×`) — Segmentation Bug Caught (Miniature Eyes):** Miniature `( · )` eyes with arc heights `8–9 px` missed the Step 3b `H >= 10` floor, leaving their `(·` halves unmerged. **Queued Fix:** lower Step 3b height floor to `≥ 8 px` so miniature eyes auto-merge into `G17`.
- **`NEW_08` (`104×`) — Major Discovery (`·)` Structural Marker & `·) X ·) Y` Cadence):**
  - Native 300-DPI line-context inspection (`new08_300dpi_context.png`, `new08_clean_gallery.png`) showed Step 3b-1 was accidentally swallowing `∇` (`G01`) whenever standalone `·)` sat to its right (`2v L1`, `3r L12`, `5v L8`, `125r L3`, `5v L7`, `7r L10`, `16r L1`; outlier `69r L1` rejected).
  - **Key Paleographic Finding:** Looking at surrounding RTL line context exposed repeating parallel phrases:
    - **`·) → ∇ → ·) → ∇`** back-to-back on `2v L1`, `3r L12`, `125r L3`
    - **`·) → | → ·) → ∇`** across three different lines/folios (`5v L7`, `5v L8`, `7r L10`)
    - Plus **`·) → 9`** (`158v L3`, `158v L5`) and standalone `·)` on Folio 1r (`L05_R02`, currently mixed inside `G12`).
  - **Decision:** Separate `∇` and `·)` via a concave-`(` left-arc guard in Step 3b-1; promote **`·)`** as its own standalone canonical sign; keep symmetric `( · )` (`G17`) merged and add an **eye-variant watchlist** tracking double-dot / colon iterations (`125r L3` `( : )`, `3r L12` `:)`).
- **`NEW_09` (`100×`) — Mixed Bucket + Two Major Discoveries:**
  - Native 300-DPI inspection (`new09_300dpi_zoom.png`) showed `NEW_09` mixed touching `∇ → )` (`G01 → G05`) pairs (`195r L4`, `5v L13`, `106r L6`) with a continuous `cc=1` loop-stem (`26r L10`, `47r L9`) and `62v L2`. **Decision:** Do NOT promote mixed `NEW_09`.
  - **Brand-New Sign Discovered via `62v L2` (`match_62v_L2_300dpi.png`, `match_186r_L9_300dpi.png`):** User pushed back on dismissing faded `62v L2`; corpus-wide matching uncovered a crisp recurring **open-`4` / `ㄐ`-hook** sign (`186r L9`, `62v L2`, `17r L7`, `19v L6`, `14v L5`, `207v L5`, `23r L7`, `21r L5`, `145v L5`), preceded immediately by `G05` `)` in 7 of 9 crisp copies! **Queued for promotion.**
  - **`∀` (Horned Upside-Down `A`) vs. `∇` (Flat Closed Delta) Test (`g01_nabla_vs_upsideA_300dpi.png`, `strict_upsideA_300dpi.png`):** Unbiased isolated-CC topological test across all `2,411` confirmed `G01` tokens found:
    - Closed flat `∇` (`1,216` tokens): `Prev G03 = 32.4%`, line-final `3.0%`.
    - Closed horned `∀` (`40` tokens — `195r L4`, `2v L5`, `3r L1`, `23r L12`, `217v L8`): identical predecessor distribution (`Prev G03 = 25.0%`, `p = 0.54`), but **6.7× higher line-final rate (`20.0%` vs `3.0%`, $p = 1.3\times 10^{-6}$)** — strong candidate for a line-final scribal flourish/allograph or rare final sign.
    - Open `V`/`4`-hook (`40` tokens, no closed triangle): distinct profile (`Prev G05 = 17.5%`, `Next G05 = 0.0%`).
    - **Decision:** Keep `∀` inside `G01` and log on the **variant watchlist** before deciding whether to split `G01B`.

### E. Right-to-Left (RTL) Writing Direction Quantitative Check
- Prompted by scribal ductus observation while handwriting signs (right-to-left top-bar overshoot on `195r L4`), verified short-line alignment across all 447 folios:
  - Across **330 short lines** (2–5 tokens), mean horizontal center is **`x_norm = 0.620`**, with **56.1% (`185`) flush-right (`x_norm >= 0.58`)** vs. **27.9% (`92`) left** (mostly captions beside illustrations) — quantitatively confirming flush-right / ragged-left RTL layout alongside `G56 → G20A` and `·) → X` directional structure.

### F. Interactive Sign Catalog & Search (`output/stage1/sign_catalog.json`, `rohonc_corpus_dashboard.html`)
- Built a persistent 54-sign visual naming registry (`sign_catalog.json`) with neutral short names, stroke descriptions, and search keywords.
- Updated `src/build_stage3_dashboard.py` to enrich each sign with real per-sign strict RTL predecessor/follower bigrams (`top_prev`, `top_next`) and diverse high-confidence sample folio locations (`samples`).
- Added a **Header Quick Search**, dedicated **Sign Catalog & Search** tab (filter by class/status/frequency, sort by count/ID/boundary lift), **Tap-to-Inspect Detail Panel**, and cross-tab click-to-inspect across `rohonc_corpus_dashboard.html`.

### G. Batch 1 Execution Results (54 → 61 Verified Exemplars) & Multi-Folio Dashboard
- **Spoiler-Free Decipherment Protocol:** Locked in strict spoiler-free practice mode until our independent CV + human-in-the-loop sign inventory approaches the ~800-sign scale, followed by independent line/structural grammar analysis before consulting any 2018 translations.
- **Step 3b Segmentation Fixes Applied (`src/segment_page.py`):**
  - Lowered Step 3b height/width floors (`8 <= H <= 22`, `10 <= W <= 26`) with miniature-eye pupil clause so `NEW_07` mini-eyes auto-merge cleanly into `G17` (`103v L2`: 2× high-confidence `G17`).
  - Added `is_left_eye_arc()` concave-`(` left-spine guard in Step 3b-1 (rejecting closed holes and right-heavy `∇`/`9` or thin `|`), cleanly un-merging `NEW_08` into `G02` (`·)`) + `G01` (`∇`) without introducing a duplicate sign ID (Folio 1r regression verified spotless at `171/171`).
- **Batch 1 Sign Promotions (`src/stage1_promote_batch1.py`, 54 → 61 exemplars):**
  - `G57` (Reversed `F`-Hook, `320×`), `G58` (Double-Triangle `B`, `404×` — automatically absorbed old `NEW_13`!), `G59` (Flat Right-Angled Wedge, `853×`), `G60` (Wide Twin-Loop Ribbon, `314×` — instant #9 corpus PMI bigram `G20A → G60`, `72×`, `+3.002`), `G61` (Circle-Wedge Compound, `1,012×`!), `G62` (Hooked `Y`-Stem, `352×`), and `G63` (`186r L9` / `62v L2` Open-`4` Hook, `125×`, preceded by `G05` `44×` [35%]).
- **Corpus Coverage & Statistical Shift (`V = 61`, 447 folios):**
  - Confirmed coverage jumped **71.3% (`25,888`) → 76.9% (`28,030 / 36,455`)**; clean unseen pool dropped `7,891 → 6,081`.
  - Strict RTL bigrams rose `17,719 → 20,687`; MI rose `0.5432 → 0.5743 bits`; entropy drop vs. shuffled-within-line strengthened from **`z = -70.78` → `z = -98.33`** (atomic) / **`z = -98.49`** (split).
  - Zipf slope relaxed from `-1.706 → -1.592` (`KS: 0.456 → 0.437`); positional bias strengthened to **`G = 728.22` ($p = 4.4\times 10^{-96}$)**.
  - Newly un-merged `G02` (`·)`) jumped to `425×` confirmed, lighting up `G02 → G07` (`55×`), `G02 → G01` (`50×`), and `G02 → G09` (`14×`).
- **Variant Watchlist (`src/stage2_variant_watchlist.py`):** Saved `output/stage2/variant_watchlist.csv/.json` tracking **15 `EYE_MULTI_DOT`** candidates (`125r L3`, etc.) and **35 `G01_HORNED_A` (`∀`)** tokens (**22.9%** line-final).
- **Live GitHub Pages Site (`docs/`):** Deployed interactive Corpus Dashboard + 61-Sign Searchable Catalog + High-Priority Human Token Queue + 5 Daily Quest Sets (`docs/index.html`) AND lazy-loaded **447-Folio Page-by-Page Workbench** (`docs/folio1r.html` + `docs/folios/`).

### H. 447-Folio Page-by-Page Workbench & Expandable Visual Occurrences Explorer (`src/build_folio_assets.py`, `src/build_folio_workbench_pages.py`, `docs/`)
- **Lazy-Loaded 447-Folio Asset Pipeline (`src/build_folio_assets.py`):**
  - Exported normalized WebP scans (`docs/folios/img/{folio}.webp`, `11.74 MB` across 447 folios, ~27 KB/page), per-folio token JSONs (`docs/folios/data/{folio}.json`, `5.89 MB`), and `docs/folios/manifest.json` (`63.2 KB`).
  - Upgraded `docs/folio1r.html` into a full **447-Folio Page-by-Page Workbench** with `◀ Prev` / `Next ▶` buttons, folio dropdown (`1r`–`224r`), quick-jump box, `←`/`→` keyboard navigation, `?folio=93r` deep-linking, confidence/line/sign overlays, zoomed glyph inspector, line strips, and per-folio CSV/JSON export.
- **Expandable Visual Occurrences Explorer (commit `f11bfab`):**
  - Extended `src/build_folio_assets.py` to export 61 compact per-sign occurrence indexes under `docs/folios/signs/{cid}.json` (`1.35 MB` total covering all **28,030** confirmed tokens; row schema `[fol, ln, rtl, x, y, w, h, conf, dist, prev, next, pos]`).
  - Added **`▸ Expand All Visual Occurrences (N)`** directly inside the Sign Detail Inspector in `docs/index.html`: lazily fetches the sign's JSON index and crops live `<canvas>` thumbnails on the fly from cached `docs/folios/img/{fol}.webp` scans (zero duplicate image storage).
  - Supports **24-at-a-time** incremental loading (`Load 24 More`, `+96 More`, `Reset to 24`), **Table** (with RTL context `prev → sign → next`, dimensions, confidence/boundary badges, distance, and `Open ↗` workbench deep link) vs. **Visual Grid** contact-sheet toggle, filters (`All`, `High`, `Med`, `Line-Initial`, `Line-Final`, folio/neighbor search), and **Folio Order / Best Match First / Outliers First** sorting for rapid visual QA of high-distance edge cases.
- **Documentation & Git Hygiene:** Added `notebook_paper_draft.md` and `*.notebook.md` to `.gitignore` so running Gemini Notebook paper drafts stay strictly local and out of GitHub while engineering notes live in `DEV_NOTES.md`.

### I. v2 Crisp Multi-Exemplar Matcher & Per-Sign Catalog Purity Audit (`src/glyph_matcher.py`, `src/stage2_rematch_v2.py`)
- **Critical Discovery via Visual Occurrences Explorer:** Inspecting `G61` (`1,012` occurrences) revealed that averaging 25 crops into a single `3×3`-blurred `28×28` centroid turned wide `2:1` signs into a smooth horizontal cosine "gravity well" that pulled in hundreds of unrelated wide glyphs (even at `high` confidence `d=0.146–0.156` on `1v L2 R6`, `1v L2 R12`, `1v L13 R5`) and lacked a physical scale guard (allowing `44×20 px` and `9×4 px` tokens to match `22×12 px` `G61`).
- **v2 Crisp Multi-Exemplar Matcher (`src/glyph_matcher.py`):**
  - Replaced blurred mean centroids with **148 crisp, un-averaged exemplars** across 61 signs (`output/stage1/exemplars_v2.npz`, taking `min` distance across crisp Folio 1r + verified tight sibling seeds; harvested exact unpadded tight crops for `G20A`, `G20B`, `G46A`, `G46B`, `G56` to avoid display-thumbnail neighbor bleed).
  - Combined 5 complementary visual channels with hard per-channel safety gates (`high`: `v2_dist <= 0.188`, `d_hog <= 0.265`, `d_iou <= 0.42`, `max_scale <= 0.38`; `medium`: `v2_dist <= 0.228`, `d_hog <= 0.320`, `d_iou <= 0.48`, `max_scale <= 0.45`): tight-cropped `28×28` sharp stroke (`sigma=0.35`), fine 9-orientation `6×6`-cell HOG (`576-D`), binary foreground IoU, symmetric Chamfer distance, and physical scale consistency (`|log(w/w_ref)|`, `|log(h/h_ref)|`).
- **Dramatic Purity & Information-Theory Improvement (`src/stage2_rematch_v2.py`):**
  - `G61` purified from **`1,012 → 76`** (ejecting all 7 false `1v` tokens cleanly to `needs_human` at `d=0.29–0.46`; revealing `G61` as #2 line-final lift at **`2.62×`**). `G14` purified `471 → 76`, `G60` `314 → 161`, `G15` `496 → 3` (pure nested triangles).
  - Confirmed corpus tightened from an inflated `28,030 (76.9%)` to a **high-purity `13,584 (37.3%)`** (`7,534 high`, `6,050 med`), causing **Mutual Information to nearly double (`0.574 → 1.069 bits`)**, conditional bigram entropy to drop **`4.40 → 3.23 bits`** (`Δ = -0.85 bits`, `z = -52.3` atomic / `-67.4` split), and `G56 → G20A` PMI to sharpen to **`+4.754` (`NPMI +0.804`)**.
- **Per-Sign Catalog Purity Audit UI (`docs/index.html`, `output/stage2/purity_audit.json`):**
  - Added `Needs Audit` / `Unaudited` filters, `Sort: Purity (Audit First)`, per-sign purity badges (`High%`, `MedD`, `Seeds`), inline `Clean ✓ / Tighten Cutoff / Split Group / Rebuild Seed` audit buttons, `Next Group ▶` stepping, and `Copy Audit` export right inside the Sign Catalog tab.

### J. Human Catalog Audit Batch 1 (`G61`, `G12`, `G06`, `G01`, `G01A`, `G31`) & Persistent Overrides Registry (`output/stage1/human_overrides.json`)
- **Persistent Human Override & Decision Registry (`output/stage1/human_overrides.json`):**
  - Created a structured JSON registry read directly by `src/stage2_rematch_v2.py` so every manual token promotion/reassignment/ejection and group-level decision survives future re-matching runs.
- **Retired Non-Unique / Touching-Pair Groups (`61 → 60` active signs):**
  - **`G61` Retired (`retire_and_split`):** Visual audit confirmed `G61` is a touching-pair merge of existing signs (`G01 → G06` / `G01 → G05`), not a standalone sign. Removed `G61` from `sign_catalog.json`, `promoted_crops/G61.png`, and `docs/folios/signs/G61.json`.
  - **`G12` Retired (`retire_and_redistribute`):** Visual & corpus breakdown confirmed 0 unique `G12` tokens (`212` matched `G02` `·)`, `41` matched `G06` `o`, `0` matched `P001_L09_R12` `U`-cup). Remapped Folio 1r tokens (`P001_L05_R02`, `P001_L09_R14` → `G02`; `P001_L03_R10` → `G06`; `P001_L09_R12` → `needs_human`), unifying `G02` (`367 → 515` confirmed).
- **Cleaned Folio 1r Seeds (`G06`, `G31`) & Spun Out `G01A` (`∀`):**
  - **`G06` Seed Cleanup:** Ejected 3 non-ring Folio 1r tokens (`P001_L04_R09` double-arc `))`, `P001_L09_R10` & `P001_L09_R11` open arches `∩`) from `G06` seeds (`1,054` confirmed, `50.2% high`).
  - **`G01` Audit & `G01A` Spin-Out (`Horned Upside-Down A (∀)`):**
    - Promoted 5 medium `G01` tokens to `high` (`1v L4 R10` / `P003_L_L04_R10`, `1v L6 R12` / `P003_L_L06_R12`, `2r L3 R18` / `P003_R_L03_R18`, `2v L1 R9` / `P004_L_L01_R09`, `2v L1 R16` / `P004_L_L01_R16`) and locked messy scribal hand `1v L9 R5` (`P003_L_L09_R05`) at `medium`.
    - Spun out **`G01A` (`∀`)** anchored on `2v L5 R9` (`P004_L_L05_R10`, `promoted_crops/G01A.png`) with a `has_top_horns()` topological guard keeping flat `∇` cleanly in `G01`: **`23` confirmed (`65.2% high`, `MedD=0.161`, `clean`)**, while `G01` sits at **`1,131` (`77.5% high`, `MedD=0.165`, `clean`)**.
  - **`G31` Rebuilt (`Upside-Down Delta with Descending Leg`):** Ejected stray `v`-like Folio 1r seed `1r L2 R13` (`P001_L02_R13` → `UNMATCHED_V`, `needs_human`) and added 3 verified Folio 4r seeds (`4r L6 R2` / `P005_R_L06_R02`, `4r L7 R11` / `P005_R_L07_R11`, `4r L10 R3` / `P005_R_L10_R03`), lifting `G31` from **`2 → 347` confirmed (`72.0% high`, `MedD=0.165`, `clean`)**.
  - **Priority-2 Split-Eye Merge:** Added `G02 → G19/CAND_G19` → `G17` post-match guard inside `stage2_rematch_v2.py` (`8` pairs merged, `G17`: `270 → 278`).
- **Updated Stage 3 Metrics (`V = 60`, `164` crisp exemplars):**
  - Confirmed corpus: **`13,774 / 36,447` (`37.8%`, `7,864 high`, `5,910 med`)**; strict RTL bigrams: **`5,705`**; `H(X) = 4.3791`, `H(Xt|Xt-1) = 3.2921`, **MI = `1.0614 bits`** (`z = -53.72` atomic / `-64.00` split); `G56 → G20A` PMI **`+4.952` (`NPMI +0.804`)**.
- **Occurrences Explorer `raw_id` Support (`src/build_folio_assets.py`, `docs/index.html`):**
  - Appended `raw_id` as the 13th column in all 60 `docs/folios/signs/{cid}.json` files and rendered exact `raw_id`s directly on Occurrences Explorer Table rows and Visual Grid cards (plus `&token={raw_id}` workbench deep links).

### K. Human Catalog Audit Batch 2 (`G01B` Solid Filled Wedge Spin-Out & Selective `G59` Retirement)
- **Spun Out `G01B` (`Solid Filled Wedge ▼`, anchored on `5r L8 R14` / `P006_R_L08_R14`):**
  - Human review flagged `5r L8 R14` (`17×15`) as an intentional, sharply bounded solid-filled wedge sitting two tokens away from crisp hollow `G01` (`5r L8 R16`) on the exact same line (and appearing on the same folio as hollow `∇` across 70% of folios).
  - Built a bidirectional `G01` ↔ `G01B` interior-fill topological guard in `src/stage2_rematch_v2.py` (`is_solid_filled_wedge`: `w>=13`, `h>=10`, `hole_area==0`, `solidity>=0.80`, `interior_p90_dark>=65`, midpoint-threshold pinhole check `s_holes45==0`, and deep `5×5` eroded core `>= 35 px`) plus `output/stage1/promoted_crops/G01B.png`: **`114` confirmed (`83.3% high`, `MedD=0.131`, `clean`, #5 corpus Line-Final Lift `2.07×`)**.
- **Retired `G59` (`Flat Right-Angled Wedge`) with Zero-Outlier Selective Re-Matching (`61 → 60` active signs):**
  - Distributional comparison showed `G59` had `0.959` predecessor cosine and `0.961` follower cosine vs. `G01` (vs. `0.762` follower cosine for distinct `G31` and `0.863` for `G01B`) and looked visually identical to `G01` across 104 same-line pairs (`12r L4`, `10v L8`, `5v L3`).
  - Rather than blindly merging `G59` tokens into `G01`, retired `G59`, added only 1 crisp hollow wide seed (`105v L5 R13` / `P107_L_L05_R13`, `17×11`) + 1 compact hollow seed (`5v L5 R8` / `P007_L_L05_R08`, `11×12`) to `G01`, added a `w <= 21, h >= 9` physical outlier bound on `G01`/`G01B`, and re-scored all 462 former `G59` tokens from scratch: **`225` hollow wide wedges → `G01`**, **`12` solid filled wedges → `G01B`**, **`40` → `G31`**, **`8` → `G01A`**, **`27` → `G23`/`G32`/`G57`**, and **`150` non-wedge outliers cleanly ejected to `needs_human`** (15/15 worst `G59 → G01` migrations visually verified pure hollow `∇`).
- **Additional Human Overrides (`11 → 28` total in `output/stage1/human_overrides.json`) & Guard Fallback Fix:**
  - Reassigned `1v L9 R5` (`P003_L_L09_R05`) → `G31` (`high`); `2v L2 R12` (`P004_L_L02_R12`) → `G01A` (`high`, seed); `5r L8 R14` (`P006_R_L08_R14`) → `G01B` (`high`, seed).
  - Promoted 10 `G01` tokens to `high` (`2v L12 R7`, `4r L12 R16`, `5r L1 R6`, `5r L11 R15`, `5r L12 R22`, `5v L5 R8`, `5v L8 R1`, `5v L8 R10`, `5v L9 R20`, `5v L10 R10`).
  - Ejected 4 non-`G01` tokens to `needs_human`: `7v L9 R3` (`P009_L_L09_R03` → `CAND_G03` blotted comma-blob), `8v L12 R13` (`P010_L_L12_R13` → `UNMATCHED_OPEN_Y`), `8v L3 R15` (`P010_L_L03_R15` → `UNMATCHED_OPEN_Y` under line-final canopy), and `24r L8 R10` (`P025_R_L08_R10` → `UNMATCHED_BLOB`).
  - Fixed `G01A`/`G01B` guard fallback in `src/stage2_rematch_v2.py` (`_fallback_to_g01`) to re-score failed guard tokens directly against `G01`'s sub-bank (auto-purging ~209 non-`G01` fallback leaks like `8v L3 R15`).
  - Logged `G01_UPPER_RIGHT_ASCENDER` under `paleographic_hypotheses` (monitoring `G01` tokens with an elevated upper-right stem such as `5r L11 R15`).
- **Updated Corpus Metrics (`V = 60`, `164` exemplars):** **`13,468 / 36,447`** confirmed (`37.0%`, `7,471 high`, `5,997 med`), **`G01` = `1,292` (`68.3% high`, `clean`)**, **`G01A` = `35`**, **`G01B` = `111` (`82.9% high`, `MedD=0.129`, `clean`)**, **`G31` = `237` (`clean`)**, **MI = `1.0896 bits`** (`H(Xt|Xt-1) = 3.1993`, `z = -53.25` atomic / `-59.31` split, Zipf $R^2 = 0.8027$).

---

## 5. Active Queue & Next Steps

1. **Continue Per-Sign Catalog Purity Audit:** Resume walking through `G01` medium-confidence tokens (after `5v`) and proceed through the remaining 60 active signs (`G02`, `G03`, …) logging every override in `output/stage1/human_overrides.json`.
2. **Apply Catalog Refinements & Re-Cluster Clean Unseen Pool:** Once existing groups are human-verified pure, re-run `stage2_cluster_unseen.py` on the freshly purified `needs_human` pool (`22,767` tokens) — and add a touching-pair splitter for retired `G61` pairs when full segmentation is next re-run.
3. **Validate Watchlist & Hypotheses:** Monitor `EYE_MULTI_DOT` (`125r L3` `( : )`), `G01A` (`∀`), `G01B` (`▼`), and `G01_UPPER_RIGHT_ASCENDER` alongside the catalog sweep.


