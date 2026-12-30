"""Bundle Stage 1 audit table, Stage 2 spread/corpus summary, Stage 3 statistics,
and Page 1 canonical exemplar thumbnails into the standalone interactive HTML dashboard."""

from __future__ import annotations

import base64
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def _build_sign_catalog_entries(
    base: Path,
    exemplar_thumbs: dict,
    stage3_stats: dict,
) -> list:
    """Combine persistent sign_catalog.json descriptions with live corpus counts,
    positional lifts, strict RTL neighbor bigrams, and clean sample folio references."""
    cat_path = base / "stage1/sign_catalog.json"
    meta_map = json.loads(cat_path.read_text(encoding="utf-8")) if cat_path.exists() else {}

    # Live stats from Full Corpus (Ligatures Atomic)
    main = stage3_stats.get("corpus_ligatures_kept", {})
    total_toks = max(1, int(main.get("tokens", 1)))
    pos_map = {
        r["canonical_id"]: r
        for r in main.get("positional", {}).get("all_glyph_lifts", [])
    }

    # Compute exact confirmed counts, top RTL neighbors (dx <= 14, no intervening sidecar),
    # and clean sample folio locations from corpus_tokens.json
    toks_path = base / "stage2/corpus_tokens.json"
    side_path = base / "stage2/corpus_sidecar.json"
    counts = Counter()
    prev_neighbors: dict[str, Counter] = defaultdict(Counter)
    next_neighbors: dict[str, Counter] = defaultdict(Counter)
    samples_by_cid: dict[str, list[str]] = defaultdict(list)
    seen_folio_by_cid: dict[str, set[str]] = defaultdict(set)

    if toks_path.exists():
        toks = json.loads(toks_path.read_text(encoding="utf-8"))
        side_spans = defaultdict(list)
        if side_path.exists():
            for s in json.loads(side_path.read_text(encoding="utf-8")):
                if s.get("line_idx", 0) > 0:
                    side_spans[(s["pdf_page"], s["side"], s["line_idx"])].append(
                        (s["x"], s["x"] + s["w"])
                    )

        by_line = defaultdict(list)
        for t in toks:
            if t.get("token_class") in ("glyph", "ligature") and t.get("review_confidence") != "needs_human":
                cid = t["canonical_id"]
                counts[cid] += 1
                by_line[(t["pdf_page"], t["side"], t["line_idx"])].append(t)
                fol = t.get("folio_guess", "")
                # Prefer high-confidence diverse folio examples (max 6)
                if len(samples_by_cid[cid]) < 6 and fol and fol not in seen_folio_by_cid[cid]:
                    if t.get("review_confidence") == "high" or len(samples_by_cid[cid]) < 2:
                        seen_folio_by_cid[cid].add(fol)
                        samples_by_cid[cid].append(f"{fol} L{t['line_idx']}")

        for key, row in by_line.items():
            row.sort(key=lambda x: x["rtl_idx"])
            spans = side_spans.get(key, [])
            for a, b in zip(row, row[1:]):
                if b["rtl_idx"] != a["rtl_idx"] + 1:
                    continue
                gap = a["x"] - (b["x"] + b["w"])
                if gap > 14:
                    continue
                x_lo, x_hi = b["x"] + b["w"], a["x"]
                if any(sx0 < x_hi and sx1 > x_lo for sx0, sx1 in spans):
                    continue
                ca, cb = a["canonical_id"], b["canonical_id"]
                next_neighbors[ca][cb] += 1
                prev_neighbors[cb][ca] += 1

    # Include every canonical ID present in exemplar_thumbs or meta_map
    all_cids = sorted(
        set(exemplar_thumbs.keys()) | set(meta_map.keys()) | set(counts.keys()),
        key=lambda cid: (-counts.get(cid, 0), cid),
    )

    # Load v2 per-sign purity audit stats if available
    purity_path = base / "stage2/purity_audit.json"
    purity_map = (
        {r["canonical_id"]: r for r in json.loads(purity_path.read_text(encoding="utf-8"))}
        if purity_path.exists()
        else {}
    )

    entries = []
    for cid in all_cids:
        m = meta_map.get(cid, {})
        cnt = int(counts.get(cid, 0))
        pr = pos_map.get(cid, {})
        pu = purity_map.get(cid, {})
        entries.append(
            {
                "canonical_id": cid,
                "short_name": m.get("short_name", cid),
                "description": m.get("description", "Canonical Rohonc Codex sign exemplar."),
                "keywords": m.get("keywords", cid),
                "status": m.get("status", "folio1r"),
                "token_class": m.get("token_class", "glyph"),
                "count": cnt,
                "pct": round(100.0 * cnt / total_toks, 2),
                "high_count": int(pu.get("high_count", 0)),
                "med_count": int(pu.get("med_count", 0)),
                "high_pct": float(pu.get("high_pct", 0.0)),
                "median_dist": float(pu.get("median_dist", 0.0)),
                "p90_dist": float(pu.get("p90_dist", 0.0)),
                "exemplar_count": int(pu.get("exemplar_count", 0)),
                "old_count": int(pu.get("old_count", cnt)),
                "purity_tier": pu.get("purity_tier", "clean"),
                "initial_lift": round(float(pr.get("initial_lift", 0.0)), 2) if pr else None,
                "final_lift": round(float(pr.get("final_lift", 0.0)), 2) if pr else None,
                "top_prev": [
                    {"cid": k, "count": v} for k, v in prev_neighbors[cid].most_common(4)
                ],
                "top_next": [
                    {"cid": k, "count": v} for k, v in next_neighbors[cid].most_common(4)
                ],
                "samples": samples_by_cid.get(cid, []),
            }
        )
    return entries


def _encode_webp_uri(rgb_arr, quality: int = 80) -> str:
    img = Image.fromarray(rgb_arr)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_human_queue_and_quests(base: Path, stage2_manifest: dict) -> tuple[list, list]:
    """Build real 300-DPI WebP crop panels for:
    1. High-Priority Human Token Queue (NEW_01..NEW_20 with current audit state & cues)
    2. Daily Decipherment Quest Board (3 curated quest sets: 4 high-priority tokens + 1 suspicious token)"""
    import cv2
    import numpy as np
    from PIL import ImageDraw
    from src.stage1_resolve import compute_glyph_embedding

    stage2 = base / "stage2"
    cand_path = stage2 / "needs_human_candidates.json"
    npz_path = stage2 / "needs_human_candidate_centroids.npz"
    toks_path = stage2 / "corpus_tokens.json"
    if not (cand_path.exists() and npz_path.exists() and toks_path.exists()):
        return [], []

    cands = json.loads(cand_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path, allow_pickle=True)
    npz_ids = [str(x) for x in npz["cids"]]
    npz_sc = npz["stroke_centroids"]
    npz_hc = npz["hog_centroids"]
    npz_la = npz["log_aspects"]
    toks = json.loads(toks_path.read_text(encoding="utf-8"))
    by_id = {t["raw_id"]: t for t in toks}
    by_fol_line = defaultdict(list)
    for t in toks:
        if t.get("resolution_mode") == "UNMATCHED_CANDIDATE":
            by_fol_line[(t["folio_guess"], t["line_idx"])].append(t)

    file_map = {}
    for r in stage2_manifest["records"]:
        if r["is_spread"]:
            file_map[(r["pdf_page"], "L")] = stage2 / r["left_file"]
            file_map[(r["pdf_page"], "R")] = stage2 / r["right_file"]
        else:
            file_map[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = stage2 / r["right_file"]

    img_cache_full = {}
    img_cache_543 = {}
    fol_by_key = {}
    for r in stage2_manifest["records"]:
        if r["is_spread"]:
            fol_by_key[(r["pdf_page"], "L")] = r["left_folio_guess"]
            fol_by_key[(r["pdf_page"], "R")] = r["right_folio_guess"]
        else:
            fol_by_key[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = r["right_folio_guess"]

    def get_full(pp: int, sd: str):
        k = (pp, sd)
        if k not in img_cache_full:
            p = base / "page_001_raw.png" if pp == 2 else file_map[k]
            if p.exists():
                img_cache_full[k] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            else:
                fol = fol_by_key.get(k, "")
                webp = base.parent / f"docs/folios/img/{fol}.webp"
                img_cache_full[k] = np.array(Image.open(webp).convert("L"))
        return img_cache_full[k]

    def get_543(pp: int, sd: str):
        k = (pp, sd)
        if k not in img_cache_543:
            g = get_full(pp, sd)
            sc = 543.0 / max(1, g.shape[0])
            img_cache_543[k] = cv2.resize(g, (int(round(g.shape[1] * sc)), 543), interpolation=cv2.INTER_AREA)
        return img_cache_543[k]

    def render_context_crop(t: dict, pad_x: int = 10, pad_y: int = 6, box_rgb=(22, 163, 74), out_w: int = 86, out_h: int = 56) -> str:
        g_full = get_full(t["pdf_page"], t["side"])
        inv_sc = g_full.shape[0] / 543.0
        tx0 = int(round(t["x"] * inv_sc))
        ty0 = int(round(t["y"] * inv_sc))
        tx1 = int(round((t["x"] + t["w"]) * inv_sc))
        ty1 = int(round((t["y"] + t["h"]) * inv_sc))
        px = int(round(pad_x * inv_sc))
        py = int(round(pad_y * inv_sc))
        cx0 = max(0, tx0 - px)
        cy0 = max(0, ty0 - py)
        cx1 = min(g_full.shape[1], tx1 + px)
        cy1 = min(g_full.shape[0], ty1 + py)
        patch = g_full[cy0:cy1, cx0:cx1]
        if patch.size == 0:
            return ""
        scale = min(out_w / max(1, patch.shape[1]), out_h / max(1, patch.shape[0]))
        rw = max(1, int(round(patch.shape[1] * scale)))
        rh = max(1, int(round(patch.shape[0] * scale)))
        resized = cv2.resize(patch, (rw, rh), interpolation=cv2.INTER_AREA)
        canvas = np.full((out_h, out_w, 3), 245, dtype=np.uint8)
        ox = (out_w - rw) // 2
        oy = (out_h - rh) // 2
        rgb_patch = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        canvas[oy : oy + rh, ox : ox + rw] = rgb_patch
        pil = Image.fromarray(canvas)
        dr = ImageDraw.Draw(pil)
        bx0 = ox + int(round((tx0 - cx0) * scale))
        by0 = oy + int(round((ty0 - cy0) * scale))
        bx1 = ox + int(round((tx1 - cx0) * scale))
        by1 = oy + int(round((ty1 - cy0) * scale))
        dr.rectangle([max(0, bx0 - 1), max(0, by0 - 1), min(out_w - 1, bx1 + 1), min(out_h - 1, by1 + 1)], outline=box_rgb, width=2)
        return _encode_webp_uri(np.array(pil), quality=82)

    # Load live variant watchlist counts if available
    vw_path = stage2 / "variant_watchlist.json"
    vw_items = json.loads(vw_path.read_text(encoding="utf-8")) if vw_path.exists() else []
    horned_items = [x for x in vw_items if x.get("variant_family") == "G01_HORNED_A"]
    horned_fin = sum(1 for x in horned_items if x.get("is_line_final"))
    eye_var_items = [x for x in vw_items if x.get("variant_family") == "EYE_MULTI_DOT"]

    human_queue = []
    for c in cands:
        cid = c["candidate_id"]
        idx_c = npz_ids.index(cid)
        sc, hc, la = npz_sc[idx_c], npz_hc[idx_c], float(npz_la[idx_c])

        # Gather medoid + 3 diverse sample tokens (prefer exact sample_raw_ids; otherwise skip medoid's folio:line)
        samples_out = []
        med = by_id.get(c["medoid_raw_id"])
        used_rids = set()
        used_folios = set()
        if med:
            samples_out.append({
                "label": f"{med['folio_guess']} L{med['line_idx']}",
                "raw_id": med["raw_id"],
                "is_medoid": True,
                "thumb": render_context_crop(med, box_rgb=(234, 88, 12)),
            })
            used_rids.add(med["raw_id"])
            used_folios.add(med["folio_guess"])

        exact_rids = c.get("sample_raw_ids") or []
        for rid in exact_rids:
            if len(samples_out) >= 4:
                break
            if rid in used_rids or rid not in by_id:
                continue
            t_ex = by_id[rid]
            used_rids.add(rid)
            used_folios.add(t_ex["folio_guess"])
            samples_out.append({
                "label": f"{t_ex['folio_guess']} L{t_ex['line_idx']}",
                "raw_id": t_ex["raw_id"],
                "is_medoid": False,
                "thumb": render_context_crop(t_ex, box_rgb=(22, 163, 74)),
            })

        for loc in [x.strip() for x in c["sample_folios"].split(",") if x.strip()]:
            if len(samples_out) >= 4:
                break
            fol, lpart = loc.split(":L")
            ln = int(lpart)
            if fol in used_folios:
                continue
            pool = [t for t in by_fol_line.get((fol, ln), []) if t["raw_id"] not in used_rids]
            if not pool:
                continue
            g543 = get_543(pool[0]["pdf_page"], pool[0]["side"])
            best = None
            for t in pool:
                cr = g543[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
                sv, hv, tla = compute_glyph_embedding(cr, t["w"], t["h"])
                d = float(0.55 * (1 - np.clip(sc @ sv, -1, 1)) + 0.35 * (1 - np.clip(hc @ hv, -1, 1)) + 0.10 * abs(la - tla))
                if best is None or d < best[0]:
                    best = (d, t)
            if best and best[0] <= 0.28:
                t_best = best[1]
                used_rids.add(t_best["raw_id"])
                used_folios.add(fol)
                samples_out.append({
                    "label": f"{t_best['folio_guess']} L{t_best['line_idx']}",
                    "raw_id": t_best["raw_id"],
                    "is_medoid": False,
                    "thumb": render_context_crop(t_best, box_rgb=(22, 163, 74)),
                })

        near_id = c["closest_existing"]
        med_d = float(c["median_dist_to_existing"])
        cue = (
            f"Batch 2 unseen cluster ({c['count']}×, median {c['median_size']} px) — "
            f"nearest verified exemplar is {near_id} (d={med_d:.2f}). Verify consistency across all 4 folios."
        )
        human_queue.append({
            "candidate_id": cid,
            "count": int(c["count"]),
            "pct_of_unseen_pool": float(c["pct_of_unseen_pool"]),
            "median_size": c["median_size"],
            "closest_existing": near_id,
            "median_dist_to_existing": med_d,
            "status": "pending_review",
            "status_label": "Needs Review",
            "cue": cue,
            "samples": samples_out,
        })

    # Helper to find a clean token by exact raw_id or fallback (folio, line)
    def find_tok(rid: str, fallback_fol: str | None = None, fallback_line: int | None = None, min_w: int = 1):
        if rid in by_id:
            return by_id[rid]
        if fallback_fol and fallback_line is not None:
            c_list = [
                t for t in toks
                if t["folio_guess"] == fallback_fol and t["line_idx"] == fallback_line and t["w"] >= min_w
            ]
            if c_list:
                return max(c_list, key=lambda x: x["w"] * x["h"])
        return None

    def build_suspicious_card(sid: str, title: str, badge: str, t1: dict | None, t2: dict | None, summary: str, question: str) -> dict:
        crops = []
        if t1:
            crops.append({
                "label": f"{t1['folio_guess']} L{t1['line_idx']} (tight)",
                "thumb": render_context_crop(t1, pad_x=6, pad_y=4, box_rgb=(220, 38, 38), out_w=110, out_h=64),
            })
            crops.append({
                "label": f"{t1['folio_guess']} L{t1['line_idx']} (line context)",
                "thumb": render_context_crop(t1, pad_x=32, pad_y=6, box_rgb=(220, 38, 38), out_w=185, out_h=64),
            })
        if t2:
            crops.append({
                "label": f"{t2['folio_guess']} L{t2['line_idx']} (comparison)",
                "thumb": render_context_crop(t2, pad_x=10, pad_y=5, box_rgb=(217, 119, 6), out_w=110, out_h=64),
            })
        return {
            "id": sid,
            "title": title,
            "badge": badge,
            "primary_ref": f"{t1['folio_guess']} L{t1['line_idx']}" if t1 else sid,
            "summary": summary,
            "question": question,
            "crops": crops,
        }

    # Build 5 rotating Daily Quests (4 high-priority Batch 2 tokens + 1 suspicious watchlist token each)
    susp_pool = [
        build_suspicious_card(
            "SUSP_EYE_DOUBLEDOT",
            "125r L3 Double-Dot Eye ( : ) vs. Standard 1r L2 G17 ( · )",
            f"Eye Watchlist ({len(eye_var_items)} flagged)",
            find_tok("P126_R_L03_R04", "125r", 3, min_w=22),
            find_tok("P001_L02_R05", "1r", 2, min_w=20),
            f"125r L3 encloses two vertically stacked dots ( : ) inside opposing arcs ({len(eye_var_items)} multi-dot eye candidates flagged across 447 folios), shown beside standard Folio 1r G17 ( · ).",
            "Keep flagged on the eye-variant watchlist as a rare iteration of G17, or treat as a scribal slip/broken pupil?",
        ),
        build_suspicious_card(
            "SUSP_G01_HORNED",
            "2v L5 & 195r L4 Horned Upside-Down A (∀)",
            f"G01 Watchlist ({len(horned_items)} flagged)",
            find_tok("P004_L_L05_R10", "2v", 5, min_w=12),
            find_tok("P196_R_L04_R07", "195r", 4, min_w=14),
            f"{len(horned_items)} confirmed G01 tokens have closed triangles with protruding top horns ({horned_fin} line-final, {100.0*horned_fin/max(1,len(horned_items)):.1f}% vs ~3% for flat ∇).",
            "Keep ∀ flagged as a line-final scribal flourish of G01, or split out a dedicated G01B sign?",
        ),
        build_suspicious_card(
            "SUSP_72R_L8",
            "72r L8 Singular Ending Anomaly vs. 13v L2 Flagged Token",
            "Isolated Anomaly Watchlist",
            find_tok("P073_R_L08_R06", "72r", 8),
            find_tok("P015_L_L02_R01", "13v", 2),
            "Quarantined during the G46→G03 audit because its ending glyph diverged from all other G46→G03 pairs (shown beside 13v L2 flagged token).",
            "Keep isolated until matching endings appear across later batches, or categorize as a scribal slip?",
        ),
    ]

    daily_quests = []
    for qi in range(0, min(20, len(human_queue)), 4):
        chunk = human_queue[qi : qi + 4]
        if not chunk:
            continue
        q_num = (qi // 4) + 1
        ids = [x["candidate_id"] for x in chunk]
        tok_sum = sum(x["count"] for x in chunk)
        sp = susp_pool[(q_num - 1) % len(susp_pool)]
        daily_quests.append({
            "quest_id": f"Q{q_num}",
            "title": f"Quest {q_num} — {ids[0]}–{ids[-1]} (Batch 2)",
            "subtitle": f"Validate {ids[0]}–{ids[-1]} ({tok_sum:,} tokens) + {sp['badge']}",
            "token_ids": ids,
            "suspicious": sp,
        })

    return human_queue, daily_quests


def build_dashboard() -> None:
    root = Path(__file__).resolve().parent.parent
    base = root / "output"
    stage1_audit = json.loads((base / "stage1/folio1r_audit_table.json").read_text())
    stage1_tokens = json.loads((base / "stage1/folio1r_resolved_tokens.json").read_text())
    stage2_manifest = json.loads((base / "stage2/spreads_manifest.json").read_text())
    stage2_folios = json.loads((base / "stage2/folio_summary.json").read_text())
    stage3_stats = json.loads((base / "stage3/stage3_stats.json").read_text())

    # Pick one clean exemplar crop thumbnail (WebP data URI) per canonical_id from Folio 1r & promoted exemplars
    exemplar_thumbs = {}
    promoted_dir = base / "stage1/promoted_crops"
    if promoted_dir.exists():
        for cp in sorted(promoted_dir.glob("*.png")):
            img = Image.open(cp).convert("L")
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=82)
            exemplar_thumbs[cp.stem] = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    for t in stage1_tokens:
        cid = t["canonical_id"]
        if cid in exemplar_thumbs or t["review_confidence"] == "needs_human":
            continue
        cpath = Path(t["crop_path"])
        if not cpath.exists():
            cpath = base / "page_001/crops" / cpath.name
        if not cpath.exists():
            continue
        img = Image.open(cpath).convert("L")
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=82)
        exemplar_thumbs[cid] = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    sign_catalog = _build_sign_catalog_entries(base, exemplar_thumbs, stage3_stats)
    human_queue, daily_quests = _build_human_queue_and_quests(base, stage2_manifest)

    total_main = sum(f.get("tokens", 0) for f in stage2_folios)
    total_conf = sum(f.get("confirmed", 0) for f in stage2_folios)
    total_nh = sum(f.get("needs_human", 0) for f in stage2_folios)
    total_side = sum(f.get("sidecar", 0) for f in stage2_folios)

    payload = {
        "stage1_audit": stage1_audit,
        "stage2_summary": {
            "num_spreads": stage2_manifest["num_spreads"],
            "folios_processed": len(stage2_folios),
            "median_page_aspect": stage2_manifest["median_page_aspect"],
            "std_page_aspect": stage2_manifest["std_page_aspect"],
            "num_flagged_spreads": stage2_manifest["num_flagged_spreads"],
            "total_main_tokens": total_main,
            "confirmed_tokens": total_conf,
            "confirmed_pct": round(100.0 * total_conf / max(1, total_main), 1),
            "needs_human_tokens": total_nh,
            "sidecar_items": total_side,
        },
        "stage2_flagged": [r for r in stage2_manifest["records"] if r.get("flagged")],
        "stage3": stage3_stats,
        "exemplar_thumbs": exemplar_thumbs,
        "sign_catalog": sign_catalog,
        "human_queue": human_queue,
        "daily_quests": daily_quests,
    }

    artifact_html = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/4f72d321-5ca5-4537-82fd-0ae2f7ba64da/rohonc_corpus_dashboard.html"
    )
    project_html = base / "stage3/rohonc_corpus_dashboard.html"
    src_html = project_html if project_html.exists() else artifact_html
    html = src_html.read_text(encoding="utf-8")
    payload_str = json.dumps(payload, separators=(",", ":"))
    if "__DASHBOARD_PAYLOAD__" in html:
        rendered = html.replace("__DASHBOARD_PAYLOAD__", payload_str)
    else:
        import re
        rendered, n_sub = re.subn(
            r"const PAYLOAD = \{.*?\};",
            lambda _: f"const PAYLOAD = {payload_str};",
            html,
            count=1,
            flags=re.S,
        )
        assert n_sub == 1, "Could not locate PAYLOAD assignment in dashboard HTML"
    project_html.write_text(rendered, encoding="utf-8")
    if artifact_html.parent.exists():
        artifact_html.write_text(rendered, encoding="utf-8")
    print(f"Bundled dashboard ({len(rendered):,} bytes, {len(exemplar_thumbs)} exemplar thumbs)")

    # Print highlights for summary
    main = stage3_stats["corpus_ligatures_kept"]
    print("\nTop 8 Bigrams by PMI (Full Corpus, Ligatures Atomic):")
    for b in main["top_bigrams_pmi"][:8]:
        print(f"  {b['pair_rtl']:12s} cnt={b['count']:4d} exp={b['expected']:6.1f} PMI={b['pmi']:+.3f} NPMI={b['npmi']:+.3f}")
    print("\nTop 5 Line-Initial Lift:")
    for r in main["positional"]["top_initial_lift"][:5]:
        print(f"  {r['canonical_id']}: {r['initial_lift']:.2f}x ({r['initial_count']}/{r['total']})")
    print("\nTop 5 Line-Final Lift:")
    for r in main["positional"]["top_final_lift"][:5]:
        print(f"  {r['canonical_id']}: {r['final_lift']:.2f}x ({r['final_count']}/{r['total']})")

    # Keep standalone GitHub Pages bundle under docs/ synced
    from src.build_gh_pages import build_gh_pages
    build_gh_pages()


if __name__ == "__main__":
    build_dashboard()
