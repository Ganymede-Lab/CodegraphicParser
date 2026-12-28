"""Stage 2b: Multi-folio text segmentation, illustration/ornament sidecar separation,
reading-order normalization, and cross-page stable canonical ID matching seeded from
verified Page 1 exemplars."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.segment_page import (
    Component,
    compute_page_mask,
    extract_ink_mask,
    detach_underlines,
    detect_text_lines,
    split_cross_line_component,
    split_touching_horizontal,
    group_line_components,
    bbox_of,
    x_overlap,
)
from src.stage1_resolve import compute_glyph_embedding


def mask_illustrations(ink: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int, int]]]:
    """Detect large framed drawings / illustrations directly on the undilated ink mask
    so they route cleanly to the sidecar table without accidentally fusing dense text lines."""
    h, w = ink.shape
    num_l, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    illus_boxes: List[Tuple[int, int, int, int, int]] = []
    clean_ink = ink.copy()
    for i in range(1, num_l):
        bx = int(st[i, cv2.CC_STAT_LEFT])
        by = int(st[i, cv2.CC_STAT_TOP])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        area = int(st[i, cv2.CC_STAT_AREA])
        # Framed illustrations in Rohonc Codex are huge contiguous drawings (>=60x60px, area >=700)
        if bh >= 60 and bw >= 60 and area >= 700:
            x0, y0 = max(0, bx - 3), max(0, by - 3)
            x1, y1 = min(w, bx + bw + 3), min(h, by + bh + 3)
            clean_ink[y0:y1, x0:x1] = 0
            illus_boxes.append((x0, y0, x1 - x0, y1 - y0, area))
    return clean_ink, illus_boxes


def segment_single_folio(
    img_path: Path,
    pdf_page: int,
    spread_idx: int,
    side: str,
    folio_guess: str,
    exemplars: Dict[str, np.ndarray],
    high_thresh: float = 0.16,
    med_thresh: float = 0.23,
    target_h: int = 543,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Segment one split folio image (normalized to Folio 1r physical pixel scale)."""
    gray_full = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray_full is None:
        return [], [], {"status": "missing"}

    fh, fw = gray_full.shape
    scale = target_h / max(1, fh)
    w = max(1, int(round(fw * scale)))
    h = target_h
    gray = cv2.resize(gray_full, (w, h), interpolation=cv2.INTER_AREA)

    filled_sheet, eroded_sheet = compute_page_mask(gray)
    # Verify enough bright paper exists (skip blank/damaged scraps)
    paper_ratio = float((filled_sheet > 0).mean())
    if paper_ratio < 0.25:
        return [], [], {"status": "low_paper", "paper_ratio": round(paper_ratio, 3)}

    ink, _ = extract_ink_mask(gray, filled_sheet, eroded_sheet, ink_thresh=72, max_ink_gray=140)
    text_ink, illus_boxes = mask_illustrations(ink)

    # Detect text lines across full vertical page height (exclude bottom 12% marginalia/folio numbers)
    bands = detect_text_lines(text_ink, exclude_bottom_ratio=0.88)
    if not bands:
        sidecar = []
        for idx_ib, (ix, iy, iw, ih, iarea) in enumerate(illus_boxes, start=1):
            sidecar.append(
                {
                    "raw_id": f"P{pdf_page:03d}_{side}_ILLUS{idx_ib:02d}",
                    "canonical_id": "ILLUS",
                    "token_class": "ornament",
                    "parent_crop_id": "",
                    "split_index": 0,
                    "resolution_mode": "QUARANTINE",
                    "base_family_guesses": "",
                    "review_confidence": "high",
                    "pdf_page": pdf_page,
                    "spread_idx": spread_idx,
                    "side": side,
                    "folio_guess": folio_guess,
                    "line_idx": 0,
                    "rtl_idx": 0,
                    "ltr_idx": 0,
                    "x": ix,
                    "y": iy,
                    "w": iw,
                    "h": ih,
                    "x_norm": round((ix + iw / 2.0) / w, 4),
                    "y_norm": round((iy + ih / 2.0) / h, 4),
                    "area": iarea,
                    "ink_ratio": round(iarea / max(1, iw * ih), 3),
                    "match_dist": 1.0,
                }
            )
        return [], sidecar, {"status": "no_text_lines", "illustrations": len(illus_boxes)}

    glyph_ink, bar_ink = detach_underlines(text_ink)
    last_y0, last_peak, last_y1 = bands[-1]

    # Collect detached horizontal bars
    raw_bars: List[Component] = []
    num_b, lab_b, st_b, cent_b = cv2.connectedComponentsWithStats(bar_ink, connectivity=8)
    for i in range(1, num_b):
        area = int(st_b[i, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        bx, by = int(st_b[i, cv2.CC_STAT_LEFT]), int(st_b[i, cv2.CC_STAT_TOP])
        bw, bh = int(st_b[i, cv2.CC_STAT_WIDTH]), int(st_b[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cent_b[i, 0]), float(cent_b[i, 1])
        if by > last_y1 + 8:
            continue
        sub = ((lab_b[by : by + bh, bx : bx + bw] == i).astype(np.uint8)) * 255
        raw_bars.append(Component(9000 + i, bx, by, bw, bh, area, cx, cy, sub, kind="underline"))

    def is_below_a_bar(x: int, y: int, cw: int, ch: int) -> bool:
        for b in raw_bars:
            if x_overlap((b.x - 4, b.x + b.w + 4), (x, x + cw)) > 0:
                if -2 <= (y - (b.y + b.h)) <= 14:
                    return True
        return False

    cids = exemplars["cids"]
    stroke_mat = exemplars["stroke_centroids"]
    hog_mat = exemplars["hog_centroids"]
    asp_arr = exemplars["log_aspects"]
    cls_arr = exemplars["classes"]

    def match_subcrop(sub_gray: np.ndarray, sub_mask: np.ndarray) -> Tuple[str, float, float]:
        ys, xs = np.where(sub_mask > 0)
        if len(xs) == 0:
            return "NONE", 0.0, 1.0
        cg = sub_gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        sh, sw = cg.shape
        sv, hv, la = compute_glyph_embedding(cg, sw, sh)
        sim_s = np.clip(stroke_mat @ sv, -1.0, 1.0)
        sim_h = np.clip(hog_mat @ hv, -1.0, 1.0)
        d_asp = np.abs(asp_arr - la)
        dists = 0.55 * (1.0 - sim_s) + 0.35 * (1.0 - sim_h) + 0.10 * d_asp
        bi = int(np.argmin(dists))
        d = float(dists[bi])
        sim = float(max(0.0, 1.0 - d))
        return str(cids[bi]), round(sim, 3), round(d, 3)

    raw_comps: List[Component] = list(raw_bars)
    num_l, lab, st, cent = cv2.connectedComponentsWithStats(glyph_ink, connectivity=8)
    for i in range(1, num_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        x, y = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
        cw, ch = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cent[i, 0]), float(cent[i, 1])
        if y > last_peak + 16 and not is_below_a_bar(x, y, cw, ch):
            continue
        sub = ((lab[y : y + ch, x : x + cw] == i).astype(np.uint8)) * 255
        comp = Component(i, x, y, cw, ch, area, cx, cy, sub, kind="glyph")
        for piece in split_cross_line_component(comp, bands):
            raw_comps.extend(
                split_touching_horizontal(
                    piece,
                    gray_page=gray,
                    match_fn=match_subcrop,
                    min_margin_frac=0.25,
                    max_margin_frac=0.75,
                    min_child_sim=0.65,
                )
            )

    line_comps: List[List[Component]] = [[] for _ in bands]
    for c in raw_comps:
        best_line = None
        best_dist = 1e9
        for li, (y0, p, y1) in enumerate(bands):
            if y0 <= c.cy <= y1:
                best_line = li
                break
            d = abs(c.cy - p)
            if d < best_dist:
                best_dist = d
                best_line = li
        if best_line is not None and abs(c.cy - bands[best_line][1]) <= 30:
            line_comps[best_line].append(c)

    main_tokens: List[Dict] = []
    sidecar_tokens: List[Dict] = []

    for idx_ib, (ix, iy, iw, ih, iarea) in enumerate(illus_boxes, start=1):
        sidecar_tokens.append(
            {
                "raw_id": f"P{pdf_page:03d}_{side}_ILLUS{idx_ib:02d}",
                "canonical_id": "ILLUS",
                "token_class": "ornament",
                "parent_crop_id": "",
                "split_index": 0,
                "resolution_mode": "QUARANTINE",
                "base_family_guesses": "",
                "review_confidence": "high",
                "pdf_page": pdf_page,
                "spread_idx": spread_idx,
                "side": side,
                "folio_guess": folio_guess,
                "line_idx": 0,
                "rtl_idx": 0,
                "ltr_idx": 0,
                "x": ix,
                "y": iy,
                "w": iw,
                "h": ih,
                "x_norm": round((ix + iw / 2.0) / w, 4),
                "y_norm": round((iy + ih / 2.0) / h, 4),
                "area": iarea,
                "ink_ratio": round(iarea / max(1, iw * ih), 3),
                "match_dist": 1.0,
            }
        )

    for li, comps in enumerate(line_comps):
        grouped = group_line_components(comps)
        line_main = []
        line_side = []
        for kind, cl in grouped:
            x0, y0, x1, y1 = bbox_of(cl)
            gw, gh = x1 - x0, y1 - y0
            area = sum(c.area for c in cl)
            if kind == "glyph" and area < 12 and gw <= 5 and gh <= 5:
                continue
            if kind in ("underline", "ornament", "dot_cluster", "dot"):
                line_side.append((x0, y0, gw, gh, area, kind))
            else:
                line_main.append((x0, y0, gw, gh, area, kind))

        # Sort main tokens right-to-left
        line_main.sort(key=lambda b: -(b[0] + b[2] / 2.0))
        n_m = len(line_main)
        line_records: List[Dict] = []
        for rtl_idx, (x0, y0, gw, gh, area, kind) in enumerate(line_main, start=1):
            ltr_idx = n_m - rtl_idx + 1
            raw_id = f"P{pdf_page:03d}_{side}_L{li+1:02d}_R{rtl_idx:02d}"
            crop_gray = gray[y0 : y0 + gh, x0 : x0 + gw]
            sv, hv, la = compute_glyph_embedding(crop_gray, gw, gh)

            d_stroke = 1.0 - np.clip(stroke_mat @ sv, -1.0, 1.0)
            d_hog = 1.0 - np.clip(hog_mat @ hv, -1.0, 1.0)
            d_asp = np.abs(asp_arr - la)
            dists = 0.55 * d_stroke + 0.35 * d_hog + 0.10 * d_asp
            best_i = int(np.argmin(dists))
            best_d = float(dists[best_i])
            best_cid = str(cids[best_i])
            best_cls = str(cls_arr[best_i])

            # Topological tie-breaker between closed-bowl G03 (9-loop) and open-crescent G05 (')'):
            # if a token matches G03 but G05 is within +0.06 distance and the stroke has 0 holes
            # and light upper-left ink (< 0.56), classify cleanly as open-crescent G05.
            if best_cid == "G03" and best_d <= med_thresh:
                g05_idxs = np.where(cids == "G05")[0]
                if len(g05_idxs) == 1:
                    g05_i = int(g05_idxs[0])
                    if float(dists[g05_i]) <= best_d + 0.06 and float(dists[g05_i]) <= med_thresh:
                        from src.wide_split_guard import count_holes
                        sub_ink = glyph_ink[y0 : y0 + gh, x0 : x0 + gw]
                        ul_ink = float((sub_ink[: max(1, gh // 2), : max(1, gw // 2)] > 0).mean())
                        if count_holes(sub_ink) == 0 and ul_ink < 0.56:
                            best_i = g05_i
                            best_d = float(dists[g05_i])
                            best_cid = "G05"
                            best_cls = str(cls_arr[g05_i])

            # Reject clearly broken mega-blobs (> 65px wide or > 48px tall) as needs_human
            if gw > 65 or gh > 48:
                canon_id = "UNSEEN_WIDE"
                tok_cls = "ligature"
                conf = "needs_human"
                res_mode = "QUARANTINE"
            elif best_d <= high_thresh:
                canon_id = best_cid
                tok_cls = best_cls
                conf = "high"
                res_mode = "KEEP_LIGATURE" if tok_cls == "ligature" else "KEEP_GLYPH"
            elif best_d <= med_thresh:
                canon_id = best_cid
                tok_cls = best_cls
                conf = "medium"
                res_mode = "KEEP_LIGATURE" if tok_cls == "ligature" else "KEEP_GLYPH"
            else:
                canon_id = f"CAND_{best_cid}"
                tok_cls = "ligature" if gw >= 32 else "glyph"
                conf = "needs_human"
                res_mode = "UNMATCHED_CANDIDATE"

            line_records.append(
                {
                    "raw_id": raw_id,
                    "canonical_id": canon_id,
                    "token_class": tok_cls,
                    "parent_crop_id": "",
                    "split_index": 0,
                    "resolution_mode": res_mode,
                    "base_family_guesses": best_cid,
                    "review_confidence": conf,
                    "pdf_page": pdf_page,
                    "spread_idx": spread_idx,
                    "side": side,
                    "folio_guess": folio_guess,
                    "line_idx": li + 1,
                    "rtl_idx": rtl_idx,
                    "ltr_idx": ltr_idx,
                    "x": x0,
                    "y": y0,
                    "w": gw,
                    "h": gh,
                    "x_norm": round((x0 + gw / 2.0) / w, 4),
                    "y_norm": round((y0 + gh / 2.0) / h, 4),
                    "area": area,
                    "ink_ratio": round(area / max(1, gw * gh), 3),
                    "match_dist": round(best_d, 4),
                }
            )

        # Post-match human-approved split-pair resolution (RTL order: a = right/first, b = left/second):
        # - Priority 1 (G07 -> G34): detached vertical leg on right of barred G34 -> merge into G34
        # - Priority 2 (G02 -> G19): compact split (·) / open-circle pair -> merge into G17
        # - G46A/G46B + G05/G03: kept as SEPARATE tokens (communicative pairs, tracked in Stage 3);
        #   human-flagged anomalous instances (13v L2, 72r L8) are quarantined below.
        resolved_line: List[Dict] = []
        idx_r = 0
        while idx_r < len(line_records):
            if idx_r + 1 < len(line_records):
                a = line_records[idx_r]
                b = line_records[idx_r + 1]
                if a["review_confidence"] != "needs_human" and b["review_confidence"] != "needs_human":
                    pair = (a["canonical_id"], b["canonical_id"])
                    dx = a["x"] - (b["x"] + b["w"])
                    mx0 = min(a["x"], b["x"])
                    my0 = min(a["y"], b["y"])
                    mx1 = max(a["x"] + a["w"], b["x"] + b["w"])
                    my1 = max(a["y"] + a["h"], b["y"] + b["h"])
                    mw, mh = mx1 - mx0, my1 - my0

                    def make_merged(canon: str, tcls: str, conf_lvl: str, guesses: str) -> Dict:
                        m_area = a["area"] + b["area"]
                        return {
                            **a,
                            "raw_id": f"{a['raw_id']}+{b['raw_id'].split('_')[-1]}",
                            "canonical_id": canon,
                            "token_class": tcls,
                            "parent_crop_id": f"{a['raw_id']}|{b['raw_id']}",
                            "resolution_mode": "MERGE_SPLIT_SIGN",
                            "base_family_guesses": guesses,
                            "review_confidence": conf_lvl,
                            "x": mx0,
                            "y": my0,
                            "w": mw,
                            "h": mh,
                            "x_norm": round((mx0 + mw / 2.0) / w, 4),
                            "y_norm": round((my0 + mh / 2.0) / h, 4),
                            "area": m_area,
                            "ink_ratio": round(m_area / max(1, mw * mh), 3),
                            "match_dist": round(min(a["match_dist"], b["match_dist"]), 4),
                        }

                    # Priority 1: G07 -> G34 (detached vertical leg beside/under G34 bar)
                    if pair == ("G07", "G34") and -14 <= dx <= 3 and mw <= 38:
                        resolved_line.append(make_merged("G34", "ligature", "high", "G07+G34"))
                        idx_r += 2
                        continue

                    # Priority 2: G02 -> G19 (compact eye/circle split)
                    if pair == ("G02", "G19") and -4 <= dx <= 1 and mw <= 24:
                        resolved_line.append(make_merged("G17", "glyph", "medium", "G02+G19"))
                        idx_r += 2
                        continue

                    # Flag human-spotted anomalous pairs (13v L2 G46A/B->G05 & 72r L8 anomalous G46B->G03)
                    if (
                        (a["folio_guess"] == "13v" and a["line_idx"] == 2 and pair[0] in ("G46A", "G46B") and pair[1] == "G05")
                        or (a["folio_guess"] == "72r" and a["line_idx"] == 8 and pair[0] in ("G46A", "G46B") and pair[1] == "G03")
                    ):
                        a_flag = {**a, "review_confidence": "needs_human", "resolution_mode": "ISOLATED_WATCHLIST"}
                        resolved_line.append(a_flag)
                        resolved_line.append(b)
                        idx_r += 2
                        continue

            resolved_line.append(line_records[idx_r])
            idx_r += 1

        # Re-index clean contiguous RTL and LTR positions after any merges
        n_res = len(resolved_line)
        for new_rtl, rec in enumerate(resolved_line, start=1):
            rec["rtl_idx"] = new_rtl
            rec["ltr_idx"] = n_res - new_rtl + 1
            main_tokens.append(rec)

        for s_idx, (x0, y0, gw, gh, area, kind) in enumerate(line_side, start=1):
            t_cls = "rule" if kind == "underline" else ("diacritic" if kind == "dot" else "ornament")
            c_id = "UNDER" if kind == "underline" else ("DIAC" if kind == "dot" else kind.upper())
            sidecar_tokens.append(
                {
                    "raw_id": f"P{pdf_page:03d}_{side}_L{li+1:02d}_S{s_idx:02d}",
                    "canonical_id": c_id,
                    "token_class": t_cls,
                    "parent_crop_id": "",
                    "split_index": 0,
                    "resolution_mode": "QUARANTINE",
                    "base_family_guesses": "",
                    "review_confidence": "high",
                    "pdf_page": pdf_page,
                    "spread_idx": spread_idx,
                    "side": side,
                    "folio_guess": folio_guess,
                    "line_idx": li + 1,
                    "rtl_idx": 0,
                    "ltr_idx": 0,
                    "x": x0,
                    "y": y0,
                    "w": gw,
                    "h": gh,
                    "x_norm": round((x0 + gw / 2.0) / w, 4),
                    "y_norm": round((y0 + gh / 2.0) / h, 4),
                    "area": area,
                    "ink_ratio": round(area / max(1, gw * gh), 3),
                    "match_dist": 1.0,
                }
            )

    summary = {
        "status": "ok",
        "lines": len(bands),
        "tokens": len(main_tokens),
        "confirmed": sum(1 for t in main_tokens if t["review_confidence"] != "needs_human"),
        "needs_human": sum(1 for t in main_tokens if t["review_confidence"] == "needs_human"),
        "sidecar": len(sidecar_tokens),
        "illustrations": len(illus_boxes),
    }
    return main_tokens, sidecar_tokens, summary


def run_stage2_corpus(max_spreads: int | None = None) -> None:
    t0 = time.time()
    stage1_dir = Path("/home/antigravity/rohonc-codex/output/stage1")
    stage2_dir = Path("/home/antigravity/rohonc-codex/output/stage2")
    manifest = json.loads((stage2_dir / "spreads_manifest.json").read_text())
    ex_npz = np.load(stage1_dir / "exemplars.npz", allow_pickle=False)
    exemplars = {k: ex_npz[k] for k in ex_npz.files}

    # Seed corpus with verified Stage 1 Folio 1r tokens & sidecar
    p1_main = json.loads((stage1_dir / "folio1r_resolved_tokens.json").read_text())
    p1_side = json.loads((stage1_dir / "folio1r_sidecar.json").read_text())
    for r in p1_main:
        r.pop("crop_path", None)
        r["match_dist"] = 0.0
    for r in p1_side:
        r.pop("crop_path", None)
        r["match_dist"] = 0.0

    all_main: List[Dict] = list(p1_main)
    all_side: List[Dict] = list(p1_side)
    folio_stats: List[Dict] = [
        {
            "pdf_page": 2,
            "spread_idx": 0,
            "side": "R",
            "folio_guess": "1r",
            "status": "stage1_verified",
            "lines": 11,
            "tokens": len(p1_main),
            "confirmed": sum(1 for t in p1_main if t["review_confidence"] != "needs_human"),
            "needs_human": sum(1 for t in p1_main if t["review_confidence"] == "needs_human"),
            "sidecar": len(p1_side),
            "illustrations": 0,
        }
    ]

    spread_recs = [r for r in manifest["records"] if r["is_spread"]]
    if max_spreads is not None:
        spread_recs = spread_recs[:max_spreads]

    for r in spread_recs:
        for side_code, f_key, folio_key in [("L", "left_file", "left_folio_guess"), ("R", "right_file", "right_folio_guess")]:
            fpath = stage2_dir / r[f_key]
            m_toks, s_toks, summ = segment_single_folio(
                fpath,
                pdf_page=r["pdf_page"],
                spread_idx=r["spread_idx"],
                side=side_code,
                folio_guess=r[folio_key],
                exemplars=exemplars,
            )
            all_main.extend(m_toks)
            all_side.extend(s_toks)
            folio_stats.append(
                {
                    "pdf_page": r["pdf_page"],
                    "spread_idx": r["spread_idx"],
                    "side": side_code,
                    "folio_guess": r[folio_key],
                    **summ,
                }
            )
        if r["spread_idx"] % 40 == 0:
            print(f"  Segmented through spread {r['spread_idx']}/{len(spread_recs)} ({len(all_main):,} tokens, {time.time()-t0:.1f}s)")

    # Quarantine user-flagged isolated rare-motif watchlist (starting with 77r L3 dotted-rosette complex
    # and tracking all dense DOT_CLUSTER rosettes >= 14x14 across the codex for future pattern matching)
    watchlist: List[Dict] = []
    dot_by_line: Dict[Tuple[int, str, int], List[Dict]] = {}
    for s in all_side:
        if s["canonical_id"] in ("DOT_CLUSTER", "DOT_C"):
            dot_by_line.setdefault((s["pdf_page"], s["side"], s["line_idx"]), []).append(s)
            if (s["folio_guess"] == "77r" and s["line_idx"] == 3) or (s["w"] >= 14 and s["h"] >= 14):
                watchlist.append(
                    {
                        "raw_id": s["raw_id"],
                        "folio_guess": s["folio_guess"],
                        "pdf_page": s["pdf_page"],
                        "side": s["side"],
                        "line_idx": s["line_idx"],
                        "motif_type": "dense_dot_rosette",
                        "x": s["x"],
                        "y": s["y"],
                        "w": s["w"],
                        "h": s["h"],
                        "review_status": "isolated_human_flagged" if s["folio_guess"] == "77r" and s["line_idx"] == 3 else "watchlist_candidate",
                    }
                )

    # Flag 77r L3 flanking glyph adjacent to the isolated dotted rosette so it is held out of confirmed bigrams
    for t in all_main:
        if t["folio_guess"] == "77r" and t["line_idx"] == 3:
            dots_here = dot_by_line.get((t["pdf_page"], t["side"], t["line_idx"]), [])
            for d in dots_here:
                # If token sits within 10px of the 77r L3 rosette
                if not (t["x"] + t["w"] < d["x"] - 10 or t["x"] > d["x"] + d["w"] + 10):
                    t["review_confidence"] = "needs_human"
                    t["resolution_mode"] = "ISOLATED_WATCHLIST"

    # Also log human-flagged anomalous glyph tokens (e.g. 72r L8, 13v L2) into isolated_watchlist
    for t in all_main:
        if t["resolution_mode"] == "ISOLATED_WATCHLIST" and not (t["folio_guess"] == "77r" and t["line_idx"] == 3):
            watchlist.append(
                {
                    "raw_id": t["raw_id"],
                    "folio_guess": t["folio_guess"],
                    "pdf_page": t["pdf_page"],
                    "side": t["side"],
                    "line_idx": t["line_idx"],
                    "motif_type": f"anomalous_{t['canonical_id']}_variant",
                    "x": t["x"],
                    "y": t["y"],
                    "w": t["w"],
                    "h": t["h"],
                    "review_status": "isolated_human_flagged",
                }
            )

    # Write main corpus token stream, sidecar table, watchlist, and per-folio stats
    def write_csv_json(stem: str, rows: List[Dict]) -> None:
        (stage2_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2))
        if rows:
            fieldnames = list(rows[0].keys())
            with open(stage2_dir / f"{stem}.csv", "w", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=fieldnames)
                w_csv.writeheader()
                w_csv.writerows(rows)

    write_csv_json("corpus_tokens", all_main)
    write_csv_json("corpus_sidecar", all_side)
    write_csv_json("isolated_watchlist", watchlist)
    write_csv_json("folio_summary", folio_stats)

    confirmed = [t for t in all_main if t["review_confidence"] != "needs_human"]
    high = [t for t in all_main if t["review_confidence"] == "high"]
    med = [t for t in all_main if t["review_confidence"] == "medium"]
    nh = [t for t in all_main if t["review_confidence"] == "needs_human"]
    print(f"Stage 2b Corpus Segmentation Complete in {time.time()-t0:.1f}s:")
    print(f"  Folios processed: {len(folio_stats)}")
    print(f"  Total main tokens: {len(all_main):,} (high={len(high):,}, medium={len(med):,}, confirmed={len(confirmed):,} [{100*len(confirmed)/max(1,len(all_main)):.1f}%], needs_human={len(nh):,})")
    print(f"  Sidecar items (underlines/ornaments/illustrations/diacritics): {len(all_side):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-spreads", type=int, default=None)
    args = parser.parse_args()
    run_stage2_corpus(max_spreads=args.max_spreads)
