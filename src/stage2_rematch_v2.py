"""Stage 2 (v2 Optimization): Crisp Multi-Exemplar Corpus Re-Matcher & Purity Audit.

Re-scores all 36,455 segmented Rohonc Codex tokens against a crisp, un-averaged
multi-exemplar bank (output/stage1/exemplars_v2.npz) using 5 visual channels:
  - Sharp 28x28 stroke cosine (sigma=0.35, tight-cropped)
  - Fine 9-orientation 6x6-cell HOG cosine (576-D)
  - Exact binary IoU (1 - IoU)
  - Symmetric Chamfer distance
  - Physical scale consistency (|log(w/w_ref)|, |log(h/h_ref)|)

Eliminates the blurry-centroid gravity well (e.g., G61's 8x explosion into 1,012
unrelated wide glyphs) and writes updated corpus_tokens.csv/.json, folio_summary,
and output/stage2/purity_audit.json.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.glyph_matcher import (
    V2_HIGH_DIOU,
    V2_HIGH_DIST,
    V2_HIGH_HOG,
    V2_HIGH_MAXSC,
    V2_MED_DIOU,
    V2_MED_DIST,
    V2_MED_HOG,
    V2_MED_MAXSC,
    build_v2_exemplar_bank,
    extract_v2_features,
    match_batch_v2,
)
from src.wide_split_guard import count_holes


# Authoritative tight seed locations for split/promoted signs whose promoted_crops/*.png
# thumbnails included display context padding (G20A, G20B, G46A, G46B, G56).
PADDED_THUMB_SIGNS = {"G20A", "G20B", "G46A", "G46B", "G56"}


def _load_folio_gray(root: Path, fol: str, cache: Dict[str, np.ndarray]) -> np.ndarray:
    if fol not in cache:
        if fol == "1r":
            im = cv2.imread(str(root / "output/page_001_raw.png"), cv2.IMREAD_GRAYSCALE)
        else:
            p_webp = root / f"docs/folios/img/{fol}.webp"
            im = np.array(Image.open(p_webp).convert("L"))
        cache[fol] = im
    return cache[fol]


def _harvest_verified_tight_seeds(
    root: Path, toks: List[Dict], fol_cache: Dict[str, np.ndarray]
) -> Dict[str, List[Tuple[np.ndarray, int, int]]]:
    """Gather exact tight unpadded crops for G20A, G20B, G46A, G46B, G56 from their
    human-verified seed folios (avoiding neighbor-ink bleed from padded display thumbnails)."""
    seeds: Dict[str, List[Tuple[np.ndarray, int, int]]] = defaultdict(list)

    # Known verified folio:line targets from stage1_split_g20.py, stage1_split_g46.py, stage1_promote_g56.py
    target_locs = {
        "G20A": {("1r", 9), ("2r", 8), ("2r", 10), ("3r", 6), ("3r", 12), ("93r", 4)},
        "G20B": {("1r", 6), ("1r", 11), ("2r", 8), ("2r", 10), ("3r", 6)},
        "G46A": {("29v", 4), ("30r", 12), ("39v", 4), ("39v", 5), ("159v", 3), ("161r", 10)},
        "G46B": {("1r", 1), ("85v", 3), ("88r", 7), ("90r", 5), ("100r", 8), ("151v", 4)},
        "G56": {("93r", 4), ("13r", 6), ("162r", 5)},
    }

    # First grab verified target-location tokens matching each cid
    for t in toks:
        cid = t["canonical_id"]
        if cid not in PADDED_THUMB_SIGNS or t["review_confidence"] != "high":
            continue
        if (t["folio_guess"], t["line_idx"]) in target_locs[cid]:
            im = _load_folio_gray(root, t["folio_guess"], fol_cache)
            cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            if cr.size > 0:
                seeds[cid].append((cr, t["w"], t["h"]))

    # Top up any padded-thumb sign with its tightest high-confidence copies across diverse folios
    for cid in sorted(PADDED_THUMB_SIGNS):
        if len(seeds[cid]) >= 6:
            continue
        pool = [t for t in toks if t["canonical_id"] == cid and t["review_confidence"] == "high"]
        pool.sort(key=lambda r: float(r["match_dist"]))
        seen_f = set()
        for t in pool:
            if t["folio_guess"] in seen_f:
                continue
            seen_f.add(t["folio_guess"])
            im = _load_folio_gray(root, t["folio_guess"], fol_cache)
            cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            if cr.size > 0:
                seeds[cid].append((cr, t["w"], t["h"]))
            if len(seeds[cid]) >= 8:
                break

    return seeds


def run_rematch_v2() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    stage1 = root / "output/stage1"
    stage2 = root / "output/stage2"

    toks: List[Dict] = []
    with open(stage2 / "corpus_tokens.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("pdf_page", "spread_idx", "line_idx", "rtl_idx", "ltr_idx", "x", "y", "w", "h", "area", "split_index"):
                r[k] = int(r[k])
            for k in ("x_norm", "y_norm", "ink_ratio", "match_dist"):
                r[k] = float(r[k])
            toks.append(r)

    N = len(toks)
    print(f"Loaded {N:,} corpus tokens ({time.time()-t0:.1f}s)")

    # Load all folio scans and extract v2 features once
    fol_cache: Dict[str, np.ndarray] = {}
    by_fol: Dict[str, List[int]] = defaultdict(list)
    for idx, t in enumerate(toks):
        by_fol[t["folio_guess"]].append(idx)

    sv_all = np.zeros((N, 784), dtype=np.float32)
    hv_all = np.zeros((N, 576), dtype=np.float32)
    bin_all = np.zeros((N, 28, 28), dtype=np.uint8)
    dt_all = np.zeros((N, 28, 28), dtype=np.float32)
    w_all = np.zeros(N, dtype=np.float32)
    h_all = np.zeros(N, dtype=np.float32)

    for fol, idxs in by_fol.items():
        im = _load_folio_gray(root, fol, fol_cache)
        H_im, W_im = im.shape
        for idx in idxs:
            t = toks[idx]
            x0, y0 = max(0, min(W_im - 1, t["x"])), max(0, min(H_im - 1, t["y"]))
            x1, y1 = max(x0 + 1, min(W_im, t["x"] + t["w"])), max(y0 + 1, min(H_im, t["y"] + t["h"]))
            sv, hv, b28, dt28, wf, hf = extract_v2_features(im[y0:y1, x0:x1], t["w"], t["h"])
            sv_all[idx], hv_all[idx], bin_all[idx], dt_all[idx], w_all[idx], h_all[idx] = sv, hv, b28, dt28, wf, hf

    print(f"Extracted v2 features for {N:,} tokens ({time.time()-t0:.1f}s)")

    # Harvest tight unpadded seeds for G20A, G20B, G46A, G46B, G56
    padded_fix_seeds = _harvest_verified_tight_seeds(root, toks, fol_cache)
    for cid, lst in sorted(padded_fix_seeds.items()):
        print(f"  Harvested {len(lst)} tight unpadded seeds for {cid}")

    # Load human_overrides.json (persistent token overrides + human-verified crisp seeds)
    ov_path = stage1 / "human_overrides.json"
    human_ov = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
    tok_overrides = human_ov.get("token_overrides", {})
    by_rid_tok = {t["raw_id"]: t for t in toks}

    # Add human-verified crisp seeds for G31, G01 (compact 14x12), and G01A (horned ∀)
    human_extra_seeds: Dict[str, List[Tuple[np.ndarray, int, int]]] = defaultdict(list)
    for cid, lst in padded_fix_seeds.items():
        human_extra_seeds[cid].extend(lst)

    # Human-verified G31 seeds + compact G01 seeds
    for rid, info in tok_overrides.items():
        if rid in by_rid_tok and (info.get("use_as_seed") or (info.get("canonical_id") == "G01" and info.get("review_confidence") == "high" and rid in ("P003_L_L04_R10", "P003_L_L06_R12"))):
            t = by_rid_tok[rid]
            im = _load_folio_gray(root, t["folio_guess"], fol_cache)
            cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            if cr.size > 0:
                human_extra_seeds[info["canonical_id"]].append((cr, t["w"], t["h"]))

    # Crisp horned ∀ seeds for G01A from variant_watchlist.json (top_gap >= 0.30, mid_top <= 0.15)
    vw_path = stage2 / "variant_watchlist.json"
    if vw_path.exists():
        for w_item in json.loads(vw_path.read_text(encoding="utf-8")):
            if w_item.get("variant_family") == "G01_HORNED_A" and w_item["raw_id"] in by_rid_tok:
                note = w_item.get("note", "")
                if "top_gap=0.3" in note or "top_gap=0.4" in note or "top_gap=0.6" in note:
                    t = by_rid_tok[w_item["raw_id"]]
                    im = _load_folio_gray(root, t["folio_guess"], fol_cache)
                    cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
                    if cr.size > 0:
                        human_extra_seeds["G01A"].append((cr, t["w"], t["h"]))

    # Helper for G01A horned top-gap check (keeps flat ∇ out of G01A)
    def has_top_horns(cr: np.ndarray) -> bool:
        if cr.shape[0] < 9 or cr.shape[1] < 9:
            return False
        _, bw = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ncc, lab, st, _ = cv2.connectedComponentsWithStats(bw)
        if ncc < 2:
            return False
        main_i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = (lab == main_i).astype(np.uint8)
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            return False
        m = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        H_m, W_m = m.shape
        if H_m < 9 or W_m < 9:
            return False
        top = m[: max(3, int(round(0.22 * H_m))), :]
        cxs = np.where(top.any(axis=0))[0]
        if len(cxs) < 3:
            return False
        gap_frac = 1.0 - (len(cxs) / max(1, cxs[-1] - cxs[0] + 1))
        mid_top = float(top[:, int(0.35 * W_m) : max(int(0.35 * W_m) + 1, int(0.65 * W_m))].mean())
        return gap_frac >= 0.14 and mid_top <= 0.35

    # Helper for G01B intentional solid-filled wedge (▼) vs hollow G01 (∇)
    def is_solid_filled_wedge(im: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
        if w < 13 or h < 10:
            return False
        H_im, W_im = im.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W_im, x + w), min(H_im, y + h)
        crop = im[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        py0, py1 = max(0, y0 - 8), min(H_im, y1 + 8)
        px0, px1 = max(0, x0 - 8), min(W_im, x1 + 8)
        bg = float(np.percentile(im[py0:py1, px0:px1], 85))
        mask = ((bg - crop.astype(np.float32)) > 45.0).astype(np.uint8)
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            return False
        outer_idx = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]))
        outer_area = cv2.contourArea(cnts[outer_idx])
        hull_area = cv2.contourArea(cv2.convexHull(cnts[outer_idx]))
        if hull_area <= 1.0:
            return False
        hole_area = sum(cv2.contourArea(cnts[i]) for i, hrow in enumerate(hier[0]) if hrow[3] == outer_idx)
        if hole_area > 0:
            return False
        solidity = outer_area / hull_area
        if solidity < 0.80:
            return False
        filled_mask = np.zeros_like(mask)
        cv2.drawContours(filled_mask, [cnts[outer_idx]], -1, 1, -1)
        eroded = cv2.erode(filled_mask, np.ones((3, 3), np.uint8), iterations=1)
        if int(eroded.sum()) < 4:
            return False
        interior_p90_dark = bg - float(np.percentile(crop[eroded > 0], 90))
        if interior_p90_dark < 65.0:
            return False
        # Strict midpoint-threshold pinhole check + deep 5x5 core area check (rejects small-pinhole hollow ∇)
        ink_p10 = float(np.percentile(crop[mask > 0], 10))
        span = max(1.0, bg - ink_p10)
        strict_mask = (crop.astype(np.float32) < ink_p10 + 0.45 * span).astype(np.uint8)
        _, sh = cv2.findContours(strict_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if sh is not None and any(hrow[3] != -1 for hrow in sh[0]):
            return False
        er2 = cv2.erode(filled_mask, np.ones((5, 5), np.uint8), iterations=1)
        return int(er2.sum()) >= 35

    # Temporarily bypass padded promoted_crops for those 5 signs during bank construction
    bank1 = _build_clean_bank(root, human_extra_seeds, max_per_sign=5)
    print(f"Pass 1 crisp bank: {len(bank1['cids'])} exemplars across {len(set(bank1['cids']))} signs")
    res1 = match_batch_v2(sv_all, hv_all, bin_all, dt_all, w_all, h_all, bank1)

    # Pass 2: For signs that only have 1-2 crisp exemplars (e.g. G57-G63, rare Folio 1r signs),
    # harvest up to 3 ultra-tight diverse sibling crops (never averaged!) so natural hand variance is covered.
    ex_counts = Counter(str(x) for x in bank1["cids"])
    sparse_signs = {cid for cid, cnt in ex_counts.items() if cnt <= 2}
    cands_by_cid = defaultdict(list)
    for idx, m in enumerate(res1):
        cid = m["best_cid"]
        if cid in sparse_signs and m["v2_dist"] <= 0.175 and m["d_hog"] <= 0.22 and m["d_iou"] <= 0.34 and m["max_sc"] <= 0.22:
            cands_by_cid[cid].append((m["v2_dist"], idx))

    extra_seeds: Dict[str, List[Tuple[np.ndarray, int, int]]] = defaultdict(list)
    for cid, lst in human_extra_seeds.items():
        extra_seeds[cid].extend(lst)
    for cid, lst in cands_by_cid.items():
        lst.sort()
        seen_f = set()
        for _, idx in lst:
            t = toks[idx]
            if t["folio_guess"] in seen_f:
                continue
            im = fol_cache[t["folio_guess"]]
            cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            if cid == "G01A" and not has_top_horns(cr):
                continue
            if cid == "G01B" and not is_solid_filled_wedge(im, t["x"], t["y"], t["w"], t["h"]):
                continue
            seen_f.add(t["folio_guess"])
            extra_seeds[cid].append((cr, t["w"], t["h"]))
            if len(extra_seeds[cid]) >= 6:
                break

    bank2 = _build_clean_bank(root, extra_seeds, max_per_sign=5)
    print(f"Pass 2 crisp bank: {len(bank2['cids'])} exemplars across {len(set(bank2['cids']))} signs")
    res2 = match_batch_v2(sv_all, hv_all, bin_all, dt_all, w_all, h_all, bank2)
    # Build tiny G01-only sub-bank so failed G01A/G01B guard fallbacks check exact G01 distance & gates
    g01_mask = bank2["cids"] == "G01"
    g01_bank = {k: v[g01_mask] for k, v in bank2.items()}
    print(f"Matched all {N:,} tokens in {time.time()-t0:.1f}s")

    # Load refreshed Folio 1r gold ground truth from folio1r_resolved_tokens.json
    f1_gold = {t["raw_id"]: t for t in json.loads((stage1 / "folio1r_resolved_tokens.json").read_text(encoding="utf-8"))}

    def _fallback_to_g01(tok_idx: int) -> Tuple[str, str, float, str]:
        m_g01 = match_batch_v2(
            sv_all[tok_idx : tok_idx + 1],
            hv_all[tok_idx : tok_idx + 1],
            bin_all[tok_idx : tok_idx + 1],
            dt_all[tok_idx : tok_idx + 1],
            w_all[tok_idx : tok_idx + 1],
            h_all[tok_idx : tok_idx + 1],
            g01_bank,
        )[0]
        return "G01", "glyph", float(m_g01["v2_dist"]), m_g01["conf"]

    old_conf_cnt = sum(1 for t in toks if t["review_confidence"] != "needs_human")
    old_counts = Counter(t["canonical_id"] for t in toks if t["review_confidence"] != "needs_human")

    updated_toks: List[Dict] = []
    for idx, (t, m) in enumerate(zip(toks, res2)):
        t_new = dict(t)
        # Sync Folio 1r Stage-1 human-verified ground truth
        if t["pdf_page"] == 2:
            g_f1 = f1_gold.get(t["raw_id"])
            if g_f1:
                t_new["canonical_id"] = g_f1["canonical_id"]
                t_new["review_confidence"] = g_f1["review_confidence"]
                t_new["resolution_mode"] = g_f1["resolution_mode"]
                t_new["token_class"] = g_f1.get("token_class", t_new["token_class"])
            updated_toks.append(t_new)
            continue

        # Apply explicit human token overrides authoritatively
        if t["raw_id"] in tok_overrides:
            ov = tok_overrides[t["raw_id"]]
            t_new["canonical_id"] = ov["canonical_id"]
            t_new["review_confidence"] = ov["review_confidence"]
            t_new["base_family_guesses"] = ov["canonical_id"]
            t_new["match_dist"] = round(float(m["v2_dist"]), 4)
            if ov["review_confidence"] == "needs_human":
                t_new["resolution_mode"] = "UNMATCHED_CANDIDATE"
            else:
                t_new["resolution_mode"] = "HUMAN_VERIFIED"
            updated_toks.append(t_new)
            continue

        # Preserve human-quarantined isolated watchlist items (13v L2, 72r L8, 77r L3)
        if t.get("resolution_mode") == "ISOLATED_WATCHLIST":
            t_new["base_family_guesses"] = m["best_cid"]
            t_new["match_dist"] = m["v2_dist"]
            updated_toks.append(t_new)
            continue

        best_cid = m["best_cid"]
        best_cls = m["best_cls"]
        best_d = m["v2_dist"]
        conf = m["conf"]

        # G01A (horned ∀) topological guard: if matched G01A without top horns, score directly against G01 exemplars
        if best_cid == "G01A" and conf != "needs_human":
            im = fol_cache[t["folio_guess"]]
            cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            if not has_top_horns(cr):
                best_cid, best_cls, best_d, conf = _fallback_to_g01(idx)

        # G01B (solid filled ▼) <-> G01 (hollow ∇) bidirectional interior-fill guard + physical outlier bounds
        if best_cid in ("G01", "G01B") and conf != "needs_human":
            # Reject wide multi-prong/compound outliers (w>21) and tiny fragments (h<9) from G01/G01B
            if t["w"] > 21 or t["h"] < 9:
                conf = "needs_human"
            else:
                im = fol_cache[t["folio_guess"]]
                solid_ok = is_solid_filled_wedge(im, t["x"], t["y"], t["w"], t["h"])
                if best_cid == "G01B" and not solid_ok:
                    best_cid, best_cls, best_d, conf = _fallback_to_g01(idx)
                elif best_cid == "G01" and solid_ok:
                    cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
                    if not has_top_horns(cr):
                        best_cid = "G01B"
                        best_cls = "glyph"

        # Preserve topological G03 (closed-bowl 9) vs G05 (open crescent ')') tie-breaker
        if best_cid == "G03" and conf != "needs_human" and m["second_cid"] == "G05" and m["second_dist"] <= best_d + 0.045:
            im = fol_cache[t["folio_guess"]]
            cr = im[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            bg = float(np.percentile(cr, 85))
            sub_ink = ((bg - cr.astype(np.float32)) >= 40).astype(np.uint8) * 255
            ul_ink = float((sub_ink[: max(1, t["h"] // 2), : max(1, t["w"] // 2)] > 0).mean())
            if count_holes(sub_ink) == 0 and ul_ink < 0.56:
                best_cid = "G05"
                best_cls = "glyph"
                best_d = m["second_dist"]

        if t["w"] > 65 or t["h"] > 48:
            t_new["canonical_id"] = "UNSEEN_WIDE"
            t_new["token_class"] = "ligature"
            t_new["review_confidence"] = "needs_human"
            t_new["resolution_mode"] = "QUARANTINE"
        elif conf in ("high", "medium"):
            t_new["canonical_id"] = best_cid
            t_new["token_class"] = best_cls
            t_new["review_confidence"] = conf
            if t_new["resolution_mode"] != "MERGE_SPLIT_SIGN":
                t_new["resolution_mode"] = "KEEP_LIGATURE" if best_cls == "ligature" else "KEEP_GLYPH"
        else:
            t_new["canonical_id"] = f"CAND_{best_cid}"
            t_new["token_class"] = "ligature" if t["w"] >= 32 else "glyph"
            t_new["review_confidence"] = "needs_human"
            t_new["resolution_mode"] = "UNMATCHED_CANDIDATE"

        t_new["base_family_guesses"] = best_cid
        t_new["match_dist"] = round(float(best_d), 4)
        updated_toks.append(t_new)

    # Priority-2 Split-Eye Merge Pass: unify adjacent G02 -> G19/CAND_G19 (dx in [-4, 3], comb_w <= 24) into G17
    by_line_upd: Dict[Tuple[int, str, int], List[Dict]] = defaultdict(list)
    for t in updated_toks:
        by_line_upd[(t["pdf_page"], t["side"], t["line_idx"])].append(t)

    merged_eye_cnt = 0
    final_toks: List[Dict] = []
    for key in sorted(by_line_upd.keys()):
        row = sorted(by_line_upd[key], key=lambda x: x["rtl_idx"])
        out_row: List[Dict] = []
        i = 0
        while i < len(row):
            if i + 1 < len(row) and key[0] != 2:
                a, b = row[i], row[i + 1]
                if (
                    a["canonical_id"] == "G02"
                    and a["review_confidence"] != "needs_human"
                    and b["canonical_id"] in ("G19", "CAND_G19")
                    and b["rtl_idx"] == a["rtl_idx"] + 1
                ):
                    dx = a["x"] - (b["x"] + b["w"])
                    mx0, my0 = min(a["x"], b["x"]), min(a["y"], b["y"])
                    mx1, my1 = max(a["x"] + a["w"], b["x"] + b["w"]), max(a["y"] + a["h"], b["y"] + b["h"])
                    mw, mh = mx1 - mx0, my1 - my0
                    if -4 <= dx <= 3 and mw <= 24 and mh <= 22:
                        m_area = a["area"] + b["area"]
                        out_row.append(
                            {
                                **a,
                                "raw_id": f"{a['raw_id']}+{b['raw_id'].split('_')[-1]}",
                                "canonical_id": "G17",
                                "token_class": "glyph",
                                "parent_crop_id": f"{a['raw_id']}|{b['raw_id']}",
                                "resolution_mode": "MERGE_SPLIT_SIGN",
                                "base_family_guesses": "G02+G19",
                                "review_confidence": "medium",
                                "x": mx0,
                                "y": my0,
                                "w": mw,
                                "h": mh,
                                "area": m_area,
                                "ink_ratio": round(m_area / max(1, mw * mh), 3),
                                "match_dist": round(min(float(a["match_dist"]), float(b["match_dist"])), 4),
                            }
                        )
                        merged_eye_cnt += 1
                        i += 2
                        continue
            out_row.append(row[i])
            i += 1
        n_r = len(out_row)
        for new_rtl, rec in enumerate(out_row, start=1):
            rec["rtl_idx"] = new_rtl
            rec["ltr_idx"] = n_r - new_rtl + 1
            final_toks.append(rec)

    if merged_eye_cnt:
        print(f"  Priority-2 Split-Eye guard merged {merged_eye_cnt} split G02 -> (CAND_)G19 pairs into G17")
    updated_toks = final_toks

    # Save updated corpus_tokens.csv & corpus_tokens.json
    fieldnames = list(updated_toks[0].keys())
    with open(stage2 / "corpus_tokens.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(updated_toks)
    (stage2 / "corpus_tokens.json").write_text(json.dumps(updated_toks, separators=(",", ":")), encoding="utf-8")

    # Update folio_summary.json & folio_summary.csv
    fsum = json.loads((stage2 / "folio_summary.json").read_text(encoding="utf-8"))
    by_fol_upd = defaultdict(list)
    for t in updated_toks:
        by_fol_upd[t["folio_guess"]].append(t)
    for fs in fsum:
        ft = by_fol_upd.get(fs["folio_guess"], [])
        fs["tokens"] = len(ft)
        fs["confirmed"] = sum(1 for t in ft if t["review_confidence"] != "needs_human")
        fs["needs_human"] = sum(1 for t in ft if t["review_confidence"] == "needs_human")
    (stage2 / "folio_summary.json").write_text(json.dumps(fsum, indent=2), encoding="utf-8")
    with open(stage2 / "folio_summary.csv", "w", newline="", encoding="utf-8") as f:
        keys = list(fsum[0].keys())
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for fs in fsum:
            w.writerow({k: fs.get(k, "") for k in keys})

    # Compute and save per-sign purity audit report
    cat = json.loads((stage1 / "sign_catalog.json").read_text(encoding="utf-8"))
    ex2_counts = Counter(str(x) for x in bank2["cids"])
    by_cid_conf = defaultdict(list)
    for t in updated_toks:
        if t["review_confidence"] != "needs_human" and t["token_class"] in ("glyph", "ligature"):
            by_cid_conf[t["canonical_id"]].append(t)

    purity_rows = []
    for cid in sorted(cat.keys()):
        arr = by_cid_conf.get(cid, [])
        cnt = len(arr)
        hi = sum(1 for x in arr if x["review_confidence"] == "high")
        med = sum(1 for x in arr if x["review_confidence"] == "medium")
        ds = sorted(float(x["match_dist"]) for x in arr if x["pdf_page"] != 2)
        ws = sorted(int(x["w"]) for x in arr)
        med_d = round(float(np.median(ds)), 3) if ds else 0.0
        p90_d = round(float(np.percentile(ds, 90)), 3) if ds else 0.0
        hi_pct = round(100.0 * hi / max(1, cnt), 1)
        w_iqr = (ws[(3 * len(ws)) // 4] - ws[len(ws) // 4]) if len(ws) >= 4 else 0
        if cnt == 0:
            tier = "empty"
        elif hi_pct >= 55.0 and med_d <= 0.185:
            tier = "clean"
        elif hi_pct >= 35.0 and med_d <= 0.205:
            tier = "moderate"
        else:
            tier = "review"
        purity_rows.append(
            {
                "canonical_id": cid,
                "short_name": cat[cid]["short_name"],
                "exemplar_count": int(ex2_counts.get(cid, 0)),
                "old_count": int(old_counts.get(cid, 0)),
                "count": cnt,
                "high_count": hi,
                "med_count": med,
                "high_pct": hi_pct,
                "median_dist": med_d,
                "p90_dist": p90_d,
                "width_iqr": int(w_iqr),
                "purity_tier": tier,
            }
        )
    (stage2 / "purity_audit.json").write_text(json.dumps(purity_rows, indent=2), encoding="utf-8")

    new_conf = sum(1 for t in updated_toks if t["review_confidence"] != "needs_human")
    new_hi = sum(1 for t in updated_toks if t["review_confidence"] == "high")
    new_med = sum(1 for t in updated_toks if t["review_confidence"] == "medium")
    print(
        f"\nREMATCH COMPLETE in {time.time()-t0:.1f}s:\n"
        f"  Confirmed: {old_conf_cnt:,} ({100*old_conf_cnt/N:.1f}%) -> {new_conf:,} ({100*new_conf/N:.1f}% | high={new_hi:,}, med={new_med:,})\n"
        f"  Unseen (needs_human): {N - new_conf:,} ({100*(N - new_conf)/N:.1f}%)"
    )
    print(f"\n{'CID':5s} {'Ex':2s} {'Old':5s} {'New':5s} {'Hi%':6s} {'MedD':6s} {'Tier'}")
    for r in sorted(purity_rows, key=lambda x: (-x["count"], x["canonical_id"]))[:28]:
        print(f"{r['canonical_id']:5s} {r['exemplar_count']:2d} {r['old_count']:5d} {r['count']:5d} {r['high_pct']:5.1f}% {r['median_dist']:6.3f} {r['purity_tier']}")


def _build_clean_bank(
    root: Path,
    extra_seeds: Dict[str, List[Tuple[np.ndarray, int, int]]],
    max_per_sign: int = 4,
) -> Dict[str, np.ndarray]:
    """Build crisp multi-exemplar bank, skipping padded display thumbnails for PADDED_THUMB_SIGNS."""
    from src.glyph_matcher import _select_diverse_seeds, pair_v2_metrics

    stage1 = root / "output/stage1"
    cat = json.loads((stage1 / "sign_catalog.json").read_text(encoding="utf-8"))
    f1_toks = json.loads((stage1 / "folio1r_resolved_tokens.json").read_text(encoding="utf-8"))
    f1_img = cv2.imread(str(root / "output/page_001_raw.png"), cv2.IMREAD_GRAYSCALE)
    promoted_dir = stage1 / "promoted_crops"

    f1_by_cid: Dict[str, List[Dict]] = defaultdict(list)
    for t in f1_toks:
        if t.get("review_confidence") != "needs_human":
            f1_by_cid[t["canonical_id"]].append(t)

    ex_cids, ex_classes, ex_sv, ex_hv, ex_bin, ex_dt, ex_w, ex_h = [], [], [], [], [], [], [], []
    for cid in sorted(cat.keys()):
        tcls = cat[cid].get("token_class", "glyph")
        seed_feats = []

        # Use promoted_crops/{cid}.png ONLY for tight crops (G57-G63), not padded thumbnails (G20A/B, G46A/B, G56)
        p_crop = promoted_dir / f"{cid}.png"
        has_tight_promoted = p_crop.exists() and cid not in PADDED_THUMB_SIGNS
        if has_tight_promoted:
            cg = cv2.imread(str(p_crop), cv2.IMREAD_GRAYSCALE)
            if cg is not None and cg.size > 0:
                seed_feats.append(extract_v2_features(cg, cg.shape[1], cg.shape[0]))

        # Verified Folio 1r tokens
        for t in f1_by_cid.get(cid, []):
            x, y, w, h = int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"])
            cg = f1_img[y : y + h, x : x + w]
            if cg.size > 0:
                seed_feats.append(extract_v2_features(cg, w, h))

        # Tight corpus seeds (authoritative for PADDED_THUMB_SIGNS, or sibling enrichment for sparse signs)
        if cid in extra_seeds:
            anchor = seed_feats[0] if (has_tight_promoted and seed_feats) else None
            for cg, w, h in extra_seeds[cid]:
                f = extract_v2_features(cg, w, h)
                if anchor is not None:
                    d0, _, dh0, di0, _, msc0 = pair_v2_metrics(anchor, f)
                    if d0 > 0.185 or dh0 > 0.23 or di0 > 0.34 or msc0 > 0.24:
                        continue
                seed_feats.append(f)

        if not seed_feats:
            continue

        k_lim = 6 if cid == "G01" else max_per_sign
        chosen = _select_diverse_seeds(seed_feats, max_k=k_lim)
        if has_tight_promoted and 0 not in chosen:
            chosen = [0] + chosen[: k_lim - 1]

        for idx_s in chosen:
            sv, hv, b28, dt28, wf, hf = seed_feats[idx_s]
            ex_cids.append(cid)
            ex_classes.append(tcls)
            ex_sv.append(sv)
            ex_hv.append(hv)
            ex_bin.append(b28)
            ex_dt.append(dt28)
            ex_w.append(wf)
            ex_h.append(hf)

    bank = {
        "cids": np.array(ex_cids, dtype=str),
        "classes": np.array(ex_classes, dtype=str),
        "sv": np.vstack(ex_sv).astype(np.float32),
        "hv": np.vstack(ex_hv).astype(np.float32),
        "bins": np.stack(ex_bin, axis=0).astype(np.uint8),
        "dts": np.stack(ex_dt, axis=0).astype(np.float32),
        "ws": np.array(ex_w, dtype=np.float32),
        "hs": np.array(ex_h, dtype=np.float32),
        "log_ws": np.log(np.maximum(1.0, np.array(ex_w, dtype=np.float32))).astype(np.float32),
        "log_hs": np.log(np.maximum(1.0, np.array(ex_h, dtype=np.float32))).astype(np.float32),
    }
    np.savez_compressed(stage1 / "exemplars_v2.npz", **bank)
    return bank


if __name__ == "__main__":
    run_rematch_v2()
