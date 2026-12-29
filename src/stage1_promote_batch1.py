"""Batch 1 human-verified sign promotion:
Promotes NEW_01..NEW_06 -> G57..G62 and the crisp open-4 (186r L9 / 62v L2 family) -> G63
into output/stage1/exemplars.npz, saves medoid crops to output/stage1/promoted_crops/,
and updates output/stage1/sign_catalog.json. Idempotent across re-runs."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.stage1_resolve import compute_glyph_embedding


def promote_batch1() -> None:
    root = Path("/home/antigravity/rohonc-codex")
    stage1 = root / "output/stage1"
    stage2 = root / "output/stage2"
    crops_dir = stage1 / "promoted_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((stage2 / "spreads_manifest.json").read_text(encoding="utf-8"))
    file_map = {}
    for r in manifest["records"]:
        if r["is_spread"]:
            file_map[(r["pdf_page"], "L")] = stage2 / r["left_file"]
            file_map[(r["pdf_page"], "R")] = stage2 / r["right_file"]
        else:
            file_map[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = stage2 / r["right_file"]

    toks = json.loads((stage2 / "corpus_tokens.json").read_text(encoding="utf-8"))
    by_id = {t["raw_id"]: t for t in toks}
    cands = json.loads((stage2 / "needs_human_candidates.json").read_text(encoding="utf-8"))
    cand_by_id = {c["candidate_id"]: c for c in cands}

    npz_cand = np.load(stage2 / "needs_human_candidate_centroids.npz", allow_pickle=True)
    cand_cids = [str(x) for x in npz_cand["cids"]]

    def load_543(pp: int, sd: str) -> np.ndarray:
        if pp == 2:
            return cv2.imread(str(root / "output/page_001_raw.png"), cv2.IMREAD_GRAYSCALE)
        g_full = cv2.imread(str(file_map[(pp, sd)]), cv2.IMREAD_GRAYSCALE)
        sc = 543.0 / max(1, g_full.shape[0])
        return cv2.resize(g_full, (int(round(g_full.shape[1] * sc)), 543), interpolation=cv2.INTER_AREA)

    # 1. Gather NEW_01..NEW_06 centroids & medoid crops -> G57..G62
    batch_new_map = [
        ("G57", "NEW_01", "Reversed F-Hook", "Upright right stem with two leftward horizontal bars (reversed F shape; promoted from NEW_01, 175r L5).", "reversed F hook two-bar stem promoted G57 NEW_01", "glyph"),
        ("G58", "NEW_02", "Double-Triangle B", "Stacked twin triangular loops / B-like sign with vertical left spine (promoted from NEW_02, 168r L4).", "B double triangle stacked loop promoted G58 NEW_02", "glyph"),
        ("G59", "NEW_03", "Flat Right-Angled Wedge", "Wide flat-topped right-angled wedge tapering sharply to the left (promoted from NEW_03, 195r L5).", "flat wedge right angle triangle wide promoted G59 NEW_03", "glyph"),
        ("G60", "NEW_04", "Wide Twin-Loop Ribbon", "Wide horizontal twin-loop stroke with central crossover (promoted from NEW_04, 104v L5).", "twin loop ribbon wide horizontal ligature promoted G60 NEW_04", "ligature"),
        ("G61", "NEW_05", "Circle-Wedge Compound", "Closed oval/circle paired directly beside a pointed wedge (promoted from NEW_05, 87v L8).", "circle wedge o-wedge compound ligature promoted G61 NEW_05", "ligature"),
        ("G62", "NEW_06", "Hooked Y-Stem", "Open hooked Y/forked curve descending into a curved foot (promoted from NEW_06, 105v L11).", "hooked Y stem fork foot promoted G62 NEW_06", "glyph"),
    ]

    new_entries = []
    for gid, new_id, short_name, desc, kw, tcls in batch_new_map:
        idx = cand_cids.index(new_id)
        sc = npz_cand["stroke_centroids"][idx].astype(np.float32)
        hc = npz_cand["hog_centroids"][idx].astype(np.float32)
        la = float(npz_cand["log_aspects"][idx])
        cnt = int(npz_cand["counts"][idx])

        med_rid = cand_by_id[new_id]["medoid_raw_id"]
        t_med = by_id[med_rid]
        g = load_543(t_med["pdf_page"], t_med["side"])
        crop = g[t_med["y"] : t_med["y"] + t_med["h"], t_med["x"] : t_med["x"] + t_med["w"]]
        cv2.imwrite(str(crops_dir / f"{gid}.png"), crop)
        new_entries.append((gid, sc, hc, la, cnt, short_name, desc, kw, tcls))

    # 2. Build G63 (Crisp Open-4 / ㄐ-Hook from 186r L9 / 62v L2 family)
    t_186 = next(t for t in toks if t["folio_guess"] == "186r" and t["line_idx"] == 9 and t["canonical_id"] == "CAND_G17")
    g_186 = load_543(t_186["pdf_page"], t_186["side"])
    crop_186 = g_186[t_186["y"] : t_186["y"] + t_186["h"], t_186["x"] : t_186["x"] + t_186["w"]]
    sv_ref, hv_ref, la_ref = compute_glyph_embedding(crop_186, t_186["w"], t_186["h"])

    # Pull the verified crisp seed folios (186r L9, 62v L2, 17r L7, 19v L6, 14v L5, 207v L5, 23r L7, 145v L5)
    seed_locs = [("186r", 9), ("62v", 2), ("17r", 7), ("19v", 6), ("14v", 5), ("207v", 5), ("23r", 7), ("145v", 5)]
    embs_63 = []
    for fol, ln in seed_locs:
        pool = [t for t in toks if t["folio_guess"] == fol and t["line_idx"] == ln and 14 <= t["w"] <= 30 and 10 <= t["h"] <= 22]
        if not pool:
            continue
        gf = load_543(pool[0]["pdf_page"], pool[0]["side"])
        best = None
        for t in pool:
            cr = gf[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            sv, hv, la = compute_glyph_embedding(cr, t["w"], t["h"])
            d = float(0.55 * (1 - np.clip(sv_ref @ sv, -1, 1)) + 0.35 * (1 - np.clip(hv_ref @ hv, -1, 1)) + 0.10 * abs(la_ref - la))
            if best is None or d < best[0]:
                best = (d, sv, hv, la)
        if best and best[0] <= 0.18:
            embs_63.append(best[1:])

    ms63 = np.mean([e[0] for e in embs_63], axis=0).astype(np.float32)
    ms63 /= max(1e-6, float(np.linalg.norm(ms63)))
    mh63 = np.mean([e[1] for e in embs_63], axis=0).astype(np.float32)
    mh63 /= max(1e-6, float(np.linalg.norm(mh63)))
    ma63 = float(np.mean([e[2] for e in embs_63]))
    cv2.imwrite(str(crops_dir / "G63.png"), crop_186)
    print(f"Built G63 (Open-4 / ㄐ-Hook) from {len(embs_63)} crisp verified seeds (medoid: 186r L9)")
    new_entries.append((
        "G63",
        ms63,
        mh63,
        ma63,
        len(embs_63),
        "Open-4 Hook (ㄐ)",
        "Vertical right stem with leftward horizontal bar and upward left spur (discovered via 62v L2 & 186r L9; frequently follows G05).",
        "open 4 four hook spur ㄐ 62v 186r promoted G63",
        "glyph",
    ))

    # 3. Idempotently upsert G57..G63 into output/stage1/exemplars.npz
    ex_path = stage1 / "exemplars.npz"
    ex = np.load(ex_path, allow_pickle=True)
    existing_cids = [str(x) for x in ex["cids"]]
    S = ex["stroke_centroids"].copy()
    H = ex["hog_centroids"].copy()
    A = ex["log_aspects"].copy()
    C = ex["counts"].copy()
    CL = [str(x) for x in ex["classes"]]

    # Drop any prior G57..G63 if re-running
    drop_set = {e[0] for e in new_entries}
    keep_idx = [i for i, cid in enumerate(existing_cids) if cid not in drop_set]
    out_cids = [existing_cids[i] for i in keep_idx]
    out_S = [S[i] for i in keep_idx]
    out_H = [H[i] for i in keep_idx]
    out_A = [float(A[i]) for i in keep_idx]
    out_C = [int(C[i]) for i in keep_idx]
    out_CL = [CL[i] for i in keep_idx]

    for gid, sc, hc, la, cnt, _sn, _desc, _kw, tcls in new_entries:
        out_cids.append(gid)
        out_S.append(sc)
        out_H.append(hc)
        out_A.append(la)
        out_C.append(cnt)
        out_CL.append(tcls)

    np.savez(
        ex_path,
        cids=np.array(out_cids, dtype=str),
        stroke_centroids=np.vstack(out_S).astype(np.float32),
        hog_centroids=np.vstack(out_H).astype(np.float32),
        log_aspects=np.array(out_A, dtype=np.float32),
        counts=np.array(out_C, dtype=np.int32),
        classes=np.array(out_CL, dtype=str),
    )
    print(f"Updated {ex_path}: {len(existing_cids)} -> {len(out_cids)} verified canonical exemplars")

    # 4. Update sign_catalog.json cleanly
    cat_path = stage1 / "sign_catalog.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8")) if cat_path.exists() else {}
    # Refresh G02 description to reflect the un-merged ·) structural marker discovery
    if "G02" in cat:
        cat["G02"]["description"] = (
            "Curved right-facing bracket enclosing a left dot (·)); un-merged from ∇/9/| via Step 3b-1 concave-arc guard, "
            "revealing repeating ·) → ∇ and ·) → | cadences across the codex."
        )
    for gid, _, _, _, _, short_name, desc, kw, tcls in new_entries:
        cat[gid] = {
            "short_name": short_name,
            "description": desc,
            "keywords": kw,
            "status": "promoted",
            "token_class": tcls,
        }
    cat_path.write_text(json.dumps(cat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {cat_path} ({len(cat)} catalog entries)")


if __name__ == "__main__":
    promote_batch1()
