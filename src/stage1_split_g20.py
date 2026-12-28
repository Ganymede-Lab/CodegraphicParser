"""Build refined exemplar bank splitting overloaded G20 into distinct verified signs:
  - G20A: clean 2-stroke Z-foot / reversed-2 hook (seeded from user-verified 2r/3r instances)
  - G20B: branched R/K-like sign with extra left stroke (seeded from Folio 1r L06_R06, L11_R14 & 2r/3r)
Also saves exemplar thumbnails for G20A and G20B for the interactive dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

from src.stage1_resolve import compute_glyph_embedding


def build_g20_split_exemplars() -> None:
    stage1_dir = Path("/home/antigravity/rohonc-codex/output/stage1")
    stage2_dir = Path("/home/antigravity/rohonc-codex/output/stage2")
    crops_dir = stage1_dir / "promoted_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((stage2_dir / "spreads_manifest.json").read_text())
    file_map = {}
    for r in manifest["records"]:
        if r["is_spread"]:
            file_map[(r["pdf_page"], "L")] = stage2_dir / r["left_file"]
            file_map[(r["pdf_page"], "R")] = stage2_dir / r["right_file"]
        else:
            file_map[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = stage2_dir / r["right_file"]

    toks = json.loads((stage2_dir / "corpus_tokens.json").read_text())
    by_line = {}
    for t in toks:
        by_line.setdefault((t["pdf_page"], t["side"], t["line_idx"]), []).append(t)

    img_cache = {}

    def load_norm(pdf_page: int, side_c: str) -> np.ndarray:
        k = (pdf_page, side_c)
        if k not in img_cache:
            if pdf_page == 2:
                g = cv2.imread("/home/antigravity/rohonc-codex/output/page_001_raw.png", cv2.IMREAD_GRAYSCALE)
            else:
                g_full = cv2.imread(str(file_map[k]), cv2.IMREAD_GRAYSCALE)
                sc = 543 / g_full.shape[0]
                g = cv2.resize(g_full, (int(round(g_full.shape[1] * sc)), 543), interpolation=cv2.INTER_AREA)
            img_cache[k] = g
        return img_cache[k]

    seed_A, seed_B = [], []
    thumb_A_saved = thumb_B_saved = False

    # User-verified Row 2 pairs:
    # (2r L8, 2r L10, 3r L6 [2nd]): right = G20A (clean Z-foot), left = G20B (branched R/K)
    # (3r L6 [1st], 3r L12):        both right & left = G20A (clean Z-foot)
    for fg, li, pair_idx, is_same in [("2r", 8, 0, False), ("2r", 10, 0, False), ("3r", 6, 0, True), ("3r", 6, 1, False), ("3r", 12, 0, True)]:
        matches = []
        for k, row in by_line.items():
            row = sorted(row, key=lambda x: x["rtl_idx"])
            if not row or row[0]["folio_guess"] != fg or row[0]["line_idx"] != li:
                continue
            for i in range(len(row) - 1):
                a, b = row[i], row[i + 1]
                if a["canonical_id"] == "G20" and b["canonical_id"] == "G20" and b["rtl_idx"] == a["rtl_idx"] + 1:
                    matches.append((a, b))
        a, b = matches[pair_idx]
        g = load_norm(a["pdf_page"], a["side"])
        ca = g[a["y"] : a["y"] + a["h"], a["x"] : a["x"] + a["w"]]
        cb = g[b["y"] : b["y"] + b["h"], b["x"] : b["x"] + b["w"]]
        seed_A.append(compute_glyph_embedding(ca, a["w"], a["h"]))
        if not thumb_A_saved:
            pad = 3
            cv2.imwrite(
                str(crops_dir / "G20A.png"),
                g[max(0, a["y"] - pad) : a["y"] + a["h"] + pad, max(0, a["x"] - pad) : a["x"] + a["w"] + pad],
            )
            thumb_A_saved = True
        if is_same:
            seed_A.append(compute_glyph_embedding(cb, b["w"], b["h"]))
        else:
            seed_B.append(compute_glyph_embedding(cb, b["w"], b["h"]))
            if not thumb_B_saved:
                pad = 3
                cv2.imwrite(
                    str(crops_dir / "G20B.png"),
                    g[max(0, b["y"] - pad) : b["y"] + b["h"] + pad, max(0, b["x"] - pad) : b["x"] + b["w"] + pad],
                )
                thumb_B_saved = True

    # Also include Folio 1r branched exemplars P001_L06_R06 & P001_L11_R14 in G20B
    for t in toks:
        if t["raw_id"] in ("P001_L06_R06", "P001_L11_R14"):
            g = load_norm(2, "R")
            c = g[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            seed_B.append(compute_glyph_embedding(c, t["w"], t["h"]))

    def mk_cent(seeds):
        s = np.mean([x[0] for x in seeds], axis=0)
        s /= np.linalg.norm(s)
        h = np.mean([x[1] for x in seeds], axis=0)
        h /= np.linalg.norm(h)
        a = float(np.mean([x[2] for x in seeds]))
        return s.astype(np.float32), h.astype(np.float32), a

    sA, hA, aA = mk_cent(seed_A)
    sB, hB, aB = mk_cent(seed_B)

    # Load existing exemplars.npz, replace G20 with G20A and G20B
    ex = np.load(stage1_dir / "exemplars.npz", allow_pickle=False)
    cids = list(ex["cids"])
    smat = list(ex["stroke_centroids"])
    hmat = list(ex["hog_centroids"])
    asps = list(ex["log_aspects"])
    cnts = list(ex["counts"])
    clss = list(ex["classes"])

    new_cids, new_s, new_h, new_a, new_cnt, new_cls = [], [], [], [], [], []
    for cid, sv, hv, av, cn, cl in zip(cids, smat, hmat, asps, cnts, clss):
        if str(cid) in ("G20", "G20A", "G20B"):
            continue
        new_cids.append(str(cid))
        new_s.append(sv)
        new_h.append(hv)
        new_a.append(float(av))
        new_cnt.append(int(cn))
        new_cls.append(str(cl))

    new_cids.extend(["G20A", "G20B"])
    new_s.extend([sA, sB])
    new_h.extend([hA, hB])
    new_a.extend([aA, aB])
    new_cnt.extend([len(seed_A), len(seed_B)])
    new_cls.extend(["glyph", "glyph"])

    np.savez(
        stage1_dir / "exemplars.npz",
        cids=np.array(new_cids),
        stroke_centroids=np.vstack(new_s),
        hog_centroids=np.vstack(new_h),
        log_aspects=np.array(new_a, dtype=np.float32),
        counts=np.array(new_cnt, dtype=np.int32),
        classes=np.array(new_cls),
    )

    # Also update Folio 1r resolved_tokens.json so P001_L06_R06 & P001_L11_R14 -> G20B, P001_L09_R16 -> G20A
    p1_path = stage1_dir / "folio1r_resolved_tokens.json"
    p1_rows = json.loads(p1_path.read_text())
    for r in p1_rows:
        if r["canonical_id"] == "G20":
            r["canonical_id"] = "G20A" if r["raw_id"] == "P001_L09_R16" else "G20B"
            r["base_family_guesses"] = r["canonical_id"]
    p1_path.write_text(json.dumps(p1_rows, indent=2))

    # Also save G46_G05 representative crop thumbnail for dashboard
    g46_toks = [t for t in toks if t["canonical_id"] == "G46_G05"]
    if g46_toks:
        t0 = g46_toks[0]
        g = load_norm(t0["pdf_page"], t0["side"])
        pad = 3
        cv2.imwrite(
            str(crops_dir / "G46_G05.png"),
            g[max(0, t0["y"] - pad) : t0["y"] + t0["h"] + pad, max(0, t0["x"] - pad) : t0["x"] + t0["w"] + pad],
        )

    print(f"Updated exemplars.npz: {len(new_cids)} centroids (replaced G20 with G20A [n={len(seed_A)}] & G20B [n={len(seed_B)}])")


if __name__ == "__main__":
    build_g20_split_exemplars()
