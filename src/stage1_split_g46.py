"""Split overloaded G46 exemplar into two distinct verified signs:
  - G46A: tall angled 7-hook (seeded from 29v L4, 30r L12, 39v L4, 39v L5, 159v L3, 161r L10)
  - G46B: 5/S-shaped sign with middle bend & bottom tail (seeded from Folio 1r L01_R04 & 85v/88r/90r/100r/151v)
Excludes anomalous 72r L8 from seeding (quarantined to isolated_watchlist)."""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

from src.stage1_resolve import compute_glyph_embedding


def build_g46_split_exemplars() -> None:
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

    g46a_targets = {("29v", 4), ("30r", 12), ("39v", 4), ("39v", 5), ("159v", 3), ("161r", 10)}
    g46b_targets = {("85v", 3), ("88r", 7), ("90r", 5), ("100r", 8), ("151v", 4)}

    seed_A, seed_B = [], []
    thumb_A = thumb_B = False

    # Include Folio 1r P001_L01_R04 in G46B (5/S shape)
    for t in toks:
        if t["raw_id"] == "P001_L01_R04":
            g = load_norm(2, "R")
            c = g[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            seed_B.append(compute_glyph_embedding(c, t["w"], t["h"]))

    for k, row in by_line.items():
        row = sorted(row, key=lambda x: x["rtl_idx"])
        for i in range(len(row) - 1):
            a, b = row[i], row[i + 1]
            if a["canonical_id"] == "G46" and b["canonical_id"] == "G03" and b["rtl_idx"] == a["rtl_idx"] + 1:
                fl = (a["folio_guess"], a["line_idx"])
                if fl in g46a_targets or fl in g46b_targets:
                    g = load_norm(a["pdf_page"], a["side"])
                    ca = g[a["y"] : a["y"] + a["h"], a["x"] : a["x"] + a["w"]]
                    emb = compute_glyph_embedding(ca, a["w"], a["h"])
                    pad = 3
                    crop_save = g[max(0, a["y"] - pad) : a["y"] + a["h"] + pad, max(0, a["x"] - pad) : a["x"] + a["w"] + pad]
                    if fl in g46a_targets:
                        seed_A.append(emb)
                        if not thumb_A and fl == ("30r", 12):
                            cv2.imwrite(str(crops_dir / "G46A.png"), crop_save)
                            thumb_A = True
                    else:
                        seed_B.append(emb)
                        if not thumb_B and fl == ("88r", 7):
                            cv2.imwrite(str(crops_dir / "G46B.png"), crop_save)
                            thumb_B = True

    def mk_cent(seeds):
        s = np.mean([x[0] for x in seeds], axis=0)
        s /= np.linalg.norm(s)
        h = np.mean([x[1] for x in seeds], axis=0)
        h /= np.linalg.norm(h)
        a = float(np.mean([x[2] for x in seeds]))
        return s.astype(np.float32), h.astype(np.float32), a

    sA, hA, aA = mk_cent(seed_A)
    sB, hB, aB = mk_cent(seed_B)

    ex = np.load(stage1_dir / "exemplars.npz", allow_pickle=False)
    new_cids, new_s, new_h, new_a, new_cnt, new_cls = [], [], [], [], [], []
    for cid, sv, hv, av, cn, cl in zip(
        ex["cids"], ex["stroke_centroids"], ex["hog_centroids"], ex["log_aspects"], ex["counts"], ex["classes"]
    ):
        if str(cid) in ("G46", "G46A", "G46B"):
            continue
        new_cids.append(str(cid))
        new_s.append(sv)
        new_h.append(hv)
        new_a.append(float(av))
        new_cnt.append(int(cn))
        new_cls.append(str(cl))

    new_cids.extend(["G46A", "G46B"])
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

    # Update Folio 1r resolved_tokens.json so P001_L01_R04 -> G46B
    p1_path = stage1_dir / "folio1r_resolved_tokens.json"
    p1_rows = json.loads(p1_path.read_text())
    for r in p1_rows:
        if r["canonical_id"] == "G46":
            r["canonical_id"] = "G46B"
            r["base_family_guesses"] = "G46B"
    p1_path.write_text(json.dumps(p1_rows, indent=2))

    # Remove stale G46_G05 thumbnail since pairs are kept separate tokens
    old_g = crops_dir / "G46_G05.png"
    if old_g.exists():
        old_g.unlink()

    print(f"Updated exemplars.npz: {len(new_cids)} centroids (replaced G46 with G46A [7-hook, n={len(seed_A)}] & G46B [5/S, n={len(seed_B)}])")


if __name__ == "__main__":
    build_g46_split_exemplars()
