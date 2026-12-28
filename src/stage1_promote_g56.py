"""Promote the recurring curved dotted-i sign (G56) — frequently preceding G20A runs —
into exemplars.npz, and render a verification strip of its seed crops."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.stage1_resolve import compute_glyph_embedding


def promote_g56() -> None:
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
    by_line = defaultdict(list)
    for t in toks:
        by_line[(t["pdf_page"], t["side"], t["line_idx"])].append(t)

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

    # Gather clean curved dotted-i candidates immediately preceding (RTL right of) G20A runs of length >= 2:
    # They are narrow-tall (w in 7..14, h in 16..26, h/w >= 1.35) and currently CAND_G46B / CAND_G46A / CAND_G10 / CAND_G09
    cands = []
    for key, row in sorted(by_line.items()):
        row = sorted(row, key=lambda x: x["rtl_idx"])
        i = 0
        while i < len(row):
            if row[i]["canonical_id"] == "G20A" and row[i]["review_confidence"] != "needs_human":
                j = i + 1
                while (
                    j < len(row)
                    and row[j]["canonical_id"] == "G20A"
                    and row[j]["review_confidence"] != "needs_human"
                    and row[j]["rtl_idx"] == row[j - 1]["rtl_idx"] + 1
                ):
                    j += 1
                if j - i >= 2 and i > 0:
                    p = row[i - 1]
                    dx = p["x"] - (row[i]["x"] + row[i]["w"])
                    if (
                        p["review_confidence"] == "needs_human"
                        and p["canonical_id"] in ("CAND_G46B", "CAND_G46A", "CAND_G10", "CAND_G09")
                        and 8 <= p["w"] <= 20
                        and 14 <= p["h"] <= 27
                        and -5 <= dx <= 5
                    ):
                        cands.append(p)
                i = j
            else:
                i += 1

    print(f"Found {len(cands)} clean curved-dotted-i lead-in candidates before G20A runs")

    # Compute embeddings for all candidates, then select the tight core cluster (top 16 closest to medoid)
    embs = []
    for p in cands:
        g = load_norm(p["pdf_page"], p["side"])
        crop = g[p["y"] : p["y"] + p["h"], p["x"] : p["x"] + p["w"]]
        embs.append(compute_glyph_embedding(crop, p["w"], p["h"]))

    S = np.vstack([e[0] for e in embs])
    H = np.vstack([e[1] for e in embs])
    A = np.array([e[2] for e in embs])

    # Pairwise distance matrix to find cleanest medoid of curved dotted-i
    dmat = 0.55 * (1.0 - np.clip(S @ S.T, -1, 1)) + 0.35 * (1.0 - np.clip(H @ H.T, -1, 1)) + 0.10 * np.abs(A[:, None] - A[None, :])
    medoid_idx = int(np.argmin(dmat.mean(axis=1)))
    order = np.argsort(dmat[medoid_idx])
    top_idx = order[: min(16, len(order))]

    seeds = [embs[k] for k in top_idx]
    s56 = np.mean([x[0] for x in seeds], axis=0)
    s56 /= np.linalg.norm(s56)
    h56 = np.mean([x[1] for x in seeds], axis=0)
    h56 /= np.linalg.norm(h56)
    a56 = float(np.mean([x[2] for x in seeds]))

    # Save medoid thumbnail as G56.png + verification strip of all 16 seeds
    med_t = cands[medoid_idx]
    g_med = load_norm(med_t["pdf_page"], med_t["side"])
    pad = 3
    cv2.imwrite(
        str(crops_dir / "G56.png"),
        g_med[max(0, med_t["y"] - pad) : med_t["y"] + med_t["h"] + pad, max(0, med_t["x"] - pad) : med_t["x"] + med_t["w"] + pad],
    )

    tiles = []
    for k in top_idx:
        t = cands[k]
        g = load_norm(t["pdf_page"], t["side"])
        x0, y0 = max(0, t["x"] - 4), max(0, t["y"] - 4)
        x1, y1 = min(g.shape[1], t["x"] + t["w"] + 4), min(g.shape[0], t["y"] + t["h"] + 4)
        cr = cv2.cvtColor(g[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        sc = min(3.0, 64 / max(1, cr.shape[1]), 72 / max(1, cr.shape[0]))
        big = cv2.resize(cr, (max(1, int(cr.shape[1] * sc)), max(1, int(cr.shape[0] * sc))), interpolation=cv2.INTER_NEAREST)
        can = np.full((104, 88, 3), 248, dtype=np.uint8)
        can[24 : 24 + big.shape[0], (88 - big.shape[1]) // 2 : (88 - big.shape[1]) // 2 + big.shape[1]] = big
        cv2.putText(can, f"{t['folio_guess']} L{t['line_idx']}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 40, 60), 1, cv2.LINE_AA)
        tiles.append(can)
    rows = [np.hstack(tiles[i : i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(stage2_dir / "g56_seed_verify.png"), np.vstack(rows))

    # Add G56 to exemplars.npz (replacing if already present)
    ex = np.load(stage1_dir / "exemplars.npz", allow_pickle=False)
    new_cids, new_s, new_h, new_a, new_cnt, new_cls = [], [], [], [], [], []
    for cid, sv, hv, av, cn, cl in zip(
        ex["cids"], ex["stroke_centroids"], ex["hog_centroids"], ex["log_aspects"], ex["counts"], ex["classes"]
    ):
        if str(cid) == "G56":
            continue
        new_cids.append(str(cid))
        new_s.append(sv)
        new_h.append(hv)
        new_a.append(float(av))
        new_cnt.append(int(cn))
        new_cls.append(str(cl))

    new_cids.append("G56")
    new_s.append(s56.astype(np.float32))
    new_h.append(h56.astype(np.float32))
    new_a.append(a56)
    new_cnt.append(len(seeds))
    new_cls.append("glyph")

    np.savez(
        stage1_dir / "exemplars.npz",
        cids=np.array(new_cids),
        stroke_centroids=np.vstack(new_s),
        hog_centroids=np.vstack(new_h),
        log_aspects=np.array(new_a, dtype=np.float32),
        counts=np.array(new_cnt, dtype=np.int32),
        classes=np.array(new_cls),
    )
    print(f"Promoted G56 (curved dotted-i, medoid={med_t['folio_guess']} L{med_t['line_idx']}, {med_t['w']}x{med_t['h']}) -> {len(new_cids)} total exemplars")


if __name__ == "__main__":
    promote_g56()
