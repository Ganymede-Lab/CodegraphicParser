"""Stage 2c: Cluster remaining clean needs_human (UNMATCHED_CANDIDATE) tokens across all
447 folios into tight candidate new sign families (NEW_01..NEW_20) and render a visual
human-review promotion sheet."""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.stage1_resolve import compute_glyph_embedding


def cluster_unseen_signs(top_k: int = 20, match_thresh: float = 0.20) -> None:
    t0 = time.time()
    stage2 = Path("/home/antigravity/rohonc-codex/output/stage2")
    manifest = json.loads((stage2 / "spreads_manifest.json").read_text())
    file_map = {}
    for r in manifest["records"]:
        if r["is_spread"]:
            file_map[(r["pdf_page"], "L")] = stage2 / r["left_file"]
            file_map[(r["pdf_page"], "R")] = stage2 / r["right_file"]
        else:
            file_map[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = stage2 / r["right_file"]

    toks = json.loads((stage2 / "corpus_tokens.json").read_text())
    # Keep clean single-glyph-sized unmatched candidates (exclude mega-blobs and tiny dust)
    unseen = [
        t for t in toks
        if t["resolution_mode"] == "UNMATCHED_CANDIDATE"
        and 6 <= t["w"] <= 36
        and 8 <= t["h"] <= 34
        and t["area"] >= 28
    ]
    print(f"Clustering {len(unseen):,} clean UNMATCHED_CANDIDATE tokens...")

    # Load images grouped by (pdf_page, side) so each folio is read once
    by_page: Dict[Tuple[int, str], List[int]] = {}
    for idx, t in enumerate(unseen):
        by_page.setdefault((t["pdf_page"], t["side"]), []).append(idx)

    strokes = np.zeros((len(unseen), 784), dtype=np.float32)
    hogs = np.zeros((len(unseen), 288), dtype=np.float32)
    asps = np.zeros(len(unseen), dtype=np.float32)

    for (pdf_page, side_c), idxs in by_page.items():
        if pdf_page == 2:
            g = cv2.imread("/home/antigravity/rohonc-codex/output/page_001_raw.png", cv2.IMREAD_GRAYSCALE)
        else:
            g_full = cv2.imread(str(file_map[(pdf_page, side_c)]), cv2.IMREAD_GRAYSCALE)
            sc = 543 / g_full.shape[0]
            g = cv2.resize(g_full, (int(round(g_full.shape[1] * sc)), 543), interpolation=cv2.INTER_AREA)
        for idx in idxs:
            t = unseen[idx]
            crop = g[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"]]
            sv, hv, la = compute_glyph_embedding(crop, t["w"], t["h"])
            strokes[idx] = sv
            hogs[idx] = hv
            asps[idx] = la

    print(f"  Embedded {len(unseen):,} unseen tokens in {time.time()-t0:.1f}s")

    # Fast deterministic online leader-follower clustering (tight threshold = 0.20)
    # Process in deterministic corpus order, updating running centroids for crisp cohesion
    c_s: List[np.ndarray] = []
    c_h: List[np.ndarray] = []
    c_a: List[float] = []
    c_members: List[List[int]] = []

    S_mat = np.empty((0, 784), dtype=np.float32)
    H_mat = np.empty((0, 288), dtype=np.float32)
    A_vec = np.empty((0,), dtype=np.float32)

    # Batch-grow centroids dynamically
    for idx in range(len(unseen)):
        sv, hv, la = strokes[idx], hogs[idx], float(asps[idx])
        if len(c_members) == 0:
            c_s.append(sv.copy())
            c_h.append(hv.copy())
            c_a.append(la)
            c_members.append([idx])
            S_mat = sv.reshape(1, -1)
            H_mat = hv.reshape(1, -1)
            A_vec = np.array([la], dtype=np.float32)
            continue

        dists = 0.55 * (1.0 - np.clip(S_mat @ sv, -1, 1)) + 0.35 * (1.0 - np.clip(H_mat @ hv, -1, 1)) + 0.10 * np.abs(A_vec - la)
        bi = int(np.argmin(dists))
        if float(dists[bi]) <= match_thresh:
            c_members[bi].append(idx)
            n_m = len(c_members[bi])
            # Update running centroid every few additions for speed & stability
            if n_m <= 12 or n_m % 10 == 0:
                ms = strokes[c_members[bi]].mean(axis=0)
                ms /= max(1e-6, float(np.linalg.norm(ms)))
                mh = hogs[c_members[bi]].mean(axis=0)
                mh /= max(1e-6, float(np.linalg.norm(mh)))
                ma = float(asps[c_members[bi]].mean())
                S_mat[bi] = ms
                H_mat[bi] = mh
                A_vec[bi] = ma
        else:
            c_members.append([idx])
            S_mat = np.vstack([S_mat, sv.reshape(1, -1)])
            H_mat = np.vstack([H_mat, hv.reshape(1, -1)])
            A_vec = np.append(A_vec, la)

    # Re-assign every token to its exact nearest final centroid within match_thresh (1 k-means refinement pass)
    # Keep only clusters with >= 15 members to focus on real recurring signs
    valid_c = [ci for ci, mem in enumerate(c_members) if len(mem) >= 15]
    S_fin = S_mat[valid_c]
    H_fin = H_mat[valid_c]
    A_fin = A_vec[valid_c]

    refined_members: List[List[Tuple[int, float]]] = [[] for _ in valid_c]
    for idx in range(len(unseen)):
        dists = (
            0.55 * (1.0 - np.clip(S_fin @ strokes[idx], -1, 1))
            + 0.35 * (1.0 - np.clip(H_fin @ hogs[idx], -1, 1))
            + 0.10 * np.abs(A_fin - asps[idx])
        )
        bi = int(np.argmin(dists))
        if float(dists[bi]) <= match_thresh + 0.02:
            refined_members[bi].append((idx, float(dists[bi])))

    # Rank clusters by descending size
    ranked = sorted(
        [(len(mem), ci, sorted(mem, key=lambda x: x[1])) for ci, mem in enumerate(refined_members) if len(mem) >= 20],
        key=lambda x: -x[0],
    )
    print(f"Discovered {len(ranked)} recurring unseen sign families (>=20 tokens each) in {time.time()-t0:.1f}s")

    # Save top_k candidate metadata & centroids so user can promote by ID (NEW_01..NEW_20)
    top_rows = []
    cand_cids, cand_s, cand_h, cand_a, cand_cnt = [], [], [], [], []
    show = ranked[:top_k]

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

    sheet_rows = []
    hdr = np.full((52, 980, 3), (28, 33, 44), dtype=np.uint8)
    cv2.putText(
        hdr,
        f"Rohonc Codex — Top {len(show)} Unseen Sign Candidates (from {len(unseen):,} held-out needs_human tokens)",
        (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 252), 1, cv2.LINE_AA,
    )
    cv2.putText(
        hdr,
        "Left-to-right: medoid exemplar + 5 diverse folio occurrences | Reply with NEW_## IDs to promote or merge into existing G##",
        (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (175, 188, 208), 1, cv2.LINE_AA,
    )
    sheet_rows.append(hdr)

    for rank_i, (cnt, ci, mem_sorted) in enumerate(show, start=1):
        nid = f"NEW_{rank_i:02d}"
        idxs_all = [m[0] for m in mem_sorted]
        # Recompute tight centroid from top 25 closest members
        top_m = idxs_all[: min(25, len(idxs_all))]
        ms = strokes[top_m].mean(axis=0); ms /= max(1e-6, float(np.linalg.norm(ms)))
        mh = hogs[top_m].mean(axis=0); mh /= max(1e-6, float(np.linalg.norm(mh)))
        ma = float(asps[top_m].mean())
        cand_cids.append(nid); cand_s.append(ms); cand_h.append(mh); cand_a.append(ma); cand_cnt.append(cnt)

        med_w = int(round(float(np.median([unseen[i]["w"] for i in idxs_all]))))
        med_h = int(round(float(np.median([unseen[i]["h"] for i in idxs_all]))))
        nearest_g = Counter(unseen[i]["base_family_guesses"] for i in idxs_all).most_common(1)[0][0]
        med_d_old = round(float(np.median([unseen[i]["match_dist"] for i in idxs_all])), 3)
        pct_pool = round(100.0 * cnt / max(1, len(unseen)), 2)

        # Pick 6 diverse folio examples (medoid first)
        picked = []
        seen_f = set()
        for idx, d in mem_sorted:
            fg = unseen[idx]["folio_guess"]
            if fg not in seen_f:
                seen_f.add(fg)
                picked.append((unseen[idx], d))
            if len(picked) == 6:
                break

        top_rows.append(
            {
                "candidate_id": nid,
                "count": cnt,
                "pct_of_unseen_pool": pct_pool,
                "median_size": f"{med_w}x{med_h}",
                "closest_existing": nearest_g,
                "median_dist_to_existing": med_d_old,
                "medoid_raw_id": picked[0][0]["raw_id"],
                "sample_raw_ids": [t["raw_id"] for t, _ in picked],
                "sample_folios": ", ".join(f"{t['folio_guess']}:L{t['line_idx']}" for t, _ in picked),
            }
        )
        print(f"  {nid}: n={cnt:4d} ({pct_pool:4.1f}%) | {med_w:2d}x{med_h:2d} | nearest={nearest_g:5s} (d={med_d_old:.3f}) | medoid={picked[0][0]['folio_guess']}:L{picked[0][0]['line_idx']}")

        # Render contact-sheet row
        rc = np.full((110, 980, 3), 248, dtype=np.uint8)
        cv2.putText(rc, nid, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 40, 95), 2, cv2.LINE_AA)
        cv2.putText(rc, f"n={cnt} ({pct_pool:.1f}%)", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 40, 55), 1, cv2.LINE_AA)
        cv2.putText(rc, f"size ~ {med_w}x{med_h}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (80, 90, 105), 1, cv2.LINE_AA)
        cv2.putText(rc, f"near {nearest_g} (d={med_d_old:.2f})", (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 75, 40), 1, cv2.LINE_AA)

        for ex_i, (t, d) in enumerate(picked):
            g = load_norm(t["pdf_page"], t["side"])
            x0 = max(0, t["x"] - 5); x1 = min(g.shape[1], t["x"] + t["w"] + 5)
            y0 = max(0, t["y"] - 4); y1 = min(g.shape[0], t["y"] + t["h"] + 4)
            crop = cv2.cvtColor(g[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            cv2.rectangle(crop, (t["x"] - x0, t["y"] - y0), (t["x"] + t["w"] - x0, t["y"] + t["h"] - y0), (30, 130, 220) if ex_i == 0 else (40, 175, 70), 1)
            sc = min(3.0, 108 / max(1, crop.shape[1]), 68 / max(1, crop.shape[0]))
            nw, nh = max(1, int(round(crop.shape[1] * sc))), max(1, int(round(crop.shape[0] * sc)))
            big = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
            ox = 196 + ex_i * 129
            cv2.rectangle(rc, (ox, 22), (ox + 120, 102), (255, 255, 255), -1)
            cv2.rectangle(rc, (ox, 22), (ox + 120, 102), (60, 130, 220) if ex_i == 0 else (210, 215, 225), 2 if ex_i == 0 else 1)
            rc[26 + (70 - nh) // 2 : 26 + (70 - nh) // 2 + nh, ox + (120 - nw) // 2 : ox + (120 - nw) // 2 + nw] = big
            cv2.putText(rc, f"{t['folio_guess']} L{t['line_idx']}", (ox + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 70, 90), 1, cv2.LINE_AA)

        cv2.line(rc, (0, 109), (980, 109), (215, 220, 228), 1)
        sheet_rows.append(rc)

    (stage2 / "needs_human_candidates.json").write_text(json.dumps(top_rows, indent=2))
    with open(stage2 / "needs_human_candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(top_rows[0].keys()))
        w.writeheader()
        w.writerows(top_rows)

    np.savez(
        stage2 / "needs_human_candidate_centroids.npz",
        cids=np.array(cand_cids),
        stroke_centroids=np.vstack(cand_s).astype(np.float32),
        hog_centroids=np.vstack(cand_h).astype(np.float32),
        log_aspects=np.array(cand_a, dtype=np.float32),
        counts=np.array(cand_cnt, dtype=np.int32),
    )

    sheet_path = stage2 / "needs_human_candidates_sheet.png"
    cv2.imwrite(str(sheet_path), np.vstack(sheet_rows))
    print(f"Saved {sheet_path} (Top {len(show)} unseen families cover {sum(r['count'] for r in top_rows):,} / {len(unseen):,} [{100*sum(r['count'] for r in top_rows)/max(1,len(unseen)):.1f}%] of unseen pool)")


if __name__ == "__main__":
    cluster_unseen_signs()
