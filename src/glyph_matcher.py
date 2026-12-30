"""v2 Crisp Multi-Exemplar Glyph Matcher for CodegraphicParser.

Replaces blurred averaged centroids (which acted as low-frequency cosine gravity
wells for wide glyphs like G61) with crisp, un-averaged multi-exemplar templates
scored by five complementary visual channels:
  1. Sharp 28x28 normalized stroke cosine distance (sigma=0.35, tight-cropped)
  2. Fine 9-orientation 6x6-cell HOG cosine distance (576-D)
  3. Exact binary foreground IoU distance (1 - IoU)
  4. Symmetric Chamfer distance on 28x28 distance transforms
  5. Physical scale consistency (|log(w/w_ref)| and |log(h/h_ref)|)

Hard scale & structural gates ensure unrelated glyphs never receive false
high/medium assignments even when they happen to be the nearest exemplar.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.feature import hog


# Calibrated v2 confidence thresholds
V2_HIGH_DIST = 0.188
V2_MED_DIST = 0.228
V2_HIGH_HOG = 0.265
V2_MED_HOG = 0.320
V2_HIGH_DIOU = 0.420
V2_MED_DIOU = 0.480
V2_HIGH_MAXSC = 0.380
V2_MED_MAXSC = 0.450


def extract_v2_features(
    crop_gray: np.ndarray, w: int, h: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Extract crisp v2 features for a single glyph crop.

    Returns (stroke_vec[784], hog_vec[576], bin_28[28,28], dt_28[28,28], w_f, h_f).
    """
    if crop_gray.size == 0:
        z_bin = np.zeros((28, 28), dtype=np.uint8)
        z_dt = np.full((28, 28), 10.0, dtype=np.float32)
        return (
            np.zeros(784, dtype=np.float32),
            np.zeros(576, dtype=np.float32),
            z_bin,
            z_dt,
            float(max(1, w)),
            float(max(1, h)),
        )

    bg = float(np.percentile(crop_gray, 85))
    dark = np.clip(bg - crop_gray.astype(np.float32), 0.0, 255.0)
    mx = float(dark.max())
    if mx > 0.0:
        dark /= mx
    bin_raw = (dark >= 0.42).astype(np.uint8)

    # Tight-crop to active ink pixels so small border padding does not shift alignment
    ys, xs = np.where(bin_raw > 0)
    if len(xs) > 0:
        y0b, y1b = int(ys.min()), int(ys.max()) + 1
        x0b, x1b = int(xs.min()), int(xs.max()) + 1
        dark_c = dark[y0b:y1b, x0b:x1b]
        bin_c = bin_raw[y0b:y1b, x0b:x1b]
    else:
        dark_c, bin_c = dark, bin_raw

    ch, cw = bin_c.shape
    sc = 24.0 / max(ch, cw, 1)
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    r_bin = cv2.resize(bin_c.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    soft_src = np.where(dark_c >= 0.35, dark_c, 0.0).astype(np.float32)
    r_soft = cv2.resize(soft_src, (nw, nh), interpolation=cv2.INTER_AREA)

    c_bin = np.zeros((28, 28), dtype=np.uint8)
    c_soft = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - nh) // 2, (28 - nw) // 2
    c_bin[oy : oy + nh, ox : ox + nw] = (r_bin >= 0.25).astype(np.uint8)
    c_soft[oy : oy + nh, ox : ox + nw] = r_soft

    # Lightly smoothed stroke vector (preserves sharp interior gaps)
    sv = cv2.GaussianBlur(c_soft, (3, 3), 0.35).ravel().astype(np.float32)
    sn = float(np.linalg.norm(sv))
    if sn > 1e-6:
        sv /= sn

    # Fine 9-orientation HOG (6x6 cells on 32x32 -> 576-D)
    patch = np.zeros((32, 32), dtype=np.float32)
    sc32 = 26.0 / max(ch, cw, 1)
    nw32, nh32 = max(1, int(round(cw * sc32))), max(1, int(round(ch * sc32)))
    r32 = cv2.resize(soft_src, (nw32, nh32), interpolation=cv2.INTER_AREA)
    patch[(32 - nh32) // 2 : (32 - nh32) // 2 + nh32, (32 - nw32) // 2 : (32 - nw32) // 2 + nw32] = r32
    hv = hog(
        patch,
        orientations=9,
        pixels_per_cell=(6, 6),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    hn = float(np.linalg.norm(hv))
    if hn > 1e-6:
        hv /= hn

    dt = cv2.distanceTransform((1 - c_bin).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    # Use tight active-ink physical dimensions (cw, ch) so border padding on saved crops never skews scale
    return sv, hv, c_bin, dt, float(max(1, cw)), float(max(1, ch))


def pair_v2_metrics(
    f1: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float],
    f2: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float],
) -> Tuple[float, float, float, float, float, float]:
    """Compute (v2_dist, d_str, d_hog, d_iou, chamf_px, max_scale_diff) between two crops."""
    sv1, hv1, b1, dt1, w1, h1 = f1
    sv2, hv2, b2, dt2, w2, h2 = f2
    d_str = 1.0 - float(np.clip(sv1 @ sv2, -1.0, 1.0))
    d_hog = 1.0 - float(np.clip(hv1 @ hv2, -1.0, 1.0))
    inter = int(np.logical_and(b1 > 0, b2 > 0).sum())
    union = int(np.logical_or(b1 > 0, b2 > 0).sum())
    d_iou = 1.0 - (inter / max(1, union))
    c12 = float(dt2[b1 > 0].mean()) if b1.any() else 5.0
    c21 = float(dt1[b2 > 0].mean()) if b2.any() else 5.0
    chamf = 0.5 * (c12 + c21)
    d_chamf = min(1.0, chamf / 1.5)
    dw = abs(float(np.log(max(1.0, w1) / max(1.0, w2))))
    dh = abs(float(np.log(max(1.0, h1) / max(1.0, h2))))
    d_scale = 0.5 * (dw + dh)
    max_sc = max(dw, dh)
    v2_d = 0.25 * d_str + 0.30 * d_hog + 0.20 * d_iou + 0.15 * d_chamf + 0.10 * d_scale
    return v2_d, d_str, d_hog, d_iou, chamf, max_sc


def _select_diverse_seeds(
    feats_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]],
    max_k: int = 5,
    min_self_sep: float = 0.08,
    max_medoid_dist: float = 0.21,
) -> List[int]:
    """Choose medoid + up to max_k-1 crisp diverse exemplars (never blurred/averaged)."""
    n = len(feats_list)
    if n <= 1:
        return list(range(n))
    # Pairwise distance matrix
    dmat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = pair_v2_metrics(feats_list[i], feats_list[j])[0]
            dmat[i, j] = dmat[j, i] = d
    medoid = int(np.argmin(dmat.mean(axis=1)))
    chosen = [medoid]
    # Greedily add diverse crisp copies that are still clearly the same sign
    while len(chosen) < max_k:
        best_cand = None
        best_min_d = -1.0
        for i in range(n):
            if i in chosen:
                continue
            if dmat[medoid, i] > max_medoid_dist:
                continue
            min_to_chosen = float(min(dmat[i, c] for c in chosen))
            if min_to_chosen >= min_self_sep and min_to_chosen > best_min_d:
                best_min_d = min_to_chosen
                best_cand = i
        if best_cand is None:
            break
        chosen.append(best_cand)
    return chosen


def build_v2_exemplar_bank(
    root: Path,
    extra_corpus_seeds: Dict[str, List[Tuple[np.ndarray, int, int]]] | None = None,
    max_per_sign: int = 5,
) -> Dict[str, np.ndarray]:
    """Build and save output/stage1/exemplars_v2.npz from crisp Folio 1r + promoted crops."""
    stage1 = root / "output/stage1"
    cat = json.loads((stage1 / "sign_catalog.json").read_text(encoding="utf-8"))
    f1_toks = json.loads((stage1 / "folio1r_resolved_tokens.json").read_text(encoding="utf-8"))
    f1_img = cv2.imread(str(root / "output/page_001_raw.png"), cv2.IMREAD_GRAYSCALE)
    if f1_img is None:
        raise FileNotFoundError(f"Missing {root / 'output/page_001_raw.png'}")

    promoted_dir = stage1 / "promoted_crops"

    f1_by_cid: Dict[str, List[Dict]] = {}
    for t in f1_toks:
        if t.get("review_confidence") == "needs_human":
            continue
        f1_by_cid.setdefault(t["canonical_id"], []).append(t)

    ex_cids: List[str] = []
    ex_classes: List[str] = []
    ex_sv: List[np.ndarray] = []
    ex_hv: List[np.ndarray] = []
    ex_bin: List[np.ndarray] = []
    ex_dt: List[np.ndarray] = []
    ex_w: List[float] = []
    ex_h: List[float] = []

    for cid in sorted(cat.keys()):
        tcls = cat[cid].get("token_class", "glyph")
        seed_feats = []

        # 1. Promoted / split crisp medoid crop first (authoritative anchor for G20A/B, G46A/B, G56..G63)
        p_crop = promoted_dir / f"{cid}.png"
        if p_crop.exists():
            cg = cv2.imread(str(p_crop), cv2.IMREAD_GRAYSCALE)
            if cg is not None and cg.size > 0:
                seed_feats.append(extract_v2_features(cg, cg.shape[1], cg.shape[0]))

        # 2. Verified Folio 1r tokens for this sign
        for t in f1_by_cid.get(cid, []):
            x, y, w, h = int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"])
            cg = f1_img[y : y + h, x : x + w]
            if cg.size > 0:
                f = extract_v2_features(cg, w, h)
                # If promoted anchor exists (e.g. G20A/G20B/G46B), keep Folio 1r token only if consistent
                if p_crop.exists() and seed_feats:
                    d0, _, dh0, di0, _, msc0 = pair_v2_metrics(seed_feats[0], f)
                    if d0 > 0.22 or dh0 > 0.28 or msc0 > 0.35:
                        continue
                seed_feats.append(f)

        # 3. Optional extra verified crisp sibling seeds (for single-seed promoted signs)
        if extra_corpus_seeds and cid in extra_corpus_seeds:
            anchor = seed_feats[0] if seed_feats else None
            for cg, w, h in extra_corpus_seeds[cid]:
                f = extract_v2_features(cg, w, h)
                if anchor is not None:
                    d0, _, dh0, di0, _, msc0 = pair_v2_metrics(anchor, f)
                    if d0 > 0.185 or dh0 > 0.23 or di0 > 0.34 or msc0 > 0.24:
                        continue
                seed_feats.append(f)

        if not seed_feats:
            continue

        chosen_idxs = _select_diverse_seeds(seed_feats, max_k=max_per_sign)
        # Always include index 0 if a promoted anchor exists
        if p_crop.exists() and 0 not in chosen_idxs:
            chosen_idxs = [0] + chosen_idxs[: max_per_sign - 1]

        for idx_s in chosen_idxs:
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


def load_v2_exemplar_bank(path: Path) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def match_batch_v2(
    sv_tok: np.ndarray,
    hv_tok: np.ndarray,
    bins_tok: np.ndarray,
    dts_tok: np.ndarray,
    ws_tok: np.ndarray,
    hs_tok: np.ndarray,
    bank: Dict[str, np.ndarray],
    top_k: int = 8,
) -> List[Dict]:
    """Fast vectorized two-stage matching of N tokens against crisp multi-exemplar bank.

    Returns a list of dicts per token:
      {best_cid, best_cls, v2_dist, d_str, d_hog, d_iou, chamf, max_sc, conf, second_cid, second_dist}
    """
    n = len(sv_tok)
    ex_cids = bank["cids"]
    ex_classes = bank["classes"]
    ex_sv = bank["sv"]
    ex_hv = bank["hv"]
    ex_bins = bank["bins"]
    ex_dts = bank["dts"]
    ex_lw = bank["log_ws"]
    ex_lh = bank["log_hs"]

    tok_lw = np.log(np.maximum(1.0, ws_tok.astype(np.float32)))
    tok_lh = np.log(np.maximum(1.0, hs_tok.astype(np.float32)))

    # Process in chunks to keep RAM tiny
    chunk = 2048
    results: List[Dict] = []

    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        d_str_m = 1.0 - np.clip(sv_tok[s0:s1] @ ex_sv.T, -1.0, 1.0)
        d_hog_m = 1.0 - np.clip(hv_tok[s0:s1] @ ex_hv.T, -1.0, 1.0)
        dw_m = np.abs(tok_lw[s0:s1, None] - ex_lw[None, :])
        dh_m = np.abs(tok_lh[s0:s1, None] - ex_lh[None, :])
        d_sc_m = 0.5 * (dw_m + dh_m)
        max_sc_m = np.maximum(dw_m, dh_m)
        sc_pen = np.where(max_sc_m > V2_MED_MAXSC, 0.35 + 0.5 * (max_sc_m - V2_MED_MAXSC), 0.0)

        # Fast proxy score for shortlist
        proxy = 0.38 * d_str_m + 0.44 * d_hog_m + 0.18 * d_sc_m + sc_pen
        k_eff = min(top_k, proxy.shape[1])
        top_idxs = np.argpartition(proxy, k_eff - 1, axis=1)[:, :k_eff]

        for loc_i in range(s1 - s0):
            ti = s0 + loc_i
            bt = bins_tok[ti]
            dtt = dts_tok[ti]
            bt_mask = bt > 0
            bt_any = bool(bt_mask.any())

            best_tuple = None
            best_by_cid: Dict[str, float] = {}

            for ei in top_idxs[loc_i]:
                ei = int(ei)
                be = ex_bins[ei]
                be_mask = be > 0
                be_any = bool(be_mask.any())

                inter = int(np.logical_and(bt_mask, be_mask).sum())
                union = int(np.logical_or(bt_mask, be_mask).sum())
                d_iou = 1.0 - (inter / max(1, union))

                c12 = float(ex_dts[ei][bt_mask].mean()) if bt_any else 5.0
                c21 = float(dtt[be_mask].mean()) if be_any else 5.0
                chamf = 0.5 * (c12 + c21)
                d_chamf = min(1.0, chamf / 1.5)

                ds = float(d_str_m[loc_i, ei])
                dh = float(d_hog_m[loc_i, ei])
                dsc = float(d_sc_m[loc_i, ei])
                msc = float(max_sc_m[loc_i, ei])

                raw_v2 = 0.25 * ds + 0.30 * dh + 0.20 * d_iou + 0.15 * d_chamf + 0.10 * dsc
                # Penalize severe scale violations during selection so valid-scale signs win
                sel_score = raw_v2 + (0.30 if msc > V2_MED_MAXSC else 0.0)

                cid = str(ex_cids[ei])
                if cid not in best_by_cid or raw_v2 < best_by_cid[cid]:
                    best_by_cid[cid] = raw_v2

                if best_tuple is None or sel_score < best_tuple[0]:
                    best_tuple = (sel_score, raw_v2, cid, str(ex_classes[ei]), ds, dh, d_iou, chamf, msc)

            _, v2_d, best_cid, best_cls, ds, dh, d_iou, chamf, msc = best_tuple

            # Confidence gates: require ALL channels (combined + HOG + IoU + physical scale)
            if (
                v2_d <= V2_HIGH_DIST
                and dh <= V2_HIGH_HOG
                and d_iou <= V2_HIGH_DIOU
                and msc <= V2_HIGH_MAXSC
            ):
                conf = "high"
            elif (
                v2_d <= V2_MED_DIST
                and dh <= V2_MED_HOG
                and d_iou <= V2_MED_DIOU
                and msc <= V2_MED_MAXSC
            ):
                conf = "medium"
            else:
                conf = "needs_human"

            # Track runner-up sign for diagnostics
            sorted_cids = sorted(best_by_cid.items(), key=lambda kv: kv[1])
            sec_cid = sorted_cids[1][0] if len(sorted_cids) > 1 else ""
            sec_d = sorted_cids[1][1] if len(sorted_cids) > 1 else 1.0

            results.append(
                {
                    "best_cid": best_cid,
                    "best_cls": best_cls,
                    "v2_dist": round(v2_d, 4),
                    "d_str": round(ds, 4),
                    "d_hog": round(dh, 4),
                    "d_iou": round(d_iou, 4),
                    "chamf": round(chamf, 3),
                    "max_sc": round(msc, 3),
                    "conf": conf,
                    "second_cid": sec_cid,
                    "second_dist": round(sec_d, 4),
                }
            )
    return results
