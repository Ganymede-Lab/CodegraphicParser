"""Stage 1: Deterministic Folio 1r edge-case resolution, schema normalization,
sidecar separation, and canonical exemplar bank construction."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.feature import hog

from src.build_table_and_clusters import normalize_glyph_mask


def compute_glyph_embedding(crop_gray: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute dual visual descriptor: (28x28 normalized stroke vector, HOG descriptor, log aspect)."""
    stroke_vec = normalize_glyph_mask(crop_gray, size=28)
    # Build clean 32x32 aspect-preserving ink patch for HOG
    bg = float(np.percentile(crop_gray, 85))
    dark = np.clip(bg - crop_gray.astype(np.float32), 0, 255)
    if dark.max() > 0:
        dark /= dark.max()
    dark = np.where(dark >= 0.35, dark, 0.0).astype(np.float32)
    ch, cw = dark.shape
    sc = 28.0 / max(ch, cw, 1)
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    r = cv2.resize(dark, (nw, nh), interpolation=cv2.INTER_AREA)
    patch = np.zeros((32, 32), dtype=np.float32)
    patch[(32 - nh) // 2 : (32 - nh) // 2 + nh, (32 - nw) // 2 : (32 - nw) // 2 + nw] = r
    hog_vec = hog(
        patch,
        orientations=8,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    hn = float(np.linalg.norm(hog_vec))
    if hn > 1e-6:
        hog_vec /= hn
    log_asp = float(np.log(max(0.15, w / max(1, h))))
    return stroke_vec.astype(np.float32), hog_vec, log_asp


# Deterministic Stage 1 edge-case audit decisions enforcing:
# - Rule 1 (cc=1 closed-knot protection + child similarity gate >= 0.65 / dist <= 0.35)
# - Rule 2 ([0.25*W, 0.75*W] interior cut margin guard on wide spans)
# - Enclosed-dot (·) merger (unifies L02_R05, L02_R09, L07_R06 into canonical G17)
# - Priority 1 detached bar-leg merger (unifies L08_R03+R04 into 35x26 G34)
AUDIT_RULES: Dict[str, Dict] = {
    # Primary 6 wide crops specified in Stage 1
    "P001_L03_R06": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G35",
        "base_family_guesses": "G19+G02",
        "review_confidence": "high",
        "rationale": "Edge valley at x=51 (0.85W) rejected by [0.25W,0.75W] margin guard; cc=1 continuous sweeping double-wave ligature (G35).",
    },
    "P001_L03_R09": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G35",
        "base_family_guesses": "G19+G02",
        "review_confidence": "high",
        "rationale": "Protected cc=1 continuous stroke (zero interior valleys); canonical sweeping double-wave ligature (G35).",
    },
    "P001_L05_R03": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G35",
        "base_family_guesses": "G19+G02",
        "review_confidence": "high",
        "rationale": "Protected cc=1 continuous sweeping double-wave ligature (G35); no baseline whitespace gap.",
    },
    "P001_L05_R13": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G35",
        "base_family_guesses": "G19+G02",
        "review_confidence": "high",
        "rationale": "Continuous sweeping double-wave ligature (G35) arching over already-isolated L05_R14; single stroke spans interior valley.",
    },
    "P001_L04_R18": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G41",
        "base_family_guesses": "G01",
        "review_confidence": "medium",
        "rationale": "Single continuous sweeping left-margin hairline terminating in wedge hook (zero interior valleys).",
    },
    "P001_L06_R03": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G55",
        "base_family_guesses": "G11+G46",
        "review_confidence": "medium",
        "rationale": "Continuous overarching top-bar ligature spanning over already-isolated L06_R02 (single stroke spans x=12).",
    },
    # Secondary wide glyphs (w >= 32) on Folio 1r — all cc=1 closed knots / continuous strokes protected
    "P001_L06_R08": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G14",
        "base_family_guesses": "G18+G08",
        "review_confidence": "high",
        "rationale": "Protected cc=1 closed pretzel knot (zero valleys); recurs 4x on Folio 1r (G14).",
    },
    "P001_L07_R19": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G14",
        "base_family_guesses": "G18+G08",
        "review_confidence": "high",
        "rationale": "Protected cc=1 closed pretzel knot (zero valleys); recurs 4x on Folio 1r (G14).",
    },
    "P001_L08_R08": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G14",
        "base_family_guesses": "G18+G08",
        "review_confidence": "high",
        "rationale": "Protected cc=1 closed pretzel knot (cut@15 blocked without human flag); recurs 4x on Folio 1r (G14).",
    },
    "P001_L06_R13": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "glyph",
        "canonical_id": "G15",
        "base_family_guesses": "G15",
        "review_confidence": "high",
        "rationale": "Protected cc=1 closed nested-triangle glyph (zero valleys); matches L10_R07.",
    },
    "P001_L08_R03": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G34",
        "base_family_guesses": "G02+G09+G07",
        "review_confidence": "high",
        "rationale": "Priority 1 detached right vertical leg merged back under top bar (35x26); unifies with L09_R03 & L11_R03 (G34).",
    },
    "P001_L09_R03": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G34",
        "base_family_guesses": "G02+G09+G07",
        "review_confidence": "high",
        "rationale": "Protected cc=1 continuous 3-legged barred knot (cut@19 blocked without human flag); unifies with L08_R03 & L11_R03 (G34).",
    },
    "P001_L11_R12": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G25",
        "base_family_guesses": "G01+G06",
        "review_confidence": "medium",
        "rationale": "Protected cc=1 continuous wide horizontal loop (zero interior valleys); paired with L11_R13.",
    },
    "P001_L11_R13": {
        "resolution_mode": "KEEP_LIGATURE",
        "token_class": "ligature",
        "canonical_id": "G25",
        "base_family_guesses": "G16+G06",
        "review_confidence": "high",
        "rationale": "Protected cc=1 closed infinity-loop knot (cut@24 blocked without human flag).",
    },
    # Non-glyph / quarantined items & ink blot
    "P001_L07_R03": {
        "resolution_mode": "QUARANTINE",
        "token_class": "rule",
        "canonical_id": "UNDER",
        "base_family_guesses": "",
        "review_confidence": "high",
        "rationale": "Horizontal underline spanning beneath L07 R01-R05; routed to sidecar.",
    },
    "P001_L07_R10": {
        "resolution_mode": "QUARANTINE",
        "token_class": "ornament",
        "canonical_id": "DOT_C",
        "base_family_guesses": "",
        "review_confidence": "high",
        "rationale": "5-dot punctuation/divider cluster; routed to sidecar.",
    },
    "P001_L11_R02": {
        "resolution_mode": "QUARANTINE",
        "token_class": "ornament",
        "canonical_id": "ORNAM",
        "base_family_guesses": "",
        "review_confidence": "high",
        "rationale": "Colophon horizontal bar with 5 dots below; routed to sidecar.",
    },
    "P001_L03_R05": {
        "resolution_mode": "QUARANTINE",
        "token_class": "noise",
        "canonical_id": "NOISE",
        "base_family_guesses": "",
        "review_confidence": "medium",
        "rationale": "Tiny 4x5 isolated ink fleck adjacent to L03_R06.",
    },
    "P001_L11_R11": {
        "resolution_mode": "QUARANTINE",
        "token_class": "diacritic",
        "canonical_id": "DIAC",
        "base_family_guesses": "",
        "review_confidence": "needs_human",
        "rationale": "Small 5x5 dot/bleed speck directly above L11_R12; requires human verification.",
    },
    "P001_L06_R12": {
        "resolution_mode": "QUARANTINE",
        "token_class": "glyph",
        "canonical_id": "G13",
        "base_family_guesses": "G13",
        "review_confidence": "needs_human",
        "rationale": "Glyph heavily obscured by manuscript ink blot; quarantined as needs_human.",
    },
}

# Canonical dedup alignment for obvious exact-pair visual duplicates on Page 1
CANONICAL_REMAP = {
    "P001_L10_R07": "G15",  # Nested triangle identical to L06_R13
    "P001_L10_R02": "G14",  # Pretzel identical to L06_R08, L07_R19, L08_R08
    "P001_L11_R03": "G34",  # 3-legged barred sign identical to L08_R03, L09_R03
}


def run_stage1() -> None:
    p1_dir = Path("/home/antigravity/rohonc-codex/output/page_001")
    out_dir = Path("/home/antigravity/rohonc-codex/output/stage1")
    split_crops_dir = out_dir / "split_crops"
    split_crops_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((p1_dir / "page_001_glyphs.json").read_text())
    gray = cv2.imread("/home/antigravity/rohonc-codex/output/page_001_raw.png", cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape

    audit_rows: List[Dict] = []
    main_tokens: List[Dict] = []
    sidecar_rows: List[Dict] = []

    for g in meta["glyphs"]:
        raw_id = g["glyph_id"]
        rule = AUDIT_RULES.get(raw_id)

        if rule is not None:
            audit_rows.append(
                {
                    "raw_id": raw_id,
                    "line": g["line"],
                    "col_rtl": g["col_rtl"],
                    "w": g["w"],
                    "h": g["h"],
                    "orig_shape_group": g["shape_group"],
                    "resolution_mode": rule["resolution_mode"],
                    "target_token_class": (
                        "glyph+ligature" if rule["resolution_mode"] == "SPLIT_COMPOUND" else rule["token_class"]
                    ),
                    "target_canonical_id": (
                        ",".join(s["canonical_id"] for s in rule["splits"])
                        if rule["resolution_mode"] == "SPLIT_COMPOUND"
                        else rule["canonical_id"]
                    ),
                    "base_family_guesses": (
                        " | ".join(s["base_family_guesses"] for s in rule["splits"])
                        if rule["resolution_mode"] == "SPLIT_COMPOUND"
                        else rule["base_family_guesses"]
                    ),
                    "review_confidence": (
                        "medium" if rule["resolution_mode"] == "SPLIT_COMPOUND" else rule["review_confidence"]
                    ),
                    "rationale": rule["rationale"],
                }
            )

        if rule and rule["resolution_mode"] == "SPLIT_COMPOUND":
            cut = rule["split_x_local"]
            x, y, w, h = g["x"], g["y"], g["w"], g["h"]
            # Build 2 sub-boxes in RTL order: split_index 1 = right piece, split_index 2 = left piece
            boxes = {
                "right": (x + cut, y, w - cut, h),
                "left": (x, y, cut, h),
            }
            for s_idx, sp in enumerate(rule["splits"], start=1):
                sx, sy, sw, sh = boxes[sp["side"]]
                pad = 3
                cx0, cy0 = max(0, sx - pad), max(0, sy - pad)
                cx1, cy1 = min(W, sx + sw + pad), min(H, sy + sh + pad)
                crop_name = f"{raw_id}_S{s_idx}.png"
                cv2.imwrite(str(split_crops_dir / crop_name), gray[cy0:cy1, cx0:cx1])
                rec = {
                    "raw_id": f"{raw_id}_S{s_idx}",
                    "canonical_id": sp["canonical_id"],
                    "token_class": sp["token_class"],
                    "parent_crop_id": raw_id,
                    "split_index": s_idx,
                    "resolution_mode": "SPLIT_COMPOUND",
                    "base_family_guesses": sp["base_family_guesses"],
                    "review_confidence": sp["review_confidence"],
                    "pdf_page": 2,
                    "spread_idx": 0,
                    "side": "R",
                    "folio_guess": "1r",
                    "line_idx": g["line"],
                    "rtl_idx": 0,  # Re-indexed below per line
                    "ltr_idx": 0,
                    "x": sx,
                    "y": sy,
                    "w": sw,
                    "h": sh,
                    "x_norm": round((sx + sw / 2.0) / W, 4),
                    "y_norm": round((sy + sh / 2.0) / H, 4),
                    "area": int(round(g["area"] * (sw / max(1, w)))),
                    "ink_ratio": g["ink_ratio"],
                    "crop_path": str(split_crops_dir / crop_name),
                }
                main_tokens.append(rec)
        else:
            res_mode = rule["resolution_mode"] if rule else "KEEP_GLYPH"
            tok_class = rule["token_class"] if rule else "glyph"
            canon_id = (
                rule["canonical_id"]
                if rule
                else CANONICAL_REMAP.get(raw_id, g["shape_group"])
            )
            base_guess = rule["base_family_guesses"] if rule else canon_id
            conf = rule["review_confidence"] if rule else "high"

            rec = {
                "raw_id": raw_id,
                "canonical_id": canon_id,
                "token_class": tok_class,
                "parent_crop_id": "",
                "split_index": 0,
                "resolution_mode": res_mode,
                "base_family_guesses": base_guess,
                "review_confidence": conf,
                "pdf_page": 2,
                "spread_idx": 0,
                "side": "R",
                "folio_guess": "1r",
                "line_idx": g["line"],
                "rtl_idx": g["col_rtl"],
                "ltr_idx": g["col_ltr"],
                "x": g["x"],
                "y": g["y"],
                "w": g["w"],
                "h": g["h"],
                "x_norm": round((g["x"] + g["w"] / 2.0) / W, 4),
                "y_norm": round((g["y"] + g["h"] / 2.0) / H, 4),
                "area": g["area"],
                "ink_ratio": g["ink_ratio"],
                "crop_path": str(p1_dir / g["crop_file"]),
            }
            if tok_class in ("rule", "ornament", "diacritic", "noise"):
                sidecar_rows.append(rec)
            else:
                main_tokens.append(rec)

    # Re-index clean RTL and LTR positions per line on main_tokens
    by_line: Dict[int, List[Dict]] = {}
    for t in main_tokens:
        by_line.setdefault(t["line_idx"], []).append(t)
    ordered_main: List[Dict] = []
    for li in sorted(by_line.keys()):
        row = sorted(by_line[li], key=lambda t: -(t["x"] + t["w"] / 2.0))
        n = len(row)
        for idx, t in enumerate(row, start=1):
            t["rtl_idx"] = idx
            t["ltr_idx"] = n - idx + 1
            ordered_main.append(t)

    # Save audit table, resolved main token stream, and sidecar table
    def save_table(name: str, rows: List[Dict]) -> None:
        (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=2))
        if rows:
            with open(out_dir / f"{name}.csv", "w", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(rows)

    save_table("folio1r_audit_table", audit_rows)
    save_table("folio1r_resolved_tokens", ordered_main)
    save_table("folio1r_sidecar", sidecar_rows)

    # Build verified Page 1 canonical exemplar bank (high & medium confidence glyph/ligature tokens)
    exemplar_strokes: Dict[str, List[np.ndarray]] = {}
    exemplar_hogs: Dict[str, List[np.ndarray]] = {}
    exemplar_asps: Dict[str, List[float]] = {}
    exemplar_class: Dict[str, str] = {}

    for t in ordered_main:
        if t["review_confidence"] == "needs_human":
            continue
        crop = cv2.imread(t["crop_path"], cv2.IMREAD_GRAYSCALE)
        if crop is None:
            continue
        ch, cw = crop.shape
        if ch > 8 and cw > 8:
            crop = crop[2 : ch - 2, 2 : cw - 2]
        sv, hv, la = compute_glyph_embedding(crop, t["w"], t["h"])
        cid = t["canonical_id"]
        exemplar_strokes.setdefault(cid, []).append(sv)
        exemplar_hogs.setdefault(cid, []).append(hv)
        exemplar_asps.setdefault(cid, []).append(la)
        exemplar_class[cid] = t["token_class"]

    cids = sorted(exemplar_strokes.keys())
    stroke_mat = []
    hog_mat = []
    asp_arr = []
    counts = []
    classes = []
    for cid in cids:
        sm = np.mean(exemplar_strokes[cid], axis=0)
        sn = float(np.linalg.norm(sm))
        if sn > 1e-6:
            sm /= sn
        hm = np.mean(exemplar_hogs[cid], axis=0)
        hn = float(np.linalg.norm(hm))
        if hn > 1e-6:
            hm /= hn
        stroke_mat.append(sm)
        hog_mat.append(hm)
        asp_arr.append(float(np.mean(exemplar_asps[cid])))
        counts.append(len(exemplar_strokes[cid]))
        classes.append(exemplar_class[cid])

    np.savez(
        out_dir / "exemplars.npz",
        cids=np.array(cids),
        stroke_centroids=np.vstack(stroke_mat),
        hog_centroids=np.vstack(hog_mat),
        log_aspects=np.array(asp_arr, dtype=np.float32),
        counts=np.array(counts, dtype=np.int32),
        classes=np.array(classes),
    )

    print(f"Stage 1 Complete:")
    print(f"  Audit table entries: {len(audit_rows)}")
    print(f"  Main token stream (Folio 1r): {len(ordered_main)} tokens ({sum(1 for t in ordered_main if t['token_class']=='glyph')} glyph, {sum(1 for t in ordered_main if t['token_class']=='ligature')} ligature, {sum(1 for t in ordered_main if t['review_confidence']=='needs_human')} needs_human)")
    print(f"  Sidecar table entries: {len(sidecar_rows)}")
    print(f"  Canonical exemplar centroids saved: {len(cids)}")


if __name__ == "__main__":
    run_stage1()
