"""Stage 2d: Build dedicated variant watchlist (output/stage2/variant_watchlist.csv/.json)
tracking:
  1. Eye variants (G17 / CAND_G17 multi-dot or double-dot '( : )' like 125r L3, oversized/high-dist eyes)
  2. G01 horned upside-down A (∀) variants (closed triangle + protruding top horns)
so we monitor whether any variant family warrants future promotion (e.g. G01B)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


def build_variant_watchlist() -> None:
    root = Path("/home/antigravity/rohonc-codex")
    stage2 = root / "output/stage2"
    manifest = json.loads((stage2 / "spreads_manifest.json").read_text(encoding="utf-8"))
    toks = json.loads((stage2 / "corpus_tokens.json").read_text(encoding="utf-8"))
    pos_map = {(t["pdf_page"], t["side"], t["line_idx"], t["rtl_idx"]): t for t in toks}

    file_map = {}
    for r in manifest["records"]:
        if r["is_spread"]:
            file_map[(r["pdf_page"], "L")] = stage2 / r["left_file"]
            file_map[(r["pdf_page"], "R")] = stage2 / r["right_file"]
        else:
            file_map[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = stage2 / r["right_file"]

    by_page = {}
    for t in toks:
        if t["canonical_id"] in ("G01", "G17", "CAND_G17"):
            by_page.setdefault((t["pdf_page"], t["side"]), []).append(t)

    records = []
    eye_multi_cnt = 0
    horned_a_cnt = 0
    horned_a_final = 0

    for (pp, sd), items in sorted(by_page.items()):
        p = root / "output/page_001_raw.png" if pp == 2 else file_map[(pp, sd)]
        g_full = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g_full is None:
            continue
        inv_sc = g_full.shape[0] / 543.0

        for t in items:
            x0 = max(0, int(round(t["x"] * inv_sc)))
            y0 = max(0, int(round(t["y"] * inv_sc)))
            x1 = min(g_full.shape[1], int(round((t["x"] + t["w"]) * inv_sc)))
            y1 = min(g_full.shape[0], int(round((t["y"] + t["h"]) * inv_sc)))
            cr = g_full[y0:y1, x0:x1]
            if cr.shape[0] < 10 or cr.shape[1] < 10:
                continue
            _, bw = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ncc, lab, st, cent = cv2.connectedComponentsWithStats(bw)

            # 1. Track G17 / CAND_G17 eye variants (multi-dot interior, cc>=4, or double-dot like 125r L3)
            if t["canonical_id"] in ("G17", "CAND_G17") and 16 <= t["w"] <= 30 and 12 <= t["h"] <= 24:
                real_ccs = [i for i in range(1, ncc) if st[i, cv2.CC_STAT_AREA] >= 6]
                # Count interior dots strictly inside middle horizontal band (28%..72% of crop width)
                W_c, H_c = cr.shape[1], cr.shape[0]
                inner_dots = [
                    i for i in real_ccs
                    if 0.28 * W_c <= cent[i, 0] <= 0.72 * W_c
                    and st[i, cv2.CC_STAT_WIDTH] <= 0.35 * W_c
                    and st[i, cv2.CC_STAT_HEIGHT] <= 0.45 * H_c
                ]
                is_125r_target = (t["folio_guess"] == "125r" and t["line_idx"] == 3 and t["w"] >= 24)
                if len(inner_dots) >= 2 or is_125r_target:
                    eye_multi_cnt += 1
                    records.append({
                        "variant_family": "EYE_MULTI_DOT",
                        "raw_id": t["raw_id"],
                        "folio_guess": t["folio_guess"],
                        "line_idx": t["line_idx"],
                        "rtl_idx": t["rtl_idx"],
                        "canonical_id": t["canonical_id"],
                        "review_confidence": t["review_confidence"],
                        "w": t["w"],
                        "h": t["h"],
                        "is_line_final": pos_map.get((pp, sd, t["line_idx"], t["rtl_idx"] + 1)) is None,
                        "note": f"interior_dots={len(inner_dots)}, cc={len(real_ccs)}",
                    })

            # 2. Track confirmed G01 horned upside-down A (∀) variants
            elif t["canonical_id"] == "G01" and t["review_confidence"] != "needs_human":
                if ncc < 2:
                    continue
                main_i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                m = (lab == main_i).astype(np.uint8)
                ys, xs = np.where(m > 0)
                m = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                H_m, W_m = m.shape
                if H_m < 10 or W_m < 10:
                    continue
                pad_m = np.pad(m * 255, 2)
                cnts, hier = cv2.findContours(pad_m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                has_hole = bool(
                    hier is not None
                    and any(hrow[3] != -1 and cv2.contourArea(cnts[ci]) >= 4 for ci, hrow in enumerate(hier[0]))
                )
                if not has_hole:
                    continue
                top = m[: max(3, int(round(0.22 * H_m))), :]
                cxs = np.where(top.any(axis=0))[0]
                if len(cxs) < 3:
                    continue
                gap_frac = 1.0 - (len(cxs) / max(1, cxs[-1] - cxs[0] + 1))
                mid_top = float(top[:, int(0.35 * W_m) : max(int(0.35 * W_m) + 1, int(0.65 * W_m))].mean())
                if gap_frac >= 0.10 and mid_top <= 0.38:
                    is_fin = pos_map.get((pp, sd, t["line_idx"], t["rtl_idx"] + 1)) is None
                    horned_a_cnt += 1
                    if is_fin:
                        horned_a_final += 1
                    records.append({
                        "variant_family": "G01_HORNED_A",
                        "raw_id": t["raw_id"],
                        "folio_guess": t["folio_guess"],
                        "line_idx": t["line_idx"],
                        "rtl_idx": t["rtl_idx"],
                        "canonical_id": t["canonical_id"],
                        "review_confidence": t["review_confidence"],
                        "w": t["w"],
                        "h": t["h"],
                        "is_line_final": is_fin,
                        "note": f"top_gap={gap_frac:.2f}, mid_top={mid_top:.2f}",
                    })

    out_json = stage2 / "variant_watchlist.json"
    out_csv = stage2 / "variant_watchlist.csv"
    out_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
    if records:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
    print(
        f"Variant watchlist saved ({len(records)} items): "
        f"EYE_MULTI_DOT={eye_multi_cnt} | G01_HORNED_A={horned_a_cnt} (line-final: {horned_a_final}, "
        f"{100.0 * horned_a_final / max(1, horned_a_cnt):.1f}%)"
    )


if __name__ == "__main__":
    build_variant_watchlist()
