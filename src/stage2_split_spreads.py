"""Stage 2a: Automated double-page spread splitter at fixed 300 DPI grayscale
with vertical ink-density & spine-gap gutter detection, manifest logging, and QA contact sheet."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pymupdf


def detect_gutter(gray: np.ndarray) -> Tuple[int, bool, float]:
    """Locate spine gutter x-coordinate in the middle 35%-65% band.

    Combines vertical spine-darkness profile (black scan background between leaves)
    with vertical foreground-ink density profile so skewed spines or tight bindings
    are separated cleanly without slicing text.

    Returns (gutter_x, used_fallback, valley_confidence).
    """
    h, w = gray.shape
    x0 = int(round(0.35 * w))
    x1 = int(round(0.65 * w))
    mid_y0, mid_y1 = int(0.08 * h), int(0.92 * h)

    band_gray = gray[mid_y0:mid_y1, x0:x1]

    # 1) Paper presence profile: fraction of bright paper pixels (> 70) per column
    paper_frac = (band_gray > 70).mean(axis=0).astype(np.float32)

    # 2) Vertical ink-density profile inside bright paper areas (local contrast)
    # Downsample slightly for fast local background estimate
    small = cv2.resize(gray, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
    bg_s = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    dark_s = np.clip(bg_s.astype(np.int16) - small.astype(np.int16), 0, 255).astype(np.uint8)
    ink_s = ((dark_s >= 55) & (small < 145) & (small > 25)).astype(np.float32)
    ink_full = cv2.resize(ink_s, (w, h), interpolation=cv2.INTER_LINEAR)
    ink_prof = ink_full[mid_y0:mid_y1, x0:x1].mean(axis=0)

    # Smooth both profiles lightly
    k = max(5, int(round(w * 0.008)) | 1)
    paper_smooth = cv2.GaussianBlur(paper_frac.reshape(1, -1), (k, 1), 0).ravel()
    ink_smooth = cv2.GaussianBlur(ink_prof.reshape(1, -1), (k, 1), 0).ravel()

    # Check if there is a clear dark spine gap between two bright paper sheets
    min_paper = float(paper_smooth.min())
    max_paper = float(paper_smooth.max())
    # Slight gentle preference for center when valley is flat (wide black gutter)
    rel_x = np.linspace(-1.0, 1.0, x1 - x0, dtype=np.float32)
    center_bias = 0.015 * (rel_x ** 2)

    if max_paper - min_paper >= 0.25 and min_paper < 0.45:
        # Clear physical gutter between left and right sheets: pick center of the darkest trough
        score = paper_smooth + 0.5 * ink_smooth + center_bias
        # Find trough region within +0.05 of minimum paper_smooth and take its midpoint
        trough = np.where(paper_smooth <= min_paper + 0.05)[0]
        if len(trough) > 0:
            # Largest contiguous trough closest to score min
            best_local = int(np.argmin(score))
            # Find contiguous run containing best_local
            left_e = best_local
            while left_e > 0 and paper_smooth[left_e - 1] <= min_paper + 0.06:
                left_e -= 1
            right_e = best_local
            while right_e < len(paper_smooth) - 1 and paper_smooth[right_e + 1] <= min_paper + 0.06:
                right_e += 1
            gutter_x = x0 + (left_e + right_e) // 2
            conf = float(max_paper - min_paper)
            return gutter_x, False, round(conf, 3)

    # Otherwise rely on minimum vertical ink-density valley
    min_ink = float(ink_smooth.min())
    max_ink = float(ink_smooth.max())
    if max_ink - min_ink >= 0.02:
        score = ink_smooth + center_bias * 0.5
        gutter_x = x0 + int(np.argmin(score))
        return gutter_x, False, round(max_ink - min_ink, 3)

    # Fallback to page midpoint if spine shadow is ambiguous
    return w // 2, True, 0.0


def run_stage2_split(
    pdf_path: Path = Path("/home/antigravity/rohonc-codex/data/Rohonci_Codex_K_114cs.pdf"),
    out_dir: Path = Path("/home/antigravity/rohonc-codex/output/stage2"),
    dpi: int = 300,
) -> None:
    t0 = time.time()
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    n_pdf = len(doc)
    print(f"Splitting {n_pdf} PDF pages at {dpi} DPI grayscale...")

    records: List[Dict] = []
    spread_thumbs: Dict[int, np.ndarray] = {}

    # Folio numbering: PDF p.2 = 1r (single); PDF p.3 = 1v (L) + 2r (R); ...; PDF p.k = (k-2)v + (k-1)r
    spread_counter = 0
    for idx in range(1, n_pdf):  # Skip PDF p.1 (idx 0 = leather book cover)
        pdf_page = idx + 1
        page = doc[idx]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        h, w = gray.shape
        aspect = w / max(1, h)
        is_spread = aspect >= 1.10

        if not is_spread:
            # Single-folio page (PDF p.2 = 1r; PDF p.226 = 224v_dup/end; PDF p.227 = back_stamp)
            folio_guess = "1r" if pdf_page == 2 else f"single_p{pdf_page:03d}"
            side = "R" if pdf_page == 2 else "S"
            fname = f"p{pdf_page:03d}_{side}_{folio_guess}.png"
            cv2.imwrite(str(pages_dir / fname), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            records.append(
                {
                    "pdf_page": pdf_page,
                    "spread_idx": 0,
                    "is_spread": False,
                    "width": w,
                    "height": h,
                    "gutter_x": -1,
                    "gutter_norm": 0.5,
                    "gutter_offset_frac": 0.0,
                    "used_fallback": False,
                    "valley_conf": 1.0,
                    "left_w": 0,
                    "right_w": w,
                    "left_aspect": 0.0,
                    "right_aspect": round(aspect, 3),
                    "left_folio_guess": "",
                    "right_folio_guess": folio_guess,
                    "left_file": "",
                    "right_file": f"pages/{fname}",
                    "flagged": False,
                    "flag_reason": "",
                }
            )
            continue

        spread_counter += 1
        gutter_x, used_fallback, vconf = detect_gutter(gray)
        offset_frac = abs(gutter_x - 0.5 * w) / w

        left_crop = gray[:, :gutter_x]
        right_crop = gray[:, gutter_x:]
        lw, rw = left_crop.shape[1], right_crop.shape[1]
        l_asp = lw / max(1, h)
        r_asp = rw / max(1, h)

        left_folio = f"{pdf_page - 2}v"
        right_folio = f"{pdf_page - 1}r"
        l_fname = f"s{spread_counter:03d}_p{pdf_page:03d}_L_{left_folio}.png"
        r_fname = f"s{spread_counter:03d}_p{pdf_page:03d}_R_{right_folio}.png"
        cv2.imwrite(str(pages_dir / l_fname), left_crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(pages_dir / r_fname), right_crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        records.append(
            {
                "pdf_page": pdf_page,
                "spread_idx": spread_counter,
                "is_spread": True,
                "width": w,
                "height": h,
                "gutter_x": gutter_x,
                "gutter_norm": round(gutter_x / w, 4),
                "gutter_offset_frac": round(offset_frac, 4),
                "used_fallback": used_fallback,
                "valley_conf": vconf,
                "left_w": lw,
                "right_w": rw,
                "left_aspect": round(l_asp, 3),
                "right_aspect": round(r_asp, 3),
                "left_folio_guess": left_folio,
                "right_folio_guess": right_folio,
                "left_file": f"pages/{l_fname}",
                "right_file": f"pages/{r_fname}",
                "flagged": False,
                "flag_reason": "",
            }
        )

        # Keep lightweight thumbnail for QA sheet construction
        th = 160
        tw = int(round(w * th / h))
        thumb = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)
        spread_thumbs[pdf_page] = thumb

        if spread_counter % 50 == 0:
            print(f"  Processed {spread_counter} spreads ({time.time() - t0:.1f}s)...")

    # Compute median single-page aspect ratio across all spreads for deviation flagging
    spread_recs = [r for r in records if r["is_spread"]]
    all_asps = [r["left_aspect"] for r in spread_recs] + [r["right_aspect"] for r in spread_recs]
    med_asp = float(np.median(all_asps))
    std_asp = float(np.std(all_asps))

    flagged_recs = []
    for r in spread_recs:
        reasons = []
        if r["gutter_offset_frac"] > 0.06:
            reasons.append(f"gutter_offset={r['gutter_offset_frac']:.3f}")
        if r["used_fallback"]:
            reasons.append("fallback_midpoint")
        if abs(r["left_aspect"] - med_asp) > 0.14 or abs(r["right_aspect"] - med_asp) > 0.14:
            reasons.append(f"aspect_dev({r['left_aspect']:.2f}/{r['right_aspect']:.2f} vs {med_asp:.2f})")
        if abs(r["left_aspect"] - r["right_aspect"]) > 0.14:
            reasons.append(f"lr_asym={abs(r['left_aspect']-r['right_aspect']):.2f}")
        if reasons:
            r["flagged"] = True
            r["flag_reason"] = "; ".join(reasons)
            flagged_recs.append(r)

    # Save manifest CSV & JSON
    manifest = {
        "dpi": dpi,
        "total_pdf_pages": n_pdf,
        "num_spreads": len(spread_recs),
        "num_single_pages": len(records) - len(spread_recs),
        "median_page_aspect": round(med_asp, 3),
        "std_page_aspect": round(std_asp, 3),
        "num_flagged_spreads": len(flagged_recs),
        "records": records,
    }
    (out_dir / "spreads_manifest.json").write_text(json.dumps(manifest, indent=2))
    with open(out_dir / "spreads_manifest.csv", "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(records)

    # Build QA contact sheet: all flagged spreads + 12 evenly sampled clean spreads
    clean_recs = [r for r in spread_recs if not r["flagged"]]
    sample_idx = np.linspace(0, len(clean_recs) - 1, min(12, len(clean_recs)), dtype=int)
    qa_list = [(True, r) for r in flagged_recs] + [(False, clean_recs[i]) for i in sample_idx]

    tile_w, tile_h = 300, 210
    tiles = []
    for is_flag, r in qa_list:
        th_img = spread_thumbs[r["pdf_page"]]
        bgr = cv2.cvtColor(th_img, cv2.COLOR_GRAY2BGR)
        th, tw = bgr.shape[:2]
        gx_t = int(round(r["gutter_norm"] * tw))
        mx_t = tw // 2
        # Dashed cyan midpoint reference
        for yy in range(0, th, 8):
            cv2.line(bgr, (mx_t, yy), (mx_t, min(th - 1, yy + 4)), (220, 200, 0), 1)
        # Solid red/green detected gutter
        g_col = (30, 30, 240) if is_flag else (40, 200, 60)
        cv2.line(bgr, (gx_t, 0), (gx_t, th - 1), g_col, 2)

        canvas = np.full((tile_h, tile_w, 3), (255, 244, 244) if is_flag else (246, 248, 250), dtype=np.uint8)
        border = (50, 50, 220) if is_flag else (180, 190, 205)
        cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), border, 2 if is_flag else 1)

        # Center thumbnail
        pw = min(tw, tile_w - 12)
        ph = min(th, 156)
        if pw != tw or ph != th:
            bgr = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        x_off = (tile_w - pw) // 2
        canvas[44 : 44 + ph, x_off : x_off + pw] = bgr

        tag = "FLAG" if is_flag else "OK"
        cv2.putText(
            canvas,
            f"[{tag}] p.{r['pdf_page']} (s{r['spread_idx']:03d}: {r['left_folio_guess']}|{r['right_folio_guess']})",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (180, 20, 20) if is_flag else (25, 45, 70),
            1,
            cv2.LINE_AA,
        )
        sub_txt = r["flag_reason"] if is_flag else f"gutter={r['gutter_norm']:.3f} L={r['left_aspect']:.2f} R={r['right_aspect']:.2f}"
        cv2.putText(canvas, sub_txt[:46], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 95, 105), 1, cv2.LINE_AA)
        tiles.append(canvas)

    cols = 4
    while len(tiles) % cols != 0:
        tiles.append(np.full((tile_h, tile_w, 3), 240, dtype=np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    qa_sheet = np.vstack(rows)
    qa_path = out_dir / "spread_gutter_qa.png"
    cv2.imwrite(str(qa_path), qa_sheet)

    elapsed = time.time() - t0
    print(f"Stage 2a Split Complete in {elapsed:.1f}s:")
    print(f"  Spreads split: {len(spread_recs)} ({len(spread_recs)*2} folio crops) + {len(records)-len(spread_recs)} single pages")
    print(f"  Median single-page aspect: {med_asp:.3f} (std {std_asp:.3f})")
    print(f"  Flagged spreads: {len(flagged_recs)} -> {[r['pdf_page'] for r in flagged_recs]}")
    print(f"  QA contact sheet saved: {qa_path}")


if __name__ == "__main__":
    run_stage2_split()
