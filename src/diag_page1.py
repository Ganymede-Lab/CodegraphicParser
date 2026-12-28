"""Diagnostic & segmentation pipeline for Rohonc Codex page images.

Stages:
1. Page mask extraction (separates paper from black scan border, handling ragged edges).
2. Illumination normalization & ink binarization (suppresses verso bleed-through).
3. Text-line detection via horizontal ink projection & vertical band assignment.
4. Connected-component extraction, noise/marginalia filtering, multi-part glyph merging
   (e.g., dots/diacritics above stems), and touching-glyph splitting.
5. Export of annotated overlay, individual glyph crops, contact sheet, CSV, and JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Glyph:
    glyph_id: str
    page: int
    line: int
    col_rtl: int
    col_ltr: int
    x: int
    y: int
    w: int
    h: int
    area: int
    ink_ratio: float
    aspect_ratio: float
    n_components: int
    crop_file: str = ""


def compute_page_mask(gray: np.ndarray) -> np.ndarray:
    """Segment the manuscript sheet from the dark scan background."""
    # Paper is mostly > 85 even near edges; dark background is < 40.
    _, rough = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY)
    # Keep largest connected component (the paper sheet)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(rough, connectivity=8)
    if num_labels <= 1:
        return np.ones_like(gray, dtype=np.uint8) * 255
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sheet = (labels == largest).astype(np.uint8) * 255

    # Fill holes inside the sheet (dark ink strokes touching holes or interior)
    contours, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(sheet)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    # Slightly erode to exclude dark shadow fringe along torn borders
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(filled, kernel, iterations=1)
    return eroded


def extract_ink_mask(gray: np.ndarray, page_mask: np.ndarray, ink_thresh: int = 62) -> Tuple[np.ndarray, np.ndarray]:
    """Separate dark foreground ink from aged paper & fainter verso bleed-through.

    Uses morphological closing on the paper surface to estimate local paper brightness,
    then computes darkness = local_paper - gray. True foreground ink has high darkness
    AND low absolute intensity; verso bleed-through is noticeably lighter.
    """
    # Replace outside-page pixels with median paper value so morphological filter doesn't bleed black inward
    paper_vals = gray[page_mask > 0]
    med_paper = int(np.percentile(paper_vals, 75))
    padded = gray.copy()
    padded[page_mask == 0] = med_paper

    # Local paper background estimate (large closing removes dark ink)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    local_bg = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, bg_kernel)
    local_bg = cv2.GaussianBlur(local_bg, (15, 15), 0)

    darkness = np.clip(local_bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    darkness[page_mask == 0] = 0

    # Combine darkness threshold with an absolute intensity ceiling to reject faint bleed-through
    ink = ((darkness >= ink_thresh) & (gray < 145) & (page_mask > 0)).astype(np.uint8) * 255

    # Remove 1-2px isolated speckles
    num_l, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean = np.zeros_like(ink)
    for i in range(1, num_l):
        if st[i, cv2.CC_STAT_AREA] >= 3:
            clean[lab == i] = 255
    return clean, darkness


def detect_text_lines(ink: np.ndarray, exclude_bottom_y: int | None = None) -> List[Tuple[int, int]]:
    """Detect horizontal text line bands (y0, y1) via smoothed horizontal ink projection."""
    h, w = ink.shape
    work = ink.copy()
    if exclude_bottom_y is not None:
        work[exclude_bottom_y:, :] = 0

    proj = (work > 0).sum(axis=1).astype(np.float32)
    # Light smoothing to bridge tiny vertical gaps inside a line while preserving inter-line valleys
    kernel_size = 7
    smooth = cv2.GaussianBlur(proj.reshape(-1, 1), (1, kernel_size), 2.0).ravel()

    # Find peaks corresponding to text lines
    max_val = smooth.max()
    if max_val == 0:
        return []

    # Local maxima with minimum prominence / height
    peaks = []
    min_height = max_val * 0.22
    min_dist = 20
    for y in range(2, h - 2):
        if smooth[y] >= min_height and smooth[y] == smooth[y - 2 : y + 3].max():
            if not peaks or (y - peaks[-1]) >= min_dist:
                peaks.append(y)
            elif smooth[y] > smooth[peaks[-1]]:
                peaks[-1] = y

    # Define band boundaries at valleys between consecutive peaks
    bands: List[Tuple[int, int]] = []
    for idx, p in enumerate(peaks):
        if idx == 0:
            # Scan upward until projection drops near 0
            y0 = p
            while y0 > 0 and smooth[y0] > max_val * 0.03:
                y0 -= 1
            y0 = max(0, y0 - 2)
        else:
            prev_p = peaks[idx - 1]
            valley = prev_p + int(np.argmin(smooth[prev_p : p + 1]))
            y0 = valley

        if idx == len(peaks) - 1:
            y1 = p
            while y1 < h - 1 and smooth[y1] > max_val * 0.03:
                y1 += 1
            y1 = min(h - 1, y1 + 4)
        else:
            next_p = peaks[idx + 1]
            valley = p + int(np.argmin(smooth[p : next_p + 1]))
            y1 = valley
        bands.append((y0, y1))

    return bands


def run_diagnostics(img_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, f"Failed to load {img_path}"
    h, w = gray.shape
    print(f"Image shape: {w}x{h}")

    page_mask = compute_page_mask(gray)
    # Test multiple ink thresholds to pick the cleanest separation
    panels = []
    for thr in [48, 58, 68, 78]:
        ink, darkness = extract_ink_mask(gray, page_mask, ink_thresh=thr)
        # Note: bottom ~115px has shelfmark K 114 and penciled page number 1
        bands = detect_text_lines(ink, exclude_bottom_y=int(h * 0.80))
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Tint ink red where detected
        vis[ink > 0] = (40, 40, 220)
        # Draw line bands
        for idx, (y0, y1) in enumerate(bands):
            cv2.line(vis, (0, y0), (w - 1, y0), (0, 180, 0), 1)
            cv2.putText(vis, f"L{idx+1}", (4, (y0 + y1) // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        cv2.putText(vis, f"thr={thr} lines={len(bands)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        panels.append(vis)
        print(f"thr={thr}: ink_px={int((ink>0).sum())}, lines={len(bands)}, bands={bands}")

    grid = np.hstack(panels)
    diag_path = out_dir / "diag_thresholds.png"
    cv2.imwrite(str(diag_path), grid)
    print(f"Saved {diag_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("/home/antigravity/rohonc-codex/output/page_001_raw.png"))
    parser.add_argument("--out", type=Path, default=Path("/home/antigravity/rohonc-codex/output/diag"))
    args = parser.parse_args()
    run_diagnostics(args.image, args.out)
