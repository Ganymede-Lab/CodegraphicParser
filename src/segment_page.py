"""Character segmentation pipeline for Rohonc Codex manuscript pages.

Extracts isolated glyph bounding boxes, cropped glyph images, an annotated page
overlay, a visual contact sheet, and structured CSV/JSON metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np


@dataclass
class Component:
    cid: int
    x: int
    y: int
    w: int
    h: int
    area: int
    cx: float
    cy: float
    mask: np.ndarray  # local binary mask (h, w) uint8 {0, 255}
    kind: str = "glyph"  # "glyph", "underline", "dot_cluster", "ornament", "dot"


@dataclass
class GlyphRecord:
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
    kind: str = "glyph"
    crop_file: str = ""


def compute_page_mask(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (filled_sheet, eroded_interior_mask)."""
    _, rough = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(rough, connectivity=8)
    if num_labels <= 1:
        full = np.ones_like(gray, dtype=np.uint8) * 255
        return full, full
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sheet = (labels == largest).astype(np.uint8) * 255

    contours, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(sheet)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(filled, k3, iterations=1)
    return filled, eroded


def extract_ink_mask(
    gray: np.ndarray,
    filled_sheet: np.ndarray,
    eroded_sheet: np.ndarray,
    ink_thresh: int = 74,
    max_ink_gray: int = 138,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separate dark foreground ink from aged paper & fainter verso bleed-through."""
    paper_vals = gray[eroded_sheet > 0]
    med_paper = int(np.percentile(paper_vals, 75))
    padded = gray.copy()
    padded[filled_sheet == 0] = med_paper

    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    local_bg = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, bg_kernel)
    local_bg = cv2.GaussianBlur(local_bg, (15, 15), 0)

    darkness = np.clip(local_bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    ink = ((darkness >= ink_thresh) & (gray < max_ink_gray) & (eroded_sheet > 0)).astype(np.uint8) * 255

    dist = cv2.distanceTransform(filled_sheet, cv2.DIST_L2, 5)
    num_l, lab, st, cent = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean = np.zeros_like(ink)

    ys, xs = np.where(filled_sheet > 0)
    sheet_x0, sheet_x1 = int(xs.min()), int(xs.max())
    sheet_y0, sheet_y1 = int(ys.min()), int(ys.max())

    for i in range(1, num_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        comp_mask = lab == i
        cw = int(st[i, cv2.CC_STAT_WIDTH])
        ch = int(st[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cent[i, 0]), float(cent[i, 1])

        mean_dist = float(dist[comp_mask].mean())
        max_dist = float(dist[comp_mask].max())
        min_gray = int(gray[comp_mask].min())

        # Reject faint verso bleed-through specks
        if area < 22 and min_gray > 98:
            continue

        # Reject thin shadow ribbons hugging the outer paper edge
        if max_dist < 5.5 and (mean_dist < 3.4 or area < 28):
            continue
        if mean_dist < 4.5 and (cw > 45 or ch > 45):
            continue

        # Reject small crease/tear marks along left and top sheet margins
        if cx < sheet_x0 + 40 and max_dist < 18 and area < 95:
            continue
        if cy < sheet_y0 + 18 and max_dist < 10 and area < 150:
            continue

        clean[comp_mask] = 255

    return clean, darkness


def detach_underlines(ink: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Separate long thin horizontal underlines/bars (>=42px wide) from touching glyphs,
    without falsely cutting through thick interior strokes of tall glyphs."""
    h, w = ink.shape
    h_close = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    h_slanted = cv2.dilate(h_close, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    bars_rough = cv2.morphologyEx(h_slanted, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (34, 1)))

    bar_cand = cv2.bitwise_and(ink, bars_rough)
    num_l, lab, st, _ = cv2.connectedComponentsWithStats(bar_cand, connectivity=8)
    valid_bars = np.zeros_like(bar_cand)
    for i in range(1, num_l):
        bx = int(st[i, cv2.CC_STAT_LEFT])
        by = int(st[i, cv2.CC_STAT_TOP])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if bw >= 42 and bh <= 9 and (bw / max(bh, 1)) >= 5.0:
            # Reject false bars cutting through the middle of a solid glyph body
            att_above = float((ink[max(0, by - 2) : by, bx : bx + bw] > 0).any(axis=0).mean())
            att_below = float((ink[by + bh : min(h, by + bh + 2), bx : bx + bw] > 0).any(axis=0).mean())
            if min(att_above, att_below) < 0.30 and max(att_above, att_below) < 0.55:
                valid_bars[lab == i] = 255

    bar_dil = cv2.dilate(valid_bars, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    glyph_ink = ink.copy()
    glyph_ink[bar_dil > 0] = 0
    return glyph_ink, valid_bars


def detect_text_lines(ink: np.ndarray, exclude_bottom_ratio: float = 0.80) -> List[Tuple[int, int, int]]:
    """Return list of (y0, y_peak, y1) for detected text lines."""
    h, w = ink.shape
    work = ink.copy()
    work[int(h * exclude_bottom_ratio) :, :] = 0

    proj = (work > 0).sum(axis=1).astype(np.float32)
    smooth = cv2.GaussianBlur(proj.reshape(-1, 1), (1, 7), 2.0).ravel()
    max_val = float(smooth.max())
    if max_val == 0:
        return []

    peaks: List[int] = []
    min_height = max_val * 0.22
    min_dist = 20
    for y in range(2, h - 2):
        if smooth[y] >= min_height and smooth[y] == smooth[y - 2 : y + 3].max():
            if not peaks or (y - peaks[-1]) >= min_dist:
                peaks.append(y)
            elif smooth[y] > smooth[peaks[-1]]:
                peaks[-1] = y

    bands: List[Tuple[int, int, int]] = []
    for idx, p in enumerate(peaks):
        if idx == 0:
            y0 = p
            while y0 > 0 and smooth[y0] > max_val * 0.03:
                y0 -= 1
            y0 = max(0, y0 - 4)
        else:
            prev_p = peaks[idx - 1]
            y0 = prev_p + int(np.argmin(smooth[prev_p : p + 1]))

        if idx == len(peaks) - 1:
            y1 = p
            while y1 < h - 1 and smooth[y1] > max_val * 0.03:
                y1 += 1
            y1 = min(h - 1, y1 + 4)
        else:
            next_p = peaks[idx + 1]
            y1 = p + int(np.argmin(smooth[p : next_p + 1]))
        bands.append((y0, p, y1))

    return bands


def split_cross_line_component(
    comp: Component, bands: List[Tuple[int, int, int]]
) -> List[Component]:
    """If a component spans across a valley between two lines, split it at the valley."""
    y_top, y_bot = comp.y, comp.y + comp.h - 1
    overlapping = [
        (i, y0, p, y1)
        for i, (y0, p, y1) in enumerate(bands)
        if not (y1 < y_top + 3 or y0 > y_bot - 3)
    ]
    if len(overlapping) <= 1 or comp.h < 34:
        return [comp]

    cut_ys = []
    for k in range(len(overlapping) - 1):
        _, _, _, y1_a = overlapping[k]
        _, y0_b, _, _ = overlapping[k + 1]
        valley_y = (y1_a + y0_b) // 2
        rel_y = valley_y - comp.y
        if 6 <= rel_y <= comp.h - 6:
            above = int((comp.mask[:rel_y, :] > 0).sum())
            below = int((comp.mask[rel_y:, :] > 0).sum())
            if above >= 20 and below >= 20:
                lo = max(4, rel_y - 3)
                hi = min(comp.h - 4, rel_y + 4)
                row_sums = (comp.mask[lo:hi, :] > 0).sum(axis=1)
                best_rel = lo + int(np.argmin(row_sums))
                cut_ys.append(best_rel)

    if not cut_ys:
        return [comp]

    sliced = comp.mask.copy()
    for cy in cut_ys:
        sliced[cy, :] = 0
    num_l, lab, st, cent = cv2.connectedComponentsWithStats(sliced, connectivity=8)
    out: List[Component] = []
    for i in range(1, num_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        lx = int(st[i, cv2.CC_STAT_LEFT])
        ly = int(st[i, cv2.CC_STAT_TOP])
        lw = int(st[i, cv2.CC_STAT_WIDTH])
        lh = int(st[i, cv2.CC_STAT_HEIGHT])
        sub = ((lab[ly : ly + lh, lx : lx + lw] == i).astype(np.uint8)) * 255
        out.append(
            Component(
                cid=comp.cid * 100 + i,
                x=comp.x + lx,
                y=comp.y + ly,
                w=lw,
                h=lh,
                area=area,
                cx=comp.x + float(cent[i, 0]),
                cy=comp.y + float(cent[i, 1]),
                mask=sub,
                kind=comp.kind,
            )
        )
    return out if out else [comp]


def split_touching_horizontal(
    comp: Component,
    gray_page: np.ndarray | None = None,
    match_fn=None,
    min_margin_frac: float = 0.25,
    max_margin_frac: float = 0.75,
    min_child_sim: float = 0.65,
    human_flag: bool = False,
) -> List[Component]:
    """Conservatively split two adjacent glyphs that kiss horizontally by <= 1px.

    Enforces:
    - Rule 2 (interior margin guard): cut_x must lie inside [0.25*W, 0.75*W].
    - Rule 1a (closed-knot protection): never slice open a closed loop unless human_flag=True.
    - Rule 1b (child similarity gate): when match_fn & gray_page are provided, require
      both resulting children to achieve sim >= min_child_sim (dist <= 0.35).
    """
    if comp.kind != "glyph" or comp.w < 33 or comp.h < 10:
        return [comp]

    from src.wide_split_guard import cut_breaks_closed_loop

    col_counts = (comp.mask > 0).sum(axis=0)
    lo = max(10, int(np.ceil(min_margin_frac * comp.w)))
    hi = min(comp.w - 10, int(np.floor(max_margin_frac * comp.w)))
    if lo > hi:
        return [comp]

    best_x = None
    best_val = 999
    for x in range(lo, hi + 1):
        val = int(col_counts[x])
        if val <= 1:
            if not human_flag and cut_breaks_closed_loop(comp.mask, x):
                continue
            left_area = int((comp.mask[:, :x] > 0).sum())
            right_area = int((comp.mask[:, x + 1 :] > 0).sum())
            if left_area >= 55 and right_area >= 55:
                if val < best_val:
                    best_val = val
                    best_x = x

    if best_x is None:
        return [comp]

    # Rule 1b: Child exemplar similarity gate (when exemplar bank is supplied)
    if match_fn is not None and gray_page is not None and not human_flag:
        cg = gray_page[comp.y : comp.y + comp.h, comp.x : comp.x + comp.w]
        lm = match_fn(cg[:, :best_x], comp.mask[:, :best_x])
        rm = match_fn(cg[:, best_x + 1 :], comp.mask[:, best_x + 1 :])
        if lm[1] < min_child_sim or rm[1] < min_child_sim:
            return [comp]

    sliced = comp.mask.copy()
    sliced[:, best_x] = 0
    num_l, lab, st, cent = cv2.connectedComponentsWithStats(sliced, connectivity=8)
    parts: List[Component] = []
    for i in range(1, num_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 5:
            continue
        lx = int(st[i, cv2.CC_STAT_LEFT])
        ly = int(st[i, cv2.CC_STAT_TOP])
        lw = int(st[i, cv2.CC_STAT_WIDTH])
        lh = int(st[i, cv2.CC_STAT_HEIGHT])
        sub = ((lab[ly : ly + lh, lx : lx + lw] == i).astype(np.uint8)) * 255
        parts.append(
            Component(
                cid=comp.cid * 1000 + i,
                x=comp.x + lx,
                y=comp.y + ly,
                w=lw,
                h=lh,
                area=area,
                cx=comp.x + float(cent[i, 0]),
                cy=comp.y + float(cent[i, 1]),
                mask=sub,
                kind=comp.kind,
            )
        )

    big_parts = [p for p in parts if p.w >= 8 and p.area >= 45]
    if len(big_parts) >= 2:
        final: List[Component] = []
        for p in parts:
            final.extend(
                split_touching_horizontal(
                    p,
                    gray_page=gray_page,
                    match_fn=match_fn,
                    min_margin_frac=min_margin_frac,
                    max_margin_frac=max_margin_frac,
                    min_child_sim=min_child_sim,
                    human_flag=human_flag,
                )
            )
        return final
    return [comp]


def x_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def bbox_of(cl: List[Component]) -> Tuple[int, int, int, int]:
    return (
        min(c.x for c in cl),
        min(c.y for c in cl),
        max(c.x + c.w for c in cl),
        max(c.y + c.h for c in cl),
    )


def min_pixel_distance(cl_a: List[Component], cl_b: List[Component]) -> float:
    """Compute exact minimum Euclidean distance between foreground ink pixels of two clusters."""
    pts_a = []
    for c in cl_a:
        ys, xs = np.where(c.mask > 0)
        pts_a.append(np.column_stack([xs + c.x, ys + c.y]))
    pts_b = []
    for c in cl_b:
        ys, xs = np.where(c.mask > 0)
        pts_b.append(np.column_stack([xs + c.x, ys + c.y]))
    pa = np.vstack(pts_a).astype(np.float32)
    pb = np.vstack(pts_b).astype(np.float32)
    # Vectorized pairwise squared distance
    diff = pa[:, None, :] - pb[None, :, :]
    d2 = (diff * diff).sum(axis=2)
    return float(np.sqrt(d2.min()))


def group_line_components(comps: List[Component]) -> List[Tuple[str, List[Component]]]:
    """Group multi-part glyphs, dotted dividers, and underlines within a single text line."""
    if not comps:
        return []

    bars = [c for c in comps if c.kind == "underline"]
    regular = [c for c in comps if c.kind != "underline"]

    results: List[Tuple[str, List[Component]]] = []
    used_reg = set()

    # Step 1: Attach dots directly underneath a horizontal bar (e.g., L11 colophon ornament)
    for bar in bars:
        below_dots = []
        for idx, c in enumerate(regular):
            if idx in used_reg:
                continue
            if c.area <= 45 and c.w <= 10 and c.h <= 10:
                ov = x_overlap((bar.x - 3, bar.x + bar.w + 3), (c.x, c.x + c.w))
                gap_y = c.y - (bar.y + bar.h)
                if ov > 0 and -2 <= gap_y <= 14:
                    below_dots.append(idx)
        if len(below_dots) >= 2:
            for idx in below_dots:
                used_reg.add(idx)
            results.append(("ornament", [bar] + [regular[i] for i in below_dots]))
        else:
            results.append(("underline", [bar]))

    rem_reg = [c for idx, c in enumerate(regular) if idx not in used_reg]

    def is_dot(c: Component) -> bool:
        return c.area <= 24 and c.w <= 8 and c.h <= 8

    dots = [c for c in rem_reg if is_dot(c)]
    bases = [c for c in rem_reg if not is_dot(c)]

    # Step 2: Cluster multi-dot punctuation/dividers (e.g. 5-dot cluster in L7)
    dot_clusters: List[List[Component]] = []
    visited = [False] * len(dots)
    for i in range(len(dots)):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        group = []
        while queue:
            cur = queue.pop(0)
            group.append(dots[cur])
            for j in range(len(dots)):
                if visited[j]:
                    continue
                if abs(dots[cur].cx - dots[j].cx) <= 9 and abs(dots[cur].cy - dots[j].cy) <= 9:
                    visited[j] = True
                    queue.append(j)
        dot_clusters.append(group)

    standalone_dots: List[Component] = []
    for dg in dot_clusters:
        if len(dg) >= 3:
            results.append(("dot_cluster", dg))
        else:
            standalone_dots.extend(dg)

    # Step 3: Merge vertically stacked, enclosed, or broken-hairline sub-strokes of a single glyph
    base_clusters: List[List[Component]] = [[b] for b in sorted(bases, key=lambda c: c.x)]
    changed = True
    while changed:
        changed = False
        best_pair = None
        best_score = -1.0
        for i in range(len(base_clusters)):
            ax0, ay0, ax1, ay1 = bbox_of(base_clusters[i])
            aw, ah = ax1 - ax0, ay1 - ay0
            aa = sum(c.area for c in base_clusters[i])
            for j in range(i + 1, len(base_clusters)):
                bx0, by0, bx1, by1 = bbox_of(base_clusters[j])
                bw, bh = bx1 - bx0, by1 - by0
                ba = sum(c.area for c in base_clusters[j])
                ov_x = x_overlap((ax0, ax1), (bx0, bx1))
                ov_ratio = ov_x / max(1, min(aw, bw))
                comb_w = max(ax1, bx1) - min(ax0, bx0)
                gap_y = max(0, max(ay0, by0) - min(ay1, by1))

                merge_ok = False
                score = 0.0
                if ov_ratio >= 0.55 and comb_w <= 24 and gap_y <= 10:
                    merge_ok = True
                    score = 10.0 + ov_ratio
                elif ov_ratio >= 0.78 and comb_w <= 29 and gap_y <= 6 and min(aw, bw) <= 10:
                    merge_ok = True
                    score = 9.0 + ov_ratio
                # Rejoin thin broken hairline flourish (low area-to-bbox density, e.g. L4 left sweep or L3 wave tip)
                elif min(aa, ba) <= 45 and (min(aa / max(1, aw * ah), ba / max(1, bw * bh)) < 0.25 or min(ah, bh) <= 6):
                    # Check if actual ink endpoints are within 2.5px of each other
                    if max(0, max(ax0, bx0) - min(ax1, bx1)) <= 3 and gap_y <= 3:
                        d_px = min_pixel_distance(base_clusters[i], base_clusters[j])
                        if d_px <= 2.6:
                            merge_ok = True
                            score = 8.0 - d_px

                if merge_ok and score > best_score:
                    best_score = score
                    best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            base_clusters[i].extend(base_clusters[j])
            base_clusters.pop(j)
            changed = True

    # Step 3b: Enclosed-dot bracket merger for ( · ) "eye" symbols.
    # Handles both:
    #   (a) 3-component ( · ): left arc + center dot (<= 8x9, area<=42) + right arc
    #   (b) 2-component kissing-dot (· + ) or ( + ·): verified by 5-zone pupil geometry
    #       (ink on left wall, right wall, dead-center pupil; whitespace at top/bottom center).
    def is_eye_pupil_geometry(cl_left: List[Component], cl_right: List[Component]) -> bool:
        x0 = min(c.x for c in cl_left + cl_right)
        y0 = min(c.y for c in cl_left + cl_right)
        x1 = max(c.x + c.w for c in cl_left + cl_right)
        y1 = max(c.y + c.h for c in cl_left + cl_right)
        W, H = x1 - x0, y1 - y0
        if not (10 <= W <= 26 and 8 <= H <= 22):
            return False
        m = np.zeros((H, W), dtype=np.float32)
        for c in cl_left + cl_right:
            m[c.y - y0 : c.y - y0 + c.h, c.x - x0 : c.x - x0 + c.w] = np.maximum(
                m[c.y - y0 : c.y - y0 + c.h, c.x - x0 : c.x - x0 + c.w],
                (c.mask > 0).astype(np.float32),
            )
        left_wall = float(m[int(0.2 * H) : int(0.8 * H), : max(1, int(0.28 * W))].mean())
        right_wall = float(m[int(0.2 * H) : int(0.8 * H), min(W - 1, int(0.72 * W)) :].mean())
        pupil = float(m[int(0.32 * H) : int(0.72 * H), int(0.36 * W) : int(0.64 * W)].mean())
        top_gap = float(m[: max(2, int(0.24 * H)), int(0.38 * W) : int(0.62 * W)].mean())
        bot_gap = float(m[min(H - 2, int(0.78 * H)) :, int(0.38 * W) : int(0.62 * W)].mean())
        std_ok = (
            left_wall >= 0.35
            and right_wall >= 0.35
            and pupil >= 0.25
            and top_gap <= 0.15
            and bot_gap <= 0.15
        )
        mini_ok = (
            H <= 11
            and left_wall >= 0.50
            and right_wall >= 0.50
            and pupil >= 0.40
            and top_gap <= 0.30
            and bot_gap <= 0.30
            and min(top_gap, bot_gap) <= 0.15
        )
        return std_ok or mini_ok

    def is_left_eye_arc(cl: List[Component]) -> bool:
        """Verify left component of 3-part ( · ) eye is a concave left-opening arc '('
        rather than a solid-right-walled wedge (G01 ∇), closed-bowl 9 (G03), or bar (G07 |)."""
        x0, y0, x1, y1 = bbox_of(cl)
        W, H = x1 - x0, y1 - y0
        if W < 3 or H < 8:
            return False
        m = np.zeros((H, W), dtype=np.uint8)
        for c in cl:
            m[c.y - y0 : c.y - y0 + c.h, c.x - x0 : c.x - x0 + c.w] = np.maximum(
                m[c.y - y0 : c.y - y0 + c.h, c.x - x0 : c.x - x0 + c.w],
                (c.mask > 0).astype(np.uint8),
            )
        # Reject closed loops/triangles (G01 ∇, G03 9, G06 o) via contour hole count
        pad_m = np.pad(m * 255, 2)
        cnts, hier = cv2.findContours(pad_m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            for ci, hrow in enumerate(hier[0]):
                if hrow[3] != -1 and cv2.contourArea(cnts[ci]) >= 2.5:
                    return False
        # Require concave left-spined '(' profile: ink strongly on left mid-spine,
        # hollower on right mid-face (unlike right-legged G01 ∇ or G03 9)
        mid_r0, mid_r1 = int(0.25 * H), max(int(0.25 * H) + 1, int(0.75 * H))
        half_w = max(1, W // 2)
        left_mid = float(m[mid_r0:mid_r1, :half_w].mean())
        right_mid = float(m[mid_r0:mid_r1, W - half_w :].mean())
        # Reject straight thin vertical bars (|)
        if W <= 4:
            return False
        return left_mid >= 0.45 and right_mid <= 0.48 and (left_mid - right_mid) >= 0.15

    # First promote slightly larger compact center dots (up to 8x9, area<=42) from base_clusters
    # as candidate eye-dots alongside standalone_dots
    used_dots_eye = set()
    consumed_base_indices = set()
    base_clusters.sort(key=lambda cl: bbox_of(cl)[0])

    # Candidate center dots: (source_tag, idx, comp)
    cand_dots: List[Tuple[str, int, Component]] = [
        ("dot", idx, d) for idx, d in enumerate(standalone_dots) if d.area <= 42 and d.w <= 9 and d.h <= 9
    ]
    for b_idx, cl in enumerate(base_clusters):
        if len(cl) == 1:
            c = cl[0]
            if c.area <= 42 and c.w <= 8 and c.h <= 9:
                cand_dots.append(("base", b_idx, c))

    for src, src_idx, d in cand_dots:
        if src == "base" and src_idx in consumed_base_indices:
            continue
        best_pair = None
        best_score = 1e9
        for i in range(len(base_clusters)):
            if i in consumed_base_indices or (src == "base" and i == src_idx):
                continue
            lx0, ly0, lx1, ly1 = bbox_of(base_clusters[i])
            lw, lh = lx1 - lx0, ly1 - ly0
            if lw > 14 or lh < 8 or lh > 25:
                continue
            if not (lx0 + 2 <= d.cx <= lx1 + 5):
                continue
            if not (ly0 - 1 <= d.cy <= ly1 + 1):
                continue
            if not is_left_eye_arc(base_clusters[i]):
                continue
            for j in range(i + 1, len(base_clusters)):
                if j in consumed_base_indices or (src == "base" and j == src_idx):
                    continue
                rx0, ry0, rx1, ry1 = bbox_of(base_clusters[j])
                rw, rh = rx1 - rx0, ry1 - ry0
                if rw > 14 or rh < 8 or rh > 25:
                    continue
                if not (rx0 - 5 <= d.cx <= rx1 - 2):
                    continue
                if not (ry0 - 1 <= d.cy <= ry1 + 1):
                    continue
                comb_w = max(lx1, rx1) - min(lx0, rx0)
                arc_gap = rx0 - lx1
                if comb_w <= 27 and -3 <= arc_gap <= 9:
                    ov_y = min(ly1, ry1) - max(ly0, ry0)
                    if ov_y >= min(lh, rh) * 0.55:
                        score = abs((d.cx - lx1) - (rx0 - d.cx)) + abs(arc_gap) + 0.2 * comb_w
                        if score < best_score:
                            best_score = score
                            best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            base_clusters[i] = base_clusters[i] + [d] + base_clusters[j]
            consumed_base_indices.add(j)
            if src == "base":
                consumed_base_indices.add(src_idx)
            else:
                used_dots_eye.add(src_idx)

    for idx_drop in sorted(consumed_base_indices, reverse=True):
        base_clusters.pop(idx_drop)

    # Step 3b-2: 2-component kissing-dot / compact (·) eye merger (Priority 2: G02->G20)
    base_clusters.sort(key=lambda cl: bbox_of(cl)[0])
    i = 0
    while i < len(base_clusters) - 1:
        lx0, ly0, lx1, ly1 = bbox_of(base_clusters[i])
        rx0, ry0, rx1, ry1 = bbox_of(base_clusters[i + 1])
        lw, lh = lx1 - lx0, ly1 - ly0
        rw, rh = rx1 - rx0, ry1 - ry0
        gap = rx0 - lx1
        comb_w = max(lx1, rx1) - min(lx0, rx0)
        ov_y = min(ly1, ry1) - max(ly0, ry0)
        std_eye = (lw <= 16 and rw <= 16 and -2 <= gap <= 2 and abs(lh - rh) <= 4 and ov_y >= 0.72 * min(lh, rh))
        compact_eye = (comb_w <= 21 and lw <= 13 and rw <= 13 and -4 <= gap <= 1 and abs(lh - rh) <= 6 and ov_y >= 0.60 * min(lh, rh))
        if (std_eye or compact_eye) and is_eye_pupil_geometry(base_clusters[i], base_clusters[i + 1]):
            base_clusters[i] = base_clusters[i] + base_clusters[i + 1]
            base_clusters.pop(i + 1)
        else:
            i += 1

    # Step 3c: Detached vertical bar-leg merger (Priority 1: G04->G33).
    # Multi-legged top-barred glyphs (width >= 20, height >= 18, horizontal top bar in upper half)
    # often have their rightmost vertical leg (width <= 9, aspect h/w >= 1.45) detached by 1-2px
    # below/beside the right edge of the top bar.
    def has_top_horizontal_bar(cl: List[Component]) -> bool:
        x0, y0, x1, y1 = bbox_of(cl)
        W, H = x1 - x0, y1 - y0
        if W < 20 or H < 18:
            return False
        m = np.zeros((H, W), dtype=np.uint8)
        for c in cl:
            m[c.y - y0 : c.y - y0 + c.h, c.x - x0 : c.x - x0 + c.w] = np.maximum(
                m[c.y - y0 : c.y - y0 + c.h, c.x - x0 : c.x - x0 + c.w],
                (c.mask > 0).astype(np.uint8),
            )
        # Check for a strong horizontal bar in the top 55% of the glyph spanning >= 60% of width
        upper = m[: int(0.55 * H), :]
        # Collapse 3-row sliding band to tolerate gentle slant
        max_span = 0.0
        for r in range(max(1, upper.shape[0] - 2)):
            band = (upper[r : r + 3, :].max(axis=0) > 0)
            span = float(band.mean())
            if span > max_span:
                max_span = span
        # Also verify multiple vertical legs below the bar (at least 2 ink transitions along bottom half)
        lower = m[int(0.62 * H) : int(0.92 * H), :]
        col_ink = (lower.mean(axis=0) > 0.25).astype(np.int32)
        legs = int(np.sum(np.diff(np.concatenate([[0], col_ink, [0]])) == 1))
        return max_span >= 0.62 and legs >= 2

    base_clusters.sort(key=lambda cl: bbox_of(cl)[0])
    i = 0
    while i < len(base_clusters) - 1:
        lx0, ly0, lx1, ly1 = bbox_of(base_clusters[i])
        rx0, ry0, rx1, ry1 = bbox_of(base_clusters[i + 1])
        lw, lh = lx1 - lx0, ly1 - ly0
        rw, rh = rx1 - rx0, ry1 - ry0
        gap = rx0 - lx1
        comb_w = max(lx1, rx1) - min(lx0, rx0)
        if (
            lw >= 20
            and lh >= 18
            and rw <= 9
            and 10 <= rh <= 18
            and (rh / max(1, rw)) >= 1.45
            and -14 <= gap <= 2
            and comb_w <= 38
            and ry0 >= ly0 + 3
            and abs(ry1 - ly1) <= 5
            and has_top_horizontal_bar(base_clusters[i])
        ):
            base_clusters[i] = base_clusters[i] + base_clusters[i + 1]
            base_clusters.pop(i + 1)
        else:
            i += 1

    # Step 4: Attach remaining standalone dots (i-dots, diacritics) to their SINGLE closest base glyph
    for d_idx, d in enumerate(standalone_dots):
        if d_idx in used_dots_eye:
            continue
        best_idx = None
        best_dist = 1e9
        for idx, cl in enumerate(base_clusters):
            x0, y0, x1, y1 = bbox_of(cl)
            dx = max(0.0, x0 - d.cx, d.cx - x1)
            dy = max(0.0, y0 - d.cy, d.cy - y1)
            comb_w = max(x1, d.x + d.w) - min(x0, d.x)
            if dx <= 2.5 and dy <= 9.0 and comb_w <= 28:
                dist = dx * 2.5 + dy
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        if best_idx is not None:
            base_clusters[best_idx].append(d)
        else:
            if d.area >= 14:
                results.append(("dot", [d]))

    for cl in base_clusters:
        results.append(("glyph", cl))

    return results


def segment_page(
    img_path: Path,
    out_dir: Path,
    page_num: int = 1,
    ink_thresh: int = 74,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    if crops_dir.exists():
        for p in crops_dir.glob("*.png"):
            p.unlink()
    crops_dir.mkdir(parents=True, exist_ok=True)

    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, f"Could not load {img_path}"
    h, w = gray.shape

    filled_sheet, eroded_sheet = compute_page_mask(gray)
    ink, _ = extract_ink_mask(gray, filled_sheet, eroded_sheet, ink_thresh=ink_thresh)
    bands = detect_text_lines(ink)
    glyph_ink, bar_ink = detach_underlines(ink)

    print(f"Detected {len(bands)} text lines: {bands}")
    last_y0, last_peak, last_y1 = bands[-1]

    raw_bars: List[Component] = []
    num_b, lab_b, st_b, cent_b = cv2.connectedComponentsWithStats(bar_ink, connectivity=8)
    for i in range(1, num_b):
        area = int(st_b[i, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        x = int(st_b[i, cv2.CC_STAT_LEFT])
        y = int(st_b[i, cv2.CC_STAT_TOP])
        cw = int(st_b[i, cv2.CC_STAT_WIDTH])
        ch = int(st_b[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cent_b[i, 0]), float(cent_b[i, 1])
        if y > last_y1 + 6:
            continue
        sub = ((lab_b[y : y + ch, x : x + cw] == i).astype(np.uint8)) * 255
        raw_bars.append(Component(9000 + i, x, y, cw, ch, area, cx, cy, sub, kind="underline"))

    def is_below_a_bar(x: int, y: int, cw: int, ch: int) -> bool:
        for b in raw_bars:
            if x_overlap((b.x - 4, b.x + b.w + 4), (x, x + cw)) > 0:
                if -2 <= (y - (b.y + b.h)) <= 14:
                    return True
        return False

    raw_comps: List[Component] = list(raw_bars)
    num_l, lab, st, cent = cv2.connectedComponentsWithStats(glyph_ink, connectivity=8)
    for i in range(1, num_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        x = int(st[i, cv2.CC_STAT_LEFT])
        y = int(st[i, cv2.CC_STAT_TOP])
        cw = int(st[i, cv2.CC_STAT_WIDTH])
        ch = int(st[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cent[i, 0]), float(cent[i, 1])

        if y > last_peak + 14 and not is_below_a_bar(x, y, cw, ch):
            continue

        sub = ((lab[y : y + ch, x : x + cw] == i).astype(np.uint8)) * 255
        comp = Component(i, x, y, cw, ch, area, cx, cy, sub, kind="glyph")
        for piece in split_cross_line_component(comp, bands):
            raw_comps.extend(split_touching_horizontal(piece))

    line_comps: List[List[Component]] = [[] for _ in bands]
    for c in raw_comps:
        best_line = None
        best_dist = 1e9
        for li, (y0, p, y1) in enumerate(bands):
            if y0 <= c.cy <= y1:
                best_line = li
                break
            d = abs(c.cy - p)
            if d < best_dist:
                best_dist = d
                best_line = li
        if best_line is not None and abs(c.cy - bands[best_line][1]) <= 32:
            line_comps[best_line].append(c)

    glyphs: List[GlyphRecord] = []
    for li, comps in enumerate(line_comps):
        grouped = group_line_components(comps)
        cluster_boxes = []
        for kind, cl in grouped:
            x0, y0, x1, y1 = bbox_of(cl)
            area = sum(c.area for c in cl)
            if kind == "glyph" and area < 12 and (x1 - x0) <= 5 and (y1 - y0) <= 5:
                continue
            cluster_boxes.append((x0, y0, x1, y1, area, kind, cl))

        # Sort right-to-left (Rohonc Codex reading order)
        cluster_boxes.sort(key=lambda b: -(b[0] + b[2]) / 2.0)
        n_line = len(cluster_boxes)
        for rtl_idx, (x0, y0, x1, y1, area, kind, cl) in enumerate(cluster_boxes, start=1):
            ltr_idx = n_line - rtl_idx + 1
            gw, gh = x1 - x0, y1 - y0
            gid = f"P{page_num:03d}_L{li+1:02d}_R{rtl_idx:02d}"

            pad = 3
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
            crop_gray = gray[cy0:cy1, cx0:cx1]
            crop_name = f"{gid}.png"
            cv2.imwrite(str(crops_dir / crop_name), crop_gray)

            glyphs.append(
                GlyphRecord(
                    glyph_id=gid,
                    page=page_num,
                    line=li + 1,
                    col_rtl=rtl_idx,
                    col_ltr=ltr_idx,
                    x=x0,
                    y=y0,
                    w=gw,
                    h=gh,
                    area=area,
                    ink_ratio=round(area / max(1, gw * gh), 3),
                    aspect_ratio=round(gw / max(1, gh), 3),
                    n_components=len(cl),
                    kind=kind,
                    crop_file=f"crops/{crop_name}",
                )
            )

    # Render high-res (3x) annotated overlay for visual QA
    scale = 3
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(vis, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    palette = [
        (220, 60, 60),
        (40, 150, 220),
        (40, 175, 80),
        (180, 70, 200),
        (220, 140, 20),
    ]
    for g in glyphs:
        col = palette[(g.line - 1) % len(palette)]
        if g.kind in ("underline", "ornament"):
            col = (0, 200, 220)
        elif g.kind == "dot_cluster":
            col = (255, 80, 180)
        x0, y0 = g.x * scale, g.y * scale
        x1, y1 = (g.x + g.w) * scale, (g.y + g.h) * scale
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
        cv2.putText(
            vis,
            f"{g.col_rtl}",
            (x0 + 1, max(12, y0 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            col,
            1,
            cv2.LINE_AA,
        )

    for li, (y0, p, y1) in enumerate(bands):
        col = palette[li % len(palette)]
        cv2.putText(
            vis,
            f"L{li+1}",
            (10, p * scale),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            col,
            2,
            cv2.LINE_AA,
        )

    overlay_path = out_dir / f"page_{page_num:03d}_annotated.png"
    cv2.imwrite(str(overlay_path), vis)

    print(f"Total glyphs extracted: {len(glyphs)}")
    for li in range(len(bands)):
        lg = [g for g in glyphs if g.line == li + 1]
        special = [f"R{g.col_rtl}:{g.kind}" for g in lg if g.kind != "glyph"]
        wide = [f"R{g.col_rtl}({g.w}x{g.h})" for g in lg if g.w >= 28 and g.kind == "glyph"]
        print(f"  Line {li+1:2d}: {len(lg):2d} items | wide={wide} | special={special}")

    meta = {
        "page": page_num,
        "image_width": w,
        "image_height": h,
        "num_lines": len(bands),
        "num_glyphs": len(glyphs),
        "reading_order": "RTL (right-to-left, top-to-bottom)",
        "line_bands": [{"line": i + 1, "y0": b[0], "y_peak": b[1], "y1": b[2]} for i, b in enumerate(bands)],
        "glyphs": [asdict(g) for g in glyphs],
    }
    (out_dir / f"page_{page_num:03d}_glyphs.json").write_text(json.dumps(meta, indent=2))
    with open(out_dir / f"page_{page_num:03d}_glyphs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(glyphs[0]).keys()))
        writer.writeheader()
        for g in glyphs:
            writer.writerow(asdict(g))

    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("/home/antigravity/rohonc-codex/output/page_001_raw.png"))
    parser.add_argument("--out", type=Path, default=Path("/home/antigravity/rohonc-codex/output/page_001"))
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--thresh", type=int, default=74)
    args = parser.parse_args()
    segment_page(args.image, args.out, args.page, args.thresh)
