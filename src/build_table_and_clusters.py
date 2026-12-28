"""Compute preliminary visual shape clusters and render a visual character table (contact sheet)
for Rohonc Codex Page 1 isolated glyphs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def normalize_glyph_mask(crop_gray: np.ndarray, size: int = 28) -> np.ndarray:
    """Create a centered, aspect-preserving normalized ink vector for shape comparison."""
    bg = float(np.percentile(crop_gray, 85))
    dark = np.clip(bg - crop_gray.astype(np.float32), 0, 255)
    if dark.max() > 0:
        dark = dark / dark.max()
    dark = np.where(dark >= 0.42, 1.0, 0.0).astype(np.float32)

    h, w = dark.shape
    scale = (size - 4) / max(h, w, 1)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(dark, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.float32)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.5)
    norm = float(np.linalg.norm(canvas))
    if norm > 1e-6:
        canvas /= norm
    return canvas.ravel()


def cluster_glyphs(meta: Dict, out_dir: Path, dist_threshold: float = 0.30) -> Dict:
    glyphs = meta["glyphs"]
    glyph_indices = [i for i, g in enumerate(glyphs) if g["kind"] == "glyph"]

    vecs = []
    aspects = []
    for idx in glyph_indices:
        g = glyphs[idx]
        crop = cv2.imread(str(out_dir / g["crop_file"]), cv2.IMREAD_GRAYSCALE)
        ch, cw = crop.shape
        if ch > 8 and cw > 8:
            crop = crop[2 : ch - 2, 2 : cw - 2]
        vecs.append(normalize_glyph_mask(crop, size=28))
        aspects.append(np.log(max(0.15, g["aspect_ratio"])))

    V = np.vstack(vecs)
    A = np.array(aspects)
    sim = np.clip(V @ V.T, -1.0, 1.0)
    cos_dist = 1.0 - sim
    aspect_diff = np.abs(A[:, None] - A[None, :])
    dist = np.clip(cos_dist + 0.18 * aspect_diff, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    Z = linkage(squareform(dist, checks=False), method="complete")
    raw_labels = fcluster(Z, t=dist_threshold, criterion="distance")

    # Sort cluster IDs by descending frequency so G01 is the most common recurring shape
    counts: Dict[int, int] = {}
    for lab in raw_labels:
        counts[int(lab)] = counts.get(int(lab), 0) + 1
    ordered = sorted(counts.keys(), key=lambda k: (-counts[k], k))
    remap = {old: f"G{new_i:02d}" for new_i, old in enumerate(ordered, start=1)}

    for g in glyphs:
        if g["kind"] != "glyph":
            g["shape_group"] = g["kind"].upper()
            g["group_freq"] = sum(1 for x in glyphs if x["kind"] == g["kind"])
        else:
            g["shape_group"] = ""
            g["group_freq"] = 1

    for idx, lab in zip(glyph_indices, raw_labels):
        gid = remap[int(lab)]
        glyphs[idx]["shape_group"] = gid
        glyphs[idx]["group_freq"] = counts[int(lab)]

    # Print summary of top recurring shape groups
    recurring = [(remap[k], counts[k]) for k in ordered if counts[k] >= 2]
    print(f"Preliminary shape clusters: {len(ordered)} groups among {len(glyph_indices)} glyphs ({len(recurring)} recurring >=2x)")
    print("Top recurring groups:", recurring[:15])
    return meta


def render_contact_sheet(meta: Dict, out_dir: Path) -> Path:
    """Render a clean, readable visual character table organized by line (RTL reading order)."""
    glyphs = meta["glyphs"]
    num_lines = meta["num_lines"]
    by_line: List[List[Dict]] = [[] for _ in range(num_lines)]
    for g in glyphs:
        by_line[g["line"] - 1].append(g)

    max_cols = max(len(row) for row in by_line)
    cell_w, cell_h = 84, 96
    left_margin = 92
    top_header = 64
    pad_bottom = 24

    W = left_margin + max_cols * cell_w + 16
    H = top_header + num_lines * cell_h + pad_bottom
    sheet = np.full((H, W, 3), 248, dtype=np.uint8)

    # Header bar
    cv2.rectangle(sheet, (0, 0), (W, top_header), (28, 33, 44), -1)
    cv2.putText(
        sheet,
        f"Rohonc Codex — Page 1 (Folio 1r) Isolated Character Table ({len(glyphs)} elements, 11 lines, RTL index R1..Rn)",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (242, 245, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Columns read Left-to-Right in table order by RTL reading position: R1 = first character on right edge of manuscript line",
        (16, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 182, 200),
        1,
        cv2.LINE_AA,
    )

    for li, row in enumerate(by_line):
        y_top = top_header + li * cell_h
        # Alternating subtle row background
        bg_col = (248, 249, 251) if li % 2 == 0 else (239, 242, 247)
        cv2.rectangle(sheet, (0, y_top), (W, y_top + cell_h), bg_col, -1)
        cv2.line(sheet, (0, y_top), (W, y_top), (215, 220, 228), 1)

        # Line label cell
        cv2.putText(sheet, f"Line {li+1:02d}", (12, y_top + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 41, 59), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"{len(row)} items", (12, y_top + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 116, 139), 1, cv2.LINE_AA)

        for ci, g in enumerate(row):
            x_left = left_margin + ci * cell_w
            # Card box
            card_border = (205, 213, 225)
            if g["kind"] in ("underline", "ornament"):
                card_border = (14, 165, 233)
            elif g["kind"] == "dot_cluster":
                card_border = (192, 60, 160)
            cv2.rectangle(sheet, (x_left + 3, y_top + 4), (x_left + cell_w - 3, y_top + cell_h - 4), (255, 255, 255), -1)
            cv2.rectangle(sheet, (x_left + 3, y_top + 4), (x_left + cell_w - 3, y_top + cell_h - 4), card_border, 1)

            # Top metadata: R index + shape group
            cv2.putText(sheet, f"R{g['col_rtl']:02d}", (x_left + 7, y_top + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (30, 41, 59), 1, cv2.LINE_AA)
            grp = g.get("shape_group", "")
            grp_col = (37, 99, 235) if g.get("group_freq", 1) >= 2 and g["kind"] == "glyph" else (148, 163, 184)
            cv2.putText(sheet, grp[:5], (x_left + 44, y_top + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.34, grp_col, 1, cv2.LINE_AA)

            # Paste scaled glyph crop centered in the middle box (72x56)
            crop = cv2.imread(str(out_dir / g["crop_file"]), cv2.IMREAD_COLOR)
            if crop is not None:
                ch, cw = crop.shape[:2]
                box_w, box_h = 70, 54
                scale = min(box_w / max(cw, 1), box_h / max(ch, 1), 2.4)
                nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
                resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST if scale >= 1.5 else cv2.INTER_AREA)
                px = x_left + (cell_w - nw) // 2
                py = y_top + 22 + (box_h - nh) // 2
                sheet[py : py + nh, px : px + nw] = resized

            # Bottom caption: dimensions
            cv2.putText(
                sheet,
                f"{g['w']}x{g['h']}",
                (x_left + 8, y_top + cell_h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (100, 116, 139),
                1,
                cv2.LINE_AA,
            )

    table_path = out_dir / "page_001_table.png"
    cv2.imwrite(str(table_path), sheet)
    print(f"Saved contact sheet table to {table_path} ({W}x{H})")
    return table_path


def main() -> None:
    out_dir = Path("/home/antigravity/rohonc-codex/output/page_001")
    json_path = out_dir / "page_001_glyphs.json"
    meta = json.loads(json_path.read_text())

    meta = cluster_glyphs(meta, out_dir, dist_threshold=0.30)
    json_path.write_text(json.dumps(meta, indent=2))

    # Rewrite CSV with shape_group and group_freq columns
    csv_path = out_dir / "page_001_glyphs.csv"
    fieldnames = list(meta["glyphs"][0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for g in meta["glyphs"]:
            writer.writerow(g)
    print(f"Updated {csv_path} and {json_path}")

    render_contact_sheet(meta, out_dir)


if __name__ == "__main__":
    main()
