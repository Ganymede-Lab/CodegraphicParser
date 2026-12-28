"""Stage 1 diagnostic audit sheet for Folio 1r wide crops using wide_split_guard:
visualizes [0.25*W, 0.75*W] interior margin guard, cc=1 closed-knot protection,
and explicit child similarity (sim in [0,1]) + distance (dist = 1 - sim) scores."""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

from src.segment_page import compute_page_mask, extract_ink_mask
from src.stage1_resolve import compute_glyph_embedding
from src.wide_split_guard import evaluate_wide_split


def inspect_wide_crops() -> None:
    out_dir = Path("/home/antigravity/rohonc-codex/output/page_001")
    meta = json.loads((out_dir / "page_001_glyphs.json").read_text())
    gray = cv2.imread("/home/antigravity/rohonc-codex/output/page_001_raw.png", cv2.IMREAD_GRAYSCALE)
    filled, eroded = compute_page_mask(gray)
    ink, _ = extract_ink_mask(gray, filled, eroded, ink_thresh=74)

    ex = np.load("/home/antigravity/rohonc-codex/output/stage1/exemplars.npz", allow_pickle=False)
    cids, smat, hmat, asps = ex["cids"], ex["stroke_centroids"], ex["hog_centroids"], ex["log_aspects"]

    def match_subcrop(sub_g: np.ndarray, sub_i: np.ndarray):
        ys, xs = np.where(sub_i > 0)
        if len(xs) == 0:
            return "NONE", 0.0, 1.0
        cg = sub_g[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        sh, sw = cg.shape
        sv, hv, la = compute_glyph_embedding(cg, sw, sh)
        sim_s = np.clip(smat @ sv, -1.0, 1.0)
        sim_h = np.clip(hmat @ hv, -1.0, 1.0)
        d_asp = np.abs(asps - la)
        dists = 0.55 * (1.0 - sim_s) + 0.35 * (1.0 - sim_h) + 0.10 * d_asp
        bi = int(np.argmin(dists))
        d = float(dists[bi])
        sim = float(max(0.0, 1.0 - d))
        return str(cids[bi]), round(sim, 3), round(d, 3)

    target_ids = [
        "P001_L03_R06", "P001_L03_R09", "P001_L05_R03", "P001_L05_R13",
        "P001_L04_R18", "P001_L06_R03",
        "P001_L06_R08", "P001_L06_R13", "P001_L07_R19", "P001_L08_R03", "P001_L08_R08",
        "P001_L09_R03", "P001_L11_R12", "P001_L11_R13",
    ]
    by_id = {g["glyph_id"]: g for g in meta["glyphs"]}
    panels = []

    for gid in target_ids:
        g = by_id[gid]
        x, y, w, h = g["x"], g["y"], g["w"], g["h"]
        cg = gray[y : y + h, x : x + w]
        ci = ink[y : y + h, x : x + w]
        col_proj = (ci > 0).sum(axis=0)

        dec = evaluate_wide_split(
            cg, ci, match_fn=match_subcrop,
            min_margin_frac=0.25, max_margin_frac=0.75,
            min_child_sim=0.65, max_child_dist=0.35,
            human_flag=False,
        )
        print(f"{gid} ({w}x{h}) cc={dec.cc_count} knot={dec.has_closed_loop} allow={dec.allow_split} | {dec.reason}")

        panel = np.full((220, 480, 3), 248, dtype=np.uint8)
        status_col = (20, 130, 50) if not dec.allow_split else (180, 100, 10)
        tag = "PROTECTED" if not dec.allow_split else "SPLIT"
        cv2.putText(
            panel,
            f"[{tag}] {gid} ({w}x{h}) cc={dec.cc_count}{' KNOT' if dec.has_closed_loop else ''}",
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, status_col, 1, cv2.LINE_AA,
        )
        cv2.putText(panel, dec.reason[:68], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 70, 90), 1, cv2.LINE_AA)

        sc = max(2, min(4, int(195 / max(w, 1)), int(70 / max(h, 1))))
        zg = cv2.resize(cv2.cvtColor(cg, cv2.COLOR_GRAY2BGR), (w * sc, h * sc), interpolation=cv2.INTER_NEAREST)
        zi = cv2.resize(cv2.cvtColor(255 - ci, cv2.COLOR_GRAY2BGR), (w * sc, h * sc), interpolation=cv2.INTER_NEAREST)

        # Draw [0.25*W, 0.75*W] interior margin guides in green dashed lines
        x_lo, x_hi = int(round(0.25 * w)) * sc, int(round(0.75 * w)) * sc
        for yy in range(0, h * sc, 6):
            cv2.line(zi, (x_lo, yy), (x_lo, min(h * sc - 1, yy + 3)), (40, 170, 60), 1)
            cv2.line(zi, (x_hi, yy), (x_hi, min(h * sc - 1, yy + 3)), (40, 170, 60), 1)
        if dec.cut_x is not None:
            cx_s = dec.cut_x * sc
            c_col = (0, 0, 220) if not dec.allow_split else (0, 150, 255)
            cv2.line(zi, (cx_s, 0), (cx_s, h * sc - 1), c_col, 1)

        panel[46 : 46 + h * sc, 10 : 10 + w * sc] = zg
        panel[46 : 46 + h * sc, 240 : 240 + w * sc] = zi

        # Vertical projection plot with shaded outer forbidden margins [0, 0.25W) & (0.75W, W]
        py0, py1 = 204, 148
        max_p = max(1, int(col_proj.max()))
        cv2.rectangle(panel, (10, py1), (10 + w * sc, py0), (235, 242, 238), -1)
        cv2.rectangle(panel, (10, py1), (10 + x_lo, py0), (235, 224, 224), -1)
        cv2.rectangle(panel, (10 + x_hi, py1), (10 + w * sc, py0), (235, 224, 224), -1)
        for xi in range(w):
            bh = int((col_proj[xi] / max_p) * (py0 - py1))
            cv2.rectangle(panel, (10 + xi * sc, py0 - bh), (10 + (xi + 1) * sc - 1, py0), (60, 90, 160), -1)
        cv2.line(panel, (10 + x_lo, py1), (10 + x_lo, py0), (40, 160, 60), 1)
        cv2.line(panel, (10 + x_hi, py1), (10 + x_hi, py0), (40, 160, 60), 1)
        if dec.cut_x is not None:
            cv2.line(panel, (10 + dec.cut_x * sc, py1), (10 + dec.cut_x * sc, py0), (0, 0, 220), 1)
            cv2.putText(
                panel, f"x={dec.cut_x} ({dec.cut_frac:.2f}W)",
                (min(360, 10 + dec.cut_x * sc + 3), py1 + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 210), 1,
            )

        panels.append(panel)

    if len(panels) % 2 == 1:
        panels.append(np.full((220, 480, 3), 248, dtype=np.uint8))
    rows = [np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)]
    grid = np.vstack(rows)
    diag_path = Path("/home/antigravity/rohonc-codex/output/stage1/wide_crops_audit_sheet.png")
    cv2.imwrite(str(diag_path), grid)
    print(f"Saved updated {diag_path} ({grid.shape})")


if __name__ == "__main__":
    inspect_wide_crops()
