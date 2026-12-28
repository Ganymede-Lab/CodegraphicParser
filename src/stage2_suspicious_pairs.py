"""Post-segmentation suspicious-pair auditor: detects remaining tight-gap / overlapping
high-PMI adjacent RTL pairs across all 447 folios and renders a visual contact sheet
so a human reviewer can decide between split multi-part signs vs. true bigrams."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def run_suspicious_audit(top_n: int = 12) -> None:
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
    side = json.loads((stage2 / "corpus_sidecar.json").read_text())
    side_by_line = defaultdict(list)
    for s in side:
        if s.get("canonical_id") in ("DOT_CLUSTER", "DOT_C", "ORNAM", "ILLUS"):
            side_by_line[(s["pdf_page"], s["side"], s["line_idx"])].append((s["x"], s["x"] + s["w"]))

    by_line = defaultdict(list)
    for t in toks:
        by_line[(t["pdf_page"], t["side"], t["line_idx"])].append(t)

    pair_gaps = defaultdict(list)
    pair_examples = defaultdict(list)
    prev_c, next_c = Counter(), Counter()
    total_bi = 0

    for key, row in by_line.items():
        row = sorted(row, key=lambda x: x["rtl_idx"])
        for i in range(len(row) - 1):
            a, b = row[i], row[i + 1]
            if a["review_confidence"] == "needs_human" or b["review_confidence"] == "needs_human":
                continue
            if b["rtl_idx"] != a["rtl_idx"] + 1:
                continue
            dx = a["x"] - (b["x"] + b["w"])
            # Break adjacency across wide gaps (> 14px) or intervening sidecar ornaments/dot-clusters
            if dx > 14:
                continue
            if any((b["x"] + b["w"] - 2) <= (sx0 + sx1) / 2.0 <= (a["x"] + 2) for sx0, sx1 in side_by_line.get(key, [])):
                continue
            p = (a["canonical_id"], b["canonical_id"])
            comb_w = max(a["x"] + a["w"], b["x"] + b["w"]) - min(a["x"], b["x"])
            pair_gaps[p].append((dx, comb_w))
            if len(pair_examples[p]) < 5:
                pair_examples[p].append((a, b, dx))
            prev_c[a["canonical_id"]] += 1
            next_c[b["canonical_id"]] += 1
            total_bi += 1

    # Flag suspicious pairs: n >= 10, PMI >= 1.2, and tight/negative median gap (med_dx <= 1.5px)
    candidates = []
    for p, vals in pair_gaps.items():
        n = len(vals)
        if n < 10:
            continue
        dxs = [v[0] for v in vals]
        cws = [v[1] for v in vals]
        med_dx = float(np.median(dxs))
        med_cw = float(np.median(cws))
        p_ab = n / total_bi
        pmi = math.log2(p_ab / max(1e-12, (prev_c[p[0]] / total_bi) * (next_c[p[1]] / total_bi)))

        if med_dx <= 1.5 and pmi >= 1.0:
            if med_dx <= -3.0:
                cat = "overhanging/nested"
            elif med_cw <= 24.0:
                cat = "possible_split_sign"
            elif p[0] == p[1]:
                cat = "doubled_sign_or_pair"
            else:
                cat = "tight_collocation"
            # Rank by suspicion score (strong PMI + tighter gap + narrower combined width)
            susp_score = pmi - 0.35 * med_dx + (0.6 if med_cw <= 24 else 0.0)
            candidates.append(
                {
                    "pair_rtl": f"{p[0]} -> {p[1]}",
                    "right_prev": p[0],
                    "left_next": p[1],
                    "count": n,
                    "median_dx_px": round(med_dx, 1),
                    "p25_dx_px": round(float(np.percentile(dxs, 25)), 1),
                    "p75_dx_px": round(float(np.percentile(dxs, 75)), 1),
                    "median_comb_w_px": round(med_cw, 1),
                    "pmi_bits": round(pmi, 3),
                    "category": cat,
                    "suspicion_score": round(susp_score, 3),
                }
            )

    candidates.sort(key=lambda r: -r["suspicion_score"])
    (stage2 / "suspicious_pairs_review.json").write_text(json.dumps(candidates, indent=2))
    if candidates:
        with open(stage2 / "suspicious_pairs_review.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(candidates[0].keys()))
            w.writeheader()
            w.writerows(candidates)

    print(f"Found {len(candidates)} remaining tight-gap (med_dx<=1.5, PMI>=1.0, n>=10) pairs:")
    for c in candidates[:15]:
        print(
            f"  {c['pair_rtl']:12s} n={c['count']:3d} dx={c['median_dx_px']:+4.1f}px "
            f"cw={c['median_comb_w_px']:4.1f}px PMI={c['pmi_bits']:+5.2f} [{c['category']}]"
        )

    # Render crisp visual contact sheet of the top candidates
    img_cache: Dict[Tuple[int, str], np.ndarray] = {}

    def load_norm(pdf_page: int, side: str) -> np.ndarray:
        k = (pdf_page, side)
        if k not in img_cache:
            if pdf_page == 2:
                g = cv2.imread("/home/antigravity/rohonc-codex/output/page_001_raw.png", cv2.IMREAD_GRAYSCALE)
            else:
                g_full = cv2.imread(str(file_map[k]), cv2.IMREAD_GRAYSCALE)
                sc = 543 / g_full.shape[0]
                g = cv2.resize(g_full, (int(round(g_full.shape[1] * sc)), 543), interpolation=cv2.INTER_AREA)
            img_cache[k] = g
        return img_cache[k]

    show = candidates[:top_n]
    rows_img = []
    header = np.full((52, 980, 3), (28, 33, 44), dtype=np.uint8)
    cv2.putText(
        header,
        "Rohonc Codex — Remaining Tight-Gap / High-PMI Pairs for Human Spot-Check (Post-(·)-Merge)",
        (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 252), 1, cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "RTL reading order: GREEN box = right/first token, ORANGE box = left/second token | Ranked by split suspicion (PMI + tight dx)",
        (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (175, 188, 208), 1, cv2.LINE_AA,
    )
    rows_img.append(header)

    for c in show:
        p = (c["right_prev"], c["left_next"])
        ex_list = pair_examples[p]
        rc = np.full((122, 980, 3), 248, dtype=np.uint8)
        cat_col = (190, 40, 40) if c["category"] == "possible_split_sign" else ((180, 110, 10) if c["category"] == "overhanging/nested" else (40, 90, 170))
        cv2.putText(rc, c["pair_rtl"], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 30, 50), 2, cv2.LINE_AA)
        cv2.putText(rc, f"[{c['category']}]", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.38, cat_col, 1, cv2.LINE_AA)
        cv2.putText(rc, f"n={c['count']}  PMI={c['pmi_bits']:+.2f}", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (50, 60, 75), 1, cv2.LINE_AA)
        cv2.putText(rc, f"dx={c['median_dx_px']:+.1f}px  cw={c['median_comb_w_px']:.0f}px", (12, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (85, 95, 110), 1, cv2.LINE_AA)

        for idx, (a, b, dx) in enumerate(ex_list):
            g = load_norm(a["pdf_page"], a["side"])
            x0 = max(0, min(a["x"], b["x"]) - 8)
            x1 = min(g.shape[1], max(a["x"] + a["w"], b["x"] + b["w"]) + 8)
            y0 = max(0, min(a["y"], b["y"]) - 5)
            y1 = min(g.shape[0], max(a["y"] + a["h"], b["y"] + b["h"]) + 5)
            crop = cv2.cvtColor(g[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            cv2.rectangle(crop, (a["x"] - x0, a["y"] - y0), (a["x"] + a["w"] - x0, a["y"] + a["h"] - y0), (40, 190, 60), 1)
            cv2.rectangle(crop, (b["x"] - x0, b["y"] - y0), (b["x"] + b["w"] - x0, b["y"] + b["h"] - y0), (20, 140, 240), 1)
            sc = min(3.0, 134 / max(1, crop.shape[1]), 78 / max(1, crop.shape[0]))
            nw, nh = max(1, int(round(crop.shape[1] * sc))), max(1, int(round(crop.shape[0] * sc)))
            big = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
            ox = 212 + idx * 152
            cv2.rectangle(rc, (ox, 24), (ox + 144, 112), (255, 255, 255), -1)
            cv2.rectangle(rc, (ox, 24), (ox + 144, 112), (210, 215, 225), 1)
            rc[28 : 28 + nh, ox + (144 - nw) // 2 : ox + (144 - nw) // 2 + nw] = big
            cv2.putText(rc, f"{a['folio_guess']} L{a['line_idx']} dx={dx:+d}", (ox + 4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 70, 90), 1, cv2.LINE_AA)

        cv2.line(rc, (0, 121), (980, 121), (215, 220, 228), 1)
        rows_img.append(rc)

    sheet_path = stage2 / "suspicious_pairs_review.png"
    cv2.imwrite(str(sheet_path), np.vstack(rows_img))
    print(f"Saved human review contact sheet: {sheet_path}")


if __name__ == "__main__":
    run_suspicious_audit()
