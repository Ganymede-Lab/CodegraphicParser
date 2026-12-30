"""Generate lazy-loaded per-folio WebP images and compact JSON token files under
docs/folios/ so the GitHub Pages Folio Workbench can flip page-by-page through
all 447 folios of the Rohonc Codex with ~28 KB per page flip."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image


def build_folio_assets() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    stage1 = root / "output/stage1"
    stage2 = root / "output/stage2"
    out_root = root / "docs/folios"
    img_dir = out_root / "img"
    data_dir = out_root / "data"
    img_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((stage2 / "spreads_manifest.json").read_text(encoding="utf-8"))
    folio_summary = json.loads((stage2 / "folio_summary.json").read_text(encoding="utf-8"))
    tokens = json.loads((stage2 / "corpus_tokens.json").read_text(encoding="utf-8"))
    sidecar = json.loads((stage2 / "corpus_sidecar.json").read_text(encoding="utf-8"))
    sign_catalog = json.loads((stage1 / "sign_catalog.json").read_text(encoding="utf-8"))

    file_map = {}
    for r in manifest["records"]:
        if r["is_spread"]:
            file_map[(r["pdf_page"], "L")] = stage2 / r["left_file"]
            file_map[(r["pdf_page"], "R")] = stage2 / r["right_file"]
        else:
            file_map[(r["pdf_page"], "R" if r["pdf_page"] == 2 else "S")] = stage2 / r["right_file"]

    toks_by_folio = defaultdict(list)
    for t in tokens:
        toks_by_folio[t["folio_guess"]].append(
            {
                "id": t["raw_id"],
                "cid": t["canonical_id"],
                "cls": t["token_class"],
                "conf": t["review_confidence"],
                "mode": t["resolution_mode"],
                "line": int(t["line_idx"]),
                "rtl": int(t["rtl_idx"]),
                "x": int(t["x"]),
                "y": int(t["y"]),
                "w": int(t["w"]),
                "h": int(t["h"]),
                "area": int(t["area"]),
                "dist": round(float(t.get("match_dist", 0.0)), 3) if t.get("match_dist") is not None else None,
            }
        )

    side_by_folio = defaultdict(list)
    for s in sidecar:
        side_by_folio[s["folio_guess"]].append(
            {
                "id": s["raw_id"],
                "cid": s["canonical_id"],
                "cls": s["token_class"],
                "conf": "sidecar",
                "mode": s.get("resolution_mode", "QUARANTINE"),
                "line": int(s.get("line_idx", 0)),
                "rtl": int(s.get("rtl_idx", 0)),
                "x": int(s["x"]),
                "y": int(s["y"]),
                "w": int(s["w"]),
                "h": int(s["h"]),
                "area": int(s.get("area", 0)),
                "dist": None,
            }
        )

    manifest_entries = []
    total_img_bytes = 0
    total_json_bytes = 0

    for fs in folio_summary:
        fol = fs["folio_guess"]
        pp = int(fs["pdf_page"])
        sd = fs["side"]

        webp_path = img_dir / f"{fol}.webp"
        if webp_path.exists():
            with Image.open(webp_path) as im_w:
                w, h = im_w.size
        elif pp == 2:
            g_norm = cv2.imread(str(root / "output/page_001_raw.png"), cv2.IMREAD_GRAYSCALE)
            h, w = g_norm.shape
            Image.fromarray(g_norm).save(webp_path, format="WEBP", quality=75)
        else:
            g_full = cv2.imread(str(file_map[(pp, sd)]), cv2.IMREAD_GRAYSCALE)
            sc = 543.0 / max(1, g_full.shape[0])
            g_norm = cv2.resize(g_full, (int(round(g_full.shape[1] * sc)), 543), interpolation=cv2.INTER_AREA)
            h, w = g_norm.shape
            Image.fromarray(g_norm).save(webp_path, format="WEBP", quality=75)
        total_img_bytes += webp_path.stat().st_size

        ftoks = toks_by_folio.get(fol, [])
        fside = side_by_folio.get(fol, [])
        ftoks.sort(key=lambda r: (r["line"], r["rtl"]))
        fside.sort(key=lambda r: (r["line"], r["y"], -r["x"]))

        payload = {
            "folio": fol,
            "pdf_page": pp,
            "side": sd,
            "w": int(w),
            "h": int(h),
            "tokens": ftoks,
            "sidecar": fside,
        }
        jpath = data_dir / f"{fol}.json"
        jstr = json.dumps(payload, separators=(",", ":"))
        jpath.write_text(jstr, encoding="utf-8")
        total_json_bytes += len(jstr.encode("utf-8"))

        manifest_entries.append(
            {
                "folio": fol,
                "pdf_page": pp,
                "side": sd,
                "w": int(w),
                "h": int(h),
                "lines": int(fs.get("lines", 0)),
                "tokens": len(ftoks),
                "confirmed": int(fs.get("confirmed", 0)),
                "needs_human": int(fs.get("needs_human", 0)),
                "sidecar": len(fside),
            }
        )

    compact_cat = {
        cid: {
            "short_name": m.get("short_name", cid),
            "description": m.get("description", ""),
        }
        for cid, m in sign_catalog.items()
    }
    manifest_out = {
        "total_folios": len(manifest_entries),
        "folios": manifest_entries,
        "sign_catalog": compact_cat,
    }
    mpath = out_root / "manifest.json"
    mpath.write_text(json.dumps(manifest_out, separators=(",", ":")), encoding="utf-8")

    # Build compact per-sign occurrence indexes under docs/folios/signs/{cid}.json
    # Schema: {"cid": "G17", "cols": ["fol","ln","rtl","x","y","w","h","c","d","prev","next","pos"], "rows": [[...], ...]}
    signs_dir = out_root / "signs"
    signs_dir.mkdir(parents=True, exist_ok=True)
    folio_order = {e["folio"]: i for i, e in enumerate(manifest_entries)}

    # Group tokens by line so we can attach exact RTL prev/next neighbor & line-initial/final flags
    by_line_all = defaultdict(list)
    for t in tokens:
        by_line_all[(t["folio_guess"], int(t["line_idx"]))].append(t)

    occ_by_cid = defaultdict(list)
    for (fol, ln), row in by_line_all.items():
        row.sort(key=lambda r: int(r["rtl_idx"]))
        max_rtl = int(row[-1]["rtl_idx"]) if row else 0
        f_ord = folio_order.get(fol, 9999)
        for idx_r, t in enumerate(row):
            if t.get("token_class") not in ("glyph", "ligature") or t.get("review_confidence") == "needs_human":
                continue
            cid = t["canonical_id"]
            prev_t = row[idx_r - 1] if idx_r > 0 else None
            next_t = row[idx_r + 1] if idx_r + 1 < len(row) else None
            prev_cid = ""
            if prev_t and int(t["rtl_idx"]) == int(prev_t["rtl_idx"]) + 1 and (int(prev_t["x"]) - (int(t["x"]) + int(t["w"]))) <= 14:
                prev_cid = prev_t["canonical_id"] if prev_t.get("review_confidence") != "needs_human" else "?"
            next_cid = ""
            if next_t and int(next_t["rtl_idx"]) == int(t["rtl_idx"]) + 1 and (int(t["x"]) - (int(next_t["x"]) + int(next_t["w"]))) <= 14:
                next_cid = next_t["canonical_id"] if next_t.get("review_confidence") != "needs_human" else "?"
            rtl_i = int(t["rtl_idx"])
            is_init = rtl_i == 1
            is_fin = rtl_i == max_rtl
            pos_flag = "B" if (is_init and is_fin) else ("I" if is_init else ("F" if is_fin else ""))
            conf_c = "h" if t.get("review_confidence") == "high" else "m"
            dist_v = round(float(t.get("match_dist", 0.0)), 3) if t.get("match_dist") is not None else 0.0
            occ_by_cid[cid].append((
                f_ord,
                ln,
                rtl_i,
                [
                    fol,
                    ln,
                    rtl_i,
                    int(t["x"]),
                    int(t["y"]),
                    int(t["w"]),
                    int(t["h"]),
                    conf_c,
                    dist_v,
                    prev_cid,
                    next_cid,
                    pos_flag,
                    t["raw_id"],
                ],
            ))

    total_sign_bytes = 0
    for cid in sorted(set(sign_catalog.keys()) | set(occ_by_cid.keys())):
        rows_sorted = [r[3] for r in sorted(occ_by_cid.get(cid, []), key=lambda x: (x[0], x[1], x[2]))]
        s_payload = {
            "cid": cid,
            "count": len(rows_sorted),
            "cols": ["fol", "ln", "rtl", "x", "y", "w", "h", "c", "d", "prev", "next", "pos", "id"],
            "rows": rows_sorted,
        }
        spath = signs_dir / f"{cid}.json"
        sstr = json.dumps(s_payload, separators=(",", ":"))
        spath.write_text(sstr, encoding="utf-8")
        total_sign_bytes += len(sstr.encode("utf-8"))

    print(
        f"Built {len(manifest_entries)} folio assets in {time.time() - t0:.1f}s | "
        f"WebP imgs: {total_img_bytes / (1024 * 1024):.2f} MB | "
        f"Folio JSONs: {total_json_bytes / (1024 * 1024):.2f} MB | "
        f"Sign indexes ({len(sign_catalog)}): {total_sign_bytes / (1024 * 1024):.2f} MB | "
        f"manifest.json: {mpath.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    build_folio_assets()
