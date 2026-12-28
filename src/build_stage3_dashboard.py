"""Bundle Stage 1 audit table, Stage 2 spread/corpus summary, Stage 3 statistics,
and Page 1 canonical exemplar thumbnails into the standalone interactive HTML dashboard."""

from __future__ import annotations

import base64
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def _build_sign_catalog_entries(
    base: Path,
    exemplar_thumbs: dict,
    stage3_stats: dict,
) -> list:
    """Combine persistent sign_catalog.json descriptions with live corpus counts,
    positional lifts, strict RTL neighbor bigrams, and clean sample folio references."""
    cat_path = base / "stage1/sign_catalog.json"
    meta_map = json.loads(cat_path.read_text(encoding="utf-8")) if cat_path.exists() else {}

    # Live stats from Full Corpus (Ligatures Atomic)
    main = stage3_stats.get("corpus_ligatures_kept", {})
    total_toks = max(1, int(main.get("tokens", 1)))
    pos_map = {
        r["canonical_id"]: r
        for r in main.get("positional", {}).get("all_glyph_lifts", [])
    }

    # Compute exact confirmed counts, top RTL neighbors (dx <= 14, no intervening sidecar),
    # and clean sample folio locations from corpus_tokens.json
    toks_path = base / "stage2/corpus_tokens.json"
    side_path = base / "stage2/corpus_sidecar.json"
    counts = Counter()
    prev_neighbors: dict[str, Counter] = defaultdict(Counter)
    next_neighbors: dict[str, Counter] = defaultdict(Counter)
    samples_by_cid: dict[str, list[str]] = defaultdict(list)
    seen_folio_by_cid: dict[str, set[str]] = defaultdict(set)

    if toks_path.exists():
        toks = json.loads(toks_path.read_text(encoding="utf-8"))
        side_spans = defaultdict(list)
        if side_path.exists():
            for s in json.loads(side_path.read_text(encoding="utf-8")):
                if s.get("line_idx", 0) > 0:
                    side_spans[(s["pdf_page"], s["side"], s["line_idx"])].append(
                        (s["x"], s["x"] + s["w"])
                    )

        by_line = defaultdict(list)
        for t in toks:
            if t.get("token_class") in ("glyph", "ligature") and t.get("review_confidence") != "needs_human":
                cid = t["canonical_id"]
                counts[cid] += 1
                by_line[(t["pdf_page"], t["side"], t["line_idx"])].append(t)
                fol = t.get("folio_guess", "")
                # Prefer high-confidence diverse folio examples (max 6)
                if len(samples_by_cid[cid]) < 6 and fol and fol not in seen_folio_by_cid[cid]:
                    if t.get("review_confidence") == "high" or len(samples_by_cid[cid]) < 2:
                        seen_folio_by_cid[cid].add(fol)
                        samples_by_cid[cid].append(f"{fol} L{t['line_idx']}")

        for key, row in by_line.items():
            row.sort(key=lambda x: x["rtl_idx"])
            spans = side_spans.get(key, [])
            for a, b in zip(row, row[1:]):
                if b["rtl_idx"] != a["rtl_idx"] + 1:
                    continue
                gap = a["x"] - (b["x"] + b["w"])
                if gap > 14:
                    continue
                x_lo, x_hi = b["x"] + b["w"], a["x"]
                if any(sx0 < x_hi and sx1 > x_lo for sx0, sx1 in spans):
                    continue
                ca, cb = a["canonical_id"], b["canonical_id"]
                next_neighbors[ca][cb] += 1
                prev_neighbors[cb][ca] += 1

    # Include every canonical ID present in exemplar_thumbs or meta_map
    all_cids = sorted(
        set(exemplar_thumbs.keys()) | set(meta_map.keys()) | set(counts.keys()),
        key=lambda cid: (-counts.get(cid, 0), cid),
    )

    entries = []
    for cid in all_cids:
        m = meta_map.get(cid, {})
        cnt = int(counts.get(cid, 0))
        pr = pos_map.get(cid, {})
        entries.append(
            {
                "canonical_id": cid,
                "short_name": m.get("short_name", cid),
                "description": m.get("description", "Canonical Rohonc Codex sign exemplar."),
                "keywords": m.get("keywords", cid),
                "status": m.get("status", "folio1r"),
                "token_class": m.get("token_class", "glyph"),
                "count": cnt,
                "pct": round(100.0 * cnt / total_toks, 2),
                "initial_lift": round(float(pr.get("initial_lift", 0.0)), 2) if pr else None,
                "final_lift": round(float(pr.get("final_lift", 0.0)), 2) if pr else None,
                "top_prev": [
                    {"cid": k, "count": v} for k, v in prev_neighbors[cid].most_common(4)
                ],
                "top_next": [
                    {"cid": k, "count": v} for k, v in next_neighbors[cid].most_common(4)
                ],
                "samples": samples_by_cid.get(cid, []),
            }
        )
    return entries


def build_dashboard() -> None:
    base = Path("/home/antigravity/rohonc-codex/output")
    stage1_audit = json.loads((base / "stage1/folio1r_audit_table.json").read_text())
    stage1_tokens = json.loads((base / "stage1/folio1r_resolved_tokens.json").read_text())
    stage2_manifest = json.loads((base / "stage2/spreads_manifest.json").read_text())
    stage2_folios = json.loads((base / "stage2/folio_summary.json").read_text())
    stage3_stats = json.loads((base / "stage3/stage3_stats.json").read_text())

    # Pick one clean exemplar crop thumbnail (WebP data URI) per canonical_id from Folio 1r & promoted exemplars
    exemplar_thumbs = {}
    promoted_dir = base / "stage1/promoted_crops"
    if promoted_dir.exists():
        for cp in sorted(promoted_dir.glob("*.png")):
            img = Image.open(cp).convert("L")
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=82)
            exemplar_thumbs[cp.stem] = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    for t in stage1_tokens:
        cid = t["canonical_id"]
        if cid in exemplar_thumbs or t["review_confidence"] == "needs_human":
            continue
        cpath = Path(t["crop_path"])
        if not cpath.exists():
            continue
        img = Image.open(cpath).convert("L")
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=82)
        exemplar_thumbs[cid] = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    sign_catalog = _build_sign_catalog_entries(base, exemplar_thumbs, stage3_stats)

    total_main = sum(f.get("tokens", 0) for f in stage2_folios)
    total_conf = sum(f.get("confirmed", 0) for f in stage2_folios)
    total_nh = sum(f.get("needs_human", 0) for f in stage2_folios)
    total_side = sum(f.get("sidecar", 0) for f in stage2_folios)

    payload = {
        "stage1_audit": stage1_audit,
        "stage2_summary": {
            "num_spreads": stage2_manifest["num_spreads"],
            "folios_processed": len(stage2_folios),
            "median_page_aspect": stage2_manifest["median_page_aspect"],
            "std_page_aspect": stage2_manifest["std_page_aspect"],
            "num_flagged_spreads": stage2_manifest["num_flagged_spreads"],
            "total_main_tokens": total_main,
            "confirmed_tokens": total_conf,
            "confirmed_pct": round(100.0 * total_conf / max(1, total_main), 1),
            "needs_human_tokens": total_nh,
            "sidecar_items": total_side,
        },
        "stage2_flagged": [r for r in stage2_manifest["records"] if r.get("flagged")],
        "stage3": stage3_stats,
        "exemplar_thumbs": exemplar_thumbs,
        "sign_catalog": sign_catalog,
    }

    artifact_html = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/4f72d321-5ca5-4537-82fd-0ae2f7ba64da/rohonc_corpus_dashboard.html"
    )
    project_html = base / "stage3/rohonc_corpus_dashboard.html"
    html = artifact_html.read_text(encoding="utf-8")
    payload_str = json.dumps(payload, separators=(",", ":"))
    if "__DASHBOARD_PAYLOAD__" in html:
        rendered = html.replace("__DASHBOARD_PAYLOAD__", payload_str)
    else:
        import re
        rendered, n_sub = re.subn(
            r"const PAYLOAD = \{.*?\};",
            lambda _: f"const PAYLOAD = {payload_str};",
            html,
            count=1,
            flags=re.S,
        )
        assert n_sub == 1, "Could not locate PAYLOAD assignment in dashboard HTML"
    artifact_html.write_text(rendered, encoding="utf-8")
    project_html.write_text(rendered, encoding="utf-8")
    print(f"Bundled dashboard ({len(rendered):,} bytes, {len(exemplar_thumbs)} exemplar thumbs)")

    # Print highlights for summary
    main = stage3_stats["corpus_ligatures_kept"]
    print("\nTop 8 Bigrams by PMI (Full Corpus, Ligatures Atomic):")
    for b in main["top_bigrams_pmi"][:8]:
        print(f"  {b['pair_rtl']:12s} cnt={b['count']:4d} exp={b['expected']:6.1f} PMI={b['pmi']:+.3f} NPMI={b['npmi']:+.3f}")
    print("\nTop 5 Line-Initial Lift:")
    for r in main["positional"]["top_initial_lift"][:5]:
        print(f"  {r['canonical_id']}: {r['initial_lift']:.2f}x ({r['initial_count']}/{r['total']})")
    print("\nTop 5 Line-Final Lift:")
    for r in main["positional"]["top_final_lift"][:5]:
        print(f"  {r['canonical_id']}: {r['final_lift']:.2f}x ({r['final_count']}/{r['total']})")

    # Keep standalone GitHub Pages bundle under docs/ synced
    from src.build_gh_pages import build_gh_pages
    build_gh_pages()


if __name__ == "__main__":
    build_dashboard()
