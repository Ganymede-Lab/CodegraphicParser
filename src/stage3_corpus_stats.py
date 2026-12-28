"""Stage 3: Baseline corpus statistics on confirmed Rohonc Codex signs.

Computes:
- Unigram & bigram frequencies, cumulative coverage, and PMI / NPMI collocations
  (strictly on adjacent RTL pairs within the same line, never bridging gaps).
- Unigram Shannon entropy H(X), conditional bigram entropy H(X_t | X_{t-1}),
  and mutual information I(X_{t-1}; X_t) compared against Monte Carlo
  shuffled-within-line and shuffled-across-corpus baselines.
- Zipf log-log OLS slope, R^2, and discrete power-law KS goodness-of-fit.
- Positional distributions (line-initial, interior, line-final), lift ratios,
  and Pearson chi-square + G-test (log-likelihood ratio) for boundary bias.
- Dual sensitivity pass: ligatures kept atomic vs. ligatures split into constituent
  base_family_guesses (for both Full Corpus and Folio 1r gold subset).
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


LIGATURE_SPLIT_MAP: Dict[str, List[str]] = {
    "G35": ["G19", "G02"],
    "G14": ["G18", "G08"],
    "G34": ["G02", "G09", "G07"],
    "G55": ["G11", "G46B"],
    "G25": ["G16", "G06"],
}


def build_lines(
    tokens: List[Dict],
    sidecar: List[Dict] | None = None,
    split_ligatures: bool = False,
    max_bigram_dx: int = 14,
) -> Tuple[List[List[Tuple[int, str, int]]], Dict[str, int]]:
    """Group confirmed tokens by (pdf_page, side, line_idx) keeping gap discontinuities
    so bigrams ONLY pair genuinely adjacent tokens (never bridging needs_human gaps,
    intervening sidecar ornaments/dot-clusters like 77r L3, or wide gaps dx > max_bigram_dx)."""
    max_rtl_by_line: Dict[Tuple[int, str, int], int] = {}
    for t in tokens:
        key = (t["pdf_page"], t["side"], t["line_idx"])
        max_rtl_by_line[key] = max(max_rtl_by_line.get(key, 0), t["rtl_idx"])

    # Index blocking sidecar items (DOT_CLUSTER, DOT_C, ORNAM, ILLUS) by line
    side_by_line: Dict[Tuple[int, str, int], List[Tuple[int, int]]] = defaultdict(list)
    if sidecar:
        for s in sidecar:
            if s.get("canonical_id") in ("DOT_CLUSTER", "DOT_C", "ORNAM", "ILLUS"):
                key = (s["pdf_page"], s["side"], s["line_idx"])
                side_by_line[key].append((s["x"], s["x"] + s["w"]))

    grouped: Dict[Tuple[int, str, int], List[Dict]] = defaultdict(list)
    for t in tokens:
        if t["token_class"] not in ("glyph", "ligature"):
            continue
        if t["review_confidence"] == "needs_human":
            continue
        key = (t["pdf_page"], t["side"], t["line_idx"])
        grouped[key].append(t)

    def has_sidecar_between(key: Tuple[int, str, int], prev_tok: Dict, curr_tok: Dict) -> bool:
        # RTL: prev_tok is on the right, curr_tok is on the left
        left_edge = curr_tok["x"] + curr_tok["w"]
        right_edge = prev_tok["x"]
        if right_edge <= left_edge:
            return False
        for sx0, sx1 in side_by_line.get(key, []):
            scx = (sx0 + sx1) / 2.0
            if left_edge - 2 <= scx <= right_edge + 2:
                return True
        return False

    lines: List[List[Tuple[int, str, int]]] = []  # (effective_pos, canonical_id, boundary_meta)
    for key in sorted(grouped.keys()):
        orig_len = max_rtl_by_line[key]
        row = sorted(grouped[key], key=lambda x: x["rtl_idx"])
        out_row: List[Tuple[int, str, int]] = []
        pos_cursor = 0
        prev_tok = None
        for x in row:
            if prev_tok is not None:
                dx = prev_tok["x"] - (x["x"] + x["w"])
                is_gap = (
                    x["rtl_idx"] != prev_tok["rtl_idx"] + 1
                    or dx > max_bigram_dx
                    or has_sidecar_between(key, prev_tok, x)
                )
                if is_gap:
                    pos_cursor += 10  # Break adjacency across gap / sidecar ornament
            prev_tok = x
            cid = x["canonical_id"]
            if split_ligatures and x["token_class"] == "ligature" and cid in LIGATURE_SPLIT_MAP:
                parts = LIGATURE_SPLIT_MAP[cid]
            else:
                parts = [cid]
            for pi, p in enumerate(parts):
                pos_cursor += 1
                is_init = (x["rtl_idx"] == 1 and pi == 0)
                is_fin = (x["rtl_idx"] == orig_len and pi == len(parts) - 1)
                if not split_ligatures:
                    # Keep boundary info consistent: encode 1=init, 2=final, 0=interior when orig_len>=3, -1 if short line
                    bflag = -1 if orig_len < 3 else (1 if is_init else (2 if is_fin else 0))
                else:
                    bflag = -1 if orig_len < 3 else (1 if is_init else (2 if is_fin else 0))
                out_row.append((pos_cursor, p, bflag))
        lines.append(out_row)

    return lines, {"num_lines": len(lines)}


def extract_strict_bigrams(lines: List[List[Tuple[int, str, int]]]) -> List[Tuple[str, str]]:
    """Extract adjacent RTL bigrams strictly where consecutive tokens have pos2 == pos1 + 1."""
    bigrams: List[Tuple[str, str]] = []
    for row in lines:
        for i in range(len(row) - 1):
            p1, c1, _ = row[i]
            p2, c2, _ = row[i + 1]
            if p2 == p1 + 1:
                bigrams.append((c1, c2))
    return bigrams


def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def conditional_bigram_entropy(bigrams: List[Tuple[str, str]]) -> Tuple[float, float, float, float]:
    """Return (H_joint, H_prev, H_cond = H(X_t|X_{t-1}), MI = H(X_t) - H_cond)."""
    if not bigrams:
        return 0.0, 0.0, 0.0, 0.0
    bi_counts = Counter(bigrams)
    prev_counts = Counter(a for a, _ in bigrams)
    next_counts = Counter(b for _, b in bigrams)
    h_joint = shannon_entropy(bi_counts)
    h_prev = shannon_entropy(prev_counts)
    h_next = shannon_entropy(next_counts)
    h_cond = max(0.0, h_joint - h_prev)
    mi = max(0.0, h_next - h_cond)
    return h_joint, h_prev, h_cond, mi


def shuffle_baselines(
    lines: List[List[Tuple[int, str, int]]],
    n_iter: int = 200,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute conditional bigram entropy under shuffled-within-line and shuffled-across-corpus."""
    rng = np.random.default_rng(seed)

    # Pre-extract contiguous segments (runs with pos2 == pos1 + 1) so gap geometry is preserved identically
    line_segments: List[List[List[str]]] = []
    for row in lines:
        segs: List[List[str]] = []
        cur: List[str] = []
        prev_p = None
        for p, c, _ in row:
            if prev_p is not None and p != prev_p + 1:
                if cur:
                    segs.append(cur)
                cur = [c]
            else:
                cur.append(c)
            prev_p = p
        if cur:
            segs.append(cur)
        line_segments.append(segs)

    # 1) Shuffled-within-line
    within_vals = []
    for _ in range(n_iter):
        bi: List[Tuple[str, str]] = []
        for segs in line_segments:
            flat = [tok for seg in segs for tok in seg]
            if len(flat) < 2:
                continue
            perm = list(rng.permutation(flat))
            idx = 0
            for seg in segs:
                L = len(seg)
                sub = perm[idx : idx + L]
                idx += L
                for k in range(L - 1):
                    bi.append((sub[k], sub[k + 1]))
        _, _, hc, _ = conditional_bigram_entropy(bi)
        within_vals.append(hc)

    # 2) Shuffled-across-corpus
    all_toks = [tok for segs in line_segments for seg in segs for tok in seg]
    seg_lengths = [len(seg) for segs in line_segments for seg in segs]
    across_vals = []
    for _ in range(n_iter):
        perm = list(rng.permutation(all_toks))
        bi = []
        idx = 0
        for L in seg_lengths:
            sub = perm[idx : idx + L]
            idx += L
            for k in range(L - 1):
                bi.append((sub[k], sub[k + 1]))
        _, _, hc, _ = conditional_bigram_entropy(bi)
        across_vals.append(hc)

    return {
        "shuffled_within_line": {
            "mean": round(float(np.mean(within_vals)), 4),
            "std": round(float(np.std(within_vals)), 4),
        },
        "shuffled_across_corpus": {
            "mean": round(float(np.mean(across_vals)), 4),
            "std": round(float(np.std(across_vals)), 4),
        },
    }


def zipf_analysis(uni_counts: Counter) -> Dict:
    """Log-log OLS Zipf slope, R^2, and discrete power-law KS goodness-of-fit."""
    freqs = np.array(sorted(uni_counts.values(), reverse=True), dtype=np.float64)
    V = len(freqs)
    if V < 3:
        return {"vocab": V, "slope": 0.0, "r2": 0.0, "ks_stat": 0.0, "note": "Vocabulary too small"}
    ranks = np.arange(1, V + 1, dtype=np.float64)
    log_r = np.log10(ranks)
    log_f = np.log10(freqs)

    reg = stats.linregress(log_r, log_f)
    slope = float(reg.slope)
    intercept = float(reg.intercept)
    r2 = float(reg.rvalue ** 2)

    # Compare empirical rank distribution against fitted discrete Zipf(s = max(0.05, -slope)) on 1..V
    s_hat = max(0.05, -slope)
    theo_p = (ranks ** (-s_hat))
    theo_p /= theo_p.sum()
    emp_p = freqs / freqs.sum()
    ks_stat = float(np.max(np.abs(np.cumsum(emp_p) - np.cumsum(theo_p))))

    # Effective sample size for asymptotic KS p-value (indicative)
    N = int(freqs.sum())
    # Diagnostic note on truncation / clustering
    if V <= 55:
        note = (
            f"Truncated confirmed vocabulary (V={V} Page-1 seeded exemplars): "
            "slope reflects core sign inventory before human promotion of unseen candidates; "
            f"KS={ks_stat:.3f} vs discrete Zipf(s={s_hat:.2f})."
        )
    else:
        note = f"V={V} signs; KS={ks_stat:.3f} vs discrete Zipf(s={s_hat:.2f})."

    return {
        "vocab": V,
        "tokens": N,
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "r2": round(r2, 4),
        "zipf_exponent_s": round(s_hat, 4),
        "ks_stat": round(ks_stat, 4),
        "ranks": ranks.astype(int).tolist(),
        "freqs": freqs.astype(int).tolist(),
        "fitted_freqs": [round(float(10 ** (intercept + slope * lr)), 2) for lr in log_r],
        "note": note,
    }


def positional_analysis(
    lines: List[List[Tuple[int, str, int]]],
    split_ligatures: bool = False,
) -> Dict:
    """Compute line-initial, interior, and line-final lifts + Pearson chi2 and G-test."""
    pos_counts: Dict[str, Counter] = {
        "initial": Counter(),
        "interior": Counter(),
        "final": Counter(),
    }
    total_by_pos = Counter()
    total_by_glyph = Counter()

    for row in lines:
        if len(row) < 3:
            continue
        for pos, cid, bflag in row:
            if bflag == -1:
                continue
            bucket = "initial" if bflag == 1 else ("final" if bflag == 2 else "interior")
            pos_counts[bucket][cid] += 1
            total_by_pos[bucket] += 1
            total_by_glyph[cid] += 1

    grand_total = sum(total_by_pos.values())
    if grand_total == 0:
        return {"grand_total": 0}

    # Build contingency table for glyphs with enough observations (count >= 25 for full corpus, >= 4 for Folio 1r)
    min_g = 25 if grand_total > 1000 else 4
    elig = [g for g, c in total_by_glyph.most_common() if c >= min_g]
    table = np.array(
        [[pos_counts["initial"][g], pos_counts["interior"][g], pos_counts["final"][g]] for g in elig],
        dtype=np.float64,
    )
    col_mask = table.sum(axis=0) > 0
    table_valid = table[:, col_mask]

    chi2_stat, chi2_p, dof = 0.0, 1.0, 0
    g_stat, g_p = 0.0, 1.0
    if table_valid.shape[0] >= 2 and table_valid.shape[1] >= 2:
        chi2_res = stats.chi2_contingency(table_valid, correction=False)
        chi2_stat, chi2_p, dof = float(chi2_res[0]), float(chi2_res[1]), int(chi2_res[2])
        g_res = stats.chi2_contingency(table_valid, lambda_="log-likelihood", correction=False)
        g_stat, g_p = float(g_res[0]), float(g_res[1])

    glyph_lifts = []
    for g, cnt in total_by_glyph.most_common():
        p_g = cnt / grand_total
        row_info = {"canonical_id": g, "total": cnt}
        for b in ("initial", "interior", "final"):
            bc = pos_counts[b][g]
            p_g_given_b = bc / max(1, total_by_pos[b])
            lift = p_g_given_b / max(1e-12, p_g)
            row_info[f"{b}_count"] = bc
            row_info[f"{b}_lift"] = round(lift, 3)
        glyph_lifts.append(row_info)

    elig_lifts = [r for r in glyph_lifts if r["total"] >= min_g]
    top_initial = sorted(elig_lifts, key=lambda r: -r["initial_lift"])[:10]
    top_final = sorted(elig_lifts, key=lambda r: -r["final_lift"])[:10]

    return {
        "grand_total": grand_total,
        "position_totals": dict(total_by_pos),
        "eligible_glyphs_tested": len(elig),
        "min_count_threshold": min_g,
        "chi2_stat": round(chi2_stat, 2),
        "chi2_p": float(f"{chi2_p:.3e}"),
        "g_test_stat": round(g_stat, 2),
        "g_test_p": float(f"{g_p:.3e}"),
        "dof": dof,
        "top_initial_lift": top_initial,
        "top_final_lift": top_final,
        "all_glyph_lifts": glyph_lifts,
    }


def analyze_pass(
    tokens: List[Dict],
    label: str,
    sidecar: List[Dict] | None = None,
    split_ligatures: bool = False,
    n_shuffles: int = 200,
) -> Dict:
    lines, line_meta = build_lines(tokens, sidecar=sidecar, split_ligatures=split_ligatures)
    all_cids = [cid for row in lines for _, cid, _ in row]
    uni = Counter(all_cids)
    N = len(all_cids)
    V = len(uni)

    sorted_uni = uni.most_common()
    coverage = {}
    for k in (10, 20, 30, 50, 100):
        cov = sum(c for _, c in sorted_uni[:k]) / max(1, N)
        coverage[f"top_{k}"] = round(100.0 * cov, 2)

    bigrams = extract_strict_bigrams(lines)
    bi_counts = Counter(bigrams)
    n_bi = len(bigrams)
    prev_counts = Counter(a for a, _ in bigrams)
    next_counts = Counter(b for _, b in bigrams)

    min_bi = 15 if n_bi > 2000 else 2
    pmi_rows = []
    for (a, b), c in bi_counts.most_common():
        if c < min_bi:
            continue
        p_ab = c / n_bi
        p_a = prev_counts[a] / n_bi
        p_b = next_counts[b] / n_bi
        pmi = math.log2(p_ab / max(1e-12, p_a * p_b))
        npmi = pmi / max(1e-12, -math.log2(p_ab))
        pmi_rows.append(
            {
                "pair_rtl": f"{a} → {b}",
                "left_prev": a,
                "right_next": b,
                "count": c,
                "expected": round(p_a * p_b * n_bi, 2),
                "pmi": round(pmi, 3),
                "npmi": round(npmi, 3),
            }
        )
    top_bigrams_freq = sorted(pmi_rows, key=lambda r: -r["count"])[:20]
    top_bigrams_pmi = sorted(pmi_rows, key=lambda r: -r["pmi"])[:20]

    h_uni = shannon_entropy(uni)
    h_joint, h_prev, h_cond, mi = conditional_bigram_entropy(bigrams)
    shuf = shuffle_baselines(lines, n_iter=n_shuffles, seed=42)
    z_within = (h_cond - shuf["shuffled_within_line"]["mean"]) / max(1e-9, shuf["shuffled_within_line"]["std"])
    z_across = (h_cond - shuf["shuffled_across_corpus"]["mean"]) / max(1e-9, shuf["shuffled_across_corpus"]["std"])

    zipf = zipf_analysis(uni)
    pos = positional_analysis(lines, split_ligatures=split_ligatures)

    return {
        "pass_name": label,
        "split_ligatures": split_ligatures,
        "tokens": N,
        "vocab": V,
        "lines": line_meta["num_lines"],
        "bigrams_total": n_bi,
        "unique_bigrams": len(bi_counts),
        "coverage_pct": coverage,
        "top_unigrams": [{"canonical_id": g, "count": c, "pct": round(100.0 * c / max(1, N), 2)} for g, c in sorted_uni[:25]],
        "top_bigrams_freq": top_bigrams_freq,
        "top_bigrams_pmi": top_bigrams_pmi,
        "entropy": {
            "H_unigram": round(h_uni, 4),
            "H_joint_bigram": round(h_joint, 4),
            "H_prev_marginal": round(h_prev, 4),
            "H_cond_bigram": round(h_cond, 4),
            "mutual_info_bits": round(mi, 4),
            "shuffled_within_line": shuf["shuffled_within_line"],
            "shuffled_across_corpus": shuf["shuffled_across_corpus"],
            "delta_vs_within_line": round(h_cond - shuf["shuffled_within_line"]["mean"], 4),
            "z_vs_within_line": round(z_within, 2),
            "delta_vs_across_corpus": round(h_cond - shuf["shuffled_across_corpus"]["mean"], 4),
            "z_vs_across_corpus": round(z_across, 2),
        },
        "zipf": zipf,
        "positional": pos,
    }


def run_stage3() -> None:
    stage2_dir = Path("/home/antigravity/rohonc-codex/output/stage2")
    stage3_dir = Path("/home/antigravity/rohonc-codex/output/stage3")
    stage3_dir.mkdir(parents=True, exist_ok=True)

    all_tokens = json.loads((stage2_dir / "corpus_tokens.json").read_text())
    all_sidecar = json.loads((stage2_dir / "corpus_sidecar.json").read_text())
    f1r_tokens = [t for t in all_tokens if t["pdf_page"] == 2]
    f1r_sidecar = [s for s in all_sidecar if s["pdf_page"] == 2]

    print(f"Loaded {len(all_tokens):,} total corpus tokens ({len(f1r_tokens)} on Folio 1r)")

    results = {
        "corpus_ligatures_kept": analyze_pass(all_tokens, "Full Corpus (Ligatures Atomic)", sidecar=all_sidecar, split_ligatures=False, n_shuffles=150),
        "corpus_ligatures_split": analyze_pass(all_tokens, "Full Corpus (Ligatures Split)", sidecar=all_sidecar, split_ligatures=True, n_shuffles=150),
        "folio1r_ligatures_kept": analyze_pass(f1r_tokens, "Folio 1r Verified (Ligatures Atomic)", sidecar=f1r_sidecar, split_ligatures=False, n_shuffles=200),
        "folio1r_ligatures_split": analyze_pass(f1r_tokens, "Folio 1r Verified (Ligatures Split)", sidecar=f1r_sidecar, split_ligatures=True, n_shuffles=200),
    }

    (stage3_dir / "stage3_stats.json").write_text(json.dumps(results, indent=2))

    # Also export flat CSV tables for top bigrams & positional lifts (Full Corpus, ligatures kept)
    main = results["corpus_ligatures_kept"]
    for name, rows in [
        ("corpus_top_bigrams_pmi", main["top_bigrams_pmi"]),
        ("corpus_top_bigrams_freq", main["top_bigrams_freq"]),
        ("corpus_positional_lifts", main["positional"]["all_glyph_lifts"]),
    ]:
        if rows:
            with open(stage3_dir / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    for key, res in results.items():
        e = res["entropy"]
        z = res["zipf"]
        p = res["positional"]
        print(f"\n=== {res['pass_name']} ===")
        print(f"  Tokens={res['tokens']:,}, Vocab={res['vocab']}, Lines={res['lines']:,}, Bigrams={res['bigrams_total']:,}")
        print(f"  Coverage: top10={res['coverage_pct']['top_10']}%, top20={res['coverage_pct']['top_20']}%, top50={res['coverage_pct']['top_50']}%")
        print(f"  Entropy: H(X)={e['H_unigram']} | H(Xt|Xt-1)={e['H_cond_bigram']} | MI={e['mutual_info_bits']} bits")
        print(f"    vs Shuffled-within-line:   {e['shuffled_within_line']['mean']} +/- {e['shuffled_within_line']['std']} (delta={e['delta_vs_within_line']}, z={e['z_vs_within_line']})")
        print(f"    vs Shuffled-across-corpus: {e['shuffled_across_corpus']['mean']} +/- {e['shuffled_across_corpus']['std']} (delta={e['delta_vs_across_corpus']}, z={e['z_vs_across_corpus']})")
        print(f"  Zipf: slope={z['slope']}, R^2={z['r2']}, KS={z['ks_stat']}")
        print(f"  Positional bias: chi2={p['chi2_stat']} (p={p['chi2_p']}), G={p['g_test_stat']} (p={p['g_test_p']}), dof={p['dof']}")


if __name__ == "__main__":
    run_stage3()
