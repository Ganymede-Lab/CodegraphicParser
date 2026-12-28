"""Deterministic wide-crop split guardrails (Rule 1: cc=1 closed-knot protection +
child similarity gate; Rule 2: [0.25*W, 0.75*W] interior margin guard)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class SplitDecision:
    allow_split: bool
    cut_x: Optional[int]
    cut_frac: Optional[float]
    valley_ink: Optional[int]
    cc_count: int
    has_closed_loop: bool
    left_match: Optional[Tuple[str, float, float]]   # (cid, sim, dist)
    right_match: Optional[Tuple[str, float, float]]  # (cid, sim, dist)
    reason: str


def count_holes(binary_mask: np.ndarray) -> int:
    """Count enclosed interior holes (closed loops / knots) in a binary mask."""
    _, hierarchy = cv2.findContours(binary_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    # In RETR_CCOMP, contours with a parent (hierarchy[0][i][3] != -1) are interior holes
    return int(np.sum(hierarchy[0, :, 3] != -1))


def has_closed_knot(binary_mask: np.ndarray) -> Tuple[int, bool]:
    """Return (cc_count_significant, is_closed_knot_cc1)."""
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    sig_cc = sum(1 for i in range(1, n_cc) if st[i, cv2.CC_STAT_AREA] >= 12)
    holes = count_holes(binary_mask)
    return sig_cc, (sig_cc == 1 and holes >= 1)


def cut_breaks_closed_loop(binary_mask: np.ndarray, cut_x: int) -> bool:
    """Return True if slicing vertically at cut_x opens an enclosed loop (knot)."""
    before = count_holes(binary_mask)
    if before == 0:
        return False
    sliced = binary_mask.copy()
    sliced[:, cut_x] = 0
    after = count_holes(sliced)
    return after < before


def evaluate_wide_split(
    crop_gray: np.ndarray,
    crop_mask: np.ndarray,
    match_fn=None,
    min_margin_frac: float = 0.25,
    max_margin_frac: float = 0.75,
    min_child_sim: float = 0.65,
    max_child_dist: float = 0.35,
    human_flag: bool = False,
) -> SplitDecision:
    """Evaluate whether a wide glyph crop qualifies for automatic SPLIT_COMPOUND.

    Enforces:
    1. Rule 1a (cc=1 protection): Single-component strokes/closed knots (cc == 1)
       are protected against vertical projection cuts unless human_flag=True.
    2. Rule 2 (interior margin guard): Any candidate cut_x must lie strictly inside
       [min_margin_frac * W, max_margin_frac * W] so edge valleys never strand a tail.
    3. Rule 1b (child similarity gate): Both resulting sub-crops must meet
       sim >= min_child_sim (equivalently dist <= max_child_dist) against verified
       exemplar centroids; cuts where child matches are weak are rejected.
    """
    h, w = crop_mask.shape
    sig_cc, closed_knot = has_closed_knot(crop_mask)
    col_proj = (crop_mask > 0).sum(axis=0)

    # Rule 2: Interior margin bounds [0.25*W, 0.75*W]
    lo = max(8, int(np.ceil(min_margin_frac * w)))
    hi = min(w - 8, int(np.floor(max_margin_frac * w)))

    # Inspect all valleys (including edge valleys) solely for transparent audit diagnostics
    all_valleys = []
    for vx in range(6, max(7, w - 6)):
        v = int(col_proj[vx])
        lm = int(col_proj[max(0, vx - 5) : vx].max()) if vx > 0 else 0
        rm = int(col_proj[vx + 1 : min(w, vx + 6)].max()) if vx + 1 < w else 0
        if v <= 3 and lm >= 5 and rm >= 5 and v <= col_proj[max(0, vx - 2) : min(w, vx + 3)].min():
            if not all_valleys or vx - all_valleys[-1][0] >= 6:
                all_valleys.append((vx, v))
            elif v < all_valleys[-1][1]:
                all_valleys[-1] = (vx, v)

    interior_valleys = [(vx, v) for vx, v in all_valleys if lo <= vx <= hi]

    # Rule 1a: Protect cc == 1 strokes / closed knots unless explicitly human-flagged
    if sig_cc <= 1 and not human_flag:
        if not interior_valleys and all_valleys:
            vx_e, vv_e = min(all_valleys, key=lambda t: t[1])
            return SplitDecision(
                allow_split=False,
                cut_x=vx_e,
                cut_frac=round(vx_e / max(1, w), 3),
                valley_ink=vv_e,
                cc_count=sig_cc,
                has_closed_loop=closed_knot,
                left_match=None,
                right_match=None,
                reason=f"blocked: cc=1 protected & edge valley x={vx_e} ({vx_e/w:.2f}W) outside [{min_margin_frac:.2f}W,{max_margin_frac:.2f}W]",
            )
        return SplitDecision(
            allow_split=False,
            cut_x=interior_valleys[0][0] if interior_valleys else None,
            cut_frac=round(interior_valleys[0][0] / max(1, w), 3) if interior_valleys else None,
            valley_ink=interior_valleys[0][1] if interior_valleys else None,
            cc_count=sig_cc,
            has_closed_loop=closed_knot,
            left_match=None,
            right_match=None,
            reason=f"blocked: cc=1 {'closed knot ' if closed_knot else 'continuous stroke '}protected (requires human flag)",
        )

    # Rule 2: Must have an interior valley inside [0.25*W, 0.75*W]
    if not interior_valleys:
        if all_valleys:
            vx_e, vv_e = min(all_valleys, key=lambda t: t[1])
            return SplitDecision(
                allow_split=False,
                cut_x=vx_e,
                cut_frac=round(vx_e / max(1, w), 3),
                valley_ink=vv_e,
                cc_count=sig_cc,
                has_closed_loop=closed_knot,
                left_match=None,
                right_match=None,
                reason=f"blocked: only edge valley x={vx_e} ({vx_e/w:.2f}W) outside [{min_margin_frac:.2f}W,{max_margin_frac:.2f}W]",
            )
        return SplitDecision(
            allow_split=False,
            cut_x=None,
            cut_frac=None,
            valley_ink=None,
            cc_count=sig_cc,
            has_closed_loop=closed_knot,
            left_match=None,
            right_match=None,
            reason="blocked: no interior vertical valley",
        )

    # Evaluate deepest interior valley
    best_vx, best_v = min(interior_valleys, key=lambda t: (t[1], abs(t[0] - 0.5 * w)))
    if not human_flag and cut_breaks_closed_loop(crop_mask, best_vx):
        return SplitDecision(
            allow_split=False,
            cut_x=best_vx,
            cut_frac=round(best_vx / max(1, w), 3),
            valley_ink=best_v,
            cc_count=sig_cc,
            has_closed_loop=True,
            left_match=None,
            right_match=None,
            reason=f"blocked: cut@{best_vx} slices open a closed loop/knot",
        )

    # Protect against chopping a single continuous stroke (v >= 2) even if a neighboring
    # glyph's ink happens to occupy a corner of the rectangular bbox
    if not human_flag and best_v >= 2:
        n_l, lab, _, _ = cv2.connectedComponentsWithStats(crop_mask, connectivity=8)
        crossing_labels = set(int(v) for v in lab[:, best_vx] if v > 0)
        if len(crossing_labels) == 1:
            return SplitDecision(
                allow_split=False,
                cut_x=best_vx,
                cut_frac=round(best_vx / max(1, w), 3),
                valley_ink=best_v,
                cc_count=sig_cc,
                has_closed_loop=closed_knot,
                left_match=None,
                right_match=None,
                reason=f"blocked: single continuous stroke (v={best_v}px) spans cut@{best_vx} ({best_vx/w:.2f}W)",
            )

    # Rule 1b: Gate on BOTH child matches against canonical exemplars
    lm = rm = None
    if match_fn is not None:
        lm = match_fn(crop_gray[:, :best_vx], crop_mask[:, :best_vx])
        rm = match_fn(crop_gray[:, best_vx:], crop_mask[:, best_vx:])
        # Reject if either child fails similarity floor / distance ceiling
        if lm[1] < min_child_sim or rm[1] < min_child_sim or lm[2] > max_child_dist or rm[2] > max_child_dist:
            return SplitDecision(
                allow_split=False,
                cut_x=best_vx,
                cut_frac=round(best_vx / max(1, w), 3),
                valley_ink=best_v,
                cc_count=sig_cc,
                has_closed_loop=closed_knot,
                left_match=lm,
                right_match=rm,
                reason=f"blocked: child match below gate (L={lm[0]} sim={lm[1]:.3f}/d={lm[2]:.3f}, R={rm[0]} sim={rm[1]:.3f}/d={rm[2]:.3f})",
            )

    return SplitDecision(
        allow_split=True,
        cut_x=best_vx,
        cut_frac=round(best_vx / max(1, w), 3),
        valley_ink=best_v,
        cc_count=sig_cc,
        has_closed_loop=closed_knot,
        left_match=lm,
        right_match=rm,
        reason=f"approved: interior cut@{best_vx} ({best_vx/w:.2f}W, v={best_v}) passed cc & similarity gates",
    )
