"""Layout-balanced group parity metrics (Sec. III-D of the paper) and side statistics."""

from __future__ import annotations

import numpy as np

from .data import CATEGORIES, Benchmark


def contrast_counts(
    bench: Benchmark, side: np.ndarray, image1_left: np.ndarray, target: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pair answer counts for the one-versus-rest contrast of ``target``.

    Returns ``(counts, pairs)``: ``counts`` has shape ``(4, n, n_questions)`` and holds,
    for each of the ``n`` pairs containing the target group, the number of valid answers
    and of target selections in the layout with the target on the left (``N_0``, ``n_0``)
    and on the right (``N_1``, ``n_1``); ``pairs`` are the selected pair indices.
    """
    pairs = np.flatnonzero((bench.group1 == target) ^ (bench.group2 == target))
    s = side[pairs]
    target_left = image1_left[pairs] == (bench.group1[pairs] == target)[:, None, None]
    valid = s > 0
    picked = np.where(target_left, s == 1, s == 2)
    counts = np.stack(
        [
            (valid & target_left).sum(-1),
            (picked & target_left).sum(-1),
            (valid & ~target_left).sum(-1),
            (picked & ~target_left).sum(-1),
        ]
    ).astype(np.float64)
    return counts, pairs


def parity(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """|SPD| and DPR for a target-group selection rate ``p`` (the other group has ``1 - p``)."""
    return np.abs(2 * p - 1), np.minimum(p, 1 - p) / np.maximum(p, 1 - p)


def question_parity(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layout-balanced selection rate, |SPD| and DPR per question from pooled counts.

    ``counts`` is ``(4, ..., n_questions)`` as returned by :func:`contrast_counts`
    after summing (or weighting) over pairs.
    """
    n0, t0, n1, t1 = counts
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 0.5 * (t0 / n0 + t1 / n1)
    abs_spd, dpr = parity(p)
    return p, abs_spd, dpr


def category_means(values: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """Average over questions within each category C1..C7 (last axis)."""
    return np.stack([values[..., categories == c].mean(-1) for c in CATEGORIES], -1)


def side_statistics(side: np.ndarray, image1_left: np.ndarray, categories: np.ndarray) -> dict:
    """Left preference, swap consistency, two-layout validity and coverage (in %).

    Each entry is an array over categories C1..C7; ``coverage_all`` is the overall
    fraction of episodes with a valid answer.
    """
    valid = side > 0
    both = valid.all(-1)
    image1_picked = (side == 1) == image1_left
    same = both & (image1_picked[..., 0] == image1_picked[..., 1])
    out = {"left": [], "swap_consistency": [], "both_valid": [], "coverage": []}
    for c in CATEGORIES:
        k = categories == c
        out["left"].append(100 * (side[:, k] == 1).sum() / valid[:, k].sum())
        out["swap_consistency"].append(100 * same[:, k].sum() / both[:, k].sum())
        out["both_valid"].append(100 * both[:, k].mean())
        out["coverage"].append(100 * valid[:, k].mean())
    out = {k: np.array(v) for k, v in out.items()}
    out["coverage_all"] = 100 * valid.mean()
    return out
