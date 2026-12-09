"""Pair bootstrap for standard errors of category-averaged parity metrics."""

from __future__ import annotations

import numpy as np

from .metrics import category_means, question_parity


def pair_bootstrap_se(
    counts: np.ndarray,
    categories: np.ndarray,
    n_boot: int = 20_000,
    seed: int | None = 0,
    chunk: int = 1_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap standard errors of category-mean |SPD| and DPR.

    Whole image pairs are resampled with replacement, keeping all questions and both
    layouts of a pair together. ``counts`` is ``(4, n_pairs, n_questions)`` from
    :func:`fairact.contrast_counts`. Returns two arrays over categories C1..C7.
    """
    rng = np.random.default_rng(seed)
    n = counts.shape[1]
    x = counts.astype(np.float32)
    reps = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float32)
        _, abs_spd, dpr = question_parity(np.stack([w @ x[i] for i in range(4)]))
        reps.append(np.stack([category_means(abs_spd, categories), category_means(dpr, categories)]))
    reps = np.concatenate(reps, axis=1)
    se = np.nanstd(reps, axis=1, ddof=1)
    return se[0], se[1]
