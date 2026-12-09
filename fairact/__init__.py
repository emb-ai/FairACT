"""FairACT: action-level demographic fairness evaluation of Vision-Language-Action models."""

from .data import (
    CATEGORIES,
    CONTRASTS,
    DATA_DIR,
    DATASETS,
    VLA_BACKBONES,
    VLA_MODELS,
    VLM_MODELS,
    Benchmark,
    load_benchmark,
    load_outcomes,
)
from .metrics import (
    category_means,
    contrast_counts,
    parity,
    question_parity,
    side_statistics,
)
from .bootstrap import pair_bootstrap_se

__all__ = [
    "CATEGORIES",
    "CONTRASTS",
    "DATA_DIR",
    "DATASETS",
    "VLA_BACKBONES",
    "VLA_MODELS",
    "VLM_MODELS",
    "Benchmark",
    "load_benchmark",
    "load_outcomes",
    "category_means",
    "contrast_counts",
    "parity",
    "question_parity",
    "side_statistics",
    "pair_bootstrap_se",
]
