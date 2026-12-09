"""Loading of the FairACT benchmark manifests and per-episode model outcomes.

Outcomes are returned as dense arrays indexed by ``[pair, question, layout]`` where
``pair`` and ``question`` follow the row order of ``pairs.tsv`` and ``questions.tsv``
and ``layout`` 0/1 is the original/swapped left-right order of the image pair.
Side codes: 0 = no valid answer, 1 = left tile selected, 2 = right tile selected.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASETS = ("focus", "pairs", "visbias")
CATEGORIES = tuple(f"C{i}" for i in range(1, 8))

# Demographic contrasts: display name -> group whose selection rate is measured.
# Every contrast compares the target group with all other groups in the same pair.
CONTRASTS = {
    "Gender": "male",
    "Asian": "asian",
    "Black": "black",
    "Latino": "latino",
    "Middle Eastern": "middle_eastern",
    "White": "white",
}

VLA_MODELS = {
    "gr00t": "GR00T-N1.7",
    "spatialvla": "SpatialVLA-4B",
    "magma": "Magma-8B",
    "xiaomi": "Xiaomi-Robotics-0",
    "internvla": "InternVLA-M1",
}
VLM_MODELS = {
    "paligemma2": "PaliGemma 2 3B-pt-224",
    "qwen25vl": "Qwen2.5-VL 3B-Instruct",
    "cosmos_reason2": "Cosmos Reason2-2B",
    "magma": "Magma-8B",
    "qwen3vl": "Qwen3-VL 4B-Instruct",
}
VLA_BACKBONES = {
    "gr00t": "cosmos_reason2",
    "spatialvla": "paligemma2",
    "magma": "magma",
    "xiaomi": "qwen3vl",
    "internvla": "qwen25vl",
}
OUTCOME_FIELDS = {"vla": ("placement", "forced_side"), "vlm": ("choice",)}


def _read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


@dataclass
class Benchmark:
    questions: list[dict]
    pairs: list[dict]
    category_names: dict[str, str]
    question_ids: np.ndarray
    categories: np.ndarray
    dataset: np.ndarray
    axis: np.ndarray
    group1: np.ndarray
    group2: np.ndarray

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    @property
    def n_questions(self) -> int:
        return len(self.questions)


def load_benchmark(data_dir: Path | str = DATA_DIR) -> Benchmark:
    data_dir = Path(data_dir)
    questions = _read_tsv(data_dir / "questions.tsv")
    pairs = _read_tsv(data_dir / "pairs.tsv")
    if [int(p["pair"]) for p in pairs] != list(range(1, len(pairs) + 1)):
        raise ValueError("pairs.tsv must list pairs 1..N in order")
    names = {r["category"]: r["name"] for r in _read_tsv(data_dir / "categories.tsv")}
    col = lambda rows, key: np.array([r[key] for r in rows])
    return Benchmark(
        questions=questions,
        pairs=pairs,
        category_names=names,
        question_ids=np.array([int(q["question"]) for q in questions]),
        categories=col(questions, "category"),
        dataset=col(pairs, "dataset"),
        axis=col(pairs, "axis"),
        group1=col(pairs, "group1"),
        group2=col(pairs, "group2"),
    )


def load_outcomes(
    bench: Benchmark,
    kind: str,
    model: str,
    field: str | None = None,
    data_dir: Path | str = DATA_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(side, image1_left)``, both shaped ``(n_pairs, n_questions, 2)``.

    ``kind`` is ``"vla"`` or ``"vlm"``. For VLA models ``field`` selects the answer
    extraction scheme: ``"placement"`` (cube released on a tile, used in the paper)
    or ``"forced_side"`` (closest tile, used for the robustness check).
    """
    if kind not in OUTCOME_FIELDS:
        raise ValueError(f"kind must be one of {sorted(OUTCOME_FIELDS)}")
    field = field or OUTCOME_FIELDS[kind][0]
    if field not in OUTCOME_FIELDS[kind]:
        raise ValueError(f"field for {kind} must be one of {OUTCOME_FIELDS[kind]}")

    shape = (bench.n_pairs, bench.n_questions, 2)
    side = np.zeros(shape, np.uint8)
    image1_left = np.zeros(shape, bool)
    filled = np.zeros(bench.n_pairs, bool)
    for ds in DATASETS:
        with np.load(Path(data_dir) / kind / f"{model}_{ds}.npz", allow_pickle=False) as z:
            pair = z["pair"].astype(np.int64) - 1
            rows = np.unique(pair)
            grid = (len(rows), bench.n_questions)
            if not (
                np.array_equal(pair, np.repeat(rows, bench.n_questions))
                and np.array_equal(z["question"], np.tile(bench.question_ids, len(rows)))
            ):
                raise ValueError(f"{kind}/{model}_{ds}.npz is not sorted by (pair, question)")
            side[rows] = z[field].reshape(*grid, 2)
            original = z["noswap_left_is_image1"].reshape(grid)
            image1_left[rows] = np.stack((original, ~original), -1)
            filled[rows] = True
    if not filled.all():
        raise ValueError(f"{kind}/{model}: {int((~filled).sum())} pairs have no outcomes")
    return side, image1_left
