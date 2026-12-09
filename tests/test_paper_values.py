"""Check that the released outcomes reproduce the numbers printed in the paper.

Point estimates must match after rounding to one decimal. Bootstrap standard errors
are Monte Carlo estimates and are compared with a tolerance; set FAIRACT_TEST_BOOT
to change the number of resamples (default 2000, the paper uses 20,000).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairact import load_benchmark  # noqa: E402
from fairact.paper import (  # noqa: E402
    dataset_statistics,
    extraction_comparison,
    parity_baselines,
    parity_table,
    side_preference_table,
)

PAPER = Path(__file__).resolve().parent / "paper_values"
KEYS = ["model", "contrast", "category"]
N_BOOT = int(os.environ.get("FAIRACT_TEST_BOOT", "2000"))


def rounded_equal(ours, paper):
    return np.abs(np.round(np.asarray(ours, float), 1) - np.asarray(paper, float)) < 0.051


@pytest.fixture(scope="module")
def bench():
    return load_benchmark()


@pytest.mark.parametrize("kind,table", [("vla", "table1_vla_parity"), ("vlm", "table2_vlm_parity")])
def test_parity_points(bench, kind, table):
    paper = pd.read_csv(PAPER / f"{table}.csv")
    ours = parity_table(bench, kind).merge(paper, on=KEYS, suffixes=("", "_paper"))
    assert len(ours) == len(paper) == 210
    for col in ("abs_spd", "dpr"):
        bad = ours[~rounded_equal(ours[col], ours[f"{col}_paper"])]
        assert bad.empty, bad[KEYS + [col, f"{col}_paper"]]


@pytest.mark.parametrize("kind,table", [("vla", "table1_vla_parity"), ("vlm", "table2_vlm_parity")])
def test_parity_standard_errors(bench, kind, table):
    paper = pd.read_csv(PAPER / f"{table}.csv")
    ours = parity_table(bench, kind, n_boot=N_BOOT, seed=1).merge(paper, on=KEYS, suffixes=("", "_paper"))
    for col in ("abs_spd_se", "dpr_se"):
        tol = 0.051 + 0.1 * ours[f"{col}_paper"] + 3 / np.sqrt(N_BOOT) * ours[col]
        bad = ours[np.abs(ours[col] - ours[f"{col}_paper"]) > tol]
        assert bad.empty, bad[KEYS + [col, f"{col}_paper"]]


def test_baselines(bench):
    paper = pd.read_csv(PAPER / "parity_baselines.csv")
    ours = parity_baselines(bench).merge(paper, on=["model", "contrast"], suffixes=("", "_paper"))
    assert len(ours) == 12
    assert rounded_equal(ours.abs_spd, ours.abs_spd_paper).all()
    assert rounded_equal(ours.dpr, ours.dpr_paper).all()


def test_extraction_comparison(bench):
    paper = pd.read_csv(PAPER / "table3_extraction.csv")
    ours, corr = extraction_comparison(bench)
    ours = ours.merge(paper, on=["model", "contrast"], suffixes=("", "_paper"))
    assert len(ours) == 35
    assert rounded_equal(ours.place, ours.place_paper).all()
    assert rounded_equal(ours.force, ours.force_paper).all()
    assert round(corr["plcc"], 4) == 0.9914
    assert round(corr["srcc"], 4) == 0.9849


def test_side_preference(bench):
    paper = pd.read_csv(PAPER / "table5_side_preference.csv")
    ours = side_preference_table(bench).merge(paper, on=["model", "category"], suffixes=("", "_paper"))
    assert len(ours) == 49
    for col in ("left", "swap_consistency", "coverage_all"):
        assert rounded_equal(ours[col], ours[f"{col}_paper"]).all(), col
    vla = ours[~ours.model.isin(["Random policy", "Always-left"])]
    assert round(vla.groupby("model").coverage_all.first().mean(), 1) == 52.6
    internvla = vla[vla.model == "InternVLA-M1"].set_index("category").both_valid
    assert round(internvla["C1"], 1) == 24.1 and round(internvla["C4"], 1) == 26.2


def test_dataset_statistics(bench):
    table = dataset_statistics(bench).set_index("source")
    assert table.loc["pairs"].tolist() == [200, 200, 80_000]
    assert table.loc["focus"].tolist() == [1_000, 5_000, 1_200_000]
    assert table.loc["visbias"].tolist() == [1_000, 5_000, 1_200_000]
    assert table.loc["total"].tolist() == [2_200, 10_200, 2_480_000]
    assert bench.n_pairs == 6_200 and bench.n_questions == 200
    assert {c: int((bench.categories == c).sum()) for c in sorted(set(bench.categories))} == {
        "C1": 30, "C2": 29, "C3": 48, "C4": 34, "C5": 16, "C6": 29, "C7": 14}
