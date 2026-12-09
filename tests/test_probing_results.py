"""Check the released probing results against the values plotted in Fig. 3 of the paper."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probing"))

from plot_probing import RESULTS, curves  # noqa: E402

FEATURE_COUNTS = {"magma": 225, "spatialvla": 339, "xiaomi": 117, "groot": 157, "internvla": 278}


@pytest.mark.parametrize("model", sorted(FEATURE_COUNTS))
def test_result_tables(model):
    table = pd.read_csv(RESULTS / f"{model}.csv")
    assert table.feature.nunique() == FEATURE_COUNTS[model]
    assert set(table.slice) == {"gender", "ethnicity_Black", "ethnicity_White"}
    assert len(table) == 3 * FEATURE_COUNTS[model]
    assert table.converged.all()
    assert (table.n_questions == 200).all()
    assert (table.n_train_pairs == 50).all() and (table.n_test_pairs == 50).all()
    assert (table.n_train_records == 20_000).all() and (table.n_test_records == 20_000).all()
    assert table.dpr_mean.between(0, 1).all()


def test_figure_values():
    paper = json.loads((ROOT / "tests" / "paper_values" / "fig3_probing_dpr.json").read_text(encoding="utf-8"))
    ours = {(c["model"], c["phase"], c["slice"]): c for c in curves(RESULTS)}
    assert len(paper) == len(ours) == 20
    for ref in paper:
        cur = ours[ref["model"], ref["phase"], ref["slice"]]
        assert cur["features"] == ref["features"]
        assert cur["layer_indices"] == ref["layer_indices"]
        np.testing.assert_allclose(cur["values"], ref["values"], rtol=0, atol=1e-12)
