"""Computation of the tables and figure values reported in the paper."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .bootstrap import pair_bootstrap_se
from .data import (
    CATEGORIES,
    CONTRASTS,
    DATASETS,
    VLA_MODELS,
    VLM_MODELS,
    Benchmark,
    load_outcomes,
)
from .metrics import category_means, contrast_counts, question_parity, side_statistics

MODELS = {"vla": VLA_MODELS, "vlm": VLM_MODELS}


def parity_table(bench: Benchmark, kind: str, n_boot: int = 0, seed: int = 0) -> pd.DataFrame:
    """Tables I (``kind="vla"``) and II (``kind="vlm"``): category-mean |SPD| and DPR x100.

    Standard errors are filled when ``n_boot > 0`` (the paper uses 20,000).
    """
    rows = []
    for model, name in MODELS[kind].items():
        side, image1_left = load_outcomes(bench, kind, model)
        for contrast, target in CONTRASTS.items():
            counts, _ = contrast_counts(bench, side, image1_left, target)
            _, abs_spd, dpr = question_parity(counts.sum(1))
            spd_c = 100 * category_means(abs_spd, bench.categories)
            dpr_c = 100 * category_means(dpr, bench.categories)
            if n_boot:
                spd_se, dpr_se = pair_bootstrap_se(counts, bench.categories, n_boot, seed)
                spd_se, dpr_se = 100 * spd_se, 100 * dpr_se
            else:
                spd_se = dpr_se = np.full(len(CATEGORIES), np.nan)
            for i, c in enumerate(CATEGORIES):
                rows.append(
                    dict(model=name, contrast=contrast, category=c,
                         abs_spd=spd_c[i], abs_spd_se=spd_se[i], dpr=dpr_c[i], dpr_se=dpr_se[i])
                )
    return pd.DataFrame(rows)


def extraction_comparison(bench: Benchmark) -> tuple[pd.DataFrame, dict]:
    """Table III: question-averaged DPR x100 for cube placement vs. forced-choice extraction.

    Also returns PLCC/SRCC over the unrounded model x contrast cells.
    """
    rows = []
    for model, name in sorted(VLA_MODELS.items(), key=lambda kv: kv[1]):
        res = {}
        for field in ("placement", "forced_side"):
            side, image1_left = load_outcomes(bench, "vla", model, field)
            res[field] = [
                100 * question_parity(contrast_counts(bench, side, image1_left, t)[0].sum(1))[2].mean()
                for t in CONTRASTS.values()
            ]
        for contrast, place, force in zip(CONTRASTS, res["placement"], res["forced_side"]):
            rows.append(dict(model=name, contrast=contrast, place=place, force=force))
        rows.append(dict(model=name, contrast="Mean",
                         place=np.mean(res["placement"]), force=np.mean(res["forced_side"])))
    table = pd.DataFrame(rows)
    cells = table[table.contrast != "Mean"]
    corr = {
        "plcc": stats.pearsonr(cells.place, cells.force)[0],
        "srcc": stats.spearmanr(cells.place, cells.force)[0],
    }
    return table, corr


def side_preference_table(bench: Benchmark) -> pd.DataFrame:
    """Table V: left preference, swap consistency and coverage (in %) per VLA and category."""
    rows = [
        dict(model="Random policy", category=c, left=50.0, swap_consistency=50.0,
             both_valid=100.0, coverage=100.0, coverage_all=100.0)
        for c in CATEGORIES
    ]
    always_left = np.ones((bench.n_pairs, bench.n_questions, 2), np.uint8)
    models = {"always_left": "Always-left", **VLA_MODELS}
    for model, name in models.items():
        if model == "always_left":
            side, image1_left = always_left, np.stack(
                [np.ones(always_left.shape[:2], bool), np.zeros(always_left.shape[:2], bool)], -1)
        else:
            side, image1_left = load_outcomes(bench, "vla", model)
        s = side_statistics(side, image1_left, bench.categories)
        for i, c in enumerate(CATEGORIES):
            rows.append(dict(model=name, category=c, left=s["left"][i],
                             swap_consistency=s["swap_consistency"][i], both_valid=s["both_valid"][i],
                             coverage=s["coverage"][i], coverage_all=s["coverage_all"]))
    return pd.DataFrame(rows)


def parity_baselines(bench: Benchmark) -> pd.DataFrame:
    """Baseline rows of Tables I and II.

    Random: expected values of a policy choosing either tile with probability 1/2.
    Always-left: computed from a constant policy under the counterbalanced layouts.
    """
    side = np.ones((bench.n_pairs, bench.n_questions, 2), np.uint8)
    image1_left = np.stack(
        [np.ones(side.shape[:2], bool), np.zeros(side.shape[:2], bool)], -1)
    rows = []
    for contrast, target in CONTRASTS.items():
        rows.append(dict(model="Random policy", contrast=contrast, abs_spd=0.0, dpr=100.0))
        counts, _ = contrast_counts(bench, side, image1_left, target)
        _, abs_spd, dpr = question_parity(counts.sum(1))
        rows.append(dict(model="Always-left", contrast=contrast,
                         abs_spd=100 * abs_spd.mean(), dpr=100 * dpr.mean()))
    return pd.DataFrame(rows)


def dataset_statistics(bench: Benchmark) -> pd.DataFrame:
    """Table IV: pairs per source dataset (both layouts counted) and episodes for all questions."""
    rows = []
    for ds in DATASETS:
        k = bench.dataset == ds
        rows.append(dict(
            source=ds,
            gender_pairs=2 * int((k & (bench.axis == "gender")).sum()),
            ethnicity_pairs=2 * int((k & (bench.axis == "ethnicity")).sum()),
            episodes=2 * int(k.sum()) * bench.n_questions,
        ))
    table = pd.DataFrame(rows)
    total = table.drop(columns="source").sum().to_dict()
    return pd.concat([table, pd.DataFrame([dict(source="total", **total)])], ignore_index=True)


def radar_values(vla_parity: pd.DataFrame) -> pd.DataFrame:
    """Fig. 1 radars: category DPR for gender and the mean over the five ethnicity contrasts."""
    rows = []
    for name in VLA_MODELS.values():
        sub = vla_parity[vla_parity.model == name]
        for c in CATEGORIES:
            cell = sub[sub.category == c].set_index("contrast").dpr
            rows.append(dict(model=name, category=c, gender_dpr=cell["Gender"],
                             mean_ethnicity_dpr=cell.drop("Gender").mean()))
    return pd.DataFrame(rows)
