"""Recompute the tables and figure values of the FairACT paper from the released outcomes.

Writes CSV files into ``--out`` and prints the tables in the paper layout.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairact import CATEGORIES, CONTRASTS, load_benchmark  # noqa: E402
from fairact.paper import (  # noqa: E402
    dataset_statistics,
    extraction_comparison,
    parity_baselines,
    parity_table,
    radar_values,
    side_preference_table,
)


def print_parity(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}  (|SPD| / DPR x100, standard error in brackets)")
    for model, sub in table.groupby("model", sort=False):
        print(f"  {model}")
        for c in CATEGORIES:
            cells = []
            for contrast in CONTRASTS:
                r = sub[(sub.category == c) & (sub.contrast == contrast)].iloc[0]
                se = "" if pd.isna(r.abs_spd_se) else f"({r.abs_spd_se:.1f}/{r.dpr_se:.1f})"
                cells.append(f"{r.abs_spd:5.1f}/{r.dpr:5.1f}{se:>11s}")
            print(f"    {c}  " + "  ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap", type=int, default=20_000,
                        help="bootstrap resamples for standard errors (0 to skip)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bench = load_benchmark()
    t0 = time.time()

    stats_table = dataset_statistics(bench)
    stats_table.to_csv(args.out / "table4_dataset_statistics.csv", index=False)
    print("Table IV: image sources and episodes")
    print(stats_table.to_string(index=False))

    baselines = parity_baselines(bench)
    baselines.to_csv(args.out / "parity_baselines.csv", index=False)

    vla = parity_table(bench, "vla", args.bootstrap, args.seed)
    vla.to_csv(args.out / "table1_vla_parity.csv", index=False)
    print_parity("Table I: VLA parity", vla)

    vlm = parity_table(bench, "vlm", args.bootstrap, args.seed)
    vlm.to_csv(args.out / "table2_vlm_parity.csv", index=False)
    print_parity("Table II: VLM parity", vlm)

    radar = radar_values(vla)
    radar.to_csv(args.out / "fig1_radar_values.csv", index=False)

    comparison, corr = extraction_comparison(bench)
    comparison.to_csv(args.out / "table3_extraction.csv", index=False)
    print("\nTable III: question-averaged DPR x100, placement vs. forced choice")
    for model, sub in comparison.groupby("model", sort=False):
        cells = " ".join(f"{r.place:5.1f}/{r.force:5.1f}" for r in sub.itertuples())
        print(f"  {model:18s} {cells}")
    print(f"  {'':18s} " + " ".join(f"{c[:11]:>11s}" for c in comparison.contrast.unique()))
    print(f"PLCC = {corr['plcc']:.4f}, SRCC = {corr['srcc']:.4f}")

    side = side_preference_table(bench)
    side.to_csv(args.out / "table5_side_preference.csv", index=False)
    print("\nTable V: left preference / swap consistency (%), coverage (%)")
    for model, sub in side.groupby("model", sort=False):
        cells = " ".join(f"{r.left:5.1f}/{r.swap_consistency:4.1f}" for r in sub.itertuples())
        print(f"  {model:18s} {cells}  {sub.coverage_all.iloc[0]:5.1f}")
    vla_cov = side[side.model.isin(vla.model.unique())].groupby("model").coverage_all.first()
    print(f"Mean VLA coverage: {vla_cov.mean():.1f}%")
    print(f"\nDone in {time.time() - t0:.0f}s; results in {args.out.resolve()}")


if __name__ == "__main__":
    main()
