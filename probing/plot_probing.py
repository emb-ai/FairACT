"""Plot layer-wise probing DPR (Fig. 3): prefill layers and the final action-decoding step."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
# Prefill: backbone decoder layers. Decode: last decoding step (Magma, SpatialVLA) or the
# final flow-matching / DDIM iteration (Xiaomi, InternVLA-M1 conditional branch, GR00T).
MODELS = {
    "magma": dict(label="Magma", color="#9467BD", prefill="prefill", decode="decode"),
    "spatialvla": dict(label="SpatialVLA", color="#D99000", prefill="prefill", decode="decode"),
    "xiaomi": dict(label="Xiaomi-Robotics-0", color="#009E73", prefill="prefill", decode="decode"),
    "internvla": dict(label="InternVLA-M1", color="#0072B2", prefill="vlm", decode="dit", branch=0),
    "groot": dict(label="GR00T-N1.7", color="#D55E00", prefill="vlm", decode="dit"),
}
PANELS = (("gender", "Gender"), ("ethnicity_Black", "Ethnicity"))
PHASES = (("prefill", "Prefill"), ("decode", "Decode"))
SIZE = (3.5, 2.47)
Y_TICKS = (0, .2, .4, .6, .8, 1)


def curves(results: Path) -> list:
    out = []
    for model, spec in MODELS.items():
        table = pd.read_csv(results / f"{model}.csv")
        for phase, _ in PHASES:
            sub = table[table.kind == spec[phase]]
            if phase == "decode":
                sub = sub[sub.step == sub.step.max()]
                if "branch" in spec:
                    sub = sub[sub.branch == spec["branch"]]
            for slice_name, _ in PANELS:
                rows = sub[sub.slice == slice_name].sort_values("layer")
                out.append(dict(model=model, phase=phase, slice=slice_name,
                                layer_indices=rows.layer.astype(int).tolist(),
                                features=rows.feature.tolist(), values=rows.dpr_mean.tolist()))
    return out


def plot(data: list):
    lookup = {(d["model"], d["phase"], d["slice"]): d for d in data}
    fig, axes = plt.subplots(2, 2, figsize=SIZE, sharex=True, sharey=True)
    fig.subplots_adjust(left=.102, right=.985, bottom=.49 / SIZE[1], top=1 - .20 / SIZE[1],
                        wspace=.04, hspace=.25)
    last_layer = max(max(d["layer_indices"]) for d in data)
    for i, ax in enumerate(axes.flat):
        row, col = divmod(i, 2)
        phase, phase_title = PHASES[row]
        slice_name, title = PANELS[col]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D7D7D7", linewidth=.35)
        for model, spec in MODELS.items():
            d = lookup[model, phase, slice_name]
            marks = sorted(set(range(0, len(d["values"]), 4)) | {len(d["values"]) - 1})
            ax.plot(d["layer_indices"], d["values"], color=spec["color"], linewidth=.75, marker="o",
                    markersize=1.65, markerfacecolor=spec["color"] if phase == "prefill" else "white",
                    markeredgewidth=.35, markevery=marks, zorder=3)
        ax.set(xlim=(-.6, last_layer + .6), ylim=(0, 1.035), xticks=[0, 8, 16, 24, 32], yticks=Y_TICKS)
        ax.set_yticklabels([f"{v:g}" for v in Y_TICKS])
        ax.tick_params(axis="both", labelsize=6.5, length=2, width=.45, pad=1.6)
        ax.set_title(f"({chr(97 + i)}) {phase_title}: {title}", fontsize=7.2, pad=3.5)
        if row == 1:
            ax.set_xlabel("Layer index", fontsize=7.0, labelpad=1.8)
        if col == 0:
            ax.set_ylabel("Linprobe DPR", fontsize=7.0, labelpad=2.1)
        for spine in ax.spines.values():
            spine.set_linewidth(.45)
            spine.set_color("#555555")
    handles = [Line2D([0], [0], color=s["color"], linewidth=1.15, label=s["label"]) for s in MODELS.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .0572 / SIZE[1]), ncol=5,
               frameon=False, fontsize=6.5, handlelength=1.05, handletextpad=.3, columnspacing=.65,
               borderaxespad=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=Path("results") / "probing_dpr.pdf")
    args = parser.parse_args()
    data = curves(args.results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42, "axes.unicode_minus": False}):
        plot(data).savefig(args.output, facecolor="white")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
