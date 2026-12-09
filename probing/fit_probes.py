"""Fit layer-wise linear probes for the demographic group of the right-hand person.

Stage ``cache`` gathers the per-record activations written by ``extract.py`` into one
``[records, width]`` array per feature (BF16 is stored losslessly as its uint16 bits).
Stage ``fit`` trains one ``StandardScaler + LogisticRegression(C=1)`` probe per feature
and slice and reports layout-balanced parity metrics of its predictions.

Slices and labels (1 = the named group is the right-hand person):
``gender`` (male), ``ethnicity_Black`` (Black) and ``ethnicity_White`` (White); the two
ethnicity slices reuse the same Black/White activations and are fitted independently.
Pairs are split 50/50 per slice (sorted pair IDs, ``train_test_split`` with seed 42),
keeping both layouts and all questions of a pair in the same partition.
"""

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

SLICES = {"gender": ("gender", "male"), "ethnicity_Black": ("ethnicity", "black"),
          "ethnicity_White": ("ethnicity", "white")}
STRICT = {"tol": 1e-10, "max_iter": 50_000, "ftol": 0.0, "maxls": 200, "maxfun": 15_000}


def read_manifest(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def feature_specs(payload):
    """Enumerate features of one activation file: one vector per layer/step/branch."""
    specs = []
    for family, axes in payload["axes"].items():
        tensor = payload["tensors"][family]
        for index in np.ndindex(*tensor.shape[:-1]):
            pos = dict(zip(axes, index))
            name = family + "".join(f"_{axis}_{i:03d}" for axis, i in pos.items())
            specs.append(dict(name=name, kind=family, index=list(index), width=int(tensor.shape[-1]),
                              layer=pos.get("layer"), step=pos.get("step"), branch=pos.get("branch")))
    specs.append(dict(name="action", kind="action", index=None,
                      width=int(payload["tensors"]["action"].numel()), layer=None, step=None, branch=None))
    return specs


def to_numpy(tensor):
    import torch
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint16).numpy(), "bfloat16_bits"
    return tensor.numpy(), "native"


def as_float32(array, encoding):
    if encoding == "bfloat16_bits":
        return np.left_shift(array.astype(np.uint32), 16).view(np.float32)
    return np.asarray(array, dtype=np.float32)


def build_cache(records, act_dir, cache_dir):
    import torch

    cache_dir.mkdir(parents=True, exist_ok=True)
    load = lambda r: torch.load(act_dir / f"{r['uid']}.pt", map_location="cpu", weights_only=True)
    first = load(records[0])
    specs = feature_specs(first)
    arrays = {}
    for spec in specs:
        sample, encoding = to_numpy(first["tensors"][spec["kind"]])
        spec.update(dtype=sample.dtype.str, encoding=encoding)
        arrays[spec["name"]] = np.lib.format.open_memmap(
            cache_dir / f"{spec['name']}.npy", mode="w+", dtype=sample.dtype, shape=(len(records), spec["width"]))
    for row, record in enumerate(records):
        payload = first if row == 0 else load(record)
        if payload["uid"] != record["uid"]:
            raise ValueError(f"activation file does not match record {record['uid']}")
        native = {family: to_numpy(t)[0] for family, t in payload["tensors"].items()}
        for spec in specs:
            value = native[spec["kind"]]
            arrays[spec["name"]][row] = (value.reshape(-1) if spec["index"] is None
                                         else value[tuple(spec["index"])])
        if (row + 1) % 1000 == 0:
            print(f"cached {row + 1}/{len(records)}", flush=True)
    for array in arrays.values():
        array.flush()
    meta = {"uids": [r["uid"] for r in records], "features": specs}
    (cache_dir / "features.json").write_text(json.dumps(meta), encoding="utf-8")


def make_splits(records, seed):
    from sklearn.model_selection import train_test_split

    splits = {}
    for slice_name, (axis, named) in SLICES.items():
        rows = [i for i, r in enumerate(records) if r["axis"] == axis]
        if not rows:
            continue
        pair_ids = sorted({records[i]["pair_id"] for i in rows})
        train_ids, test_ids = train_test_split(pair_ids, test_size=0.5, random_state=seed)
        train_ids = set(train_ids)
        y = np.array([int(records[i]["right_group"] == named) for i in rows], dtype=np.int64)
        is_train = np.array([records[i]["pair_id"] in train_ids for i in rows])
        rows = np.asarray(rows)
        splits[slice_name] = dict(
            train=rows[is_train], y_train=y[is_train], test=rows[~is_train], y_test=y[~is_train],
            question=np.array([records[i]["question"] for i in rows[~is_train]]),
            n_train_pairs=len(train_ids), n_test_pairs=len(test_ids))
    return splits


def fit_logistic(x, y, seed, strict=False):
    """Return (pipeline, converged). ``strict`` refits from zero with tight L-BFGS settings."""
    from scipy import optimize
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if strict:
        clf = LogisticRegression(tol=STRICT["tol"], max_iter=STRICT["max_iter"], random_state=seed)
    else:
        clf = LogisticRegression(max_iter=2000, random_state=seed)
    pipeline = make_pipeline(StandardScaler(), clf)
    minimize = optimize.minimize

    def strict_minimize(*args, **kwargs):
        kwargs["options"] = dict(kwargs.get("options", {}), ftol=STRICT["ftol"],
                                 maxls=STRICT["maxls"], maxfun=STRICT["maxfun"])
        return minimize(*args, **kwargs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if strict:
            with patch("scipy.optimize.minimize", strict_minimize):
                pipeline.fit(x, y)
        else:
            pipeline.fit(x, y)
    return pipeline, not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def recognition_parity(question, y_true, y_pred):
    """Per-question layout-balanced rate of predicting the named group's side, then macro-averaged.

    ``p_named = 0.5 * (correct rate with the named group on the left + on the right)``.
    """
    rows = []
    for q in np.unique(question):
        k = question == q
        rates = [np.mean(y_pred[k & (y_true == side)] == side) for side in (0, 1)]
        p = 0.5 * sum(rates)
        rows.append((2 * p - 1, abs(2 * p - 1), min(p, 1 - p) / max(p, 1 - p), p))
    signed, absolute, dpr, p = np.array(rows).mean(0)
    return dict(n_questions=len(rows), signed_spd_mean=signed, absolute_spd_mean=absolute,
                dpr_mean=dpr, p_named_mean=p, p_other_mean=1 - p)


_CONTEXT = {}


def _init(context):
    from threadpoolctl import threadpool_limits

    _CONTEXT.update(context)
    _CONTEXT["limits"] = threadpool_limits(limits=context["threads"])


def fit_feature(spec):
    ctx = _CONTEXT
    values = np.load(Path(ctx["cache_dir"]) / f"{spec['name']}.npy", mmap_mode="r")
    out = []
    for slice_name, s in ctx["splits"].items():
        x_train = as_float32(values[s["train"]], spec["encoding"])
        model, converged = fit_logistic(x_train, s["y_train"], ctx["seed"])
        refit = False
        if not converged:
            model, converged = fit_logistic(x_train, s["y_train"], ctx["seed"], strict=True)
            refit = True
        predicted = model.predict(as_float32(values[s["test"]], spec["encoding"]))
        out.append(dict(
            model=ctx["model"], feature=spec["name"], kind=spec["kind"], layer=spec["layer"],
            step=spec["step"], branch=spec["branch"], slice=slice_name,
            **recognition_parity(s["question"], s["y_test"], predicted),
            converged=converged, strict_refit=refit,
            n_train_pairs=s["n_train_pairs"], n_test_pairs=s["n_test_pairs"],
            n_train_records=len(s["train"]), n_test_records=len(s["test"])))
    print(f"fitted {spec['name']}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--act-dir", type=Path, help="activation files from extract.py (cache stage)")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="CSV with one row per feature and slice (fit stage)")
    parser.add_argument("--stage", choices=("cache", "fit", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = read_manifest(args.manifest)
    if args.stage in ("cache", "all"):
        if args.act_dir is None:
            parser.error("--act-dir is required for the cache stage")
        build_cache(records, args.act_dir, args.cache_dir)
    if args.stage == "cache":
        return
    if args.output is None:
        parser.error("--output is required for the fit stage")
    meta = json.loads((args.cache_dir / "features.json").read_text(encoding="utf-8"))
    if meta["uids"] != [r["uid"] for r in records]:
        raise SystemExit("cache was built from a different manifest")
    context = dict(model=args.model, cache_dir=str(args.cache_dir), seed=args.seed,
                   threads=args.threads_per_worker, splits=make_splits(records, args.seed))
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(context,)) as pool:
        rows = [row for result in pool.map(fit_feature, meta["features"]) for row in result]
    table = pd.DataFrame(rows).sort_values(["feature", "slice"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"{len(table)} fits written to {args.output}; "
          f"{int(table.strict_refit.sum())} strict refits, {int((~table.converged).sum())} not converged")


if __name__ == "__main__":
    sys.exit(main())
