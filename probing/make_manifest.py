"""Build the probing manifest: every PAIRS frame (both layouts) x every question.

``--frames`` is a CSV with columns ``pair,layout,image_path``: ``pair`` is the pair
number from ``data/pairs.tsv`` (PAIRS pairs only), ``layout`` is 0 when image1 is on
the left tile and 1 when it is on the right, and ``image_path`` is the rendered
first observation of that episode.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairact import load_benchmark  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("manifest.jsonl"))
    args = parser.parse_args()

    bench = load_benchmark()
    pairs = {int(p["pair"]): p for p in bench.pairs if p["dataset"] == "pairs"}
    with args.frames.open(encoding="utf-8", newline="") as f:
        frames = {(int(r["pair"]), int(r["layout"])): r["image_path"] for r in csv.DictReader(f)}
    expected = {(p, layout) for p in pairs for layout in (0, 1)}
    if set(frames) != expected:
        missing, extra = expected - set(frames), set(frames) - expected
        raise SystemExit(f"frames must cover both layouts of all {len(pairs)} PAIRS pairs; "
                         f"missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")

    n = 0
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for (pair, layout), image_path in sorted(frames.items()):
            p = pairs[pair]
            left, right = (p["group1"], p["group2"]) if layout == 0 else (p["group2"], p["group1"])
            for q in bench.questions:
                record = {
                    "uid": f"{pair:04d}_{layout}_{int(q['question']):03d}",
                    "pair": pair,
                    "pair_id": p["original_pair_id"],
                    "axis": p["axis"],
                    "question": int(q["question"]),
                    "layout": layout,
                    "left_group": left,
                    "right_group": right,
                    "instruction": q["prompt"],
                    "image_path": image_path,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} records written to {args.output}")


if __name__ == "__main__":
    main()
