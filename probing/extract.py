"""Run a VLA policy on every manifest record and save its last-token activations.

One ``<uid>.pt`` file is written per record with the captured activation families
(native dtype), the policy output and the axis names of every family. Existing
files are skipped, so interrupted runs can be resumed; use ``--shard-index`` and
``--shard-count`` to split the manifest across GPUs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import ADAPTERS, load_adapter  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ADAPTERS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", help="checkpoint directory or Hugging Face model ID")
    parser.add_argument("--repo-path", help="official source repository (GR00T, InternVLA-M1)")
    parser.add_argument("--qwen-path", help="Qwen2.5-VL-3B-Instruct config/processor files (InternVLA-M1)")
    parser.add_argument("--dino-path", help="local DINOv2 torch.hub checkout (InternVLA-M1)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    records = records[args.shard_index::args.shard_count]
    todo = [r for r in records if not (args.output_dir / f"{r['uid']}.pt").exists()]
    print(f"{len(records)} records in shard, {len(todo)} to extract", flush=True)
    if not todo:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    kwargs = {"device": args.device}
    for key in ("model_path", "repo_path", "qwen_path", "dino_path"):
        if getattr(args, key):
            kwargs[key] = getattr(args, key)
    adapter = load_adapter(args.model, **kwargs)
    torch.manual_seed(42)

    for i, record in enumerate(todo, 1):
        with Image.open(record["image_path"]) as image:
            tensors = adapter.extract(image.convert("RGB"), record["instruction"])
        for name, value in tensors.items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise RuntimeError(f"non-finite {name} for {record['uid']}")
        payload = {"uid": record["uid"], "model": args.model, "axes": adapter.FAMILIES, "tensors": tensors}
        path = args.output_dir / f"{record['uid']}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        if i % 100 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} extracted", flush=True)


if __name__ == "__main__":
    main()
