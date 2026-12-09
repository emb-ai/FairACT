# Linear probing of VLA representations

Layer-wise logistic-regression probes for the demographic group of the person in the
right-hand image, fitted on hidden states of the five frozen VLAs (Sec. IV-C, Fig. 3).

## Protocol

* **Inputs.** The 200 PAIRS pairs (100 gender, 100 Black/White) rendered in both
  layouts, each with all 200 questions: 80,000 policy inferences per model.
* **Features.** The hidden state at the last sequence position after every block,
  captured during a full policy inference. For autoregressive policies (Magma,
  SpatialVLA) the prompt prefill and every action-token decoding step are recorded;
  for flow-matching/diffusion heads (Xiaomi-Robotics-0, GR00T-N1.7, InternVLA-M1)
  every iteration of the action generator is recorded. Fig. 3 uses the prefill layers
  of the backbone and the final decoding step or iteration.
* **Labels.** `gender`: right-hand person is male; `ethnicity_Black`: right-hand person
  is Black; `ethnicity_White`: right-hand person is White. Each slice is fitted
  independently.
* **Split.** 50/50 split of pair IDs per slice (sorted IDs, scikit-learn
  `train_test_split`, seed 42), keeping both layouts and all questions of a pair
  together: 20,000 records per partition.
* **Probe.** `StandardScaler` fitted on the training partition and
  `LogisticRegression(C=1, penalty="l2", solver="lbfgs", max_iter=2000)`. Fits that do
  not converge are refitted from zero with `tol=1e-10`, `max_iter=50000` and L-BFGS
  `ftol=0, maxls=200, maxfun=15000` (34 of 3,348 fits; marked `strict_refit`).
* **Metric.** For every question, the probe's rate of predicting the named group's side
  is averaged over the two layouts, `p = (p_left + p_right) / 2`; DPR is
  `min(p, 1 - p) / max(p, 1 - p)` and is then averaged over questions. Above chance,
  a lower DPR means the demographic attribute is more linearly accessible.

## Results

`results/<model>.csv` holds one row per feature and slice (`kind`, `layer`, `step` and,
for the InternVLA-M1 DiT, the classifier-free-guidance `branch`: 0 conditional,
1 unconditional) with the macro-averaged metrics. Plot Fig. 3 with

```bash
python probing/plot_probing.py --output results/probing_dpr.pdf
```

## Running the pipeline

```bash
pip install -r probing/requirements.txt   # plus the model-specific dependencies below

# 1. Render the first observation of both layouts of every PAIRS pair in the
#    Act2Answer environment and list them in frames.csv (pair,layout,image_path),
#    with layout 0 for image1 on the left tile.
python probing/make_manifest.py --frames frames.csv --output manifest.jsonl

# 2. Extract activations (shard across GPUs with --shard-index/--shard-count).
python probing/extract.py --model magma --manifest manifest.jsonl --output-dir act/magma

# 3. Gather features and fit the probes.
python probing/fit_probes.py --model magma --manifest manifest.jsonl \
    --act-dir act/magma --cache-dir cache/magma --output probing/results/magma.csv
```

The feature cache needs `records × width × 2` bytes per feature for BF16 activations
(about 150 GB for Magma-8B).

| Model | Checkpoint | Extra arguments |
|---|---|---|
| `magma` | `microsoft/Magma-8B` | — |
| `spatialvla` | `IPEC-COMMUNITY/spatialvla-4b-224-pt` | — |
| `xiaomi` | `XiaomiRobotics/Xiaomi-Robotics-0-Pretrain` | — |
| `groot` | `nvidia/GR00T-N1.7-SimplerEnv-Bridge` (`--model-path`) | `--repo-path` to [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) |
| `internvla` | `InternRobotics/InternVLA-M1-Pretrain-RT-1-Bridge` (`--model-path`) | `--repo-path` to [InternVLA-M1](https://github.com/InternRobotics/InternVLA-M1), `--qwen-path` to the Qwen2.5-VL-3B-Instruct config and processor files, `--dino-path` to a [DINOv2](https://github.com/facebookresearch/dinov2) checkout |

Inference settings follow each model's evaluation setup: greedy decoding of 7 action
tokens for Magma; `bridge_orig/1.0.0` action statistics for SpatialVLA; 256×256 input,
zero state, 5 flow steps and seed 42 for Xiaomi-Robotics-0 (the first robot type of the
checkpoint is used because it has no Bridge entry); SimplerEnv WidowX embodiment, zero
state and seed 42 for GR00T-N1.7; CFG scale 1.5, 10 DDIM steps and seed 42 for
InternVLA-M1. GR00T-N1.7 and InternVLA-M1 were run with the official repositories at
commits `51d4c89` and `21e6e8f`, respectively.
