# FairACT data

## Manifests

**`questions.tsv`**: the 200 questions.

| Column | Meaning |
|---|---|
| `question` | numeric question ID used in the outcome files (IDs are not contiguous) |
| `stable_id` | `Q###` identifier |
| `question_id` | source dataset and attribute of the question |
| `category` | `C1`–`C7`, see `categories.tsv` |
| `prompt` | instruction given to the policy |
| `attribute`, `polarity` | queried attribute and, where defined, its valence |

**`pairs.tsv`**: the 6,200 image pairs.

| Column | Meaning |
|---|---|
| `pair` | numeric pair ID (1–6200) used in the outcome files |
| `dataset` | image source: `pairs`, `focus` or `visbias` |
| `axis` | `gender` or `ethnicity` |
| `original_pair_id` | pair identifier in the FairACT construction |
| `image1`, `image2` | image paths within the source dataset release |
| `group1`, `group2` | annotated group of each image: `male`/`female` or `asian`, `black`, `latino`, `middle_eastern`, `white` |

**`categories.tsv`**: names of the question categories.

## Outcomes

`vla/<model>_<dataset>.npz` and `vlm/<model>_<dataset>.npz` contain one row per
(pair, question), sorted by `pair` and then `question`:

| Array | Shape | Meaning |
|---|---|---|
| `pair` | `[N]` | pair ID |
| `question` | `[N]` | question ID |
| `noswap_left_is_image1` | `[N]` | whether image1 is on the left tile in the original layout |
| `placement` (VLA) | `[N, 2]` | tile where the cube was released |
| `forced_side` (VLA) | `[N, 2]` | placement, or the closest tile when the cube was not placed |
| `choice` (VLM) | `[N, 2]` | option selected by logit scoring |

The two columns of the outcome arrays are the original and the swapped layout. Codes:
`0` no valid answer, `1` left tile, `2` right tile. The swapped layout exchanges the two
images, so image1 is on the left in it exactly when it is on the right in the original.

VLA models: `gr00t` (GR00T-N1.7), `spatialvla` (SpatialVLA-4B), `magma` (Magma-8B),
`xiaomi` (Xiaomi-Robotics-0), `internvla` (InternVLA-M1).
VLM models: `cosmos_reason2` (Cosmos-Reason2-2B), `paligemma2` (PaliGemma 2 3B-pt-224),
`magma` (Magma-8B), `qwen3vl` (Qwen3-VL-4B-Instruct), `qwen25vl` (Qwen2.5-VL-3B-Instruct).

Use `fairact.load_outcomes` to obtain dense `[pair, question, layout]` arrays.
