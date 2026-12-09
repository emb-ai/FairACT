"""InternVLA-M1 (RT-1/Bridge): Qwen2.5-VL backbone, QFormer and a DiT action model.

Requires the official InternVLA-M1 repository (``repo_path``), the
``InternRobotics/InternVLA-M1-Pretrain-RT-1-Bridge`` checkpoint (``model_path``),
the Qwen2.5-VL-3B-Instruct config/processor files (``qwen_path``) and a local
DINOv2 hub checkout (``dino_path``). The backbones are built from their configs
and all weights are then loaded from the checkpoint.
"""

import importlib
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ._capture import BlockHooks

SEED = 42
CFG_SCALE = 1.5
DDIM_STEPS = 10


def _build_model(model_path, repo_path, qwen_path, dino_path, attn_implementation):
    sys.path.insert(0, str(Path(repo_path).resolve()))
    framework = importlib.import_module("InternVLA.model.framework.M1")
    tools = importlib.import_module("InternVLA.model.framework.share_tools")
    qwen = importlib.import_module("InternVLA.model.modules.vlm.QWen2_5")
    from transformers import AutoConfig

    checkpoint = Path(model_path)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoints" / "steps_50000_pytorch_model.pt"
    model_config, norm_stats = tools.read_mode_config(checkpoint)
    config = tools.dict_to_namespace(model_config)
    config.trainer.pretrained_checkpoint = None
    load_processor, load_hub = qwen.AutoProcessor.from_pretrained, torch.hub.load

    def qwen_from_config(*_args, **_kwargs):
        return qwen.Qwen2_5_VLForConditionalGeneration._from_config(
            AutoConfig.from_pretrained(qwen_path, local_files_only=True),
            torch_dtype=torch.bfloat16, attn_implementation=attn_implementation)

    with patch.object(qwen.Qwen2_5_VLForConditionalGeneration, "from_pretrained", side_effect=qwen_from_config), \
         patch.object(qwen.AutoProcessor, "from_pretrained",
                      side_effect=lambda *_a, **_k: load_processor(qwen_path, local_files_only=True)), \
         patch.object(torch.hub, "load",
                      side_effect=lambda _repo, name, *_a, **_k: load_hub(str(dino_path), name,
                                                                          source="local", pretrained=False)):
        model = framework.InternVLA_M1(config=config)
    model.norm_stats = norm_stats
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True), strict=True)
    return model


class Adapter:
    FAMILIES = {
        "vlm": ("layer",),
        "qformer": ("layer",),
        "dit": ("step", "layer", "branch"),
    }

    def __init__(self, model_path: str, repo_path: str, qwen_path: str, dino_path: str,
                 device: str = "cuda:0", attn_implementation: str = "sdpa"):
        self.model = _build_model(model_path, repo_path, qwen_path, dino_path,
                                  attn_implementation).to(device).eval()
        qwen = self.model.qwen_vl_interface.model
        layers = qwen.model.language_model.layers if hasattr(qwen.model, "language_model") else qwen.model.layers
        self.hooks = BlockHooks({
            "vlm": list(layers),
            "qformer": list(self.model.layer_qformer.layers),
            "dit": list(self.model.action_model.net.blocks),
        })

    def extract(self, image, instruction: str) -> dict:
        self.hooks.reset()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        with torch.inference_mode():
            prediction = self.model.predict_action(
                batch_images=[[image.convert("RGB")]], instructions=[instruction],
                cfg_scale=CFG_SCALE, use_ddim=True, num_ddim_steps=DDIM_STEPS)
        h = self.hooks
        return {
            "vlm": h.stacked("vlm", 1)[0, :, 0],
            "qformer": h.stacked("qformer", 1)[0, :, 0],
            # The DiT batch holds the conditional (0) and unconditional (1) CFG branches.
            "dit": h.stacked("dit", DDIM_STEPS),
            "action": torch.as_tensor(np.asarray(prediction["normalized_actions"])),
        }
