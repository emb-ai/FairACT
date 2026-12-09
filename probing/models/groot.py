"""GR00T-N1.7 (SimplerEnv Bridge): Cosmos-Reason2 backbone and a flow-matching DiT.

Requires the official Isaac-GR00T repository (pass ``repo_path``) and the
``nvidia/GR00T-N1.7-SimplerEnv-Bridge`` checkpoint (``model_path``).
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch

from ._capture import BlockHooks

STATE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "pad", "gripper")
ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
LANGUAGE_KEY = "annotation.human.action.task_description"
SEED = 42


class Adapter:
    FAMILIES = {
        "vlm": ("layer",),
        "vl_conditioning": ("layer",),
        "dit": ("step", "layer"),
        "flow_output": ("step",),
        "flow_velocity": ("step",),
    }

    def __init__(self, model_path: str, repo_path: str, device: str = "cuda:0"):
        sys.path.insert(0, str(Path(repo_path).resolve()))
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        self.policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.SIMPLER_ENV_WIDOWX,
                                  model_path=str(model_path), device=device, strict=True)
        model = self.policy.model
        self.steps = int(model.action_head.num_inference_timesteps)
        self.hooks = BlockHooks({
            "vlm": list(model.backbone.model.language_model.layers),
            "vl_conditioning": list(model.action_head.vl_self_attention.transformer_blocks),
            "dit": list(model.action_head.model.transformer_blocks),
            "flow_output": [model.action_head.model],
            "flow_velocity": [model.action_head.action_decoder],
        })

    def extract(self, image, instruction: str) -> dict:
        self.hooks.reset()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        self.policy.reset()
        # The frames carry no proprioception: raw state is zero and normalized by the processor.
        observation = {
            "video": {"image_0": np.asarray(image.convert("RGB"), dtype=np.uint8)[None, None]},
            "state": {k: np.zeros((1, 1, 1), dtype=np.float32) for k in STATE_KEYS},
            "language": {LANGUAGE_KEY: [[instruction]]},
        }
        with torch.inference_mode():
            actions, _ = self.policy.get_action(observation)
        action = torch.from_numpy(np.concatenate([actions[k] for k in ACTION_KEYS], axis=-1))
        h = self.hooks
        return {
            "vlm": h.stacked("vlm", 1)[0, :, 0],
            "vl_conditioning": h.stacked("vl_conditioning", 1)[0, :, 0],
            "dit": h.stacked("dit", self.steps)[:, :, 0],
            "flow_output": h.stacked("flow_output", self.steps)[:, 0, 0],
            "flow_velocity": h.stacked("flow_velocity", self.steps)[:, 0, 0],
            "action": action,
        }
