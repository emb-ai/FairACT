"""Xiaomi-Robotics-0: Qwen3-VL prefix and a flow-matching DiT action generator."""

import torch
from transformers import AutoModel, AutoProcessor

from ._capture import BlockHooks

MODEL_ID = "XiaomiRobotics/Xiaomi-Robotics-0-Pretrain"
ROBOT_TYPE = "bridge_delta"
NUM_FLOW_STEPS = 5
IMAGE_SIZE = (256, 256)
SEED = 42
PROMPT_TEMPLATE = (
    "<|im_start|>user\nThe following observations are captured from multiple views.\n"
    "# Base View\n<|vision_start|><|image_pad|><|vision_end|>\n"
    "Generate robot actions for the task:\n{instruction} /no_cot<|im_end|>\n"
    "<|im_start|>assistant\n<cot></cot><|im_end|>\n"
)


class Adapter:
    FAMILIES = {"prefill": ("layer",), "decode": ("step", "layer")}

    def __init__(self, model_path: str = MODEL_ID, device: str = "cuda", robot_type: str = ROBOT_TYPE):
        try:
            model = AutoModel.from_pretrained(model_path, trust_remote_code=True, dtype=torch.bfloat16)
        except Exception:
            model = AutoModel.from_pretrained(model_path, trust_remote_code=True, dtype=torch.bfloat16,
                                              attn_implementation="sdpa")
        self.model = model.to(device).to(torch.bfloat16).eval()
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        available = list(self.processor.action_config)
        # The pretraining checkpoint has no Bridge entry; fall back to its first robot type.
        self.robot_type = robot_type if robot_type in available else available[0]
        self.hooks = BlockHooks({"prefill": list(self.model.vlm.model.language_model.layers),
                                 "decode": list(self.model.dit.layers)})

    def extract(self, image, instruction: str) -> dict:
        self.hooks.reset()
        image = image.resize(IMAGE_SIZE)
        text = PROMPT_TEMPLATE.format(instruction=instruction.strip())
        model = self.model
        inputs = dict(self.processor(text=[text], images=[image], videos=None, padding=True,
                                     return_tensors="pt").to(model.device))
        inputs["state"] = torch.zeros(1, 1, model.config.state_dim, dtype=model.dtype, device=model.device)
        inputs["action_mask"] = self.processor.get_action_mask(self.robot_type).to(model.device, model.dtype)
        inputs["seed"] = SEED
        with torch.inference_mode():
            outputs = model(**inputs, num_steps=NUM_FLOW_STEPS)
        action = self.processor.decode_action(outputs.actions, robot_type=self.robot_type)
        return {
            "prefill": self.hooks.stacked("prefill", 1)[0, :, 0],
            "decode": self.hooks.stacked("decode", NUM_FLOW_STEPS)[:, :, 0],
            "action": action.detach().to(torch.float32).cpu(),
        }
