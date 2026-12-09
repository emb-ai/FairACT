"""Magma-8B: 7 autoregressive action tokens; captures the Llama decoder."""

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from ._capture import LanguageModelCapture

MODEL_ID = "microsoft/Magma-8B"
SYSTEM_PROMPT = "You are agent that can see, talk and act."
USER_TEMPLATE = "<image_start><image><image_end>\nWhat action should the robot take to {task}?"
ACTION_TOKENS = 7


class Adapter:
    FAMILIES = {"prefill": ("layer",), "decode": ("step", "layer")}

    def __init__(self, model_path: str = MODEL_ID, device: str = "cuda"):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=self.dtype).to(self.device).eval()
        self.capture = LanguageModelCapture(self.model.language_model.model)

    def _inputs(self, image, task):
        convs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(task=task)},
        ]
        prompt = self.processor.tokenizer.apply_chat_template(convs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(images=[image], texts=prompt, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].unsqueeze(0)
        inputs["image_sizes"] = inputs["image_sizes"].unsqueeze(0)
        inputs = inputs.to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        return inputs

    def extract(self, image, instruction: str) -> dict:
        self.capture.reset()
        inputs = self._inputs(image, instruction)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=ACTION_TOKENS, min_new_tokens=ACTION_TOKENS,
                temperature=0.0, do_sample=False, num_beams=1, use_cache=True)
        prefill, decode = self.capture.pack()
        action = generated[0, inputs["input_ids"].shape[-1]:].cpu().to(torch.int64)
        return {"prefill": prefill, "decode": decode, "action": action}
