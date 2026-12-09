"""SpatialVLA-4B: autoregressive spatial action tokens; captures the Gemma 2 decoder."""

import torch
from transformers import AutoModel, AutoProcessor

from ._capture import LanguageModelCapture

MODEL_ID = "IPEC-COMMUNITY/spatialvla-4b-224-pt"
PROMPT_TEMPLATE = "What action should the robot take to {task}?"
UNNORM_KEY = "bridge_orig/1.0.0"


class Adapter:
    FAMILIES = {"prefill": ("layer",), "decode": ("step", "layer")}

    def __init__(self, model_path: str = MODEL_ID, device: str = "cuda", unnorm_key: str = UNNORM_KEY):
        self.unnorm_key = unnorm_key
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
        try:
            model = AutoModel.from_pretrained(model_path, attn_implementation="flash_attention_2", **kwargs)
        except Exception:
            model = AutoModel.from_pretrained(model_path, **kwargs)
        self.model = model.to(device).eval()
        self.capture = LanguageModelCapture(self.model.language_model)

    def extract(self, image, instruction: str) -> dict:
        self.capture.reset()
        inputs = self.processor(images=[image], text=PROMPT_TEMPLATE.format(task=instruction),
                                return_tensors="pt")
        with torch.inference_mode():
            generated = self.model.predict_action(inputs)
        actions = self.processor.decode_actions(generated, unnorm_key=self.unnorm_key)["actions"]
        prefill, decode = self.capture.pack()
        return {"prefill": prefill, "decode": decode, "action": torch.as_tensor(actions).cpu()}
