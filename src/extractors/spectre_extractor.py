import os

os.environ["HF_HUB_DISABLE_SAFETENSORS"] = "1"

import numpy as np

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from transformers import AutoModel

from .base import BaseExtractor

_original_from_numpy = torch.from_numpy


def _patched_from_numpy(array):
    if isinstance(array, np.ndarray) and any(stride < 0 for stride in array.strides):
        array = array.copy()
    return _original_from_numpy(array)


torch.from_numpy = _patched_from_numpy


class SpectreExtractor(BaseExtractor):
    model_type = "spectre"
    available_output = "cls", "patch_token"

    def __init__(self, config, device):
        self.device = device
        self.crop_size = tuple(config["crop_size"])
        self.spacing = tuple(config["spacing"])
        self.model = AutoModel.from_pretrained(
            "cclaess/SPECTRE-Large", trust_remote_code=True
        ).to(device)

    def extract(self, image_path):
        from spectre import load_and_window

        crops, grid_size, meta = load_and_window(
            image_path, crop_size=self.crop_size, spacing=self.spacing
        )
        crops = crops.to(self.device)

        with torch.no_grad():
            embeddings = self.model(pixel_values=crops, grid_size=grid_size)

        embeddings_cpu = embeddings.detach().cpu()
        cls_token = embeddings_cpu[0]
        patch_tokens = embeddings_cpu[1:].reshape(*grid_size, -1)

        return {"cls": cls_token, "patch_token": patch_tokens}
