import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import SlidingWindowInferer
from transformers import AutoImageProcessor, AutoModel

from .base import BaseExtractor


class TapCTExtractor(BaseExtractor):
    model_type = "tap_ct"
    available_output = ("image",)

    def __init__(self, config, device):
        self.device = device
        self.crop_size = tuple(config["crop_size"])
        self.model = (
            AutoModel.from_pretrained("fomofo/tap-ct-b-3d", trust_remote_code=True)
            .to(device)
            .eval()
        )
        self.preprocessor = AutoImageProcessor.from_pretrained(
            "fomofo/tap-ct-b-3d", trust_remote_code=True
        )

        self.inferer = SlidingWindowInferer(
            roi_size=self.crop_size, sw_batch_size=1, overlap=0.75, mode="gaussian"
        )

    def predictor_fn(self, x):
        out = self.model(x, reshape=True)
        return out.last_hidden_state

    def extract(self, image_path):
        volume = sitk.ReadImage(image_path)
        volume = sitk.DICOMOrient(volume, "LPS")

        array = sitk.GetArrayFromImage(volume)
        array = np.expand_dims(array, axis=(0, 1))
        x = self.preprocessor(array)["pixel_values"].to(self.device)

        with torch.no_grad():
            embeddings = self.inferer(x, self.predictor_fn)

        avg = torch.nn.functional.adaptive_avg_pool3d(embeddings, 1).flatten()
        max_ = torch.nn.functional.adaptive_max_pool3d(embeddings, 1).flatten()
        emb = torch.cat([avg, max_], dim=0).cpu()
        return {"image": emb}
