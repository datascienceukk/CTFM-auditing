import monai
import torch
from monai.inferers import SlidingWindowInferer
from monai.transforms import Compose

from .base import BaseExtractor


class CTFMExtractor(BaseExtractor):
    model_type = "ct_fm"
    available_output = ("image",)

    def __init__(self, config, device):
        from lighter_zoo import SegResEncoder

        self.device = device
        self.input_size = tuple(config["crop_size"])
        self.spacing = tuple(config["spacing"])
        self.model = SegResEncoder.from_pretrained(
            "project-lighter/ct_fm_feature_extractor"
        )
        self.model.to(device).eval()
        self.preprocess = Compose(
            [
                monai.transforms.LoadImaged(keys=["image"], ensure_channel_first=True),
                monai.transforms.EnsureTyped(keys=["image"]),
                monai.transforms.Orientationd(keys=["image"], axcodes="SPL"),
                monai.transforms.Spacingd(
                    keys=["image"], pixdim=self.spacing, mode="bilinear"
                ),
                monai.transforms.CropForegroundd(keys=["image"], source_key="image"),
                monai.transforms.ScaleIntensityRanged(
                    keys="image", a_min=-1024, a_max=2048, b_min=0, b_max=1, clip=True
                ),
            ]
        )

        self.inferer = SlidingWindowInferer(
            roi_size=self.input_size, overlap=0.625, mode="gaussian"
        )

    def extract(self, image_path):
        data = self.preprocess({"image": str(image_path)})
        batch = data["image"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            feats = self.inferer(batch, self.model)[-1]

        avg = torch.nn.functional.adaptive_avg_pool3d(feats, 1).flatten()
        max_ = torch.nn.functional.adaptive_max_pool3d(feats, 1).flatten()
        emb = torch.cat([avg, max_], dim=0).cpu()

        return {"image": emb}
