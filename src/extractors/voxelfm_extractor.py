from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from dinov2.inference import build_model, extract_features

from .base import BaseExtractor


class VoxelFMExtractor(BaseExtractor):
    model_type = "voxel_fm"
    available_output = ("cls", "patch_token")

    def __init__(self, config, device):
        self.device = device
        self.checkpoint_path = hf_hub_download(
            "rmaguado/VoxelFM", "vitb_3d/checkpoints/99999.pth"
        )
        self.config_path = hf_hub_download("rmaguado/VoxelFM", "vitb_3d/config.yaml")
        self.config = OmegaConf.load(self.config_path)
        self.model = build_model(self.checkpoint_path, self.config, device=device)

    def extract(self, image_path):
        features = extract_features(
            self.model,
            self.config,
            str(image_path),
            self.device,
            max_patches=12000,
            crop_background=True,
        )
        cls_token = features.cls
        patch_tokens = features.patch

        return {"cls": cls_token, "patch_token": patch_tokens}
