import torch
from merlin import Merlin
from merlin.data import DataLoader

from .base import BaseExtractor


class MerlinExtractor(BaseExtractor):
    model_type = "merlin"
    available_output = ("image",)

    def __init__(self, config, device):

        self.device = device
        self.model = Merlin(ImageEmbedding=True)
        self.model.to(device)
        self.model.eval()

    def extract(self, image_path):

        datalist = [{"image": image_path}]
        loader = DataLoader(
            datalist=datalist,
            batchsize=1,
            shuffle=False,
            num_workers=0,
            cache_dir="../data/cache/",
        )

        with torch.no_grad():
            for batch in loader:
                embeddings = self.model(batch["image"].to(self.device))
                embeddings_cpu = embeddings[0].detach().cpu()

        return {"image": embeddings_cpu}
