import importlib
import sys

print(sys.path)
print([p for p in sys.path if p])


EXTRACTOR_REGISTRY: dict[str, str] = {
    "voxel_fm": ("voxelfm_extractor", "VoxelFMExtractor"),
    "spectre": ("spectre_extractor", "SpectreExtractor"),
    "ct_fm": ("ctfm_extractor", "CTFMExtractor"),
    "tap_ct": ("tap_ct_extractor", "TapCTExtractor"),
    "merlin": ("merlin_extractor", "MerlinExtractor"),
}


def get_extractor_class(name: str) -> type["BaseExtractor"]:
    if name not in EXTRACTOR_REGISTRY:
        raise KeyError(
            f"Unknown model_type '{name}'. Available: {list(EXTRACTOR_REGISTRY)}"
        )
    module_path, cls_name = EXTRACTOR_REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)
