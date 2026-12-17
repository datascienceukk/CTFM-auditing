import os

os.environ['HF_HUB_DISABLE_SAFETENSORS'] = '1'

import argparse
import importlib
from pathlib import Path

import pandas as pd
import torch
import yaml
from tqdm import tqdm

# Extractors
from src.extractors.base import BaseExtractor

# Script for running the extractors for each of the FMs


EXTRACTOR_REGISTRY: dict[str, str] = {
    'voxel_fm': ('src.extractors.voxelfm_extractor', 'VoxelFMExtractor'),
    'spectre': ('src.extractors.spectre_extractor', 'SpectreExtractor'),
    'ct_fm': ('src.extractors.ctfm_extractor', 'CTFMExtractor'),
    'tap_ct': ('src.extractors.tap_ct_extractor', 'TapCTExtractor'),
    'merlin': ('src.extractors.merlin_extractor', 'MerlinExtractor'),
}


def get_extractor_class(name: str) -> type['BaseExtractor']:
    if name not in EXTRACTOR_REGISTRY:
        raise KeyError(
            f'Unknown model_type {name}. Available: {list(EXTRACTOR_REGISTRY)}'
        )
    module_path, cls_name = EXTRACTOR_REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)


def main():
    parser = argparse.ArgumentParser(description='Run FM Extractors')
    parser.add_argument('--config', type=str, required=True, help='Yaml Path')
    args = parser.parse_args()

    config_path = Path(args.config)
    config_dir = config_path.parent

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    extractor_cls = get_extractor_class(config['model_type'])
    feature_extractor = extractor_cls(config, device=device)
    df = pd.read_csv(config_dir / config['imaging_paths'])
    output_dir = config_dir / config['output_dir']
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, row in tqdm(df.iterrows(), total=len(df), desc='Extracting'):
        print(f'\n--- Row {index} ---')
        print(row.to_string())
        image_path = Path(row['file'])
        print(f'image_path: {image_path}')

        with torch.no_grad():
            tokens = feature_extractor.extract(image_path)

        for name in feature_extractor.available_output:
            emb_dir = output_dir / feature_extractor.model_type / name
            emb_dir.mkdir(parents=True, exist_ok=True)
            torch.save(tokens[name].squeeze(0).cpu(), emb_dir / f'{row['patient']}.pt')

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
