import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')
root = Path.cwd().parent
if str(root) not in sys.path:
    sys.path.append(str(root))

import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from src.utils.load_data import preprocess_dfs
from src.utils.spatial_autocorr import generate_morrans

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
VIS_DIR = PROJECT_ROOT / 'visualizations'

# Data Import

def run_morrans(use_pca, n_components):

    (
        voxel_fm_df,
        spectre_df,
        ct_fm_df,
        merlin_df,
        tap_ct_df,
        tb_data,
        therapy_data,
        scanner_data,
    ) = preprocess_dfs()

    merged_df = pd.merge(
        therapy_data[
            [
                'PatientSex',
                'Age',
                'CancerTypeGrouped',
            ]
        ],
        tb_data,
        left_index=True,
        right_index=True,
    )
    merged_df = pd.merge(
        merged_df,
        scanner_data[
            [
                'Manufacturer',
                'ManufacturerModelName',
                'ConvolutionKernel',
                'ReconstructionDiameter',
                'KVP',
                'XRayTubeCurrent',
                'Exposure',
            ]
        ],
        left_index=True,
        right_index=True,
    )

    merged_df['TotalTumorBurden'] = merged_df[
        [
            'Liver',
            'Lung',
            'LymphNodes',
            'Adrenal',
            'Spleen',
            'SoftTissue',
            'Pleura',
            'Peritoneum',
            'Others',
        ]
    ].sum(axis=1)


    embeddings = {
        'CT-FM': ct_fm_df,
        'TAP-CT': tap_ct_df,
        'Merlin': merlin_df,
        'Spectre': spectre_df,
        'VoxelFM': voxel_fm_df,
    }


    continuous_features = [
        'Age',
    
        'ReconstructionDiameter',
        'KVP',
        'XRayTubeCurrent',
        'Exposure',
    
        'Lung',
        'LymphNodes',
        'Liver',
        'SoftTissue',
        'TotalTumorBurden',
    ]

    morrans_df = generate_morrans(merged_df, embeddings, continuous_features, use_pca=use_pca, n_components=n_components)
    print(morrans_df)
    vis_df = pd.DataFrame(
        morrans_df, columns=['embedding', 'feature', 'morans_I', 'p_bh', 'enrichment']
    )

    pivot_I = vis_df.pivot(index='embedding', columns='feature', values='morans_I')
    pivot_p = vis_df.pivot(index='embedding', columns='feature', values='p_bh')


    pivot_I = pivot_I.reindex(index=embeddings, columns=continuous_features)
    pivot_p = pivot_p.reindex(index=embeddings, columns=continuous_features)

    def stars(p):
        return  '*' if p < 0.05 else 'ns'

    n_rows, n_cols = pivot_I.shape
    fig, ax = plt.subplots(figsize=(0.7 * n_cols + 2, 0.9 * n_rows + 2))

    annot = (
        pivot_I.round(3).astype(str)
        + '\n'
        + pivot_p.apply(lambda c: c.map(stars))
    )

    sns.heatmap(
        pivot_I,
        annot=annot,
        fmt='',
        cmap='RdBu_r',
        center=0,
        vmin=-0.1,
        vmax=1,
        linewidths=0.5,
        annot_kws={'size': 9},
        square=True,
        cbar_kws={'label': 'Morans I', 'shrink': 0.8},
        ax=ax,
    )

    ax.set_title('Spatial autocorrelation of features across embedding spaces', pad=12)
    ax.set_xlabel('Feature')
    ax.set_ylabel('Embedding')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    fig.tight_layout()
    plt.savefig(VIS_DIR / f'morrans_heatmap_{use_pca}_components{n_components}.png', dpi=300)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_pca", required=False, default=False)
    parser.add_argument("--n_components", required=False, type = float, default=0)
    args = parser.parse_args()
    run_morrans(args.use_pca, args.n_components)

if __name__ == "__main__":
    main()