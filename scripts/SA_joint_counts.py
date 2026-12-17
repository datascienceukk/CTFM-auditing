import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')
root = Path.cwd().parent
if str(root) not in sys.path:
    sys.path.append(str(root))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import argparse 
from src.utils.load_data import preprocess_dfs
from src.utils.spatial_autocorr import generate_jc

# Script for applying spatial autocorrelation. Join Counts are computed and run followed by the heatmap visualization.


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
VIS_DIR = PROJECT_ROOT / 'visualizations'

# Data Import

def run_join_counts(use_pca, n_components):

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

    merged_df_jc = pd.get_dummies(
        merged_df,
        columns=[
            'CancerTypeGrouped',
            'Manufacturer',
            'ManufacturerModelName',
            'ConvolutionKernel',
        ],
    )


    embeddings = {
        'CT-FM': ct_fm_df,
        'TAP-CT': tap_ct_df,
        'Merlin': merlin_df,
        'Spectre': spectre_df,
        'VoxelFM': voxel_fm_df,
    }

    # Features to be visualized
    features = [
        'PatientSex',
        'Adrenal',
        'Pleura',
        'Peritoneum',
        'Others',
        'CancerTypeGrouped_BladderCancer',
        'CancerTypeGrouped_HeadNeck',
        'CancerTypeGrouped_Lung/intrathoracic',
        'CancerTypeGrouped_Melanoma',
        'CancerTypeGrouped_RenalCancer',
        'Manufacturer_Philips',
        'Manufacturer_SIEMENS',
        'Manufacturer_TOSHIBA',
        'ManufacturerModelName_IQon - Spectral CT',
        'ManufacturerModelName_Biograph128',
        'ManufacturerModelName_Brilliance 6',
        'ManufacturerModelName_Brilliance 64',
        'ManufacturerModelName_SOMATOM Force',
        'ManufacturerModelName_iCT 256',
    ]

    enrichment_df = generate_jc(
        merged_df_jc, embeddings, features, use_pca=use_pca, n_components=n_components
    )

    vis_df = pd.DataFrame(
        enrichment_df, columns=['embedding', 'feature', 'p_bh', 'enrichment']
    )

    pivot = vis_df.pivot(index='embedding', columns='feature', values='enrichment')
    pvals = vis_df.pivot(index='embedding', columns='feature', values='p_bh')


    pivot = pivot.reindex(index=embeddings, columns=features)
    pvals = pvals.reindex(index=embeddings, columns=features)


    def stars(p):
        return  '*' if p < 0.05 else 'ns'

    annot = pivot.round(2).astype(str) + 'x\n' + pvals.apply(lambda c: c.map(stars))

    vals = pivot.to_numpy()
    finite_vals = vals[np.isfinite(vals)]

    vmin = np.nanpercentile(finite_vals, 2)
    vmax = np.nanpercentile(finite_vals, 95)

    n_rows, n_cols = pivot.shape

    fig, ax = plt.subplots(figsize=(0.7 * n_cols + 2, 0.9 * n_rows + 2))

    sns.heatmap(
        pivot,
        annot=annot,
        fmt='',
        cmap='Reds',
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        annot_kws={'size': 9},
        square=True,
        cbar_kws={'label': 'Enrichment ratio (observed / expected joins)', 'shrink': 0.8},
        ax=ax,
    )

    ax.set_title('Join-count enrichment of encoded features in embedding graphs', pad=12)
    ax.set_xlabel('Variable')
    ax.set_ylabel('Model')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)

    fig.tight_layout()
    plt.savefig(VIS_DIR / f'jc_enrichment_heatmap_{use_pca}_components{n_components}.png', dpi=300)
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_pca", required=False, default=False)
    parser.add_argument("--n_components", required=False, type = float, default=0)
    args = parser.parse_args()
    run_join_counts(args.use_pca, args.n_components)

if __name__ == "__main__":
    main()