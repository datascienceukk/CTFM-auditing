import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')
root = Path.cwd().parent
if str(root) not in sys.path:
    sys.path.append(str(root))

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import argparse

from src.utils.load_data import preprocess_dfs
from src.utils.get_similarity import get_nearest_neighbors, get_neighbor_overlap

# Script for generating the nearest neighbor similarity and generating a heatmap.   


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
VIS_DIR = PROJECT_ROOT / 'visualizations'

# Data Import
def assess_nn_similarity(use_pca, n_components):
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

    k = int(np.sqrt(len(therapy_data)))

    # Generate neighorhoods per FM
    voxel_patients, voxel_neighbors = get_nearest_neighbors(
        voxel_fm_df, k, use_pca, n_components
    )
    voxel_fm_df_nn = pd.DataFrame(
        {
            'patient': voxel_patients,
            'neighborhood': [ids.tolist() for ids in voxel_neighbors],
        }
    )

    merlin_patients, merlin_neighbors = get_nearest_neighbors(
        merlin_df, k, use_pca, n_components
    )
    merlin_df_nn = pd.DataFrame(
        {
            'patient': merlin_patients,
            'neighborhood': [ids.tolist() for ids in merlin_neighbors],
        }
    )

    ct_fm_patients, ct_fm_neighbors = get_nearest_neighbors(
        ct_fm_df, k, use_pca, n_components
    )
    ct_fm_df_nn = pd.DataFrame(
        {
            'patient': ct_fm_patients,
            'neighborhood': [ids.tolist() for ids in ct_fm_neighbors],
        }
    )

    tap_ct_patients, tap_ct_neighbors = get_nearest_neighbors(
        tap_ct_df, k, use_pca, n_components
    )
    tap_ct_df_nn = pd.DataFrame(
        {
            'patient': tap_ct_patients,
            'neighborhood': [ids.tolist() for ids in tap_ct_neighbors],
        }
    )

    spectre_patients, spectre_neighbors = get_nearest_neighbors(
        spectre_df, k, use_pca, n_components
    )
    spectre_df_nn = pd.DataFrame(
        {
            'patient': spectre_patients,
            'neighborhood': [ids.tolist() for ids in spectre_neighbors],
        }
    )

    nn_dfs = {
        'Merlin': merlin_df_nn,
        'Spectre': spectre_df_nn,
        'VoxelFM': voxel_fm_df_nn,
        'TAPCT': tap_ct_df_nn,
        'CT-FM': ct_fm_df_nn,
    }
    records = []
    keys = list(nn_dfs.keys())

    # Get overlap per combination
    for (name_A, df_A), (name_B, df_B) in combinations(nn_dfs.items(), 2):
        score = get_neighbor_overlap(df_A, df_B, k)
        print(f'{name_A} - {name_B}: {score}')

        records.append({'Model A': name_A, 'Model B': name_B, 'Overlap': score})
        records.append({'Model A': name_B, 'Model B': name_A, 'Overlap': score})

    for key in keys:
        records.append({'Model A': key, 'Model B': key, 'Overlap': 1.0})

    df_records = pd.DataFrame(records)
    overlap_matrix = df_records.pivot(index='Model A', columns='Model B', values='Overlap')

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        overlap_matrix,
        annot=True,
        fmt='.3f',
        cmap='Reds',
        vmin=0.0,
        vmax=1.0,
        cbar_kws={'label': 'Neighbor Overlap'},
    )

    plt.title(f'Neighborhood Overlap Matrix (k={k})', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(VIS_DIR / f'heatmap_nn_pca_{use_pca}_components_{n_components}.png', dpi=300)
    plt.show()



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_pca", required=False, default=False)
    parser.add_argument("--n_components", required=False, type = float, default=0)
    args = parser.parse_args()
    assess_nn_similarity(args.use_pca, args.n_components)

if __name__ == "__main__":
    main()





