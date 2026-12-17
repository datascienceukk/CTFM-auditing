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

from src.utils.cka import cka, gram_linear, gram_rbf
from src.utils.load_data import preprocess_dfs

# Script for applying linear CKA to the embeddings and generating a heatmap.  


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
VIS_DIR = PROJECT_ROOT / 'visualizations'

# Data Import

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


# Define Datasets for CKA
cka_dfs = {
    'CT-FM': ct_fm_df,
    'TAPCT': tap_ct_df,
    'Merlin': merlin_df,
    'Spectre': spectre_df,
    'VoxelFM': voxel_fm_df,
}

records = []
keys = list(cka_dfs.keys())

# CKA per combination
for (name_A, df_A), (name_B, df_B) in combinations(cka_dfs.items(), 2):
    if not df_A.index.equals(df_B.index):
        df_A = df_A.sort_index()
        df_B = df_B.sort_index()

    arr_A = df_A.to_numpy(dtype=np.float64)
    arr_B = df_B.to_numpy(dtype=np.float64)

    lin_cka_score = cka(gram_linear(arr_A), gram_linear(arr_B))
    rbf_cka_score = cka(gram_rbf(arr_A, 0.5), gram_rbf(arr_B, 0.5))

    print(
        f'{name_A} - {name_B} | Linear: {lin_cka_score:.6f} | RBF: {rbf_cka_score:.6f}'
    )
    records.append({'Model A': name_A, 'Model B': name_B, 'Overlap': lin_cka_score})
    records.append({'Model A': name_B, 'Model B': name_A, 'Overlap': lin_cka_score})

for key in keys:
    records.append({'Model A': key, 'Model B': key, 'Overlap': 1.0})

df_records = pd.DataFrame(records)

# Generate overlap matrix
overlap_matrix = df_records.pivot(index='Model A', columns='Model B', values='Overlap')

plt.figure(figsize=(8, 6))

sns.heatmap(
    overlap_matrix,
    annot=True,
    fmt='.3f',
    cmap='Reds',
    vmin=0.0,
    vmax=1.0,
    cbar_kws={'label': 'Centered Kernel Alignment'},
)

plt.title('Global Overlap Matrix', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(VIS_DIR / 'heatmap_cka.png', dpi=300)
plt.show()
