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
import umap
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from src.utils.load_data import preprocess_dfs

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


merged_df = pd.merge(therapy_data[['CancerTypeGrouped']], tb_data, left_index=True, right_index=True)
merged_df = pd.merge(merged_df, scanner_data, left_index=True, right_index=True)

patient_counts = patient_counts = (
    merged_df.groupby(['Manufacturer', 'ManufacturerModelName'])
    .size()
    .rename('n_patients')
)

count_per_row = (
    patient_counts
    .reindex(
        pd.MultiIndex.from_frame(
            merged_df[['Manufacturer', 'ManufacturerModelName']]
        )
    )
    .values
)

merged_df['ManufacturerModelName'] = merged_df['ManufacturerModelName'].where(
    count_per_row >= 5,
    merged_df['Manufacturer'] + ' Others',
)

merged_df['CancerTypeGrouped'] = (merged_df['CancerTypeGrouped']
    .map(merged_df['CancerTypeGrouped'].value_counts())
    .pipe(lambda s: merged_df['CancerTypeGrouped'].where(s >= 5, 'Others'))
)

merged_df = merged_df[
    ['PatientSex', 'CancerTypeGrouped', 'ManufacturerModelName']
] 

# Embedding dict and UMAP reducer
embeddings = {
    'CT-FM': ct_fm_df,
    'VoxelFM': voxel_fm_df,
    'Merlin': merlin_df,
    'TAP-CT': tap_ct_df,
    'Spectre': spectre_df,
}

reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.6,
    metric='cosine',
    random_state=42,
)

use_pca = False

# Visualize 3x5 UMAP plots
fig = plt.figure(figsize=(25, 15))

gs = fig.add_gridspec(
    3,
    6,
    width_ratios=[1, 1, 1, 1, 1, 0.8],
    left=0.05,
    right=0.98,
    bottom=0.08,
    top=0.95,
    wspace=0.15,
    hspace=0.1,
)

axes = [[fig.add_subplot(gs[row, col]) for col in range(5)] for row in range(3)]

legend_axes = [fig.add_subplot(gs[row, 5]) for row in range(3)]

for ax in legend_axes:
    ax.axis('off')


# Calculate UMAP coordinates for all embeddings
embedding_coords = {}

for name, X in embeddings.items():
    X_scaled = normalize(X, norm='l2', axis=1)

    if use_pca:
        pca = PCA(n_components=0.9, svd_solver='full', random_state=42)
        X_pca = pca.fit_transform(X_scaled)
    else:
        X_pca = X_scaled

    Z = reducer.fit_transform(X_pca)

    embedding_coords[name] = pd.DataFrame(
        {'UMAP1': Z[:, 0], 'UMAP2': Z[:, 1]}, index=X.index)

COLOR_MAPS = {
    'ManufacturerModelName': {
        # Philips: blue family, muted natural tones
        'IQon - Spectral CT': '#3B6FB6',   # steel blue
        'iCT 256': '#A8C8E8',              # pale sky blue
        'Brilliance 64': '#1F3B6E',        # deep navy
        'Brilliance 6': '#5E8FC4',         # dusty blue
        'Philips Others': '#152F5E',       # darkest blue, marks the rest
        # Siemens: green family, earthy tones
        'SOMATOM Force': '#4F7D4F',        # sage green
        'Biograph128': '#A3C29A',          # soft moss
        'Biograph 128 Edge': '#2E5A3C',    # forest green
        'SIEMENS Others': '#1E3D28',       # darkest green
        # Toshiba/Canon: warm earth tones
        'Aquilion': '#C97B3D',            # terracotta
        'TOSHIBA Others': '#7A421F',      # dark umber
        # manufacturer not covered above
        'Others': '#D62728',               # muted brick red
    },
}


row_legends = []

for row, col in enumerate(merged_df.columns):

    hue = merged_df[col].astype(str)

    if col in COLOR_MAPS:
        palette = COLOR_MAPS[col]
        hue = hue.where(hue.isin(palette.keys()), 'Others')
    else:
        palette = dict(zip(hue.unique(), sns.color_palette('tab10', hue.nunique()).as_hex()))

    row_handles, row_labels = None, None

    for i, (name, X) in enumerate(embeddings.items()):
        ax = axes[row][i]

        plot_df = embedding_coords[name].copy()
        plot_df['label'] = hue.values

        sns.scatterplot(
            data=plot_df,
            x='UMAP1',
            y='UMAP2',
            hue='label',
            palette=palette,
            s=25,
            alpha=0.9,
            ax=ax,
            legend=True,
        )

        current_handles, current_labels = ax.get_legend_handles_labels()

        if row_handles is None:
            row_handles, row_labels = current_handles, current_labels

        ax.get_legend().remove()

        if row == 0:
            ax.set_title(name, fontsize=16, fontweight='bold', pad=12)
        else:
            ax.set_title('')

        if i == 0:
            ax.set_ylabel('UMAP2', fontsize=14)
        else:
            ax.set_ylabel('')

        if row == len(merged_df.columns) - 1:
            ax.set_xlabel('UMAP1', fontsize=14)
        else:
            ax.set_xlabel('')

        ax.tick_params(axis='both', labelsize=11)

    row_legends.append((row, row_handles, row_labels))


    legend_axes[row].legend(
        row_handles,
        row_labels,
        title=col,
        loc='upper left',
        frameon=False,
        fontsize=12,
        title_fontsize=14,
    )

    legend_axes[row].set_axis_off()

fig.savefig(VIS_DIR / 'umap_comparison.png', dpi=300, format='png')

plt.show()
