import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
root = Path.cwd().parent
if str(root) not in sys.path:
    sys.path.append(str(root))

import numpy as np
from itertools import combinations
from statsmodels.stats.multitest import multipletests
from src.utils.load_data import preprocess_dfs
from src.utils.stats_utils import run_pair

# Initial metadata association analysis. Statistical testing for scanner metadata and patient demographics.


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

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
            "PatientSex",
            "Age",
            "CancerTypeGrouped",
        ]
    ],
    tb_data,
    left_index=True,
    right_index=True,
)
merged_df = pd.merge(
    therapy_data[["Age", "CancerTypeGrouped", "PatientSex"]],
    scanner_data[
        [
            "Manufacturer",
            "ManufacturerModelName",
            "ReconstructionDiameter",
            "KVP",
            "XRayTubeCurrent",
            "Exposure",
            "InstitutionName",
        ]
    ],
    left_index=True,
    right_index=True,
)


numeric_vars = ['Age', "ReconstructionDiameter", "KVP", "XRayTubeCurrent", "Exposure"]
merged_df[numeric_vars] = merged_df[numeric_vars].apply(pd.to_numeric, errors="coerce")
categorical_vars = ['CancerTypeGrouped', 'Manufacturer', 'ManufacturerModelName', 'InstitutionName']
binary_vars = ['PatientSex']
merged_df["PatientSex"] = merged_df["PatientSex"].astype(int)

col_types = {
    **{c: "numeric" for c in numeric_vars},
    **{c: "binary" for c in binary_vars},
    **{c: "categorical" for c in categorical_vars},
}

all_vars = list(col_types.keys())

rows = [
    run_pair(merged_df, col_types, var_a, var_b)
    for var_a, var_b in combinations(all_vars, 2)
]

results_df = pd.DataFrame(rows)

results_df["p_adj_bh"] = np.nan
valid = results_df["p"].notna()

if valid.any():
    _, p_adj, _, _ = multipletests(
        results_df.loc[valid, "p"],
        alpha=0.05,
        method="fdr_bh",
    )
    results_df.loc[valid, "p_adj_bh"] = p_adj
    results_df[["stat"]] = results_df[["stat"]].round(2)
    results_df = results_df.sort_values(by="p_adj_bh", ascending=True)
    results_df["significant"] = results_df["p_adj_bh"].lt(0.05)

results_df.to_excel(RESULTS_DIR /'metadata_associations.xlsx', index = False)