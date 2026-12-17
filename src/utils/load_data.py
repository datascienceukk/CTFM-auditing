import os
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def load_data():

    root = Path.cwd().parent
    if str(root) not in sys.path:
        sys.path.append(str(root))

    therapy_data = pd.read_csv(DATA_DIR / "therapy_data_preprocessed.csv")
    therapy_data = therapy_data.rename(columns={
        'age':'Age',
        'patient_sex': 'PatientSex',
        'cancer_type_grouped': 'CancerTypeGrouped',
    })
    tb_data = pd.read_csv(DATA_DIR / "tumor_burden.csv")
    tb_data = tb_data.rename(columns={'Soft Tissue': 'SoftTissue', 'LN':'LymphNodes'})
    scanner_df = pd.read_csv("/media/rehbachn/hdd/preprocessed/scanner_metadata.csv")

    return therapy_data, tb_data, scanner_df


def extract_pt(src):
    rows, vec_len = [], None
    for fname in sorted(os.listdir(src)):
        if not fname.endswith(".pt"):
            continue
        patient_id = os.path.splitext(fname)[0]
        tensor = torch.load(
            os.path.join(src, fname), map_location="cpu", weights_only=False
        )

        if isinstance(tensor, dict):
            if "features" not in tensor:
                raise KeyError(
                    f"{fname}: no 'features' key, found {list(tensor.keys())}"
                )
            tensor = tensor["features"]

        vec = tensor.detach().cpu().numpy().ravel()
        if vec_len is None:
            vec_len = vec.shape[0]
        elif vec.shape[0] != vec_len:
            raise ValueError(f"{fname}: length {vec.shape[0]} != expected {vec_len}")
        rows.append([patient_id, *vec])

    return pd.DataFrame(
        rows, columns=["patient"] + [f"feature_{i + 1}" for i in range(vec_len)]
    )


def preprocess_dfs():
    therapy_data, tb_data, scanner_data = load_data()

    therapy_data = therapy_data.set_index("patient")
    tb_data = tb_data.set_index("patient")
    scanner_data = scanner_data.set_index("patient")

    feature_dfs = {
        "voxel_fm": extract_pt(DATA_DIR / "voxel_fm_outputs/voxel_fm/cls").set_index(
            "patient"
        ),
        "spectre": extract_pt(DATA_DIR / "spectre_outputs/spectre/cls").set_index(
            "patient"
        ),
        "ct_fm": extract_pt(DATA_DIR / "ctfm_outputs/ct_fm/image").set_index("patient"),
        "merlin": extract_pt(DATA_DIR / "merlin_outputs/merlin/image").set_index(
            "patient"
        ),
        "tap_ct": extract_pt(DATA_DIR / "tap_ct_outputs/tap_ct/image").set_index(
            "patient"
        ),
        "tb": tb_data.copy(),
        "therapy": therapy_data.copy(),
    }

    common_ids = set.intersection(*(set(df.index) for df in feature_dfs.values()))

    for name, df in feature_dfs.items():
        feature_dfs[name] = df[df.index.isin(common_ids)].sort_index()

    voxel_fm_df = feature_dfs["voxel_fm"]
    spectre_df = feature_dfs["spectre"]
    ct_fm_df = feature_dfs["ct_fm"]
    merlin_df = feature_dfs["merlin"]
    tap_ct_df = feature_dfs["tap_ct"]
    tb_data = feature_dfs["tb"]
    therapy_data = feature_dfs["therapy"]

    return (
        voxel_fm_df,
        spectre_df,
        ct_fm_df,
        merlin_df,
        tap_ct_df,
        tb_data,
        therapy_data,
        scanner_data,
    )
