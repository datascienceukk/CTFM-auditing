import sys
import warnings
from pathlib import Path
import pandas as pd
warnings.filterwarnings("ignore")
root = Path.cwd().parent
if str(root) not in sys.path:
    sys.path.append(str(root))

import numpy as np
from scipy import stats



def bucket_rare_levels(df: pd.DataFrame, col: str, min_size: int = 5) -> pd.Series:
    """Replace levels with fewer than min_size occurrences in df[col] by 'Other'."""
    s = df[col].astype("object")
    counts = s.value_counts()
    rare = counts[counts < min_size].index
    if len(rare) > 0:
        s = s.where(~s.isin(rare), "Other")
    return s.astype("category")

def test_numeric_numeric(df: pd.DataFrame, col_a: str, col_b: str) -> dict:
    paired = df[[col_a, col_b]].dropna()
    n = len(paired)

    res = stats.spearmanr(paired[col_a], paired[col_b])
    return {
        "type": "numeric-numeric",
        "test": "spearman",
        "n": n,
        "stat": float(res.statistic),
        "p": float(res.pvalue),
         }


def test_numeric_binary(
    df: pd.DataFrame,
    num_col: str,
    bin_col: str,
    group_a=0,
    group_b=1,
) -> dict:
    paired = df[[num_col, bin_col]].dropna()
    paired[bin_col] = bucket_rare_levels(df = paired, col = bin_col, min_size = 10)

    x = paired.loc[paired[bin_col] == group_a, num_col]
    y = paired.loc[paired[bin_col] == group_b, num_col]
    n = len(paired)

    if len(x) == 0 or len(y) == 0:
        return {
            "type": "numeric-binary",
            "test": "mannwhitney",
            "n": n,
            "stat": np.nan,
            "p": np.nan,
        }

    res = stats.mannwhitneyu(x, y, alternative="two-sided")
    return {
        "type": "numeric-binary",
        "test": "mannwhitney",
        "n": n,
        "stat": float(res.statistic),
        "p": float(res.pvalue),
    }

def test_numeric_categorical(df: pd.DataFrame, num_col: str, cat_col: str) -> dict:
    paired = df[[num_col, cat_col]].dropna().copy()
    paired[cat_col] = bucket_rare_levels(paired, cat_col, min_size=10)

    groups = [
        group[num_col].to_numpy()
        for _, group in paired.groupby(cat_col, observed=False)
        if len(group) > 0
    ]
    
    n = int(sum(len(g) for g in groups))

    if len(groups) < 2:
        return {
            "type": "numeric-categorical",
            "test": "kruskal",
            "n": n,
            "stat": np.nan,
            "p": np.nan,
        }

    res = stats.kruskal(*groups)
    return {
        "type": "numeric-categorical",
        "test": "kruskal",
        "n": n,
        "stat": float(res.statistic),
        "p": float(res.pvalue),
    }

def test_binary_categorical_categorical(
    df: pd.DataFrame, col_a: str, col_b: str
) -> dict:
    paired = df[[col_a, col_b]].dropna().copy()
    paired[col_a] = bucket_rare_levels(paired, col_a, min_size=10)
    paired[col_b] = bucket_rare_levels(paired, col_b, min_size=10)

    is_binary_a = paired[col_a].nunique(dropna=True) == 2
    is_binary_b = paired[col_b].nunique(dropna=True) == 2

    label_a = "binary" if is_binary_a else "categorical"
    label_b = "binary" if is_binary_b else "categorical"
    var_type = f"{label_a}-{label_b}"

    # Generate contingency table
    table = pd.crosstab(paired[col_a], paired[col_b])
    n = int(table.to_numpy().sum())

    chi2_res = stats.chi2_contingency(table, correction=False)
    expected = chi2_res.expected_freq

    # If low expected count, switch to fisher
    if table.shape == (2, 2) and (expected < 5).any():
        odds_ratio, p = stats.fisher_exact(table.to_numpy(), alternative="two-sided")
        return {
            "type": var_type,
            "test": "fisher_exact",
            "n": n,
            "stat": float(odds_ratio),
            "p": float(p),
        }

    return {
        "type": var_type,
        "test": "chi2",
        "n": n,
        "stat": float(chi2_res.statistic),
        "p": float(chi2_res.pvalue),
    }


def run_pair(df: pd.DataFrame, col_types, col_a: str, col_b: str) -> dict:
    t_a, t_b = col_types[col_a], col_types[col_b]

    pair_order = {t_a, t_b}

    if t_a == "numeric" and t_b == "numeric":
        res = test_numeric_numeric(df, col_a, col_b)
    elif pair_order == {"numeric", "binary"}:
        num_c, bin_c = (col_a, col_b) if t_a == "numeric" else (col_b, col_a)
        res = test_numeric_binary(df, num_col = num_c, bin_col = bin_c)
    elif pair_order == {"numeric", "categorical"}:
        num_c, cat_c = (col_a, col_b) if t_a == "numeric" else (col_b, col_a)
        res = test_numeric_categorical(df, num_col = num_c, cat_col = cat_c)
    else:
        res = test_binary_categorical_categorical(df, col_a, col_b)

    return {"var_a": col_a, "var_b": col_b, **res}