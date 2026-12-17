import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
root = Path.cwd().parent
if str(root) not in sys.path:
    sys.path.append(str(root))

import libpysal
import numpy as np
from esda.join_counts import Join_Counts
from esda.moran import Moran
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from statsmodels.stats.multitest import multipletests

np.random.seed(42)


def generate_jc(merged_df_jc, embeddings, features, use_pca, n_components):
    records = []
    enrichment_df = []

    for name, emb_df in embeddings.items():
        print("Name:", name)

        emb_df = pd.DataFrame(
            normalize(emb_df, norm="l2", axis=1),
            index=emb_df.index,
            columns=emb_df.columns,
        )

        X_pca_df = emb_df.copy()

        if use_pca:
            pca = PCA(n_components=n_components, svd_solver="full", random_state=42)
            X_pca = pca.fit_transform(emb_df)

            n_pcs = pca.n_components_
            explained = pca.explained_variance_ratio_.sum()

            print(
                f"PCA retained {n_pcs} components ({explained:.1%} explained variance)"
            )

            X_pca_df = pd.DataFrame(
                X_pca,
                index=emb_df.index,
                columns=[f"PC{i + 1}" for i in range(X_pca.shape[1])],
            )
        else:
            print("PCA skipped, using normalized embeddings")

        merged_jc = pd.merge(
            X_pca_df,
            merged_df_jc,
            left_index=True,
            right_index=True,
        )
        embedding_cols = list(X_pca_df.columns)
        emb_matrix = merged_jc[embedding_cols].to_numpy()

        # kNN graph, cosine, k = sqrt(n)
        k = round(np.sqrt(len(emb_df)))
        nbrs = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb_matrix)
        _, indices = nbrs.kneighbors(emb_matrix)
        neighbor_dict = {
            i: list(map(int, indices[i, 1:])) for i in range(len(emb_matrix))
        }

        w = libpysal.weights.W(neighbor_dict)
        w.transform = "b"

        for feat in features:
            target_values = merged_jc[feat].astype(int).to_numpy()

            jc = Join_Counts(target_values, w, permutations=10000)

            enrichment_ratio = jc.bb / jc.mean_bb

            print(f"[{name} | {feat}]")
            print(f"  Observed 1-1 Joins: {jc.bb}")
            print(f"  Expected by Chance: {jc.mean_bb:.2f}")
            print(f"  Enrichment: {enrichment_ratio:.2f}x")
            print(f"  p-value: {jc.p_sim_bb}")

            records.append(
                [name, feat, jc.bb, jc.mean_bb, jc.p_sim_bb, enrichment_ratio]
            )

    enrichment_df = pd.DataFrame(
        records,
        columns=[
            "embedding",
            "feature",
            "jc_feature",
            "jc_sim_permutations",
            "p_value",
            "enrichment",
        ],
    )

    enrichment_df["p_bh"] = enrichment_df.groupby("embedding")["p_value"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1]
    )
    enrichment_df["sig_fdr_05"] = enrichment_df["p_bh"] < 0.05

    return enrichment_df


def generate_morrans(merged_df, embeddings, continuous_features, use_pca, n_components):
    results = []
    for name, emb_df in embeddings.items():

        emb_df = pd.DataFrame(
            normalize(emb_df, norm="l2", axis=1),
            index=emb_df.index,
            columns=emb_df.columns,
        )

        if use_pca:
            pca = PCA(n_components=n_components, svd_solver="full", random_state=42)
            X_pca = pca.fit_transform(emb_df)

            n_pcs = pca.n_components_
            explained = pca.explained_variance_ratio_.sum()

            print(
                f"PCA retained {n_pcs} components ({explained:.1%} explained variance)"
            )

            X_pca_df = pd.DataFrame(
                X_pca,
                index=emb_df.index,
                columns=[f"PC{i + 1}" for i in range(X_pca.shape[1])],
            )
        else:
            X_pca_df = emb_df.copy()
            print("PCA skipped, using normalized embeddings")

        merged_morrans = pd.merge(
            X_pca_df,
            merged_df,
            left_index=True,
            right_index=True,
        ).dropna()

        embedding_cols = list(X_pca_df.columns)
        emb_matrix = merged_morrans[embedding_cols].to_numpy()

        k = round(np.sqrt(len(emb_df)))
        nbrs = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb_matrix)
        _, indices = nbrs.kneighbors(emb_matrix)
        neighbor_dict = {
            i: list(map(int, indices[i, 1:])) for i in range(len(emb_matrix))
        }

        w = libpysal.weights.W(neighbor_dict)
        w.transform = "r"

        for feat in continuous_features:
            target_values = merged_morrans[feat].astype(float)
            mo = Moran(target_values, w, permutations=10000)

            print(f"[{name} | {feat}]")
            print(f"  Moran's I: {mo.I:.3f}")
            print(f"  Expected under randomness: {mo.EI:.3f}")
            print(f"  z-score: {mo.z_norm:.2f} (or {mo.z_rand:.2f} randomization)")
            print(f"  p-value: {mo.p_sim}")

            results.append(
                {
                    "embedding": name,
                    "feature": feat,
                    "morans_I": mo.I,
                    "p_value": mo.p_sim,
                    "z_score": mo.z_norm,
                }
            )
    results = pd.DataFrame(results)
    results["p_bh"] = results.groupby("embedding")["p_value"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1]
    )
    results["sig_fdr_05"] = results["p_bh"] < 0.05

    return results
