import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def get_nearest_neighbors(df, k, use_pca, n_components):
    X = df.copy()

    patient = X.index.to_numpy()

    X_normalized = normalize(X, norm="l2", axis=1)

    if use_pca:
        pca = PCA(n_components=n_components, random_state=42)
        X_transformed = pca.fit_transform(X_normalized)

        X_transformed = normalize(X_transformed, norm="l2", axis=1)
    else:
        X_transformed = X_normalized

    nn = NearestNeighbors(n_neighbors=k, metric="cosine")
    nn.fit(X_transformed)

    _, indices = nn.kneighbors(X_transformed)

    # Exclude the first neighbor, which is the sample itself
    neighbor_indices = indices[:, 1:]
    neighbor_ids = patient[neighbor_indices]

    return patient, neighbor_ids


def get_neighbor_overlap(df1, df2, k):

    overlapping_patients = []
    overlapping_counts = []

    for nn1, nn2 in zip(df1["neighborhood"], df2["neighborhood"]):
        shared = np.intersect1d(nn1, nn2)
        overlapping_patients.append(list(shared))
        overlapping_counts.append(len(shared))

    mean_overlap = np.mean(np.array(overlapping_counts) / k)
    return mean_overlap
