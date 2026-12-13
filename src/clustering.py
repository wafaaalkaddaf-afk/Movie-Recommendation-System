"""User clustering by genre preference (Member 3).

Improvements: features are standardised, several validity indices are reported (not only silhouette),
clusters get readable names/statistics, stability is measured, and a hierarchical alternative is compared.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from src.content_recommendation import multi_hot_genres


def build_user_features(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """One row per user, one column per genre: rating-weighted share of the user's rating mass that
    went to movies of that genre   feature[u, g] = sum_i r_ui * 1[g in genres_i] / sum_i r_ui.
    Pass TRAIN ratings only to stay leakage-free."""
    G = multi_hot_genres(movies)
    df = ratings[["userId", "movieId", "rating"]].merge(G, left_on="movieId", right_index=True)
    w = df["rating"].to_numpy()[:, None]
    weighted = pd.DataFrame(df[G.columns].to_numpy() * w, columns=G.columns)
    weighted["userId"] = df["userId"].to_numpy()
    feats = weighted.groupby("userId")[list(G.columns)].sum()
    return feats.div(df.groupby("userId")["rating"].sum(), axis=0)


def scale(features: pd.DataFrame):
    """Standardise genre features (otherwise Drama/Comedy dominate the distance)."""
    sc = StandardScaler().fit(features)
    return pd.DataFrame(sc.transform(features), index=features.index, columns=features.columns), sc


def choose_k(X, k_range=range(2, 11), seed=42) -> pd.DataFrame:
    """Elbow (inertia) + Silhouette + Davies-Bouldin (lower=better) + Calinski-Harabasz (higher=better)."""
    rows = []
    for k in k_range:
        if k < 2 or k >= len(X):
            continue
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_),
                     "davies_bouldin": davies_bouldin_score(X, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(X, km.labels_)})
    if not rows:
        raise ValueError("No valid K values.")
    return pd.DataFrame(rows)


def fit_kmeans(X, k, seed=42):
    if k < 2 or k >= len(X):
        raise ValueError("K must be >= 2 and smaller than the number of users.")
    model = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X)
    return model, model.labels_


def compare_hierarchical(X, k):
    """Silhouette of Ward hierarchical clustering at the same K (compare with K-Means)."""
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    return {"silhouette": float(silhouette_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels)), "labels": labels}


def stability_ari(X, k, n_boot=10, frac=0.8, seed=0):
    """Fit K-Means on random 80% subsamples, predict ALL users, compare with the reference labels
    (Adjusted Rand Index; 1 = identical, ~0 = random)."""
    X = np.asarray(X)
    ref = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    rng, scores = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        km = KMeans(n_clusters=k, random_state=int(rng.integers(1e6)), n_init=10).fit(X[idx])
        scores.append(adjusted_rand_score(ref, km.predict(X)))
    return float(np.mean(scores)), float(np.std(scores))


def describe_clusters(features: pd.DataFrame, labels, ratings: pd.DataFrame, top_n=3) -> pd.DataFrame:
    """Readable summary: size, activity, average rating and the genres each group over/under-represents
    compared with all users (this is what explains the groups)."""
    labels = np.asarray(labels)
    overall = features.mean()
    rows = []
    for c in sorted(set(labels)):
        users = features.index[labels == c]
        diff = (features.loc[users].mean() - overall).sort_values(ascending=False)
        sub = ratings[ratings["userId"].isin(users)]
        rows.append({"cluster": c, "name": f"{diff.index[0]} / {diff.index[1]} fans",
                     "users": len(users), "share_%": 100 * len(users) / len(features),
                     "avg_rating": sub["rating"].mean(),
                     "ratings_per_user": len(sub) / len(users),
                     "over_represented": ", ".join(diff.index[:top_n]),
                     "under_represented": ", ".join(diff.index[-2:])})
    return pd.DataFrame(rows)


def pca_2d(X, seed=42):
    p = PCA(n_components=2, random_state=seed)
    return p.fit_transform(np.asarray(X)), p.explained_variance_ratio_
