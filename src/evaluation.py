"""Evaluation utilities (Member 4).

One consistent API used by notebooks 02, 03, 04 and the app:

    evaluate_ratings(model, test)                       -> dict  (MAE, RMSE, Rating coverage)
    evaluate_ranking(model, test, ks, catalog_size)     -> dict  (Precision/Recall/NDCG@K, Catalog coverage)
    evaluate_diversity(model, users, movies, k)         -> dict  (intra-list genre diversity, avg popularity)
    error_by_movie_popularity(model, test, train)       -> DataFrame
    compare_models(models, test, ks, catalog_size)      -> DataFrame

A "model" is any object with  predict_many(df, return_supported=True)  and  recommend(user_id, k).
Relevant item = a held-out movie the user rated >= `threshold` (default 4.0).
Movies already rated in training are excluded by the model itself (recommend()).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- basic metrics
def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else float("nan")


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else float("nan")


def precision_at_k(recommended, relevant, k=10):
    if k <= 0:
        raise ValueError("k must be > 0")
    rec, rel = list(recommended)[:k], set(relevant)
    return sum(i in rel for i in rec) / k


def recall_at_k(recommended, relevant, k=10):
    if k <= 0:
        raise ValueError("k must be > 0")
    rel = set(relevant)
    if not rel:
        return 0.0
    return sum(i in rel for i in list(recommended)[:k]) / len(rel)


def ndcg_at_k(recommended, relevant, k=10):
    if k <= 0:
        raise ValueError("k must be > 0")
    rel = set(relevant)
    if not rel:
        return 0.0
    dcg = sum(1.0 / np.log2(r + 1) for r, i in enumerate(list(recommended)[:k], start=1) if i in rel)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, min(len(rel), k) + 1))
    return float(dcg / idcg) if idcg else 0.0


# ---------------------------------------------------------------- rating prediction
def evaluate_ratings(model, test_data, model_name=None):
    """RMSE/MAE over ALL test rows (the model falls back to the user/global mean when CF has no
    information) + 'Rating coverage' = share of rows that got a real model prediction."""
    need = {"userId", "movieId", "rating"}
    if need - set(test_data.columns):
        raise ValueError(f"test_data needs columns {sorted(need)}")
    test = test_data.reset_index(drop=True)
    preds, supported = model.predict_many(test, return_supported=True)
    preds = np.clip(np.asarray(preds, float), 0.5, 5.0)
    y = test["rating"].to_numpy(float)
    return {"MAE": mae(y, preds), "RMSE": rmse(y, preds),
            "Rating coverage": float(np.mean(supported))}


# ---------------------------------------------------------------- ranking
def evaluate_ranking(model, test_data, ks=(5, 10, 20), catalog_size=None,
                     threshold=4.0, return_user_metrics=False):
    """Top-K ranking quality against held-out relevant movies (rating >= threshold)."""
    need = {"userId", "movieId", "rating"}
    if need - set(test_data.columns):
        raise ValueError(f"test_data needs columns {sorted(need)}")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("ks must be positive integers")
    relevant = (test_data[test_data["rating"] >= threshold]
                .groupby("userId")["movieId"].apply(set))
    cols = {f"{m}@{k}": [] for k in ks for m in ("Precision", "Recall", "NDCG")}
    users, catalog = [], set()
    for user_id, rel in relevant.items():
        try:
            recs = model.recommend(user_id, k=max(ks))
        except (KeyError, ValueError):
            continue                                   # user unknown to the model
        ids = recs["movieId"].tolist() if isinstance(recs, pd.DataFrame) else list(recs)
        catalog.update(ids)
        users.append(user_id)
        for k in ks:
            cols[f"Precision@{k}"].append(precision_at_k(ids, rel, k))
            cols[f"Recall@{k}"].append(recall_at_k(ids, rel, k))
            cols[f"NDCG@{k}"].append(ndcg_at_k(ids, rel, k))
    if not users:
        raise ValueError("No users could be evaluated. Check the model and data.")
    out = {c: float(np.mean(v)) for c, v in cols.items()}
    out["Evaluated users"] = len(users)
    if catalog_size:
        out["Catalog coverage"] = len(catalog) / catalog_size
    if return_user_metrics:
        return out, pd.DataFrame({"userId": users, **cols})
    return out


# ---------------------------------------------------------------- diversity
def _genre_sets(movies):
    return movies.set_index("movieId")["genres"].fillna("").apply(
        lambda g: set(g.split("|")) - {"", "(no genres listed)"}).to_dict()


def intra_list_diversity(movie_ids, genre_sets):
    """Average pairwise Jaccard DISTANCE between the genre sets of the recommended movies."""
    sets = [genre_sets.get(m, set()) for m in movie_ids]
    d = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            d.append(1 - len(sets[i] & sets[j]) / len(u) if u else 0.0)
    return float(np.mean(d)) if d else 0.0


def evaluate_diversity(model, user_ids, movies, train=None, k=10):
    """Intra-list diversity, number of distinct genres, and average popularity of the top-k lists."""
    gs = _genre_sets(movies)
    pop = train.groupby("movieId").size() if train is not None else None
    div, ngen, avg_pop = [], [], []
    for u in user_ids:
        try:
            ids = model.recommend(u, k=k)["movieId"].tolist()
        except (KeyError, ValueError):
            continue
        if not ids:                                    # model returned nothing for this user -> skip it
            continue
        div.append(intra_list_diversity(ids, gs))
        ngen.append(len(set().union(*[gs.get(m, set()) for m in ids])) if ids else 0)
        if pop is not None:
            avg_pop.append(float(pop.reindex(ids).fillna(0).mean()))
    out = {"Intra-list diversity": float(np.mean(div)) if div else float("nan"),
           "Distinct genres / list": float(np.mean(ngen)) if ngen else float("nan")}
    if pop is not None:
        out["Avg. popularity of recs"] = float(np.mean(avg_pop)) if avg_pop else float("nan")
    return out


# ---------------------------------------------------------------- error analysis
def error_by_movie_popularity(model, test_data, train_data,
                              bins=(-1, 0, 5, 20, 100, np.inf),
                              labels=("unseen (0)", "1-5", "6-20", "21-100", ">100")):
    """MAE grouped by how many training ratings the movie has."""
    test = test_data.reset_index(drop=True).copy()
    preds = np.clip(np.asarray(model.predict_many(test), float), 0.5, 5.0)
    test["abs_error"] = (test["rating"] - preds).abs()
    counts = train_data.groupby("movieId").size()
    test["n_train"] = test["movieId"].map(counts).fillna(0)
    test["group"] = pd.cut(test["n_train"], bins=list(bins), labels=list(labels))
    return (test.groupby("group", observed=True)
            .agg(n_test_ratings=("rating", "size"), MAE=("abs_error", "mean")).reset_index())


# ---------------------------------------------------------------- comparison
def compare_models(models: dict, test_data, ks=(5, 10, 20), catalog_size=None):
    rows = {}
    for name, m in models.items():
        rating = evaluate_ratings(m, test_data) if hasattr(m, "predict_many") else {}
        rows[name] = {**rating, **evaluate_ranking(m, test_data, ks=ks, catalog_size=catalog_size)}
    return pd.DataFrame(rows).T
