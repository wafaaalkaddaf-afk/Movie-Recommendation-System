"""Evaluation metrics shared by the whole team.

Owner: Member 4 (Member 2 wrote the first working version so tuning can start now;
Member 4 can extend it, e.g. add more metrics or models).

Any model with  .predict_many(df, return_supported=True)  and  .recommend(user_id, k)
can be evaluated with these functions.
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- rating metrics
def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


# --------------------------------------------------------------- ranking metrics
def precision_at_k(recommended, relevant, k):
    """Share of the top-k recommendations that are relevant."""
    return len(set(recommended[:k]) & set(relevant)) / k


def recall_at_k(recommended, relevant, k):
    """Share of all relevant movies that appear in the top-k."""
    return len(set(recommended[:k]) & set(relevant)) / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    """Like precision, but hits at the top of the list count more."""
    relevant = set(relevant)
    dcg = sum(1 / np.log2(pos + 2) for pos, m in enumerate(recommended[:k]) if m in relevant)
    ideal = sum(1 / np.log2(pos + 2) for pos in range(min(len(relevant), k)))
    return dcg / ideal


# ------------------------------------------------------------------- evaluators
def evaluate_ratings(model, test: pd.DataFrame):
    """MAE / RMSE on the test ratings + how many predictions were real CF predictions."""
    preds, supported = model.predict_many(test, return_supported=True)
    preds = np.clip(preds, 0.5, 5.0)
    return {"MAE": mae(test["rating"], preds),
            "RMSE": rmse(test["rating"], preds),
            "Rating coverage": float(supported.mean())}


def evaluate_ranking(model, test: pd.DataFrame, ks=(5, 10, 20), threshold=4.0, catalog_size=None):
    """Precision@K, Recall@K, NDCG@K using 'relevant = test rating >= threshold'.

    Only users that have at least one relevant movie in the test set are used.
    Already-rated (training) movies are never recommended.
    """
    relevant = test[test["rating"] >= threshold].groupby("userId")["movieId"].apply(list)
    max_k = max(ks)
    scores = {f"{name}@{k}": [] for name in ("Precision", "Recall", "NDCG") for k in ks}
    recommended_items = set()
    for user_id, rel in relevant.items():
        try:
            recs = list(model.recommend(user_id, k=max_k)["movieId"])
        except KeyError:                       # user not in training data
            continue
        recommended_items.update(recs)
        for k in ks:
            scores[f"Precision@{k}"].append(precision_at_k(recs, rel, k))
            scores[f"Recall@{k}"].append(recall_at_k(recs, rel, k))
            scores[f"NDCG@{k}"].append(ndcg_at_k(recs, rel, k))
    result = {name: float(np.mean(v)) if v else float("nan") for name, v in scores.items()}
    if catalog_size:
        result["Catalog coverage"] = len(recommended_items) / catalog_size
    return result
