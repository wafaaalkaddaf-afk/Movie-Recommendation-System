"""Popularity-based baseline recommender.

Owner: Member 2

Idea: recommend the movies that are both well rated AND rated by many users.
A movie with a single 5-star rating should not beat a movie with 500 ratings
averaging 4.3, so we shrink each movie's mean towards the global mean
(the classic "weighted rating" formula):

    score = v / (v + m) * movie_mean  +  m / (v + m) * global_mean

    v = number of ratings of the movie,  m = shrinkage strength.
"""
import joblib
import numpy as np
import pandas as pd


class PopularityRecommender:
    def __init__(self, m=20):
        self.m = m

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame):
        """`train` needs the columns: userId, movieId, rating."""
        self.global_mean = float(train["rating"].mean())
        stats = train.groupby("movieId")["rating"].agg(n_ratings="count", mean="mean")
        v = stats["n_ratings"]
        stats["score"] = v / (v + self.m) * stats["mean"] + self.m / (v + self.m) * self.global_mean
        self.item_stats = stats.sort_values("score", ascending=False)
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        self.n_items = len(stats)
        return self

    # -------------------------------------------------------------- predict
    def predict(self, user_id, movie_id):
        """Predicted rating = the movie's shrunk mean (global mean if unseen movie)."""
        if movie_id in self.item_stats.index:
            return float(self.item_stats.at[movie_id, "score"])
        return self.global_mean

    def predict_many(self, df: pd.DataFrame, return_supported=False):
        scores = df["movieId"].map(self.item_stats["score"])
        supported = scores.notna().to_numpy()
        preds = scores.fillna(self.global_mean).to_numpy(dtype=float)
        return (preds, supported) if return_supported else preds

    # ------------------------------------------------------------ recommend
    def _top(self, exclude, k):
        out = self.item_stats[~self.item_stats.index.isin(exclude)].head(k)
        return pd.DataFrame({"movieId": out.index, "predicted_rating": out["score"].values,
                             "support": out["n_ratings"].values})

    def recommend(self, user_id=None, k=10):
        """Top-k popular movies the user has not rated yet (same list for everybody)."""
        return self._top(self.seen.get(user_id, set()), k)

    def recommend_from_ratings(self, ratings: dict, k=10):
        """Cold-start: new user who has not rated anything (or only a few movies)."""
        return self._top(set(ratings), k)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
