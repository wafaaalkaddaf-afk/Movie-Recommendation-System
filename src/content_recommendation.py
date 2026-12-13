"""Genre-based content recommender (Member 3).

Fixes compared with the old version:
  * no hidden global variables -> a proper class that can be imported by the app and the notebooks
  * profiles are built from the TRAINING ratings only -> can be evaluated on held-out data without leakage
  * same API as the CF models: fit / recommend / recommend_from_ratings / save / load
  * ties between movies with identical genres are broken by shrunk popularity (instead of arbitrary order)

Idea: user profile  p[g] = sum_i (r_i - mean_u) * 1[g in genres_i] / n_g      (liked genres > 0, disliked < 0)
      score(movie)  = cosine(p, multi-hot genres of the movie)  (+ tiny popularity tie-breaker)
"""
import joblib
import numpy as np
import pandas as pd


def multi_hot_genres(movies: pd.DataFrame) -> pd.DataFrame:
    """Multi-hot encoding of the genres column. Index = movieId, one 0/1 column per genre."""
    g = movies.set_index("movieId")["genres"].fillna("").str.get_dummies("|")
    return g.drop(columns=["(no genres listed)"], errors="ignore")


class GenreContentRecommender:
    def __init__(self, shrink: int = 20):
        self.shrink = shrink

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, movies: pd.DataFrame):
        """train needs userId, movieId, rating (TRAIN ratings only)."""
        self.G = multi_hot_genres(movies)
        self.genres = list(self.G.columns)
        self._X = self.G.to_numpy(float)
        self._norms = np.linalg.norm(self._X, axis=1)
        self._norms[self._norms == 0] = 1.0
        gm = float(train["rating"].mean())
        st = train.groupby("movieId")["rating"].agg(n="count", mean="mean")
        shrunk = st["n"] / (st["n"] + self.shrink) * st["mean"] + self.shrink / (st["n"] + self.shrink) * gm
        self.pop = shrunk.reindex(self.G.index).fillna(gm)
        self.n_ratings = st["n"].reindex(self.G.index).fillna(0)
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        self.profiles = {u: self.profile_from_ratings(dict(zip(g["movieId"], g["rating"])))
                         for u, g in train.groupby("userId")}
        return self

    # --------------------------------------------------------------- profile
    def profile_from_ratings(self, ratings: dict) -> np.ndarray:
        ids = [m for m in ratings if m in self.G.index]
        if not ids:
            raise ValueError("None of the rated movies exist in the data.")
        r = np.array([ratings[m] for m in ids], float)
        X = self.G.loc[ids].to_numpy(float)
        rc = r - r.mean()
        if np.allclose(rc, 0):                      # one rating / all ratings equal -> use the genre mix
            return X.mean(axis=0)
        return (X.T @ rc) / np.maximum(X.sum(axis=0), 1)

    def top_genres(self, profile: np.ndarray, n: int = 3):
        order = np.argsort(-profile)[:n]
        return [(self.genres[i], float(profile[i])) for i in order]

    # --------------------------------------------------------------- recommend
    def _rank(self, profile, exclude, k):
        pn = np.linalg.norm(profile) or 1.0
        cos = (self._X @ profile) / (self._norms * pn)
        score = pd.Series(cos + 1e-3 * self.pop.to_numpy(), index=self.G.index)
        score = score[~score.index.isin(exclude)].nlargest(k)
        ids = score.index
        return pd.DataFrame({"movieId": ids, "score": score.values,
                             "predicted_rating": self.pop.loc[ids].values,
                             "support": self.n_ratings.loc[ids].values})

    def recommend(self, user_id, k=10, **_):
        if user_id not in self.profiles:
            raise KeyError(f"Unknown user {user_id}")
        return self._rank(self.profiles[user_id], self.seen.get(user_id, set()), k)

    def recommend_from_ratings(self, ratings: dict, k=10, **_):
        return self._rank(self.profile_from_ratings(ratings), set(ratings), k)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
