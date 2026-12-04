"""User-based and Item-based Collaborative Filtering (memory-based, from scratch).

Owner: Member 2

How it works (short version)
----------------------------
1. Build the user-item matrix R (rows = users, columns = movies, value = rating).
2. Measure similarity between users (user-based) or between movies (item-based).
3. Keep only the K most similar neighbours of each user / movie.
4. Predict a missing rating as the user's average rating plus a
   similarity-weighted average of the neighbours' deviations from THEIR averages:

       pred(u, i) = mean_u + sum( sim * (r_neighbour - mean_neighbour) ) / sum( sim )

Similarity measures (`metric` argument)
---------------------------------------
- "cosine"   : plain cosine similarity on the raw ratings.
- "centered" : cosine similarity after subtracting each user's mean rating
               (= "adjusted cosine" for items, Pearson-like for users).
               It removes the "this user always rates high" effect.

`shrink` = significance weighting: sim is multiplied by n/(n + shrink), where n is
the number of co-rated entries. Two movies that only 1 user rated together are
NOT considered very similar.

Public API (used by Member 4 / the Streamlit app)
-------------------------------------------------
    model.fit(train_df)
    model.predict(user_id, movie_id)
    model.predict_many(df)                       -> numpy array of ratings
    model.recommend(user_id, k=10)               -> DataFrame (existing user)
    model.recommend_from_ratings({movieId: r})   -> DataFrame (brand-new user)
    model.save(path) / Model.load(path)
"""
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy import sparse


# ----------------------------------------------------------------------------
# 1) User-item matrix
# ----------------------------------------------------------------------------
@dataclass
class UserItemMatrix:
    R: sparse.csr_matrix      # users x movies, 0 = "not rated"
    user_ids: np.ndarray      # row i    -> original userId
    movie_ids: np.ndarray     # column j -> original movieId
    user_index: dict          # userId  -> row i
    movie_index: dict         # movieId -> column j

    @property
    def sparsity(self):
        n_users, n_movies = self.R.shape
        return 1 - self.R.nnz / (n_users * n_movies)


def build_user_item_matrix(train: pd.DataFrame) -> UserItemMatrix:
    """Turn the ratings table into a sparse user-item matrix."""
    train = train.drop_duplicates(subset=["userId", "movieId"], keep="last")
    user_ids = np.sort(train["userId"].unique())
    movie_ids = np.sort(train["movieId"].unique())
    user_index = {u: i for i, u in enumerate(user_ids)}
    movie_index = {m: j for j, m in enumerate(movie_ids)}
    rows = train["userId"].map(user_index).to_numpy()
    cols = train["movieId"].map(movie_index).to_numpy()
    R = sparse.csr_matrix((train["rating"].to_numpy(np.float32), (rows, cols)),
                          shape=(len(user_ids), len(movie_ids)))
    return UserItemMatrix(R, user_ids, movie_ids, user_index, movie_index)


# ----------------------------------------------------------------------------
# 2) Similarity: keep only the top-K neighbours of every row
# ----------------------------------------------------------------------------
def top_k_similarity(X, B, k=30, shrink=0, chunk=500):
    """Cosine similarity between the rows of X, keeping the K best per row.

    X : sparse matrix, one row per entity (user or movie) -> values used for cosine
    B : sparse 0/1 matrix, same shape -> "was it rated?" (used for shrinkage)
    Returns a sparse (n x n) matrix with at most K positive similarities per row.
    The full n x n matrix is never stored (it would be ~750 MB for the movies).
    """
    X = X.tocsr().astype(np.float32)
    B = B.tocsr().astype(np.float32)
    n = X.shape[0]
    XT, BT = X.T.tocsr(), B.T.tocsr()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()).astype(np.float32)
    norms[norms == 0] = 1.0
    kk = min(k, n - 1)

    rows, cols, vals = [], [], []
    for start in range(0, n, chunk):                      # work in chunks -> low memory
        end = min(start + chunk, n)
        sim = (X[start:end] @ XT).toarray() / np.outer(norms[start:end], norms)
        if shrink > 0:
            common = (B[start:end] @ BT).toarray()        # how many co-rated entries
            sim *= common / (common + shrink)
        sim[np.arange(end - start), np.arange(start, end)] = 0   # not similar to itself
        sim[sim < 0] = 0                                  # keep positive similarities only
        best = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        best_vals = np.take_along_axis(sim, best, axis=1)
        keep = best_vals > 0
        r = np.repeat(np.arange(start, end), kk).reshape(-1, kk)
        rows.append(r[keep]); cols.append(best[keep]); vals.append(best_vals[keep])

    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n, n), dtype=np.float32)


# ----------------------------------------------------------------------------
# 3) Shared logic
# ----------------------------------------------------------------------------
class _BaseCF:
    def __init__(self, k=30, metric="centered", shrink=10, min_support=3):
        assert metric in ("cosine", "centered")
        self.k, self.metric, self.shrink, self.min_support = k, metric, shrink, min_support
        self._cache = None

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame):
        """`train` needs the columns: userId, movieId, rating."""
        self.matrix = build_user_item_matrix(train)
        R = self.matrix.R
        counts = np.diff(R.indptr)                                    # ratings per user
        self.global_mean = float(train["rating"].mean())
        sums = np.asarray(R.sum(axis=1)).ravel()
        self.user_means = np.where(counts > 0, sums / np.maximum(counts, 1),
                                   self.global_mean).astype(np.float32)
        self.B = R.copy(); self.B.data[:] = 1                         # 1 = rated
        self.C = R.copy()                                             # centered ratings
        self.C.data = self.C.data - np.repeat(self.user_means, counts)
        self._fit_similarity()
        self._cache = None
        return self

    def _fit_similarity(self):
        raise NotImplementedError

    def _compute_scores(self):
        raise NotImplementedError

    # --------------------------------------------------------- score matrix
    @staticmethod
    def _combine(means, num, den, cnt):
        """pred = mean + num/den  (NaN where no neighbour gave information)."""
        pred = np.full(num.shape, np.nan, dtype=np.float32)
        ok = den > 0
        pred[ok] = (np.broadcast_to(means[:, None], num.shape)[ok] + num[ok] / den[ok])
        return np.clip(pred, 0.5, 5.0), cnt

    def _scores(self):
        """Predicted ratings for ALL (user, movie) pairs + number of supporting neighbours."""
        if self._cache is None:
            self._cache = self._compute_scores()
        return self._cache

    # -------------------------------------------------------------- predict
    def predict_many(self, df: pd.DataFrame, return_supported=False):
        """Predict ratings for a table with userId / movieId columns.

        If the CF cannot say anything (new movie, no similar neighbours) we fall
        back to the user's average rating. `supported` tells which rows were real CF predictions.
        """
        pred_matrix, _ = self._scores()
        u = df["userId"].map(self.matrix.user_index).to_numpy(dtype=float)
        i = df["movieId"].map(self.matrix.movie_index).to_numpy(dtype=float)
        user_known, known = ~np.isnan(u), ~np.isnan(u) & ~np.isnan(i)
        out = np.where(user_known, self.user_means[np.nan_to_num(u).astype(int)], self.global_mean)
        supported = np.zeros(len(df), dtype=bool)
        vals = pred_matrix[u[known].astype(int), i[known].astype(int)]
        good = ~np.isnan(vals)
        where = np.where(known)[0][good]
        out[where], supported[where] = vals[good], True
        return (out, supported) if return_supported else out

    def predict(self, user_id, movie_id):
        one = pd.DataFrame({"userId": [user_id], "movieId": [movie_id]})
        return float(self.predict_many(one)[0])

    # ------------------------------------------------------------ recommend
    def _rank(self, pred, cnt, exclude, k, min_support):
        """Pick the top-k movies. Prefer movies backed by >= min_support neighbours."""
        min_support = self.min_support if min_support is None else min_support
        ok = ~exclude & ~np.isnan(pred)
        strong = ok & (cnt >= min_support)
        pool = np.where(strong if strong.sum() >= k else ok)[0]
        order = np.lexsort((-cnt[pool], -pred[pool]))      # highest rating first
        top = pool[order][:k]
        return pd.DataFrame({"movieId": self.matrix.movie_ids[top],
                             "predicted_rating": pred[top], "support": cnt[top]})

    def recommend(self, user_id, k=10, min_support=None):
        """Top-k movies for a user from the training data (already-rated movies are removed)."""
        if user_id not in self.matrix.user_index:
            raise KeyError(f"Unknown user {user_id}")
        u = self.matrix.user_index[user_id]
        pred, cnt = self._scores()
        seen = self.B[u].toarray().ravel() > 0
        return self._rank(pred[u], cnt[u], seen, k, min_support)

    def _vector_from_ratings(self, ratings: dict):
        """{movieId: rating} -> dense vectors over all movies (rating, rated?, centered)."""
        r = np.zeros(self.matrix.R.shape[1], dtype=np.float32)
        for movie_id, value in ratings.items():
            j = self.matrix.movie_index.get(movie_id)
            if j is not None:
                r[j] = value
        b = (r > 0).astype(np.float32)
        if b.sum() == 0:
            raise ValueError("None of the rated movies exist in the training data.")
        mean = float(r[b > 0].mean())
        c = np.where(b > 0, r - mean, 0).astype(np.float32)
        return r, b, c, mean

    def recommend_from_ratings(self, ratings: dict, k=10, min_support=None):
        """Recommend for a NEW user described only by {movieId: rating} (used by the app)."""
        r, b, c, mean = self._vector_from_ratings(ratings)
        pred, cnt = self._new_user_scores(r, b, c, mean)
        return self._rank(pred, cnt, b > 0, k, min_support)

    def _new_user_scores(self, r, b, c, mean):
        raise NotImplementedError

    # ------------------------------------------------------------ save/load
    def save(self, path):
        cache, self._cache = self._cache, None        # do not store the big score matrix
        joblib.dump(self, path)
        self._cache = cache

    @staticmethod
    def load(path):
        return joblib.load(path)


# ----------------------------------------------------------------------------
# 4) User-based CF  ("users like me also liked ...")
# ----------------------------------------------------------------------------
class UserBasedCF(_BaseCF):
    def _fit_similarity(self):
        self.M = self.matrix.R if self.metric == "cosine" else self.C      # vectors used for similarity
        self.M_norms = np.sqrt(np.asarray(self.M.multiply(self.M).sum(axis=1)).ravel())
        self.M_norms[self.M_norms == 0] = 1.0
        self.S = top_k_similarity(self.M, self.B, k=self.k, shrink=self.shrink)   # users x users

    def _compute_scores(self):
        S = self.S
        S_bin = S.copy(); S_bin.data[:] = 1
        num = (S @ self.C).toarray()       # sum sim * (rating - neighbour mean)
        den = (S @ self.B).toarray()       # sum sim (only neighbours who rated the movie)
        cnt = (S_bin @ self.B).toarray()   # number of neighbours who rated the movie
        return self._combine(self.user_means, num, den, cnt)

    def _new_user_scores(self, r, b, c, mean):
        v = r if self.metric == "cosine" else c
        sim = (self.M @ v) / (self.M_norms * (np.linalg.norm(v) or 1.0))
        if self.shrink > 0:
            common = self.B @ b
            sim = sim * common / (common + self.shrink)
        sim = np.where(sim > 0, sim, 0)
        keep = np.argsort(-sim)[:self.k]
        w = np.zeros_like(sim); w[keep] = sim[keep]
        num, den = self.C.T @ w, self.B.T @ w
        cnt = self.B.T @ (w > 0).astype(np.float32)
        pred, cnt = self._combine(np.array([mean], dtype=np.float32), num[None, :], den[None, :], cnt[None, :])
        return pred[0], cnt[0]

    def similar_users(self, user_id, n=10):
        """The n most similar users (useful to explain a recommendation)."""
        row = self.S[self.matrix.user_index[user_id]]
        order = np.argsort(-row.data)[:n]
        return pd.DataFrame({"userId": self.matrix.user_ids[row.indices[order]],
                             "similarity": row.data[order]})


# ----------------------------------------------------------------------------
# 5) Item-based CF  ("movies similar to the ones you liked")
# ----------------------------------------------------------------------------
class ItemBasedCF(_BaseCF):
    def _fit_similarity(self):
        M = self.matrix.R if self.metric == "cosine" else self.C
        self.S = top_k_similarity(M.T.tocsr(), self.B.T.tocsr(), k=self.k, shrink=self.shrink)  # movies x movies

    def _compute_scores(self):
        S_bin = self.S.copy(); S_bin.data[:] = 1
        num = (self.C @ self.S.T).toarray()      # sum sim * (user rating - user mean)
        den = (self.B @ self.S.T).toarray()      # sum sim (only neighbours the user rated)
        cnt = (self.B @ S_bin.T).toarray()       # number of neighbours the user rated
        return self._combine(self.user_means, num, den, cnt)

    def _new_user_scores(self, r, b, c, mean):
        S_bin = self.S.copy(); S_bin.data[:] = 1
        num, den, cnt = self.S @ c, self.S @ b, S_bin @ b
        pred, cnt = self._combine(np.array([mean], dtype=np.float32), num[None, :], den[None, :], cnt[None, :])
        return pred[0], cnt[0]

    def similar_movies(self, movie_id, n=10):
        """The n movies most similar to `movie_id` (useful to explain a recommendation)."""
        row = self.S[self.matrix.movie_index[movie_id]]
        order = np.argsort(-row.data)[:n]
        return pd.DataFrame({"movieId": self.matrix.movie_ids[row.indices[order]],
                             "similarity": row.data[order]})
