"""EDA helpers (Member 1). Each plot_* function draws ONE figure and returns a dict of key numbers
so the notebook can print them next to the written interpretation."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def genres_long(movies):
    g = movies[["movieId", "genres"]].copy()
    g["genre"] = g["genres"].str.split("|")
    g = g.explode("genre")
    return g[~g["genre"].isin(["", "(no genres listed)"])][["movieId", "genre"]]


def dataset_overview(ratings, movies):
    n_u, n_m, n = ratings.userId.nunique(), ratings.movieId.nunique(), len(ratings)
    return {"ratings": n, "users": n_u, "rated_movies": n_m, "movies_in_catalog": len(movies),
            "sparsity_%": 100 * (1 - n / (n_u * n_m)), "mean_rating": ratings.rating.mean(),
            "median_rating": ratings.rating.median()}


def plot_rating_distribution(ratings):
    fig, ax = plt.subplots(figsize=(7, 4))
    c = ratings["rating"].value_counts().sort_index()
    ax.bar(c.index.astype(str), c.values, color="#4C72B0")
    ax.set_title("1. Rating distribution"); ax.set_xlabel("Rating"); ax.set_ylabel("Count")
    plt.tight_layout()
    return {"most_common_rating": float(c.idxmax()), "share_>=4_%": 100 * (ratings.rating >= 4).mean(),
            "share_<=2_%": 100 * (ratings.rating <= 2).mean()}


def plot_ratings_per_user(ratings):
    u = ratings.groupby("userId").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(u, bins=50, log_scale=(True, False), ax=ax, color="#55A868")
    ax.set_title("2. Ratings per user (log x-axis)"); ax.set_xlabel("Number of ratings"); ax.set_ylabel("Users")
    plt.tight_layout()
    return {"min": int(u.min()), "median": float(u.median()), "mean": float(u.mean()), "max": int(u.max()),
            "users<=50_ratings": int((u <= 50).sum())}


def plot_movie_long_tail(ratings):
    m = ratings.groupby("movieId").size().sort_values(ascending=False).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(np.arange(1, len(m) + 1), m, color="#C44E52")
    ax.set_title("3. Long tail: ratings per movie (rank vs count, log-log)")
    ax.set_xlabel("Movie rank"); ax.set_ylabel("Number of ratings")
    plt.tight_layout()
    top20 = m[: max(1, int(np.ceil(0.2 * len(m))))].sum() / m.sum()
    return {"top20%_movies_share_of_ratings_%": 100 * top20, "movies_with_1_rating": int((m == 1).sum()),
            "movies_with_<=5_ratings_%": 100 * (m <= 5).mean()}


def plot_genre_counts(movies):
    gl = genres_long(movies)
    c = gl["genre"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=c.values, y=c.index, ax=ax, color="#8172B2")
    ax.set_title("4. Number of movies per genre"); ax.set_xlabel("Movies")
    plt.tight_layout()
    return {"top3": c.head(3).to_dict(), "rarest": c.tail(2).to_dict(),
            "avg_genres_per_movie": float(movies["genres"].str.count(r"\|").add(1).mean())}


def plot_genre_mean_rating(ratings, movies):
    gl = genres_long(movies).merge(ratings, on="movieId")
    s = gl.groupby("genre")["rating"].agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=s["mean"], y=s.index, ax=ax, color="#CCB974")
    ax.axvline(ratings.rating.mean(), color="k", ls="--", label="global mean"); ax.legend()
    ax.set_xlim(2.5, 4.3); ax.set_title("5. Mean rating per genre"); ax.set_xlabel("Mean rating")
    plt.tight_layout()
    return {"lowest": s["mean"].head(2).round(3).to_dict(), "highest": s["mean"].tail(2).round(3).to_dict()}


def plot_genre_cooccurrence(movies):
    G = movies["genres"].str.get_dummies("|").drop(columns=["(no genres listed)"], errors="ignore")
    co = pd.DataFrame((G.T @ G).to_numpy().copy(), index=G.columns, columns=G.columns)
    co = co.mask(np.eye(len(co), dtype=bool), 0)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(co, cmap="mako_r", ax=ax)
    ax.set_title("6. Genre co-occurrence (number of movies sharing two genres)")
    plt.tight_layout()
    stack = co.stack().sort_values(ascending=False)
    pair = stack.index[0]
    return {"most_common_pair": f"{pair[0]} + {pair[1]}", "count": int(stack.iloc[0])}


def plot_ratings_over_time(ratings):
    if "timestamp" not in ratings.columns:
        return {}
    y = pd.to_datetime(ratings["timestamp"], unit="s", utc=True).dt.year
    s = ratings.assign(year=y).groupby("year")["rating"].agg(["count", "mean"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(s.index, s["count"], color="#4C72B0", alpha=.7); ax.set_ylabel("Ratings")
    ax2 = ax.twinx(); ax2.plot(s.index, s["mean"], color="#C44E52", marker="o"); ax2.set_ylabel("Mean rating")
    ax2.set_ylim(3, 4.2); ax2.grid(False)
    ax.set_title("7. Ratings per year (bars) and mean rating (line)")
    plt.tight_layout()
    return {"peak_year": int(s["count"].idxmax()), "peak_count": int(s["count"].max())}


def plot_year_vs_rating(ratings, movies, min_ratings=20):
    mp = ratings.groupby("movieId")["rating"].agg(n="count", mean="mean").reset_index()
    d = movies[["movieId", "year"]].dropna().merge(mp, on="movieId")
    d = d[d["n"] >= min_ratings]
    corr = float(d["year"].astype(float).corr(d["mean"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.regplot(x=d["year"].astype(float), y=d["mean"], scatter_kws={"s": 8, "alpha": .4}, line_kws={"color": "r"}, ax=ax)
    ax.set_title(f"8. Release year vs mean rating (movies with >= {min_ratings} ratings)")
    ax.set_xlabel("Release year"); ax.set_ylabel("Mean rating")
    plt.tight_layout()
    return {"pearson_r": corr, "movies_used": len(d)}


def plot_user_mean_rating(ratings):
    um = ratings.groupby("userId")["rating"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(um, bins=30, kde=True, ax=ax, color="#64B5CD")
    ax.set_title("9. Distribution of each user's mean rating (user bias)"); ax.set_xlabel("User mean rating")
    plt.tight_layout()
    return {"min": float(um.min()), "max": float(um.max()), "std": float(um.std())}


def plot_popularity_vs_quality(ratings):
    mp = ratings.groupby("movieId")["rating"].agg(n="count", mean="mean")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(mp["n"], mp["mean"], s=6, alpha=.35); ax.set_xscale("log")
    ax.set_title("10. Popularity vs quality: ratings count vs mean rating")
    ax.set_xlabel("Number of ratings (log)"); ax.set_ylabel("Mean rating")
    plt.tight_layout()
    return {"spearman": float(mp["n"].corr(mp["mean"], method="spearman")),
            "mean_rating_of_movies_with_1_rating": float(mp.loc[mp.n == 1, "mean"].mean())}


def plot_sparsity(ratings, n_top=100):
    u = ratings.groupby("userId").size().sort_values(ascending=False)
    m = ratings.groupby("movieId").size().sort_values(ascending=False)
    sub = ratings[ratings.userId.isin(u.index[:n_top]) & ratings.movieId.isin(m.index[:n_top])]
    dense = len(sub) / (n_top * n_top)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    um = np.zeros((n_top, n_top))
    ui = {x: i for i, x in enumerate(u.index[:n_top])}; mi = {x: i for i, x in enumerate(m.index[:n_top])}
    for a, b in zip(sub.userId, sub.movieId):
        um[ui[a], mi[b]] = 1
    ax[0].spy(um, markersize=1.5)
    ax[0].set_title(f"11a. Interaction matrix: top {n_top} users x top {n_top} movies")
    cum = np.cumsum(m.to_numpy()) / m.sum()
    ax[1].plot(np.arange(1, len(m) + 1) / len(m), cum); ax[1].plot([0, 1], [0, 1], "k--")
    ax[1].set_title("11b. Concentration: cumulative share of ratings by movie rank")
    ax[1].set_xlabel("Share of movies (most rated first)"); ax[1].set_ylabel("Share of ratings")
    plt.tight_layout()
    return {"density_of_top_block_%": 100 * dense,
            "overall_sparsity_%": 100 * (1 - len(ratings) / (ratings.userId.nunique() * ratings.movieId.nunique()))}


def plot_outlier_boxplots(ratings):
    u = ratings.groupby("userId").size(); m = ratings.groupby("movieId").size()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].boxplot(u, patch_artist=True); ax[0].set_yscale("log"); ax[0].set_title("12a. Ratings per user (log)")
    ax[1].boxplot(m, patch_artist=True); ax[1].set_yscale("log"); ax[1].set_title("12b. Ratings per movie (log)")
    plt.tight_layout()
    q = lambda s: s.quantile(.75) + 1.5 * (s.quantile(.75) - s.quantile(.25))
    return {"user_outlier_threshold": float(q(u)), "users_above": int((u > q(u)).sum()),
            "movie_outlier_threshold": float(q(m)), "movies_above": int((m > q(m)).sum())}


def plot_genre_preference_correlation(ratings, movies):
    from src.clustering import build_user_features
    f = build_user_features(ratings, movies)
    corr = f.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("13. Correlation between users' genre preferences")
    plt.tight_layout()
    s = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values()
    return {"most_negative": f"{s.index[0][0]} vs {s.index[0][1]} ({s.iloc[0]:.2f})",
            "most_positive": f"{s.index[-1][0]} vs {s.index[-1][1]} ({s.iloc[-1]:.2f})"}
