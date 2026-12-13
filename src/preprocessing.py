"""Data loading, cleaning, and shared train/test split for Movie Recommendation System."""

import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def extract_release_year(title_series: pd.Series) -> pd.Series:
    """Extract 4-digit release year from the last parentheses group in title."""
    years = title_series.astype(str).str.extract(r"\((\d{4})\)\s*$")[0]
    return pd.to_numeric(years, errors="coerce").astype("Int64")


def download_movielens(raw_dir: str = "data/raw") -> None:
    """Download and unzip MovieLens ml-latest-small if missing (certificate is always verified)."""
    os.makedirs(raw_dir, exist_ok=True)
    zip_path = os.path.join(raw_dir, "ml-latest-small.zip")
    if not os.path.exists(zip_path):
        print("Downloading MovieLens ...")
        urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)


def load_raw(raw_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw ratings and movies tables (downloads them if needed)."""
    folder = os.path.join(raw_dir, "ml-latest-small")
    if not os.path.exists(os.path.join(folder, "ratings.csv")):
        download_movielens(raw_dir)
    ratings = pd.read_csv(os.path.join(folder, "ratings.csv"))
    movies = pd.read_csv(os.path.join(folder, "movies.csv"))
    return ratings, movies


def clean(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    drop_no_genres: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean ratings and movies tables:
    - Drop missing required values and out-of-range ratings
    - Deduplicate ratings (per userId, movieId) and movies (per movieId)
    - Extract release year using trailing (YYYY) pattern; keep missing years as <NA>
    - Handle '(no genres listed)' before Multi-Hot encoding
    """
    ratings_clean = ratings.dropna(subset=["userId", "movieId", "rating"]).copy()
    ratings_clean["userId"] = pd.to_numeric(ratings_clean["userId"], errors="coerce")
    ratings_clean["movieId"] = pd.to_numeric(ratings_clean["movieId"], errors="coerce")
    ratings_clean["rating"] = pd.to_numeric(ratings_clean["rating"], errors="coerce")
    ratings_clean = ratings_clean.dropna(subset=["userId", "movieId", "rating"])
    ratings_clean["userId"] = ratings_clean["userId"].astype(int)
    ratings_clean["movieId"] = ratings_clean["movieId"].astype(int)
    ratings_clean = ratings_clean[
        (ratings_clean["rating"] >= 0.5) & (ratings_clean["rating"] <= 5.0)
    ]
    if "timestamp" in ratings_clean.columns:
        ratings_clean["timestamp"] = pd.to_numeric(ratings_clean["timestamp"], errors="coerce")
        ratings_clean = ratings_clean.dropna(subset=["timestamp"])
        ratings_clean["timestamp"] = ratings_clean["timestamp"].astype(int)

    ratings_clean = ratings_clean.drop_duplicates().copy()
    ratings_clean = ratings_clean.drop_duplicates(
        subset=["userId", "movieId"], keep="last"
    ).reset_index(drop=True)

    movies_clean = movies.drop_duplicates().copy()
    movies_clean = movies_clean.drop_duplicates(subset=["movieId"]).copy()
    movies_clean["movieId"] = pd.to_numeric(movies_clean["movieId"], errors="coerce")
    movies_clean = movies_clean.dropna(subset=["movieId"])
    movies_clean["movieId"] = movies_clean["movieId"].astype(int)
    movies_clean["title"] = movies_clean["title"].astype(str).str.strip()
    movies_clean["year"] = extract_release_year(movies_clean["title"])

    no_genre_mask = (
        movies_clean["genres"].isna()
        | (movies_clean["genres"].astype(str).str.strip() == "")
        | (movies_clean["genres"].astype(str).str.strip() == "(no genres listed)")
    )
    if drop_no_genres:
        movies_clean = movies_clean[~no_genre_mask].copy().reset_index(drop=True)
        valid_movie_ids = set(movies_clean["movieId"])
        ratings_clean = (
            ratings_clean[ratings_clean["movieId"].isin(valid_movie_ids)]
            .copy()
            .reset_index(drop=True)
        )
    else:
        movies_clean["genres"] = movies_clean["genres"].replace("(no genres listed)", np.nan)
        movies_clean = movies_clean.reset_index(drop=True)

    return ratings_clean, movies_clean


def load_ratings_and_movies(base_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use processed files in `data/processed/` if present, otherwise load & clean raw."""
    r_path = os.path.join(base_dir, "processed", "ratings_clean.csv")
    m_path = os.path.join(base_dir, "processed", "movies_clean.csv")
    if os.path.exists(r_path) and os.path.exists(m_path):
        ratings = pd.read_csv(r_path)
        movies = pd.read_csv(m_path)
        if "year" in movies.columns:
            movies["year"] = pd.to_numeric(movies["year"], errors="coerce").astype("Int64")
    else:
        ratings, movies = load_raw(os.path.join(base_dir, "raw"))
        ratings, movies = clean(ratings, movies, drop_no_genres=True)

    rating_cols = ["userId", "movieId", "rating"] + (
        ["timestamp"] if "timestamp" in ratings.columns else []
    )
    movie_cols = ["movieId", "title", "genres"] + (
        ["year"] if "year" in movies.columns else []
    )
    return ratings[rating_cols], movies[movie_cols]


def train_test_split_by_user(
    ratings: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out `test_ratio` of EACH user's ratings as the test set."""
    rng = np.random.default_rng(seed)
    test_index = []
    for _, group in ratings.groupby("userId"):
        if len(group) < 5:
            continue
        n_test = max(1, int(round(len(group) * test_ratio)))
        test_index.extend(rng.choice(group.index.values, size=n_test, replace=False))
    test = ratings.loc[test_index]
    train = ratings.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def prepare_processed(base_dir: str = "data") -> None:
    """Download + clean once and save data/processed/*.csv (commit these two files to GitHub
    so the deployed app does not need to download anything at start-up)."""
    ratings, movies = load_raw(os.path.join(base_dir, "raw"))
    ratings, movies = clean(ratings, movies, drop_no_genres=True)
    out = os.path.join(base_dir, "processed")
    os.makedirs(out, exist_ok=True)
    ratings.to_csv(os.path.join(out, "ratings_clean.csv"), index=False)
    movies.to_csv(os.path.join(out, "movies_clean.csv"), index=False)
    print(f"Saved {len(ratings)} ratings and {len(movies)} movies to {out}")


if __name__ == "__main__":
    prepare_processed()
