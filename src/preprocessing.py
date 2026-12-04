"""Data loading, light cleaning and the SHARED train/test split.

Owner: Member 1 (Member 2 added the loader + split so everybody can start now).

Everybody in the team must use `train_test_split_by_user` with the same
seed, so Member 4 can compare all models fairly on the same test data.
"""
import os
import ssl
import urllib.request
import zipfile

import numpy as np
import pandas as pd

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download_movielens(raw_dir="data/raw"):
    """Download and unzip MovieLens ml-latest-small (only if it is missing)."""
    os.makedirs(raw_dir, exist_ok=True)
    zip_path = os.path.join(raw_dir, "ml-latest-small.zip")
    if not os.path.exists(zip_path):
        print("Downloading MovieLens ...")
        try:
            urllib.request.urlretrieve(DATA_URL, zip_path)
        except Exception:
            # Some machines (e.g. Colab) cannot verify GroupLens' SSL certificate.
            # The file is public data, so we retry without certificate verification.
            print("SSL check failed, retrying without certificate verification ...")
            context = ssl._create_unverified_context()
            with urllib.request.urlopen(DATA_URL, context=context) as response, open(zip_path, "wb") as out:
                out.write(response.read())
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)


def load_raw(raw_dir="data/raw"):
    """Return the raw ratings and movies tables (downloads them if needed)."""
    folder = os.path.join(raw_dir, "ml-latest-small")
    if not os.path.exists(os.path.join(folder, "ratings.csv")):
        download_movielens(raw_dir)
    ratings = pd.read_csv(os.path.join(folder, "ratings.csv"))
    movies = pd.read_csv(os.path.join(folder, "movies.csv"))
    return ratings, movies


def clean(ratings, movies):
    """Minimal cleaning: remove missing values, duplicates, invalid ratings."""
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings = ratings[(ratings["rating"] >= 0.5) & (ratings["rating"] <= 5)]
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")
    movies = movies.drop_duplicates(subset=["movieId"])
    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


def load_ratings_and_movies(base_dir="data"):
    """Use Member 1's cleaned files if they exist, otherwise clean the raw ones."""
    r_path = os.path.join(base_dir, "processed", "ratings_clean.csv")
    m_path = os.path.join(base_dir, "processed", "movies_clean.csv")
    if os.path.exists(r_path) and os.path.exists(m_path):
        ratings = pd.read_csv(r_path)
        movies = pd.read_csv(m_path)
    else:
        ratings, movies = load_raw(os.path.join(base_dir, "raw"))
        ratings, movies = clean(ratings, movies)
    ratings = ratings[["userId", "movieId", "rating"]]
    movies = movies[["movieId", "title", "genres"]]
    return ratings, movies


def train_test_split_by_user(ratings, test_ratio=0.2, seed=42):
    """Hold out `test_ratio` of EACH user's ratings as the test set.

    Why per user? Every user then appears in both train and test, so
    collaborative filtering can be evaluated for every user.
    """
    rng = np.random.default_rng(seed)
    test_index = []
    for _, group in ratings.groupby("userId"):
        if len(group) < 5:                      # too few ratings: keep all in train
            continue
        n_test = max(1, int(round(len(group) * test_ratio)))
        test_index.extend(rng.choice(group.index.values, size=n_test, replace=False))
    test = ratings.loc[test_index]
    train = ratings.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)
