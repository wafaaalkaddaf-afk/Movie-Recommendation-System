
import pandas as pd
import numpy as np

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def build_user_features(ratings, movies):
    """
    Build numerical features for each user based on genre preferences.
    """

    movies = movies.copy()

    movies["genres_list"] = movies["genres"].fillna("").apply(
        lambda x: [] if x in ["", "(no genres listed)"]
        else x.split("|")
    )

    mlb = MultiLabelBinarizer()
    encoded = mlb.fit_transform(movies["genres_list"])

    genre_matrix = pd.DataFrame(
        encoded,
        columns=mlb.classes_,
        index=movies["movieId"]
    )

    merged = ratings.merge(
        genre_matrix,
        left_on="movieId",
        right_index=True,
        how="inner"
    )

    genre_columns = list(mlb.classes_)

    user_features = merged.groupby("userId").apply(
        lambda group: pd.Series({
            genre: np.average(
                group[genre],
                weights=group["rating"]
            )
            for genre in genre_columns
        })
    )

    return user_features


def choose_k(X, k_range=range(2, 11)):
    """
    Evaluate different K values using Elbow and Silhouette methods.
    """

    if len(X) < 3:
        raise ValueError("At least 3 users are required.")

    results = []

    for k in k_range:

        if k < 2 or k >= len(X):
            continue

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X, labels)
        })

    if not results:
        raise ValueError("No valid K values were provided.")

    return pd.DataFrame(results)


def fit_kmeans(X, k):
    """
    Fit K-Means and return the trained model and user cluster labels.
    """

    if k < 2 or k >= len(X):
        raise ValueError("K must be at least 2 and smaller than the number of users.")

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    return model, labels
