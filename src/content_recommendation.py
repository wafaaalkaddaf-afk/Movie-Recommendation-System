
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer


def multi_hot_genres(movies):
    """
    Convert movie genres into Multi-Hot Encoding.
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
        index=movies.index
    )

    genre_matrix.insert(0, "movieId", movies["movieId"].values)

    return genre_matrix
    


def build_user_profile(user_ratings, genre_matrix):
    """
    Build a genre preference profile for each user.

    Ratings are centered around each user's average rating.
    """

    genre_columns = [
        col for col in genre_matrix.columns
        if col != "movieId"
    ]

    merged = user_ratings.merge(
        genre_matrix,
        on="movieId",
        how="inner"
    )

    user_means = merged.groupby("userId")["rating"].transform("mean")

    merged["rating_centered"] = merged["rating"] - user_means

    profile = merged.groupby("userId").apply(
        lambda group: pd.Series({
            genre: (
                group[genre] * group["rating_centered"]
            ).sum() / max(group[genre].sum(), 1)
            for genre in genre_columns
        }),
        include_groups=False
    )

    return profile

from sklearn.metrics.pairwise import cosine_similarity


def recommend_by_content(user_id, k=10):
    """
    Recommend movies based on the user's genre preferences.
    """

    if user_id not in user_profiles.index:
        raise ValueError(f"User {user_id} not found.")

    profile = user_profiles.loc[user_id].values.reshape(1, -1)

    movie_features = genre_matrix.drop(columns=["movieId"])

    scores = cosine_similarity(
        profile,
        movie_features
    ).flatten()

    recommendations = movies.copy()
    recommendations["score"] = scores

    rated_movies = ratings.loc[
        ratings["userId"] == user_id, "movieId"
    ]

    recommendations = recommendations[
        ~recommendations["movieId"].isin(rated_movies)
    ]

    return recommendations.sort_values(
        "score", ascending=False
    ).head(k)[["movieId", "title", "genres", "score"]]
