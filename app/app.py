"""Streamlit app - Movie Recommendation & Audience Mining (AIE323).

Run:  streamlit run app/app.py
Uses the REAL trained models in results/models (CF + popularity), a genre content model fitted at start-up,
and K-Means user groups. Nothing is hard-coded.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.clustering import (build_user_features, describe_clusters, fit_kmeans,  # noqa: E402
                            pca_2d, scale)
from src.content_recommendation import GenreContentRecommender  # noqa: E402
from src.preprocessing import load_ratings_and_movies  # noqa: E402

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

CF_FILES = {
    "User-based CF (ranking-tuned)  - recommended": "user_based_cf_ranking.joblib",
    "Item-based CF (ranking-tuned)": "item_based_cf_ranking.joblib",
    "Item-based CF (RMSE-tuned)": "item_based_cf.joblib",
    "User-based CF (RMSE-tuned)": "user_based_cf.joblib",
    "Popularity (baseline)": "popularity.joblib",
}
CONTENT = "Genre-based content (baseline)"
MODEL_HELP = {
    "User-based": "Finds users with similar taste to yours and recommends what they liked.",
    "Item-based": "Recommends movies similar (in rating patterns) to the ones you rated.",
    "Popularity": "Same well-rated popular movies for everybody (strong baseline).",
    "Genre-based": "Builds your genre profile from your ratings and recommends movies with matching genres.",
}


# ------------------------------------------------------------------ cached resources
@st.cache_data(show_spinner="Loading MovieLens data...")
def get_data():
    return load_ratings_and_movies(base_dir=str(ROOT / "data"))


@st.cache_resource(show_spinner="Loading model...")
def get_cf_model(filename):
    return joblib.load(ROOT / "results" / "models" / filename)


@st.cache_resource(show_spinner="Fitting genre model...")
def get_content_model():
    ratings, movies = get_data()
    return GenreContentRecommender().fit(ratings, movies)


@st.cache_resource(show_spinner="Clustering users...")
def get_clusters(k):
    ratings, movies = get_data()
    feats = build_user_features(ratings, movies)
    Xs, sc = scale(feats)
    km, labels = fit_kmeans(Xs, k)
    summary = describe_clusters(feats, labels, ratings)
    coords, var = pca_2d(Xs)
    return feats, sc, km, labels, summary, coords, var


try:
    ratings, movies = get_data()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the MovieLens data: {e}. Run `python -m src.preprocessing` once.")
    st.stop()

title_to_id = dict(zip(movies["title"], movies["movieId"]))
id_to_title = dict(zip(movies["movieId"], movies["title"]))

st.title("🎬 Movie Recommendation & Audience Mining")
st.caption("MovieLens ml-latest-small · user-based / item-based collaborative filtering · genre content baseline · "
           "K-Means user groups. Recommendations are statistical suggestions, not guarantees.")

tab_rec, tab_groups, tab_eda, tab_res = st.tabs(
    ["🎯 Recommend", "👥 User groups", "📊 Data explorer", "🏁 Model results"])

# ================================================================== TAB 1: recommend
with tab_rec:
    left, right = st.columns([1, 2])
    with left:
        model_name = st.selectbox("Model", list(CF_FILES) + [CONTENT])
        kind = ("Genre-based" if model_name == CONTENT else
                "Popularity" if model_name.startswith("Popularity") else
                "User-based" if model_name.startswith("User") else "Item-based")
        st.info(MODEL_HELP[kind])
        k = st.slider("Number of recommendations", 5, 20, 10)
        min_support = st.slider("Min. supporting neighbours (CF only)", 1, 10, 3,
                                help="Hide recommendations backed by fewer neighbours: they are noisy.")
        genre_filter = st.multiselect("Only these genres (optional)",
                                      sorted(set(g for s in movies["genres"] for g in s.split("|"))))
    with right:
        chosen = st.multiselect("Movies you have watched (1-20)", sorted(title_to_id), max_selections=20,
                                placeholder="Type to search a title...")
        user_ratings, cols = {}, st.columns(3)
        for i, t in enumerate(chosen):
            user_ratings[int(title_to_id[t])] = cols[i % 3].slider(t, 0.5, 5.0, 4.0, 0.5, key=f"r_{t}")

    if st.button("Recommend", type="primary", disabled=len(chosen) == 0):
        if len(chosen) < 3:
            st.warning("Only a few ratings were given - recommendations will be noisy. Rate 3-5 movies or more.")
        if len(chosen) >= 2 and len(set(user_ratings.values())) == 1:
            st.info("All your ratings are identical, so the model cannot tell what you like MORE.")
        try:
            model = get_content_model() if kind == "Genre-based" else get_cf_model(CF_FILES[model_name])
            n_ask = k * 6 if genre_filter else k
            if hasattr(model, "min_support"):
                recs = model.recommend_from_ratings(user_ratings, k=n_ask, min_support=min_support)
            else:
                recs = model.recommend_from_ratings(user_ratings, k=n_ask)
            recs = recs.merge(movies, on="movieId")
            if genre_filter:
                mask = recs["genres"].apply(lambda s: set(genre_filter) <= set(s.split("|")))
                recs = recs[mask]
            recs = recs.head(k)
            if recs.empty:
                if genre_filter:
                    st.warning("No recommendations matched. Remove the genre filter or add more rated movies.")
                elif len(set(user_ratings.values())) == 1:
                    st.warning("This model compares the *differences* between your ratings, and all of them are "
                               "identical, so it found no similar users. Give some movies different ratings, "
                               "or pick another model.")
                else:
                    st.warning("The model found no recommendations for these movies. Add more rated movies "
                               "or choose another model.")
            else:
                show = recs[["title", "genres"] + [c for c in ("predicted_rating", "score", "support") if c in recs]]
                st.subheader(f"Top {len(recs)} for you - {model_name}")
                st.dataframe(show.round(2), hide_index=True, width="stretch")
                xcol = "score" if kind == "Genre-based" else "predicted_rating"
                fig = px.bar(recs.iloc[::-1], x=xcol, y="title", orientation="h", color=xcol,
                             color_continuous_scale="Blues", hover_data=["genres"],
                             title="Predicted rating" if xcol == "predicted_rating" else "Genre-match score")
                st.plotly_chart(fig, width="stretch")
                g = recs["genres"].str.split("|").explode().value_counts().reset_index()
                g.columns = ["genre", "movies"]
                st.plotly_chart(px.pie(g, names="genre", values="movies", title="Genre mix of the recommendations"),
                                width="stretch")
                # ---- explanations
                st.markdown("#### Why these movies?")
                if kind == "Genre-based":
                    prof = model.profile_from_ratings(user_ratings)
                    st.write("Your strongest genres: " + ", ".join(f"**{g}** ({v:+.2f})" for g, v in model.top_genres(prof, 4)))
                elif kind == "Item-based":
                    known = {m: r for m, r in user_ratings.items() if m in model.matrix.movie_index}
                    if known:
                        anchor = max(known, key=known.get)
                        sim = model.similar_movies(anchor, 5)
                        sim["title"] = sim["movieId"].map(id_to_title)
                        st.write(f"Movies whose rating pattern is closest to your favourite, **{id_to_title[anchor]}**:")
                        st.dataframe(sim[["title", "similarity"]].round(3), hide_index=True)
                elif kind == "User-based":
                    st.write("Each score is the average opinion of the users most similar to you, adjusted for how "
                             "generous each of them is. **support** = how many such users rated the movie.")
                else:
                    st.write("Popularity ignores your taste: score = average rating shrunk towards the global mean "
                             "for movies with few ratings.")
                if "support" in recs and kind in ("User-based", "Item-based") and (recs["support"] < 3).any():
                    st.caption("⚠️ Some recommendations have support < 3 (few neighbours) - treat them as uncertain.")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not generate recommendations: {e}")

# ================================================================== TAB 2: user groups
with tab_groups:
    k_groups = st.slider("Number of user groups (K)", 2, 8, 4)
    feats, sc, km, labels, summary, coords, var = get_clusters(k_groups)
    st.dataframe(summary.round(2), hide_index=True, width="stretch")
    pcadf = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                          "group": [summary.loc[summary.cluster == c, "name"].iloc[0] for c in labels]})
    st.plotly_chart(px.scatter(pcadf, x="PC1", y="PC2", color="group", opacity=.7,
                               title=f"Users in 2-D PCA space ({var.sum():.0%} of variance)"),
                    width="stretch")
    prof = feats.groupby(labels).mean()
    prof.index = [summary.loc[summary.cluster == c, "name"].iloc[0] for c in prof.index]
    st.plotly_chart(px.imshow(prof, aspect="auto", color_continuous_scale="Viridis",
                              title="Average genre share per group"), width="stretch")
    if chosen:
        row = pd.DataFrame([{"userId": 0, "movieId": m, "rating": r} for m, r in user_ratings.items()])
        f_new = build_user_features(row, movies).reindex(columns=feats.columns).fillna(0)
        c_new = int(km.predict(pd.DataFrame(sc.transform(f_new), columns=feats.columns))[0])
        st.success(f"Based on the movies you rated, you fit the group: **{summary.loc[summary.cluster == c_new, 'name'].iloc[0]}**")
    else:
        st.caption("Pick movies in the Recommend tab to see which group you belong to.")

# ================================================================== TAB 3: data explorer
with tab_eda:
    c1, c2 = st.columns(2)
    dist = ratings["rating"].value_counts().sort_index().reset_index()
    dist.columns = ["rating", "count"]
    c1.plotly_chart(px.bar(dist, x="rating", y="count", title="Rating distribution"), width="stretch")
    per_user = ratings.groupby("userId").size()
    c2.plotly_chart(px.histogram(per_user, nbins=50, log_x=True, title="Ratings per user"), width="stretch")
    gl = movies.assign(genre=movies["genres"].str.split("|")).explode("genre").merge(ratings, on="movieId")
    gs = gl.groupby("genre")["rating"].agg(movies_rated="count", mean_rating="mean").reset_index()
    st.plotly_chart(px.bar(gs.sort_values("mean_rating"), x="mean_rating", y="genre", orientation="h",
                           hover_data=["movies_rated"], title="Mean rating per genre"), width="stretch")
    n_u, n_m = ratings.userId.nunique(), ratings.movieId.nunique()
    st.metric("Interaction-matrix sparsity", f"{100 * (1 - len(ratings) / (n_u * n_m)):.2f}%")

# ================================================================== TAB 4: model results
with tab_res:
    files = [ROOT / "results" / "evaluation" / "final_comparison.csv",
             ROOT / "results" / "reports" / "cf_results" / "final_comparison_all.csv"]
    f = next((p for p in files if p.exists()), None)
    if f is None:
        st.info("Run notebooks/04_Evaluation.ipynb to generate results/evaluation/final_comparison.csv")
    else:
        res = pd.read_csv(f, index_col=0)
        st.dataframe(res.round(4), width="stretch")
        metric = st.selectbox("Metric", [c for c in res.columns if c in ("RMSE", "MAE", "Precision@10", "Recall@10", "NDCG@10",
                                                                          "Catalog coverage", "Rating coverage")])
        st.plotly_chart(px.bar(res.reset_index(), x="index", y=metric, title=metric), width="stretch")
        st.caption("Rating metrics (RMSE/MAE: lower is better) and top-10 ranking metrics (higher is better) are measured "
                   "on a held-out test set (20% of each user's ratings). Ranking-tuned and RMSE-tuned models trade off.")
