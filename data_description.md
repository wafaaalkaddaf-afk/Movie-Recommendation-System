# Data description - MovieLens `ml-latest-small`

**Source:** GroupLens Research, University of Minnesota - https://grouplens.org/datasets/movielens/latest/
(file: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip, last updated 09/2018).
**Why this version:** small enough to build a full in-memory user-item matrix and to tune neighbourhood models in seconds
(610 users x ~9.7k movies), while still showing every real recommender problem (sparsity, long tail, cold start).

| File | Rows | Columns (dtype) | Meaning |
|---|---|---|---|
| `ratings.csv` | 100,836 | `userId` (int), `movieId` (int), `rating` (float, 0.5-5.0 in 0.5 steps), `timestamp` (int, Unix seconds) | **Explicit feedback**: how much a user liked a movie. This is the interaction/target. |
| `movies.csv` | 9,742 | `movieId` (int), `title` (str, ends with `(YYYY)`), `genres` (str, pipe-separated, 19 genres + `(no genres listed)`) | Item metadata used for content-based recommendation and clustering. |
| `tags.csv`, `links.csv` | - | free-text tags / IMDb-TMDb ids | Not used. |

Every user has at least 20 ratings. A missing (user, movie) pair means "not rated", **not** "disliked".

## Engineered attributes
| Name | Type | How |
|---|---|---|
| `year` | Int64 | regex `\((\d{4})\)\s*$` on `title` |
| genre multi-hot (19 columns) | 0/1 | `MultiLabelBinarizer` / `str.get_dummies("pipe")` |
| user genre share | float 0-1 | rating-weighted share of a user's ratings that fall in a genre (used for clustering) |
| user genre profile | float | mean-centred rating x genre indicator (used for content-based recommendation) |

## Cleaning decisions (`src/preprocessing.py::clean`)
1. Drop rows with missing user/movie/rating and ratings outside 0.5-5.0.
2. Drop exact duplicates and duplicate (user, movie) pairs (keep last).
3. Movies with `(no genres listed)` are removed (they cannot be used by content-based models) together with their ratings.
4. Missing release years stay `<NA>` (never invented).
5. **Outliers:** heavy raters and blockbuster movies are *kept* - they are genuine behaviour, not errors.
6. **No scaling** for CF (ratings are already on a common scale; similarities are mean-centred); genre features are standardised only for K-Means.
7. **Leakage control:** per-user 80/20 split (seed 42); hyper-parameters are chosen on a validation split taken from the training part only;
   the test set is used once. User profiles/clusters are built from training ratings only.
