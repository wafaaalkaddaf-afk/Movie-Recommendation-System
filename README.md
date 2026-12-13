# Movie Recommendation & Audience Mining
Data Mining Final Project (AIE323, AIU) - **Project 5**, MovieLens `ml-latest-small` (610 users, ~9.7k movies, 100k ratings).

**Live app:** `PASTE-YOUR-STREAMLIT-URL-HERE` &nbsp;|&nbsp; **Demo video:** `PASTE-LINK-HERE`

## What the project contains
| Requirement | Where |
|---|---|
| Dataset understanding, 13 EDA plots + interpretations, sparsity | `notebooks/01_EDA.ipynb`, `src/eda.py`, `data_description.md` |
| User-item matrix, popularity baseline, user-based & item-based CF, tuning | `notebooks/02_Collaborative_Filtering.ipynb`, `src/collaborative_filtering.py`, `src/baseline.py` |
| Genre-based content baseline, K-Means user groups, cold-start simulation, diversity | `notebooks/03_Content_Clustering.ipynb`, `src/content_recommendation.py`, `src/clustering.py` |
| Held-out evaluation, bootstrap significance, error analysis, comparison of all models | `notebooks/04_Evaluation.ipynb`, `src/evaluation.py` |
| Interactive web app (rate movies -> recommendations, user groups, data explorer, results) | `app/app.py` |

## Team
| Member | Role | Files |
|---|---|---|
| 1 | Data Analysis Engineer | `01_EDA.ipynb`, `src/preprocessing.py`, `src/eda.py`, `data_description.md` |
| 2 | Collaborative Filtering Engineer | `02_*.ipynb`, `src/baseline.py`, `src/collaborative_filtering.py` |
| 3 | Content-Based & Clustering Engineer | `03_*.ipynb`, `src/content_recommendation.py`, `src/clustering.py` |
| 4 | Evaluation & Deployment Engineer | `04_*.ipynb`, `src/evaluation.py`, `app/app.py`, `requirements.txt` |

## Setup
```bash
git clone https://github.com/wafaaalkaddaf-afk/Movie-Recommendation-System.git
cd Movie-Recommendation-System
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.preprocessing        # downloads MovieLens once and writes data/processed/*.csv (commit these 2 files)
streamlit run app/app.py
```
The trained models are already in `results/models/`. To regenerate everything run the notebooks in order 01 -> 02 -> 03 -> 04 (from the repo root or from `notebooks/`).
Google Colab: `!git clone <repo>` -> `%cd Movie-Recommendation-System` -> `!pip install -r requirements.txt` -> open a notebook.

## Method in short
- **Split:** 20% of each user's ratings -> test (seed 42); hyper-parameters tuned on a validation split taken from the training part; test used once. Profiles and clusters use training ratings only.
- **Models:** shrunk-popularity baseline; user-based and item-based CF written from scratch (mean-centred/adjusted cosine, top-K neighbours, significance weighting); genre content recommender; K-Means (+ Ward comparison) for user groups.
- **Metrics:** RMSE/MAE (rating), Precision/Recall/NDCG@K with relevant = rating >= 4 (ranking), catalog coverage, intra-list diversity, rating coverage.

## Results (test set, from `results/reports/cf_results/final_comparison_all.csv`)
| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage |
|---|---|---|---|---|---|---|
| Popularity (baseline) | 1.0178 | 0.8041 | 0.1208 | 0.0960 | 0.1590 | 1.0% |
| User-based CF (RMSE-tuned, K=80) | 0.8882 | 0.6758 | 0.0226 | 0.0176 | 0.0325 | 11.1% |
| Item-based CF (RMSE-tuned, K=80) | **0.8762** | **0.6582** | 0.0045 | 0.0093 | 0.0077 | 40.6% |
| User-based CF (ranking-tuned, K=10) | 0.9617 | 0.7382 | 0.1030 | **0.1178** | 0.1372 | 12.0% |
| Item-based CF (ranking-tuned, K=10) | 0.9532 | 0.7107 | 0.1118 | 0.1106 | 0.1381 | 13.9% |
| Genre content / clusters | see `results/evaluation/final_comparison.csv` and notebook 03 after running them | | | | | |

## Key insights
1. **CF predicts ratings clearly better than popularity:** item-based RMSE 0.8762 vs 1.0178 (-13.9%), MAE -18.1%. *Action:* use it to display predicted ratings.
2. **Best K for rating prediction is the worst for ranking:** item-based NDCG@10 is 0.0077 at K=80 but 0.1381 at K=10. *Action:* tune separately per goal; the app defaults to the ranking-tuned user-based model.
3. **Popularity is a very strong ranking baseline** (NDCG@10 0.159) but recommends only ~1% of the catalogue; ranking-tuned CF beats it on Recall@10 (+15-23%) and covers 12-14%. *Action:* blend them (hybrid).
4. **Long-tail problem:** MAE falls from 0.754 (unseen movies) to 0.592 (>100 ratings); ~17% of test ratings belong to movies with <=5 training ratings. *Action:* show `support` and hide low-support recommendations.
5. **Sparsity is 98.5%**, so neighbourhoods need significance weighting (`shrink`) - it lowers RMSE for both models.
6. **User taste is a continuum:** cluster stability and silhouette (notebook 03) show groups are tendencies rather than sharp segments; cold-start curves show how many ratings a new user needs.

## Limitations and Future Work
**Limitations**
1. *Dataset:* only 610 users; every user has >=20 ratings, so true cold-start users never appear in the offline test; ratings are explicit and chosen by the user (selection bias).
2. *Evaluation:* offline only (an unrated movie is not a disliked movie), random (not temporal) split, single seed.
3. *Methods:* neighbourhood CF has no latent factors; genre is a coarse content signal; RMSE-tuned and ranking-tuned models trade off.
4. *Application:* models are loaded from pickles and need the same package versions; recommendations for users who rate <3 movies are noisy.

**Future improvements (ordered by impact / feasibility)**
| # | Improvement | Why | How | Evidence it works |
|---|---|---|---|---|
| 1 | Hybrid CF + popularity + content | popularity wins NDCG, CF wins Recall/RMSE | score = a*CF + b*pop + c*content, tune a,b,c on validation | NDCG@10 and Recall@10 above both parents (paired bootstrap CI excludes 0) |
| 2 | Matrix factorisation (SVD/ALS) | sparsity 98.5%; K trade-off between RMSE and ranking | `scipy.sparse.linalg.svds` or `implicit`; tune factors/regularisation | RMSE < 0.8762 **and** NDCG@10 > 0.138 simultaneously |
| 3 | Temporal split + cold-start protocol | random split leaks the future; no new-user test | last 20% of each user's ratings by timestamp; reveal n=1..20 ratings | metric drop vs random split; NDCG@10-vs-n curve |
| 4 | Diversity-aware re-ranking (MMR) | popularity bias, 1% catalogue coverage | re-rank top-50 with lambda*relevance - (1-lambda)*similarity | diversity up with NDCG@10 loss < 2% |
| 5 | Monitoring + larger data (ml-25m) | small dataset, models can go stale | sparse/ANN similarity, periodic re-training, log thumbs-up/down in the app | online click/like rate in an A/B test |

## Deployment
Streamlit Community Cloud: new app -> repo `wafaaalkaddaf-afk/Movie-Recommendation-System`, branch `main`, main file `app/app.py`. Make sure `data/processed/*.csv` and `results/models/*.joblib` are committed. Risk estimates and recommendations are statistical suggestions, not guarantees.
