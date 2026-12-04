# Movie Recommendation & Audience Mining
Data Mining Final Project (AIE323) - MovieLens `ml-latest-small`.

## Team
| Member | Role | Files |
|---|---|---|
| 1 | Data Analysis Engineer | `notebooks/01_EDA.ipynb`, `src/preprocessing.py` |
| 2 | Collaborative Filtering Engineer | `notebooks/02_*.ipynb`, `src/baseline.py`, `src/collaborative_filtering.py` |
| 3 | Content-Based & Clustering Engineer | `notebooks/03_*.ipynb`, `src/content_recommendation.py`, `src/clustering.py` |
| 4 | Evaluation & Deployment Engineer | `notebooks/04_*.ipynb`, `src/evaluation.py`, `app/app.py` |

## Setup
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Quick start for Member 2's part
1. Open `notebooks/02_Collaborative_Filtering.ipynb` (Colab: upload the whole repo, run all cells; the dataset downloads automatically).
2. Outputs: tuning tables + charts in `reports/cf_results/`, trained models in `models/*.joblib`.
3. Use in the app:
```python
from src.collaborative_filtering import ItemBasedCF
model = ItemBasedCF.load("models/item_based_cf.joblib")
model.recommend_from_ratings({movie_id: rating}, k=10)
```

## Results / Insights / Limitations & Future Work
TODO

## Deployment URL
TODO
