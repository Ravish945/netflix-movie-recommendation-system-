# Netflix Movie Recommendation System

Collaborative filtering recommender built on the Netflix Prize ratings dataset (`combined_data_1.txt.zip`) and MovieLens metadata (`movies.csv`). It parses the 24.05M raw ratings, runs exploratory analysis across rating, user, popularity, and genre trends, and compares linear-algebraic truncated SVD against regularized Funk SVD.

## Quickstart

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place `combined_data_1.txt.zip` (or extracted `combined_data_1.txt`) and `movies.csv` inside `data/`.

Run the full pipeline (preprocessing, EDA charts, model training, evaluation, and sample recommendations):

```bash
python run_pipeline.py
```

Query recommendations or similar movies using the saved model:

```bash
python recommend.py --user-id 1663888 --top-n 10
python recommend.py --user-id 2118461 --top-n 5 --genre Action
python recommend.py --similar-to 1905 --top-n 8
```

Run tests or open the executed walkthrough notebook:

```bash
pytest -v
jupyter notebook notebooks/Netflix_Movie_Recommendation_System.ipynb
```

## Repository Layout

```text
data/              Raw datasets and cached ratings.parquet (ignored in git)
notebooks/         Executed notebook walkthrough (Netflix_Movie_Recommendation_System.ipynb)
outputs/
  figures/         EDA, evaluation, and latent-space plots
  models/          Saved best_svd_model.pkl (ignored in git)
  *.json, *.csv    Audit summaries, model metrics, and sample recommendations
src/
  preprocessing.py Raw stream parser, Parquet cache, movie enrichment, k-core filter
  eda.py           Full-dataset aggregations and chart generation
  recommender.py   BiasBaseline, TruncatedSVD (svds), FunkSVD (Sparse-BLAS Adam)
  evaluation.py    Per-user 80/20 split, RMSE/MAE/R2, Top-K ranking metrics
recommend.py       CLI entrypoint for inference
run_pipeline.py    End-to-end training and evaluation script
tests/             Unit and integration tests
```

## Dataset & Preprocessing

The raw `combined_data_1.txt` file stores blocks starting with `<id>:` followed by comma-separated rating rows. Although the assignment prompt describes the colon lines as user IDs, inspecting the file and joining against `movies.csv` confirms the headers `1:` through `4499:` are movie IDs and each subsequent line is `user_id,rating,date`.

- **Raw dataset:** 24,053,764 ratings (1 to 5 stars), 470,758 users, 4,499 movies, spanning 1999-11-11 to 2005-12-31 (98.86% sparse).
- **Metadata match:** `movies.csv` (27,278 titles) matches 4,405 of the 4,499 rated movies, covering 99.00% of all ratings.
- **Training core:** Iterative k-core filtering (`min_user_ratings=100`, `min_movie_ratings=500`, matched metadata required) retains 12,365,267 ratings (51.41%) across 68,093 users and 1,828 movies (9.934% density).
- **Split:** Deterministic per-user 80/20 split (`9,865,058` train / `2,500,209` test, with `1,016,606` validation rows held out from train for early stopping).

On first load, `src/preprocessing.py` caches the parsed ratings to `data/ratings.parquet` so subsequent runs read in roughly 2 seconds instead of re-parsing the 472 MB text file.

## Exploratory Analysis

Across the full 24.05M ratings, the global mean is 3.600 (median 4.0, std 1.086), with 4-star (33.62%) and 5-star (22.89%) ratings making up over half of interactions. User activity follows a heavy skew: the median user rated 24 movies while the 90th percentile is 132. Movie popularity follows a similar long tail (median 552 ratings vs. 193,941 for the most-rated title), and log popularity correlates positively with mean rating (`r = 0.454`).

By genre, `Drama` (11.45M ratings across 2,130 rated titles) and `Comedy` (8.45M across 1,525 titles) dominate total volume, whereas `IMAX` (3.826), `Musical` (3.734), and `Horror` (3.734) have the highest average ratings.

![Rating Distribution and Temporal Trend](outputs/figures/01_rating_distribution_and_temporal_trend.png)
![Genre Analysis Volume and Ratings](outputs/figures/04_genre_analysis_volume_and_ratings.png)

## Modeling & Results

Three collaborative filtering approaches are implemented in `src/recommender.py`:

1. `BiasBaselineRecommender`: alternating L2-regularized user and movie bias model (`mu + b_u + b_i`).
2. `TruncatedSVDRecommender`: sparse matrix SVD (`scipy.sparse.linalg.svds`) fit either on user-mean-centered ratings or bias residuals.
3. `FunkSVDRecommender`: bias-regularized matrix factorization (`mu + b_u + b_i + p_u^T q_i`) trained over observed entries using sparse-matrix Adam updates.

Evaluation on the 2,500,209 held-out test ratings and full-catalog Top-10 ranking across 2,000 sampled users (treating test ratings >= 4 as relevant):

| Model | RMSE | MAE | R2 | Precision@10 | NDCG@10 | HitRate@10 | Coverage@10 | Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FunkSVD (k=64, full train refit) | 0.8228 | 0.6398 | 0.4029 | 0.0838 | 0.0895 | 0.5095 | 0.4026 | - |
| FunkSVD (k=64, val split) | 0.8281 | 0.6436 | 0.3953 | 0.0748 | 0.0782 | 0.4845 | 0.4261 | 100.38s |
| FunkSVD (k=32, val split) | 0.8294 | 0.6449 | 0.3934 | 0.0739 | 0.0765 | 0.4670 | 0.4130 | 44.83s |
| FunkSVD (k=16, val split) | 0.8334 | 0.6488 | 0.3874 | 0.0670 | 0.0695 | 0.4305 | 0.3556 | 28.17s |
| Bias + TruncatedSVD (k=50) | 0.8761 | 0.6840 | 0.3231 | 0.0795 | 0.0849 | 0.5270 | 0.1581 | 5.73s |
| BiasBaseline | 0.9030 | 0.7096 | 0.2808 | 0.0415 | 0.0354 | 0.3335 | 0.1111 | 1.53s |
| UserCenteredTruncatedSVD (k=50) | 0.9271 | 0.7335 | 0.2419 | 0.2744 | 0.3110 | 0.9190 | 0.1575 | 4.44s |

`FunkSVD(k=64)` reaches the lowest rating error (RMSE 0.8228, down from 0.9030 for the bias baseline) and surfaces personalized recommendations across 40.26% of the catalog. `UserCenteredTruncatedSVD(k=50)` gets higher full-catalog `HitRate@10` (0.9190) and `NDCG@10` (0.3110) because zero-imputing missing entries biases scores toward popular titles that users are more likely to watch in the test split.

![Model Comparison and Learning Curve](outputs/figures/06_model_comparison_and_learning_curve.png)
![SVD Recommendations and Latent Space](outputs/figures/07_svd_recommendations_and_latent_space.png)
