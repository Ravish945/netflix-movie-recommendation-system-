# Netflix Prize Movie Recommendation System (EDA + SVD Collaborative Filtering)

An end-to-end Movie Recommendation System built on the **Netflix Prize** dataset (`combined_data_1.txt.zip`) enriched with **MovieLens** title & genre metadata (`movies.csv`). The project transforms raw block-delimited rating logs into structured data, performs full-scale Exploratory Data Analysis across all **24.05 million ratings**, implements and compares linear-algebraic and regularized SVD collaborative filtering models, and serves personalized movie recommendations and latent item-similarity queries.

---

## Project Structure

```text
.
├── data/                                   # Raw datasets & Parquet cache (gitignored)
│   ├── combined_data_1.txt.zip
│   ├── combined_data_1.txt
│   ├── movies.csv
│   └── ratings.parquet
├── notebooks/
│   └── Netflix_Movie_Recommendation_System.ipynb  # Executed walkthrough with inline charts
├── outputs/                                # Generated artifacts, figures, & saved model
│   ├── figures/
│   │   ├── 01_rating_distribution_and_temporal_trend.png
│   │   ├── 02_user_behavior_distributions.png
│   │   ├── 03_movie_popularity_and_top_movies.png
│   │   ├── 04_genre_analysis_volume_and_ratings.png
│   │   ├── 05_genre_temporal_trends.png
│   │   ├── 06_model_comparison_and_learning_curve.png
│   │   └── 07_svd_recommendations_and_latent_space.png
│   ├── models/best_svd_model.pkl
│   ├── eda_summary.json
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── sample_recommendations.csv
├── src/
│   ├── preprocessing.py                    # Block-format parser, Parquet caching, k-core filter
│   ├── eda.py                              # Full-dataset aggregation & EDA visualization suite
│   ├── recommender.py                      # BiasBaseline, TruncatedSVD (svds), FunkSVD (Adam)
│   └── evaluation.py                       # Per-user split, RMSE/MAE/R^2, Precision/Recall/NDCG@10
├── tests/
│   └── test_netflix_recsys.py              # Unit & integration tests
├── recommend.py                            # CLI for user recommendations & similar movies
├── run_pipeline.py                         # Full training, evaluation, and artifact generator
├── pyproject.toml
└── requirements.txt
```

---

## Dataset Audit & Preprocessing

- **Raw Format Transformation**: `combined_data_1.txt` stores movie headers ending with `:` (`1:` through `4499:`) followed by `user_id,rating,date` rows. *(Note: Although the problem statement PDF describes colon entries as User IDs, inspecting the raw file and matching IDs against `movies.csv` confirms colon headers are Movie IDs and subsequent rows are `(user_id, rating, date)`.)*
- **Scale**: **24,053,764** ratings (`1–5` stars) from **470,758** unique users across **4,499** movies (`1999-11-11` to `2005-12-31`, `98.86%` matrix sparsity).
- **Metadata Alignment**: `movies.csv` contains **27,278** movies (`movieId`, `title`, `genres`). Joining on `movie_id` matches **4,405 / 4,499** rated movies, covering **99.00%** of all 24.05M ratings.
- **Core Filtering**: Iterative k-core filtering (`min_user_ratings=100`, `min_movie_ratings=500`, `require_metadata=True`) yields a dense collaborative-filtering core of **12,365,267** ratings (`51.41%` of raw) across **68,093** users and **1,828** movies (`9.934%` density), split deterministically per user **80/20** (`9,865,058` train / `2,500,209` test).

---

## Exploratory Data Analysis Highlights

- **Rating Distribution**: Mean **`3.600`**, median **`4.0`**, std **`1.086`** (`1★: 4.65%`, `2★: 10.14%`, `3★: 28.70%`, `4★: 33.62%`, `5★: 22.89%`).
- **User Behavior**: Heavy right-skewed activity with mean `51.1` ratings/user, median `24`, IQR `[8, 64]`, 90th percentile `132`, and 99th percentile `340`.
- **Movie Popularity**: Strong long-tail distribution (median `552` ratings/movie vs. max `193,941`); log-popularity correlates positively with mean rating (`r = 0.454`).
- **Genre Trends**: `Drama` (`11.45M` ratings, `2,130` titles) and `Comedy` (`8.45M` ratings, `1,525` titles) dominate volume, while `IMAX` (`3.826`), `Musical` (`3.734`), and `Horror` (`3.734`) achieve the highest average ratings.

![Rating Distribution and Temporal Trend](outputs/figures/01_rating_distribution_and_temporal_trend.png)
![Genre Analysis Volume and Ratings](outputs/figures/04_genre_analysis_volume_and_ratings.png)

---

## Model Evaluation & Comparison

All models are evaluated on the **2,500,209** held-out test ratings and full-catalog Top-10 ranking across **2,000** sampled users (`rating >= 4.0` treated as relevant):

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Precision@10 ↑ | NDCG@10 ↑ | HitRate@10 ↑ | Coverage@10 | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FunkSVD(k=64)` (Full Train Refit)** | **`0.8228`** | **`0.6398`** | **`0.4029`** | `0.0838` | `0.0895` | `0.5095` | `0.4026` | — |
| `FunkSVD(k=64)` (Val Split) | `0.8281` | `0.6436` | `0.3953` | `0.0748` | `0.0782` | `0.4845` | `0.4261` | `100.38s` |
| `FunkSVD(k=32)` (Val Split) | `0.8294` | `0.6449` | `0.3934` | `0.0739` | `0.0765` | `0.4670` | `0.4130` | `44.83s` |
| `FunkSVD(k=16)` (Val Split) | `0.8334` | `0.6488` | `0.3874` | `0.0670` | `0.0695` | `0.4305` | `0.3556` | `28.17s` |
| `Bias+TruncatedSVD(k=50)` (`svds`) | `0.8761` | `0.6840` | `0.3231` | `0.0795` | `0.0849` | `0.5270` | `0.1581` | `5.73s` |
| `BiasBaseline` ($\mu + b_u + b_i$) | `0.9030` | `0.7096` | `0.2808` | `0.0415` | `0.0354` | `0.3335` | `0.1111` | `1.53s` |
| `UserCenteredTruncatedSVD(k=50)` (`svds`) | `0.9271` | `0.7335` | `0.2419` | **`0.2744`** | **`0.3110`** | **`0.9190`** | `0.1575` | `4.44s` |

> **Key Insight (Rating Accuracy vs. Implicit Discovery)**: Regularized `FunkSVD(k=64)` learns rich explicit preference factors and cuts rating prediction RMSE down to **`0.8228`** (an **8.9%** improvement over the regularized Bias Baseline `0.9030`) while covering **40.26%** of the catalog in Top-10 recommendations. Conversely, `UserCenteredTruncatedSVD(k=50)` excels at full-catalog `HitRate@10` (`91.9%`) and `NDCG@10` (`0.3110`) because zero-imputing missing entries implicitly couples predicted scores with interaction likelihood/popularity.

![Model Comparison and Learning Curve](outputs/figures/06_model_comparison_and_learning_curve.png)
![SVD Recommendations and Latent Space](outputs/figures/07_svd_recommendations_and_latent_space.png)

---

## Setup & Usage

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Place `combined_data_1.txt.zip` (or extracted `combined_data_1.txt`) and `movies.csv` inside `data/`.

### 2. Run Full Pipeline (Preprocessing, EDA, SVD Training & Evaluation)
```bash
python run_pipeline.py
```

### 3. Generate Personalized Recommendations or Similar Movies via CLI
```bash
# Top-10 personalized recommendations for user 1663888
python recommend.py --user-id 1663888 --top-n 10

# Genre-filtered recommendations
python recommend.py --user-id 1663888 --top-n 8 --genre Action

# Nearest neighbors in learned SVD latent space
python recommend.py --similar-to 1905 --top-n 8
```

### 4. Run Tests & Explore Notebook
```bash
pytest -v
jupyter notebook notebooks/Netflix_Movie_Recommendation_System.ipynb
```
