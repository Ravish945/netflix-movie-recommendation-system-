"""Unit and integration tests for the Netflix SVD Movie Recommendation System."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    compute_ranking_metrics,
    compute_rating_metrics,
    train_test_split_per_user,
)
from src.preprocessing import (
    filter_core_ratings,
    load_movies,
    load_raw_ratings,
    parse_combined_ratings_stream,
    summarize_dataset,
)
from src.recommender import (
    BiasBaselineRecommender,
    FunkSVDRecommender,
    TruncatedSVDRecommender,
    explain_user_profile,
)


def _make_synthetic_ratings(n_users: int = 60, n_movies: int = 40, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.7, size=(n_users, 3))
    Q = rng.normal(0.0, 0.7, size=(n_movies, 3))
    u_bias = rng.normal(0.0, 0.3, size=(n_users, 1))
    m_bias = rng.normal(0.0, 0.3, size=(1, n_movies))
    full_scores = np.clip(np.rint(3.5 + u_bias + m_bias + P @ Q.T), 1, 5).astype(np.int8)

    rows = []
    for u in range(n_users):
        watched = rng.choice(n_movies, size=min(25, max(1, n_movies - 2)), replace=False)
        for m in watched:
            rows.append(
                {
                    "movie_id": int(m + 1),
                    "user_id": int(1000 + u),
                    "rating": int(full_scores[u, m]),
                    "date": pd.Timestamp("2005-01-15"),
                }
            )
    ratings_df = pd.DataFrame(rows)

    genres_pool = ["Drama|Romance", "Action|Thriller", "Comedy", "Sci-Fi|Adventure"]
    movies_df = pd.DataFrame(
        {
            "movie_id": np.arange(1, n_movies + 1, dtype=np.int32),
            "title": [f"Movie {i} (200{i % 5})" for i in range(1, n_movies + 1)],
            "clean_title": [f"Movie {i}" for i in range(1, n_movies + 1)],
            "genres": [genres_pool[i % len(genres_pool)] for i in range(n_movies)],
            "release_year": pd.array([2000 + (i % 5) for i in range(n_movies)], dtype="Int64"),
            "genre_list": [genres_pool[i % len(genres_pool)].split("|") for i in range(n_movies)],
        }
    )
    return ratings_df, movies_df


def test_parse_combined_ratings_stream_and_zip(tmp_path: Path) -> None:
    raw_text = (
        b"10:\n"
        b"100,5,2005-01-01\n"
        b"101,3,2005-02-02\n"
        b"20:\n"
        b"100,4,2005-03-03\n"
    )
    df_stream = parse_combined_ratings_stream(io.BytesIO(raw_text))
    assert len(df_stream) == 3
    assert list(df_stream["movie_id"]) == [10, 10, 20]
    assert list(df_stream["user_id"]) == [100, 101, 100]
    assert list(df_stream["rating"]) == [5, 3, 4]

    zip_path = tmp_path / "ratings.zip"
    parquet_path = tmp_path / "ratings.parquet"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("combined_data_1.txt", raw_text)

    df_zip = load_raw_ratings(
        raw_txt_path=tmp_path / "missing.txt",
        raw_zip_path=zip_path,
        cache_parquet_path=parquet_path,
    )
    assert df_zip.equals(df_stream)
    assert parquet_path.exists()

    with pytest.raises(ValueError, match="before any '<movie_id>:' header"):
        parse_combined_ratings_stream(io.BytesIO(b"100,5,2005-01-01\n"))


def test_load_movies_and_core_filtering(tmp_path: Path) -> None:
    csv_path = tmp_path / "movies.csv"
    csv_path.write_text(
        "movieId,title,genres\n"
        '1,"Toy Story (1995)",Adventure|Animation|Comedy\n'
        "2,Untitled Special,Drama\n",
        encoding="utf-8",
    )
    movies = load_movies(csv_path)
    assert movies.loc[0, "release_year"] == 1995
    assert movies.loc[0, "clean_title"] == "Toy Story"
    assert pd.isna(movies.loc[1, "release_year"])
    assert movies.loc[0, "genre_list"] == ["Adventure", "Animation", "Comedy"]

    ratings_df, synth_movies = _make_synthetic_ratings(n_users=40, n_movies=20)
    # Add sparse outliers that should be pruned by k-core convergence
    sparse_extra = pd.DataFrame(
        [
            {"movie_id": 1, "user_id": 99999, "rating": 5, "date": pd.Timestamp("2005-01-01")},
            {"movie_id": 999, "user_id": 1000, "rating": 4, "date": pd.Timestamp("2005-01-01")},
        ]
    )
    combined = pd.concat([ratings_df, sparse_extra], ignore_index=True)
    summary = summarize_dataset(combined, synth_movies)
    assert summary.unmatched_movie_ids == 1

    core, stats = filter_core_ratings(
        combined, synth_movies, min_user_ratings=15, min_movie_ratings=20, require_metadata=True
    )
    assert 99999 not in set(core["user_id"])
    assert 999 not in set(core["movie_id"])
    assert core["user_id"].value_counts().min() >= 15
    assert core["movie_id"].value_counts().min() >= 20
    assert stats["core_ratings"] == len(core)


def test_train_test_split_per_user_invariants() -> None:
    ratings_df, _ = _make_synthetic_ratings(n_users=30, n_movies=25)
    tr1, te1 = train_test_split_per_user(ratings_df, test_ratio=0.2, min_train_per_user=1, random_state=42)
    tr2, te2 = train_test_split_per_user(ratings_df, test_ratio=0.2, min_train_per_user=1, random_state=42)

    assert len(tr1) + len(te1) == len(ratings_df)
    assert set(tr1["user_id"]) == set(ratings_df["user_id"])
    assert tr1.equals(tr2) and te1.equals(te2)

    train_pairs = set(zip(tr1["user_id"], tr1["movie_id"]))
    test_pairs = set(zip(te1["user_id"], te1["movie_id"]))
    assert train_pairs.isdisjoint(test_pairs)


def test_svd_models_and_recommendations_roundtrip(tmp_path: Path) -> None:
    ratings_df, movies_df = _make_synthetic_ratings(n_users=70, n_movies=45, seed=11)
    train_df, test_df = train_test_split_per_user(ratings_df, test_ratio=0.2, random_state=42)
    tr_sub, val_sub = train_test_split_per_user(train_df, test_ratio=0.1, random_state=99)

    baseline = BiasBaselineRecommender().fit(train_df)
    svds_bias = TruncatedSVDRecommender(n_factors=5, centering="bias").fit(train_df)
    svds_user = TruncatedSVDRecommender(n_factors=5, centering="user_mean").fit(train_df)
    funk = FunkSVDRecommender(
        n_factors=6, n_epochs=60, lr=0.03, reg_factors=0.02, random_state=42
    ).fit(tr_sub, val_df=val_sub, eval_every=10, early_stopping_patience=4)

    for model in (baseline, svds_bias, svds_user, funk):
        preds = model.predict_pairs(test_df["user_id"].to_numpy(), test_df["movie_id"].to_numpy())
        assert preds.shape == (len(test_df),)
        assert np.all((preds >= 1.0) & (preds <= 5.0))

    base_rmse = compute_rating_metrics(
        test_df["rating"].to_numpy(),
        baseline.predict_pairs(test_df["user_id"], test_df["movie_id"]),
    )["rmse"]
    funk_rmse = compute_rating_metrics(
        test_df["rating"].to_numpy(),
        funk.predict_pairs(test_df["user_id"], test_df["movie_id"]),
    )["rmse"]
    assert funk_rmse < base_rmse

    # Cold-start unseen user & unseen movie fallback
    cold_preds = funk.predict_pairs([999999, 1000], [888888, 999999])
    assert len(cold_preds) == 2
    assert np.all((cold_preds >= 1.0) & (cold_preds <= 5.0))

    # Save and reload roundtrip
    model_file = tmp_path / "funk.pkl"
    funk.save(model_file)
    loaded = FunkSVDRecommender.load(model_file)
    np.testing.assert_allclose(
        funk.predict_pairs(test_df["user_id"], test_df["movie_id"]),
        loaded.predict_pairs(test_df["user_id"], test_df["movie_id"]),
    )

    # Recommendation excludes seen training items and respects genre filter
    target_uid = int(tr_sub["user_id"].iloc[0])
    seen_in_train = set(tr_sub.loc[tr_sub["user_id"] == target_uid, "movie_id"].tolist())
    recs = loaded.recommend_for_user(target_uid, movies_df=movies_df, top_n=10, genre_filter="Drama")
    assert not recs.empty
    assert set(recs["movie_id"]).isdisjoint(seen_in_train)
    assert all("Drama" in g for g in recs["genres"])

    # Cold-start user recommendation works gracefully
    cold_recs = loaded.recommend_for_user(999999, movies_df=movies_df, top_n=5)
    assert len(cold_recs) == 5

    # Similar movies excludes anchor and returns cosine scores <= 1.0
    sim_df = loaded.similar_movies(1, movies_df=movies_df, top_n=5)
    assert len(sim_df) == 5
    assert 1 not in set(sim_df["movie_id"])
    assert (sim_df["cosine_similarity"] <= 1.0001).all()

    profile = explain_user_profile(target_uid, ratings_df, movies_df)
    assert profile["found"] is True
    assert profile["rating_count"] == 25


def test_ranking_metrics_exact_values() -> None:
    # Construct a tiny deterministic recommender where user 1 prefers movies 2, 3, 4
    train_df = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 1, "rating": 5},
            {"user_id": 1, "movie_id": 5, "rating": 2},
            {"user_id": 2, "movie_id": 2, "rating": 5},
            {"user_id": 2, "movie_id": 3, "rating": 5},
            {"user_id": 2, "movie_id": 4, "rating": 1},
        ]
    )
    model = BiasBaselineRecommender(reg_u=0.0, reg_m=0.0, n_iters=20).fit(train_df)
    # Test set: user 1 holds out movie 2 (relevant=5) and movie 4 (not relevant=2)
    test_df = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 2, "rating": 5},
            {"user_id": 1, "movie_id": 4, "rating": 2},
        ]
    )
    metrics = compute_ranking_metrics(model, test_df, k=2, relevance_threshold=4.0)
    assert metrics["evaluated_users"] == 1
    assert metrics["hit_rate@2"] == 1.0
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 0.5
    assert metrics["ndcg@2"] > 0.0
