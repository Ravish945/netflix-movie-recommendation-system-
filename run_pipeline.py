"""End-to-end training, evaluation, and recommendation pipeline for Netflix SVD."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import pandas as pd

from src.eda import compute_movie_stats, run_eda
from src.evaluation import (
    evaluate_model,
    plot_evaluation_results,
    plot_recommendations_and_latent_space,
    train_test_split_per_user,
)
from src.preprocessing import (
    filter_core_ratings,
    load_movies,
    load_raw_ratings,
    summarize_dataset,
)
from src.recommender import (
    BiasBaselineRecommender,
    FunkSVDRecommender,
    TruncatedSVDRecommender,
    explain_user_profile,
)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data"
    outputs_dir = project_dir / "outputs"
    figures_dir = outputs_dir / "figures"
    models_dir = outputs_dir / "models"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print("[1/5] Loading raw ratings and movie metadata...")
    ratings = load_raw_ratings(
        raw_txt_path=data_dir / "combined_data_1.txt",
        raw_zip_path=data_dir / "combined_data_1.txt.zip",
        cache_parquet_path=data_dir / "ratings.parquet",
    )
    movies = load_movies(data_dir / "movies.csv")
    summary = summarize_dataset(ratings, movies)
    (outputs_dir / "dataset_summary.json").write_text(
        json.dumps(asdict(summary), indent=2), encoding="utf-8"
    )
    print(
        f"      Loaded {summary.total_ratings:,} ratings | "
        f"{summary.unique_users:,} users | {summary.unique_movies:,} movies | "
        f"matched={summary.matched_movie_ids:,}/{summary.unique_movies:,} "
        f"({summary.matched_rating_share * 100:.2f}% ratings)"
    )

    print("[2/5] Running full-dataset EDA and generating figures...")
    run_eda(
        ratings=ratings,
        movies=movies,
        figures_dir=figures_dir,
        summary_json_path=outputs_dir / "eda_summary.json",
    )
    movie_stats = compute_movie_stats(ratings, movies)

    print("[3/5] Building dense collaborative-filtering core & per-user 80/20 split...")
    core_df, core_stats = filter_core_ratings(
        ratings,
        movies,
        min_user_ratings=100,
        min_movie_ratings=500,
        require_metadata=True,
    )
    print(
        f"      Core dataset: {core_stats['core_ratings']:,} ratings "
        f"({core_stats['retention_pct']}% of raw) | "
        f"{core_stats['core_users']:,} users x {core_stats['core_movies']:,} movies "
        f"(density={core_stats['core_density_pct']}%)"
    )

    train_full, test_df = train_test_split_per_user(core_df, test_ratio=0.2, random_state=42)
    train_sub, val_df = train_test_split_per_user(train_full, test_ratio=0.1, random_state=123)
    print(f"      Split sizes: train={len(train_full):,}, test={len(test_df):,} (val={len(val_df):,})")

    print("[4/5] Training and evaluating SVD recommender models...")
    candidates = [
        ("baseline", BiasBaselineRecommender(), train_full, None),
        ("user_svds_50", TruncatedSVDRecommender(n_factors=50, centering="user_mean"), train_full, None),
        ("bias_svds_50", TruncatedSVDRecommender(n_factors=50, centering="bias"), train_full, None),
        ("funk_svd_16", FunkSVDRecommender(n_factors=16, n_epochs=45, lr=0.02, reg_factors=0.05), train_sub, val_df),
        ("funk_svd_32", FunkSVDRecommender(n_factors=32, n_epochs=45, lr=0.02, reg_factors=0.05), train_sub, val_df),
        ("funk_svd_64", FunkSVDRecommender(n_factors=64, n_epochs=50, lr=0.02, reg_factors=0.05), train_sub, val_df),
    ]

    eval_rows = []
    trained_models = {}
    for key, model, tr_df, v_df in candidates:
        t0 = time.time()
        if isinstance(model, FunkSVDRecommender):
            model.fit(tr_df, val_df=v_df, eval_every=5, early_stopping_patience=3)
        else:
            model.fit(tr_df)
        train_secs = round(time.time() - t0, 2)
        metrics = evaluate_model(model, test_df, k=10, relevance_threshold=4.0, max_ranking_users=2000)
        metrics["train_time_sec"] = train_secs
        eval_rows.append(metrics)
        trained_models[key] = model
        print(
            f"      {model.name:<28} RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} | "
            f"NDCG@10={metrics['ndcg@10']:.4f} | HitRate@10={metrics['hit_rate@10']:.4f} ({train_secs:.1f}s)"
        )

    results_df = pd.DataFrame(eval_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    results_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    best_name = str(results_df.iloc[0]["model"])
    best_model = next(m for m in trained_models.values() if m.name == best_name)
    plot_evaluation_results(results_df, best_model, figures_dir)

    # Refit best FunkSVD configuration on full train_full for final personalized recommendations
    if isinstance(best_model, FunkSVDRecommender):
        final_epochs = max(getattr(best_model, "best_epoch_", best_model.n_epochs), 25)
        final_model = FunkSVDRecommender(
            n_factors=best_model.n_factors,
            n_epochs=final_epochs,
            lr=best_model.lr,
            reg_factors=best_model.reg_factors,
            reg_biases=best_model.reg_biases,
            random_state=best_model.random_state,
        ).fit(train_full, val_df=None, eval_every=10)
        final_metrics = evaluate_model(
            final_model, test_df, k=10, relevance_threshold=4.0, max_ranking_users=2000
        )
        print(
            f"      Final refitted {final_model.name} (epochs={final_epochs}): "
            f"RMSE={final_metrics['rmse']:.4f} | MAE={final_metrics['mae']:.4f} | "
            f"NDCG@10={final_metrics['ndcg@10']:.4f} | HitRate@10={final_metrics['hit_rate@10']:.4f}"
        )
    else:
        final_model = best_model
        final_metrics = dict(results_df.iloc[0])

    model_path = models_dir / "best_svd_model.pkl"
    final_model.save(model_path)

    print("[5/5] Generating sample personalized recommendations & saving artifacts...")
    # Pick 3 diverse active users from core_df (balanced, selective, enthusiastic)
    u_stats = (
        core_df.groupby("user_id")["rating"]
        .agg(cnt="count", mean="mean")
        .sort_values("cnt", ascending=False)
    )
    balanced_pool = u_stats[(u_stats["mean"] >= 3.4) & (u_stats["mean"] <= 3.85) & (u_stats["cnt"] >= 200)]
    sample_user_ids = [
        int(balanced_pool.index[0]),
        int(u_stats[u_stats["mean"] <= 3.2].index[0]),
        int(u_stats[u_stats["mean"] >= 4.1].index[0]),
    ]

    sample_payload = []
    rec_frames = []
    for uid in sample_user_ids:
        profile = explain_user_profile(uid, core_df, movies, top_n=5)
        recs = final_model.recommend_for_user(
            uid,
            movies_df=movies,
            movie_stats_df=movie_stats,
            top_n=10,
            min_movie_ratings=1000,
        )
        recs.insert(0, "user_id", uid)
        rec_frames.append(recs)
        sample_payload.append(
            {
                "user_profile": {
                    "user_id": profile["user_id"],
                    "rating_count": profile["rating_count"],
                    "mean_rating": profile["mean_rating"],
                    "top_genres": profile["top_genres"],
                    "favorite_watched_movies": [
                        {
                            "movie_id": int(m["movie_id"]),
                            "title": m["title"],
                            "genres": m["genres"],
                            "rating": int(m["rating"]),
                        }
                        for m in profile["favorite_watched_movies"]
                    ],
                },
                "recommendations": recs.to_dict("records"),
            }
        )

    # Also compute sample latent similar movies for movie_id=1905 (most-rated movie) and movie_id=1
    similar_examples = {}
    for anchor_id in [1905, 1]:
        if anchor_id in final_model.movie_to_idx:
            anchor_title = movies.loc[movies["movie_id"] == anchor_id, "title"].iloc[0]
            sim_df = final_model.similar_movies(anchor_id, movies, top_n=8, min_movie_ratings=1000)
            similar_examples[str(anchor_id)] = {
                "anchor_title": anchor_title,
                "neighbors": sim_df.to_dict("records"),
            }

    pd.concat(rec_frames, ignore_index=True).to_csv(
        outputs_dir / "sample_recommendations.csv", index=False
    )

    first_user = sample_payload[0]
    plot_recommendations_and_latent_space(
        model=final_model,
        movies_df=movies,
        movie_stats_df=movie_stats,
        sample_user_id=first_user["user_profile"]["user_id"],
        sample_recs_df=rec_frames[0],
        user_profile=first_user["user_profile"],
        figures_dir=figures_dir,
    )

    metrics_payload = {
        "dataset_summary": asdict(summary),
        "core_dataset": core_stats,
        "split": {"train_full": int(len(train_full)), "test": int(len(test_df)), "val": int(len(val_df))},
        "model_comparison": eval_rows,
        "best_model_name": best_model.name,
        "final_model_metrics": final_metrics,
        "sample_users": sample_payload,
        "similar_movies_examples": similar_examples,
        "total_runtime_sec": round(time.time() - t_start, 2),
    }
    (outputs_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t_start:.2f}s! Artifacts saved to {outputs_dir}")


if __name__ == "__main__":
    main()
