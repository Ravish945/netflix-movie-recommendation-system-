"""CLI tool for serving personalized Netflix SVD movie recommendations."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.eda import compute_movie_stats
from src.preprocessing import load_movies, load_raw_ratings
from src.recommender import BaseFactorRecommender, explain_user_profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Get personalized SVD movie recommendations or similar movies."
    )
    parser.add_argument("--user-id", type=int, default=None, help="Target user_id for recommendations")
    parser.add_argument("--top-n", type=int, default=10, help="Number of recommendations to return")
    parser.add_argument("--genre", type=str, default=None, help="Optional genre filter (e.g. Drama, Action)")
    parser.add_argument(
        "--min-ratings",
        type=int,
        default=500,
        help="Minimum training rating count for candidate movies",
    )
    parser.add_argument(
        "--similar-to",
        type=int,
        default=None,
        help="Movie ID to find similar movies in the learned SVD latent space",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("outputs/models/best_svd_model.pkl"),
        help="Path to trained SVD model pickle",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data"
    model_path = args.model_path if args.model_path.is_absolute() else project_dir / args.model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python run_pipeline.py` first."
        )

    model = BaseFactorRecommender.load(model_path)
    movies = load_movies(data_dir / "movies.csv")
    ratings = load_raw_ratings(
        raw_txt_path=data_dir / "combined_data_1.txt",
        raw_zip_path=data_dir / "combined_data_1.txt.zip",
        cache_parquet_path=data_dir / "ratings.parquet",
    )
    movie_stats = compute_movie_stats(ratings, movies)

    if args.similar_to is not None:
        anchor_row = movies[movies["movie_id"] == args.similar_to]
        anchor_title = anchor_row["title"].iloc[0] if not anchor_row.empty else f"ID {args.similar_to}"
        print(f"\nMovies most similar to [{args.similar_to}] {anchor_title}:\n")
        sim_df = model.similar_movies(
            movie_id=args.similar_to,
            movies_df=movies,
            top_n=args.top_n,
            min_movie_ratings=args.min_ratings,
        )
        print(sim_df.to_string(index=False))
        return

    target_uid = args.user_id if args.user_id is not None else int(model.user_ids[0])
    profile = explain_user_profile(target_uid, ratings, movies, top_n=5)
    if profile["found"]:
        print(
            f"\nUser {target_uid} Profile: {profile['rating_count']} total ratings "
            f"| Mean rating: {profile['mean_rating']}"
        )
        top_genres = ", ".join(
            f"{g['genre']} ({g['count']}, avg {g['mean_rating']:.2f})"
            for g in profile["top_genres"][:5]
        )
        print(f"Top Genres: {top_genres}")
        print("\nTop Watched Favorites:")
        for m in profile["favorite_watched_movies"]:
            print(f"  - [{m['rating']}★] {m['title']} ({m['genres']})")
    else:
        print(f"\nUser {target_uid} not found in historical logs; serving popularity-aware cold-start recommendations.")

    recs = model.recommend_for_user(
        user_id=target_uid,
        movies_df=movies,
        movie_stats_df=movie_stats,
        top_n=args.top_n,
        genre_filter=args.genre,
        min_movie_ratings=args.min_ratings,
    )
    print(f"\nTop-{len(recs)} SVD Personalized Recommendations for User {target_uid}:\n")
    print(recs.to_string(index=False))


if __name__ == "__main__":
    main()
