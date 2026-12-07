"""Preprocessing utilities for Netflix Prize ratings and MovieLens metadata."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSummary:
    """Summary statistics captured during raw ingestion and filtering."""

    total_ratings: int
    unique_users: int
    unique_movies: int
    date_min: str
    date_max: str
    movies_catalog_count: int
    matched_movie_ids: int
    unmatched_movie_ids: int
    matched_rating_share: float
    sparsity: float


def parse_combined_ratings_stream(stream: BinaryIO) -> pd.DataFrame:
    """Parse raw Netflix Prize combined_data_*.txt byte stream into a DataFrame.

    Raw files alternate movie header lines ending with ``:`` (e.g. ``1:``)
    and rating rows formatted as ``user_id,rating,YYYY-MM-DD``.

    Note: The project prompt text swaps the labels for colon headers and row
    entries; inspecting ``combined_data_1.txt`` confirms headers ``1:``..``4499:``
    are movie IDs (4,405 of which match ``movies.csv``), and each rating row
    contains ``user_id,rating,date``.
    """
    movies: list[int] = []
    users: list[int] = []
    ratings: list[int] = []
    dates: list[str] = []

    current_movie: int | None = None
    for raw_line in stream:
        line = raw_line.strip()
        if not line:
            continue
        if line.endswith(b":"):
            current_movie = int(line[:-1])
            continue
        if current_movie is None:
            raise ValueError("Encountered rating row before any '<movie_id>:' header.")

        first_comma = line.find(b",")
        second_comma = line.find(b",", first_comma + 1)
        if first_comma == -1 or second_comma == -1:
            raise ValueError(f"Malformed rating line: {line!r}")

        movies.append(current_movie)
        users.append(int(line[:first_comma]))
        ratings.append(int(line[first_comma + 1 : second_comma]))
        dates.append(line[second_comma + 1 :].decode("ascii"))

    return pd.DataFrame(
        {
            "movie_id": np.asarray(movies, dtype=np.int32),
            "user_id": np.asarray(users, dtype=np.int32),
            "rating": np.asarray(ratings, dtype=np.int8),
            "date": pd.to_datetime(dates, format="%Y-%m-%d"),
        }
    )


def load_raw_ratings(
    raw_txt_path: Path,
    raw_zip_path: Path | None = None,
    cache_parquet_path: Path | None = None,
    force_reparse: bool = False,
) -> pd.DataFrame:
    """Load structured ratings from Parquet cache, raw .txt, or raw .zip."""
    if cache_parquet_path is not None and cache_parquet_path.exists() and not force_reparse:
        return pd.read_parquet(cache_parquet_path)

    if raw_txt_path.exists():
        with raw_txt_path.open("rb") as f:
            df = parse_combined_ratings_stream(f)
    elif raw_zip_path is not None and raw_zip_path.exists():
        with zipfile.ZipFile(raw_zip_path, "r") as zf:
            txt_members = [name for name in zf.namelist() if name.endswith(".txt")]
            if not txt_members:
                raise FileNotFoundError(f"No .txt member found inside {raw_zip_path}")
            with zf.open(txt_members[0], "r") as member:
                df = parse_combined_ratings_stream(io.BufferedReader(member))
    else:
        raise FileNotFoundError(
            f"Neither {raw_txt_path} nor {raw_zip_path} was found."
        )

    if cache_parquet_path is not None:
        cache_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_parquet_path, index=False)

    return df


def load_movies(movies_csv_path: Path) -> pd.DataFrame:
    """Load and enrich movie metadata from movies.csv."""
    movies = pd.read_csv(movies_csv_path)
    movies = movies.rename(columns={"movieId": "movie_id"}).copy()
    movies["movie_id"] = movies["movie_id"].astype(np.int32)
    movies["title"] = movies["title"].astype(str).str.strip()
    movies["genres"] = movies["genres"].fillna("(no genres listed)").astype(str)

    # Extract trailing release year such as 'Toy Story (1995)' -> 1995
    years = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    movies["release_year"] = pd.to_numeric(years, errors="coerce").astype("Int64")
    movies["clean_title"] = (
        movies["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    )
    movies["genre_list"] = movies["genres"].str.split("|")
    return movies


def summarize_dataset(ratings: pd.DataFrame, movies: pd.DataFrame) -> DatasetSummary:
    """Compute global dataset audit statistics without duplicating string columns."""
    n_ratings = len(ratings)
    unique_users = int(ratings["user_id"].nunique())
    rating_movie_ids = set(ratings["movie_id"].unique().tolist())
    catalog_movie_ids = set(movies["movie_id"].unique().tolist())
    matched = rating_movie_ids & catalog_movie_ids
    unmatched = rating_movie_ids - catalog_movie_ids

    matched_mask = ratings["movie_id"].isin(catalog_movie_ids)
    total_cells = unique_users * len(rating_movie_ids)
    sparsity = 1.0 - (n_ratings / total_cells) if total_cells > 0 else 1.0

    return DatasetSummary(
        total_ratings=n_ratings,
        unique_users=unique_users,
        unique_movies=len(rating_movie_ids),
        date_min=ratings["date"].min().strftime("%Y-%m-%d"),
        date_max=ratings["date"].max().strftime("%Y-%m-%d"),
        movies_catalog_count=len(catalog_movie_ids),
        matched_movie_ids=len(matched),
        unmatched_movie_ids=len(unmatched),
        matched_rating_share=float(matched_mask.mean()),
        sparsity=float(sparsity),
    )


def filter_core_ratings(
    ratings: pd.DataFrame,
    movies: pd.DataFrame | None = None,
    min_user_ratings: int = 100,
    min_movie_ratings: int = 500,
    require_metadata: bool = True,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Filter ratings to a dense collaborative-filtering core.

    Applies metadata alignment (optional) followed by iterative k-core-style
    user/movie minimum support filtering until thresholds hold on the retained subset.
    """
    df = ratings
    if require_metadata and movies is not None:
        valid_ids = set(movies["movie_id"].unique().tolist())
        df = df[df["movie_id"].isin(valid_ids)]

    # Iterate until both user and movie minimum support thresholds strictly hold.
    while not df.empty:
        movie_counts = df["movie_id"].value_counts()
        keep_movies = movie_counts[movie_counts >= min_movie_ratings].index
        if len(keep_movies) < len(movie_counts):
            df = df[df["movie_id"].isin(keep_movies)]

        user_counts = df["user_id"].value_counts()
        keep_users = user_counts[user_counts >= min_user_ratings].index
        if len(keep_users) < len(user_counts):
            df = df[df["user_id"].isin(keep_users)]

        if (
            len(keep_movies) == len(movie_counts)
            and len(keep_users) == len(user_counts)
        ):
            break

    df = df.reset_index(drop=True)
    n_users = int(df["user_id"].nunique())
    n_movies = int(df["movie_id"].nunique())
    density = len(df) / (n_users * n_movies) if n_users and n_movies else 0.0

    stats = {
        "raw_ratings": int(len(ratings)),
        "core_ratings": int(len(df)),
        "retention_pct": round(100.0 * len(df) / max(len(ratings), 1), 2),
        "core_users": n_users,
        "core_movies": n_movies,
        "core_density_pct": round(100.0 * density, 3),
        "core_sparsity_pct": round(100.0 * (1.0 - density), 3),
    }
    return df, stats
