"""Exploratory Data Analysis (EDA) and visualization suite for Netflix Prize data."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

NETFLIX_RED = "#E50914"
DARK_CHARCOAL = "#221F1F"
SLATE_BLUE = "#2B5B84"
WARM_AMBER = "#D97706"
TEAL_ACCENT = "#0D9488"


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "font.family": "sans-serif",
        }
    )


def compute_movie_stats(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-movie rating counts and means joined with catalog metadata."""
    movie_agg = (
        ratings.groupby("movie_id", sort=False)["rating"]
        .agg(rating_count="count", mean_rating="mean", std_rating="std")
        .reset_index()
    )
    merged = movie_agg.merge(
        movies[["movie_id", "title", "clean_title", "genres", "release_year", "genre_list"]],
        on="movie_id",
        how="left",
    )
    merged["title"] = merged["title"].fillna(
        "Unknown Movie (ID " + merged["movie_id"].astype(str) + ")"
    )
    merged["genres"] = merged["genres"].fillna("(no genres listed)")
    merged["genre_list"] = merged["genres"].str.split("|")
    return merged


def compute_genre_stats(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute genre-level aggregations and yearly genre rating trends without blowing RAM."""
    # Pre-aggregate at (movie_id, year) granularity first (~25k rows instead of 24M rows!)
    ratings_yr = ratings.assign(year=ratings["date"].dt.year)
    movie_year_agg = (
        ratings_yr.groupby(["movie_id", "year"], sort=False)["rating"]
        .agg(rating_count="count", rating_sum="sum", rating_sq_sum=lambda s: float((s.astype(np.float64) ** 2).sum()))
        .reset_index()
    )

    rated_movie_ids = set(movie_year_agg["movie_id"].unique().tolist())
    rated_movies = movies[movies["movie_id"].isin(rated_movie_ids)]
    movie_genres = rated_movies[["movie_id", "genre_list"]].explode("genre_list").rename(
        columns={"genre_list": "genre"}
    )
    movie_counts_per_genre = (
        movie_genres.groupby("genre")["movie_id"].nunique().rename("movie_count")
    )

    joined = movie_year_agg.merge(movie_genres, on="movie_id", how="inner")

    genre_totals = (
        joined.groupby("genre")
        .agg(
            total_ratings=("rating_count", "sum"),
            rating_sum=("rating_sum", "sum"),
            rating_sq_sum=("rating_sq_sum", "sum"),
        )
        .join(movie_counts_per_genre)
        .reset_index()
    )
    genre_totals["mean_rating"] = genre_totals["rating_sum"] / genre_totals["total_ratings"]
    variance = (
        genre_totals["rating_sq_sum"] / genre_totals["total_ratings"]
        - genre_totals["mean_rating"] ** 2
    ).clip(lower=0.0)
    genre_totals["std_rating"] = np.sqrt(variance)
    genre_totals["ratings_per_movie"] = genre_totals["total_ratings"] / genre_totals["movie_count"]
    genre_totals = genre_totals.sort_values("total_ratings", ascending=False).reset_index(drop=True)

    genre_yearly = (
        joined.groupby(["year", "genre"])
        .agg(total_ratings=("rating_count", "sum"), rating_sum=("rating_sum", "sum"))
        .reset_index()
    )
    genre_yearly["mean_rating"] = genre_yearly["rating_sum"] / genre_yearly["total_ratings"]
    year_totals = genre_yearly.groupby("year")["total_ratings"].transform("sum")
    genre_yearly["rating_share_pct"] = 100.0 * genre_yearly["total_ratings"] / year_totals
    return genre_totals, genre_yearly


def run_eda(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    figures_dir: Path,
    summary_json_path: Path | None = None,
) -> dict[str, Any]:
    """Compute comprehensive EDA tables and save visualizations."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Rating distribution & temporal trend
    rating_counts = ratings["rating"].value_counts().sort_index()
    rating_pcts = 100.0 * rating_counts / len(ratings)
    overall_mean = float(ratings["rating"].mean())
    overall_median = float(ratings["rating"].median())
    overall_std = float(ratings["rating"].std())

    monthly = (
        ratings.assign(year_month=ratings["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("year_month")["rating"]
        .agg(count="count", mean="mean")
        .reset_index()
        .sort_values("year_month")
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=180)
    bars = axes[0].bar(
        rating_counts.index.astype(str),
        rating_counts.values / 1e6,
        color=[DARK_CHARCOAL, "#52525B", "#71717A", SLATE_BLUE, NETFLIX_RED],
        width=0.62,
        edgecolor="white",
    )
    axes[0].set_title("Distribution of Ratings (24.05M Observations)")
    axes[0].set_xlabel("Star Rating")
    axes[0].set_ylabel("Number of Ratings (Millions)")
    axes[0].set_ylim(0, (rating_counts.max() / 1e6) * 1.18)
    for bar, cnt, pct in zip(bars, rating_counts.values, rating_pcts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{cnt/1e6:.2f}M\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].text(
        0.04,
        0.90,
        f"Mean: {overall_mean:.3f}\nMedian: {overall_median:.1f}\nStd: {overall_std:.3f}",
        transform=axes[0].transAxes,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
        fontsize=9.5,
    )

    ax1 = axes[1]
    ax1.fill_between(
        monthly["year_month"],
        monthly["count"] / 1e3,
        color=SLATE_BLUE,
        alpha=0.22,
        label="Monthly Volume (K)",
    )
    ax1.plot(monthly["year_month"], monthly["count"] / 1e3, color=SLATE_BLUE, linewidth=1.6)
    ax1.set_title("Monthly Rating Volume & Average Score (1999–2005)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Monthly Ratings (Thousands)", color=SLATE_BLUE)
    ax1.tick_params(axis="y", labelcolor=SLATE_BLUE)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    # Show smoothed curve where volume >= 500 to avoid early sparse noise spikes
    stable_m = monthly[monthly["count"] >= 500]
    ax2.plot(
        stable_m["year_month"],
        stable_m["mean"],
        color=NETFLIX_RED,
        linewidth=2.0,
        label="Mean Rating (>=500/mo)",
    )
    ax2.set_ylabel("Average Rating", color=NETFLIX_RED)
    ax2.tick_params(axis="y", labelcolor=NETFLIX_RED)
    ax2.set_ylim(2.8, 4.1)

    fig.tight_layout()
    fig.savefig(figures_dir / "01_rating_distribution_and_temporal_trend.png", bbox_inches="tight")
    plt.close(fig)

    # 2. User behavior analysis
    user_stats = (
        ratings.groupby("user_id", sort=False)["rating"]
        .agg(rating_count="count", mean_rating="mean")
    )
    u_counts = user_stats["rating_count"].to_numpy()
    u_pcts = np.percentile(u_counts, [10, 25, 50, 75, 90, 99])
    active_users = user_stats[user_stats["rating_count"] >= 10]["mean_rating"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=180)
    log_bins = np.logspace(0, np.log10(u_counts.max()), 45)
    axes[0].hist(u_counts, bins=log_bins, color=SLATE_BLUE, alpha=0.85, edgecolor="white")
    axes[0].set_xscale("log")
    axes[0].set_title("Ratings per User (Log-Scale Power-Law Distribution)")
    axes[0].set_xlabel("Number of Ratings per User (Log Scale)")
    axes[0].set_ylabel("Number of Users")
    axes[0].axvline(u_pcts[2], color=NETFLIX_RED, linestyle="--", linewidth=1.8, label=f"Median: {u_pcts[2]:.0f}")
    axes[0].axvline(u_pcts[4], color=WARM_AMBER, linestyle="-.", linewidth=1.8, label=f"90th pct: {u_pcts[4]:.0f}")
    axes[0].legend()

    axes[1].hist(active_users, bins=40, color=TEAL_ACCENT, alpha=0.85, edgecolor="white", density=True)
    sns.kdeplot(active_users, ax=axes[1], color=DARK_CHARCOAL, linewidth=2.0)
    axes[1].axvline(active_users.mean(), color=NETFLIX_RED, linestyle="--", linewidth=1.8, label=f"Mean: {active_users.mean():.2f}")
    axes[1].set_title("User Mean Rating Distribution (Users with >=10 Ratings)")
    axes[1].set_xlabel("User's Average Rating")
    axes[1].set_ylabel("Density")
    axes[1].set_xlim(1.5, 5.0)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "02_user_behavior_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Movie popularity & top movies
    movie_stats = compute_movie_stats(ratings, movies)
    sorted_counts = np.sort(movie_stats["rating_count"].to_numpy())[::-1]
    m_pcts = np.percentile(sorted_counts, [10, 25, 50, 75, 90, 99])

    matched_movies = movie_stats[movie_stats["clean_title"].notna()].copy()
    top_most_rated = matched_movies.sort_values("rating_count", ascending=False).head(12)
    top_highest_rated = (
        matched_movies[matched_movies["rating_count"] >= 5000]
        .sort_values(["mean_rating", "rating_count"], ascending=[False, False])
        .head(12)
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=180)
    axes[0, 0].plot(np.arange(1, len(sorted_counts) + 1), sorted_counts, color=NETFLIX_RED, linewidth=2.0)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Movie Popularity Long-Tail Curve (4,499 Movies)")
    axes[0, 0].set_xlabel("Movie Popularity Rank")
    axes[0, 0].set_ylabel("Rating Count (Log Scale)")
    axes[0, 0].fill_between(np.arange(1, len(sorted_counts) + 1), sorted_counts, color=NETFLIX_RED, alpha=0.12)

    pop_corr = float(movie_stats["rating_count"].apply(np.log10).corr(movie_stats["mean_rating"]))
    hb = axes[0, 1].hexbin(
        np.log10(movie_stats["rating_count"]),
        movie_stats["mean_rating"],
        gridsize=35,
        cmap="YlGnBu",
        mincnt=1,
    )
    fig.colorbar(hb, ax=axes[0, 1], label="Movie Count")
    axes[0, 1].set_title(f"Movie Popularity vs. Mean Rating (r = {pop_corr:.3f})")
    axes[0, 1].set_xlabel("log10(Rating Count)")
    axes[0, 1].set_ylabel("Mean Rating")

    y_pos = np.arange(len(top_most_rated))
    axes[1, 0].barh(y_pos, top_most_rated["rating_count"] / 1e3, color=SLATE_BLUE)
    axes[1, 0].set_yticks(y_pos)
    axes[1, 0].set_yticklabels(top_most_rated["title"].str.slice(0, 32))
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Top 12 Most-Rated Movies")
    axes[1, 0].set_xlabel("Total Ratings (Thousands)")
    for idx, (_, row) in enumerate(top_most_rated.iterrows()):
        axes[1, 0].text(
            row["rating_count"] / 1e3 + 2.5,
            idx,
            f"{row['rating_count']/1e3:.1f}K (avg {row['mean_rating']:.2f})",
            va="center",
            fontsize=8.2,
        )
    axes[1, 0].set_xlim(0, (top_most_rated["rating_count"].max() / 1e3) * 1.40)

    y_pos2 = np.arange(len(top_highest_rated))
    axes[1, 1].barh(y_pos2, top_highest_rated["mean_rating"], color=NETFLIX_RED)
    axes[1, 1].set_yticks(y_pos2)
    axes[1, 1].set_yticklabels(top_highest_rated["title"].str.slice(0, 32))
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Top 12 Highest-Rated Movies (>=5,000 Ratings)")
    axes[1, 1].set_xlabel("Average Rating")
    axes[1, 1].set_xlim(3.5, 4.92)
    for idx, (_, row) in enumerate(top_highest_rated.iterrows()):
        axes[1, 1].text(
            row["mean_rating"] + 0.015,
            idx,
            f"{row['mean_rating']:.3f} ({row['rating_count']/1e3:.1f}K)",
            va="center",
            fontsize=8.2,
        )

    fig.tight_layout(w_pad=3.2, h_pad=2.2)
    fig.savefig(figures_dir / "03_movie_popularity_and_top_movies.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Genre analysis (volume & average rating)
    genre_totals, genre_yearly = compute_genre_stats(ratings, movies)
    g_plot = genre_totals[genre_totals["genre"] != "(no genres listed)"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=180)
    g_vol = g_plot.sort_values("total_ratings", ascending=True)
    axes[0].barh(g_vol["genre"], g_vol["total_ratings"] / 1e6, color=SLATE_BLUE)
    axes[0].set_title("Total Rating Volume by Genre (Matched Movies)")
    axes[0].set_xlabel("Total Ratings (Millions)")
    for idx, (_, row) in enumerate(g_vol.iterrows()):
        axes[0].text(
            row["total_ratings"] / 1e6 + 0.12,
            idx,
            f"{row['total_ratings']/1e6:.2f}M ({int(row['movie_count'])} titles)",
            va="center",
            fontsize=8.3,
        )
    axes[0].set_xlim(0, (g_vol["total_ratings"].max() / 1e6) * 1.28)

    g_rat = g_plot.sort_values("mean_rating", ascending=True)
    colors_g = [NETFLIX_RED if m >= overall_mean else "#6B7280" for m in g_rat["mean_rating"]]
    axes[1].barh(g_rat["genre"], g_rat["mean_rating"], color=colors_g)
    axes[1].axvline(overall_mean, color=DARK_CHARCOAL, linestyle="--", linewidth=1.4, label=f"Global Mean ({overall_mean:.2f})")
    axes[1].set_title("Average Rating by Genre")
    axes[1].set_xlabel("Average Star Rating")
    axes[1].set_xlim(3.2, 4.05)
    axes[1].legend(loc="lower right")
    for idx, (_, row) in enumerate(g_rat.iterrows()):
        axes[1].text(
            row["mean_rating"] + 0.010,
            idx,
            f"{row['mean_rating']:.3f}",
            va="center",
            fontsize=8.5,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6),
        )

    fig.tight_layout()
    fig.savefig(figures_dir / "04_genre_analysis_volume_and_ratings.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Genre temporal trends & movie release decade trends
    top8_genres = g_plot.head(8)["genre"].tolist()
    gy_sub = genre_yearly[(genre_yearly["year"] >= 2000) & (genre_yearly["genre"].isin(top8_genres))]

    decade_df = matched_movies.dropna(subset=["release_year"]).copy()
    decade_df["decade"] = (decade_df["release_year"] // 10) * 10
    decade_df["rating_sum"] = decade_df["mean_rating"] * decade_df["rating_count"]
    decade_agg = (
        decade_df[decade_df["decade"] >= 1930]
        .groupby("decade")
        .agg(
            movie_count=("movie_id", "count"),
            total_ratings=("rating_count", "sum"),
            rating_sum=("rating_sum", "sum"),
        )
        .reset_index()
    )
    decade_agg["mean_rating"] = decade_agg["rating_sum"] / decade_agg["total_ratings"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=180)
    palette = sns.color_palette("tab10", n_colors=len(top8_genres))
    for color, g_name in zip(palette, top8_genres):
        sub = gy_sub[gy_sub["genre"] == g_name].sort_values("year")
        axes[0].plot(sub["year"], sub["rating_share_pct"], marker="o", linewidth=2.0, label=g_name, color=color)
    axes[0].set_title("Top 8 Genres: Share of Genre-Tagged Ratings (2000–2005)")
    axes[0].set_xlabel("Rating Year")
    axes[0].set_ylabel("Share of Genre Occurrences (%)")
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    axes[0].legend(ncol=2, fontsize=8.5)

    x_dec = np.arange(len(decade_agg))
    axes[1].bar(x_dec, decade_agg["total_ratings"] / 1e6, color=SLATE_BLUE, alpha=0.82, label="Ratings (Millions)")
    axes[1].set_xticks(x_dec)
    axes[1].set_xticklabels([f"{int(d)}s" for d in decade_agg["decade"]])
    axes[1].set_title("Ratings Volume & Mean Rating by Movie Release Decade")
    axes[1].set_xlabel("Movie Release Decade")
    axes[1].set_ylabel("Total Ratings (Millions)", color=SLATE_BLUE)
    ax_d2 = axes[1].twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.plot(x_dec, decade_agg["mean_rating"], color=NETFLIX_RED, marker="s", linewidth=2.2, label="Weighted Mean Rating")
    ax_d2.set_ylabel("Mean Rating", color=NETFLIX_RED)
    ax_d2.set_ylim(3.4, 4.1)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(figures_dir / "05_genre_temporal_trends.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "overall": {
            "total_ratings": int(len(ratings)),
            "unique_users": int(user_stats.shape[0]),
            "unique_movies": int(movie_stats.shape[0]),
            "mean_rating": round(overall_mean, 4),
            "median_rating": overall_median,
            "std_rating": round(overall_std, 4),
            "rating_distribution": {int(k): int(v) for k, v in rating_counts.items()},
            "rating_percentages": {int(k): round(float(v), 2) for k, v in rating_pcts.items()},
        },
        "user_behavior": {
            "ratings_per_user_mean": round(float(u_counts.mean()), 2),
            "ratings_per_user_percentiles": {
                str(p): float(val) for p, val in zip([10, 25, 50, 75, 90, 99], u_pcts)
            },
            "user_mean_rating_avg_ge10": round(float(active_users.mean()), 4),
        },
        "movie_popularity": {
            "ratings_per_movie_mean": round(float(sorted_counts.mean()), 2),
            "ratings_per_movie_percentiles": {
                str(p): float(val) for p, val in zip([10, 25, 50, 75, 90, 99], m_pcts)
            },
            "log_popularity_rating_corr": round(pop_corr, 4),
            "top_most_rated": top_most_rated[["movie_id", "title", "genres", "rating_count", "mean_rating"]]
            .head(5)
            .to_dict("records"),
            "top_highest_rated_5k": top_highest_rated[["movie_id", "title", "genres", "rating_count", "mean_rating"]]
            .head(5)
            .to_dict("records"),
        },
        "genre_trends": {
            "top_genres_by_volume": g_plot[["genre", "movie_count", "total_ratings", "mean_rating"]]
            .head(8)
            .to_dict("records"),
            "highest_rated_genres": g_plot.sort_values("mean_rating", ascending=False)[
                ["genre", "movie_count", "total_ratings", "mean_rating"]
            ]
            .head(5)
            .to_dict("records"),
        },
    }

    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
