"""Train/test splitting, rating prediction metrics, and Top-N ranking evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import r2_score

from src.recommender import BaseFactorRecommender


def train_test_split_per_user(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    min_train_per_user: int = 1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized deterministic per-user train/test split.

    Shuffles ratings within each user and holds out roughly ``test_ratio`` of
    each user's interactions while guaranteeing at least ``min_train_per_user``
    training records per user.
    """
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must lie strictly between 0 and 1.")

    rng = np.random.default_rng(random_state)
    rand_key = rng.random(len(df))
    users = df["user_id"].to_numpy()

    order = np.lexsort((rand_key, users))
    sorted_users = users[order]

    # Identify group boundaries in sorted user array
    is_new_group = np.empty(len(sorted_users), dtype=bool)
    is_new_group[0] = True
    is_new_group[1:] = sorted_users[1:] != sorted_users[:-1]
    group_starts = np.flatnonzero(is_new_group)
    group_ends = np.r_[group_starts[1:], len(sorted_users)]
    group_sizes = group_ends - group_starts

    # Broadcast group start & size to every element
    group_ids = np.cumsum(is_new_group) - 1
    row_rank = np.arange(len(sorted_users)) - group_starts[group_ids]
    row_group_size = group_sizes[group_ids]

    n_train = np.maximum(min_train_per_user, np.floor((1.0 - test_ratio) * row_group_size).astype(np.int64))
    is_test_sorted = row_rank >= n_train

    train_idx = order[~is_test_sorted]
    test_idx = order[is_test_sorted]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def compute_rating_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R^2 on rating predictions."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    err = y_t - y_p
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(r2_score(y_t, y_p))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def compute_ranking_metrics(
    model: BaseFactorRecommender,
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    max_users: int = 2000,
    random_state: int = 42,
) -> dict[str, float]:
    """Evaluate full-catalog Top-K ranking metrics (Precision@K, Recall@K, NDCG@K, HitRate@K).

    For each sampled test user having at least one relevant held-out item
    (``rating >= relevance_threshold``), scores all catalog movies, masks out
    items seen during training, and measures ranking quality over the top ``k``.
    """
    rel_df = test_df[test_df["rating"] >= relevance_threshold]
    if rel_df.empty:
        return {
            f"precision@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            f"coverage@{k}": 0.0,
            "evaluated_users": 0,
        }

    # Build relevant movie_id sets per user only for users known to the model
    user_rel: dict[int, set[int]] = {}
    for uid, mid in zip(rel_df["user_id"].to_numpy(), rel_df["movie_id"].to_numpy()):
        uid_i = int(uid)
        if uid_i in model.user_to_idx and int(mid) in model.movie_to_idx:
            user_rel.setdefault(uid_i, set()).add(int(mid))

    candidate_users = np.array(sorted(user_rel.keys()), dtype=np.int32)
    if len(candidate_users) == 0:
        return {
            f"precision@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            f"coverage@{k}": 0.0,
            "evaluated_users": 0,
        }

    if len(candidate_users) > max_users:
        rng = np.random.default_rng(random_state)
        candidate_users = rng.choice(candidate_users, size=max_users, replace=False)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    hits_any: list[float] = []
    recommended_movies: set[int] = set()

    for uid in candidate_users:
        u_idx = model.user_to_idx[int(uid)]
        scores = model.predict_all_for_user_idx(u_idx).copy()
        seen_idx = model.user_seen_movies.get(u_idx)
        if seen_idx is not None and len(seen_idx) > 0:
            scores[seen_idx] = -np.inf

        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        rec_ids = [int(model.movie_ids[i]) for i in top_idx]
        recommended_movies.update(rec_ids)

        rel_set = user_rel[int(uid)]
        rel_flags = np.array([1.0 if mid in rel_set else 0.0 for mid in rec_ids], dtype=np.float64)
        n_hits = float(rel_flags.sum())

        precisions.append(n_hits / k)
        recalls.append(n_hits / len(rel_set))
        hits_any.append(1.0 if n_hits > 0 else 0.0)

        dcg = float(np.sum(rel_flags * discounts))
        ideal_len = min(len(rel_set), k)
        idcg = float(np.sum(discounts[:ideal_len]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    coverage = len(recommended_movies) / max(len(model.movie_ids), 1)
    return {
        f"precision@{k}": round(float(np.mean(precisions)), 4),
        f"recall@{k}": round(float(np.mean(recalls)), 4),
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
        f"hit_rate@{k}": round(float(np.mean(hits_any)), 4),
        f"coverage@{k}": round(float(coverage), 4),
        "evaluated_users": int(len(candidate_users)),
    }


def evaluate_model(
    model: BaseFactorRecommender,
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    max_ranking_users: int = 2000,
) -> dict[str, Any]:
    """Compute both rating prediction and Top-K ranking metrics for a model."""
    y_pred = model.predict_pairs(test_df["user_id"].to_numpy(), test_df["movie_id"].to_numpy())
    rating_metrics = compute_rating_metrics(test_df["rating"].to_numpy(), y_pred)
    ranking_metrics = compute_ranking_metrics(
        model,
        test_df,
        k=k,
        relevance_threshold=relevance_threshold,
        max_users=max_ranking_users,
    )
    return {"model": model.name, **rating_metrics, **ranking_metrics}


def plot_evaluation_results(
    results_df: pd.DataFrame,
    best_model: BaseFactorRecommender,
    figures_dir: Path,
) -> None:
    """Save model comparison, learning curve, and Top-N ranking charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=180)

    # Panel 1: RMSE & MAE across models
    df_sorted = results_df.sort_values("rmse", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_sorted))
    h = 0.36
    axes[0].barh(y - h / 2, df_sorted["rmse"], height=h, color="#E50914", label="RMSE")
    axes[0].barh(y + h / 2, df_sorted["mae"], height=h, color="#2B5B84", label="MAE")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df_sorted["model"])
    axes[0].invert_yaxis()
    axes[0].set_title("Rating Error Comparison (Lower is Better)")
    axes[0].set_xlabel("Error")
    axes[0].set_xlim(0.5, max(df_sorted["rmse"].max(), df_sorted["mae"].max()) * 1.15)
    axes[0].legend()
    for idx, row in df_sorted.iterrows():
        axes[0].text(row["rmse"] + 0.008, idx - h / 2, f"{row['rmse']:.4f}", va="center", fontsize=8.5)
        axes[0].text(row["mae"] + 0.008, idx + h / 2, f"{row['mae']:.4f}", va="center", fontsize=8.5)

    # Panel 2: Learning curve of best FunkSVD model
    if best_model.history:
        hist = pd.DataFrame(best_model.history)
        axes[1].plot(hist["epoch"], hist["train_rmse"], marker="o", color="#2B5B84", linewidth=2, label="Train RMSE")
        if "val_rmse" in hist.columns:
            axes[1].plot(hist["epoch"], hist["val_rmse"], marker="s", color="#E50914", linewidth=2, label="Validation RMSE")
        axes[1].set_title(f"{best_model.name} Optimization Curve")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("RMSE")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "No training history available", ha="center", va="center")

    # Panel 3: Top-10 Ranking Metrics (Precision@10, NDCG@10, HitRate@10)
    rank_cols = [c for c in ("precision@10", "ndcg@10", "hit_rate@10") if c in df_sorted.columns]
    if rank_cols:
        x = np.arange(len(df_sorted))
        width = 0.25
        colors = ["#0D9488", "#D97706", "#221F1F"]
        for i, col in enumerate(rank_cols):
            axes[2].bar(x + (i - 1) * width, df_sorted[col], width=width, label=col.upper(), color=colors[i % len(colors)])
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(df_sorted["model"], rotation=25, ha="right", fontsize=8.5)
        axes[2].set_title("Top-10 Ranking Quality (Higher is Better)")
        axes[2].set_ylabel("Score")
        axes[2].set_ylim(0, min(1.05, df_sorted[rank_cols].to_numpy().max() * 1.25 + 0.05))
        axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "06_model_comparison_and_learning_curve.png", bbox_inches="tight")
    plt.close(fig)


def plot_recommendations_and_latent_space(
    model: BaseFactorRecommender,
    movies_df: pd.DataFrame,
    movie_stats_df: pd.DataFrame,
    sample_user_id: int,
    sample_recs_df: pd.DataFrame,
    user_profile: dict[str, Any],
    figures_dir: Path,
) -> None:
    """Visualize personalized recommendations and learned SVD item latent embeddings."""
    if model.Q is None:
        return

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), dpi=180)

    # Panel 1: Sample user's top recommendations with predicted rating vs global mean
    recs = sample_recs_df.sort_values("predicted_rating", ascending=True)
    y = np.arange(len(recs))
    axes[0].barh(y, recs["predicted_rating"], color="#E50914", alpha=0.88, label="SVD Predicted Score")
    if recs["historical_mean_rating"].notna().all():
        axes[0].scatter(
            recs["historical_mean_rating"],
            y,
            color="#221F1F",
            zorder=5,
            s=45,
            label="Catalog Mean Rating",
        )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(recs["title"].str.slice(0, 34))
    x_min = min(2.0, float(recs["predicted_rating"].min()) - 0.35)
    axes[0].set_xlim(x_min, 5.2)
    axes[0].set_xlabel("Star Rating")
    top_g = ", ".join(g["genre"] for g in user_profile.get("top_genres", [])[:3])
    axes[0].set_title(
        f"Top-10 SVD Recommendations for User {sample_user_id}\n"
        f"(History: {user_profile['rating_count']} ratings, avg {user_profile['mean_rating']:.2f} | Top genres: {top_g})",
        fontsize=11,
    )
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=True,
        fontsize=8.8,
    )
    for idx, (_, row) in enumerate(recs.iterrows()):
        axes[0].text(row["predicted_rating"] + 0.04, idx, f"{row['predicted_rating']:.2f}", va="center", fontsize=8.5)

    # Panel 2: 2D SVD/PCA projection of top popular movies colored by mean rating
    pop_mask = model.movie_popularity >= 5000
    if int(np.sum(pop_mask)) < 20:
        pop_mask = np.ones(len(model.movie_ids), dtype=bool)
    Q_sub = model.Q[pop_mask]
    Q_centered = Q_sub - Q_sub.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Q_centered, full_matrices=False)
    coords = Q_centered @ vt[:2].T

    mids_sub = model.movie_ids[pop_mask]
    stats_map = movie_stats_df.set_index("movie_id")["mean_rating"].to_dict()
    title_map = movies_df.set_index("movie_id")["clean_title"].to_dict()
    ratings_sub = np.array([stats_map.get(int(mid), 3.5) for mid in mids_sub])

    sc = axes[1].scatter(
        coords[:, 0],
        coords[:, 1],
        c=ratings_sub,
        cmap="RdYlBu_r",
        alpha=0.72,
        s=28,
        edgecolors="white",
        linewidth=0.3,
    )
    fig.colorbar(sc, ax=axes[1], label="Historical Mean Rating")
    axes[1].set_title("2D Projection of Learned SVD Movie Latent Factors (Q)")
    axes[1].set_xlabel("Latent Axis 1")
    axes[1].set_ylabel("Latent Axis 2")

    # Annotate well-separated popular landmark titles so labels never collide
    pop_vals = model.movie_popularity[pop_mask]
    placed: list[np.ndarray] = []
    min_sep = 0.28 * max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])), 1e-3)
    for li in np.argsort(-pop_vals):
        pt = coords[li]
        if any(np.linalg.norm(pt - p) < min_sep for p in placed):
            continue
        placed.append(pt)
        mid = int(mids_sub[li])
        label = str(title_map.get(mid, mid))[:22]
        axes[1].annotate(
            label,
            (pt[0], pt[1]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#111827",
            bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=0.8),
        )
        if len(placed) >= 7:
            break

    fig.tight_layout()
    fig.savefig(figures_dir / "07_svd_recommendations_and_latent_space.png", bbox_inches="tight")
    plt.close(fig)
