"""SVD-based collaborative filtering recommendation models."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


def _fit_regularized_biases(
    u_idx: np.ndarray,
    m_idx: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_movies: int,
    reg_u: float = 10.0,
    reg_m: float = 5.0,
    n_iters: int = 12,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute global mean and alternating L2-regularized user/movie biases."""
    mu = float(np.mean(ratings))
    u_counts = np.bincount(u_idx, minlength=n_users).astype(np.float64)
    m_counts = np.bincount(m_idx, minlength=n_movies).astype(np.float64)

    bu = np.zeros(n_users, dtype=np.float64)
    bm = np.zeros(n_movies, dtype=np.float64)

    for _ in range(n_iters):
        res_m = ratings - mu - bu[u_idx]
        bm = np.bincount(m_idx, weights=res_m, minlength=n_movies) / (m_counts + reg_m)
        res_u = ratings - mu - bm[m_idx]
        bu = np.bincount(u_idx, weights=res_u, minlength=n_users) / (u_counts + reg_u)

    return mu, bu, bm, u_counts, m_counts


def _chunked_dot(
    P: np.ndarray,
    Q: np.ndarray,
    u_idx: np.ndarray,
    m_idx: np.ndarray,
    chunk_size: int = 500_000,
) -> np.ndarray:
    """Compute row-wise dot products P[u_idx] * Q[m_idx] in memory-safe chunks."""
    out = np.empty(len(u_idx), dtype=np.float64)
    for start in range(0, len(u_idx), chunk_size):
        end = start + chunk_size
        out[start:end] = np.einsum("ij,ij->i", P[u_idx[start:end]], Q[m_idx[start:end]])
    return out


@dataclass
class BaseFactorRecommender:
    """Shared base class for bias + latent-factor collaborative filtering models."""

    name: str = "BaseRecommender"
    global_mean: float = 0.0
    user_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    movie_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    user_to_idx: dict[int, int] = field(default_factory=dict)
    movie_to_idx: dict[int, int] = field(default_factory=dict)
    bu: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    bm: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    P: np.ndarray | None = None
    Q: np.ndarray | None = None
    user_seen_movies: dict[int, np.ndarray] = field(default_factory=dict)
    movie_popularity: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    history: list[dict[str, float]] = field(default_factory=list)

    def _init_index(self, train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_codes, u_uniques = pd.factorize(train_df["user_id"], sort=True)
        m_codes, m_uniques = pd.factorize(train_df["movie_id"], sort=True)

        self.user_ids = u_uniques.to_numpy(dtype=np.int32)
        self.movie_ids = m_uniques.to_numpy(dtype=np.int32)
        self.user_to_idx = {int(uid): idx for idx, uid in enumerate(self.user_ids)}
        self.movie_to_idx = {int(mid): idx for idx, mid in enumerate(self.movie_ids)}

        # Record seen movie indices per user so recommendations exclude watched items fast
        order = np.argsort(u_codes, kind="mergesort")
        su = u_codes[order]
        sm = m_codes[order]
        splits = np.flatnonzero(np.diff(su)) + 1
        groups_u = su[np.r_[0, splits]]
        groups_m = np.split(sm, splits) if len(splits) > 0 else ([sm] if len(sm) else [])
        self.user_seen_movies = {int(u): grp.astype(np.int32) for u, grp in zip(groups_u, groups_m)}

        ratings = train_df["rating"].to_numpy(dtype=np.float64)
        self.movie_popularity = np.bincount(m_codes, minlength=len(self.movie_ids)).astype(np.int32)
        return u_codes.astype(np.int32), m_codes.astype(np.int32), ratings

    def predict_pairs(self, user_ids: np.ndarray | list[int], movie_ids: np.ndarray | list[int]) -> np.ndarray:
        """Predict clipped ratings in [1, 5] for arbitrary (user_id, movie_id) pairs."""
        u_arr = np.asarray(user_ids, dtype=np.int64)
        m_arr = np.asarray(movie_ids, dtype=np.int64)
        u_idx = np.array([self.user_to_idx.get(int(u), -1) for u in u_arr], dtype=np.int32)
        m_idx = np.array([self.movie_to_idx.get(int(m), -1) for m in m_arr], dtype=np.int32)

        preds = np.full(len(u_idx), self.global_mean, dtype=np.float64)
        valid_u = u_idx >= 0
        valid_m = m_idx >= 0
        preds[valid_u] += self.bu[u_idx[valid_u]]
        preds[valid_m] += self.bm[m_idx[valid_m]]

        if self.P is not None and self.Q is not None:
            both = valid_u & valid_m
            if np.any(both):
                preds[both] += _chunked_dot(self.P, self.Q, u_idx[both], m_idx[both])

        return np.clip(preds, 1.0, 5.0)

    def predict_all_for_user_idx(self, u_idx: int) -> np.ndarray:
        """Predict ratings across all catalog movies for an internal user index."""
        scores = self.global_mean + self.bu[u_idx] + self.bm
        if self.P is not None and self.Q is not None:
            scores = scores + (self.Q @ self.P[u_idx])
        return np.clip(scores, 1.0, 5.0)

    def recommend_for_user(
        self,
        user_id: int,
        movies_df: pd.DataFrame,
        movie_stats_df: pd.DataFrame | None = None,
        extra_seen_movie_ids: set[int] | None = None,
        top_n: int = 10,
        genre_filter: str | None = None,
        min_movie_ratings: int = 0,
    ) -> pd.DataFrame:
        """Generate personalized Top-N movie recommendations for a user."""
        u_idx = self.user_to_idx.get(int(user_id))
        if u_idx is None:
            # Cold-start fallback: global mean + movie bias (popularity-filtered)
            scores = np.clip(self.global_mean + self.bm, 1.0, 5.0)
            seen_idx = np.empty(0, dtype=np.int32)
        else:
            scores = self.predict_all_for_user_idx(u_idx).copy()
            seen_idx = self.user_seen_movies.get(u_idx, np.empty(0, dtype=np.int32))

        scores[seen_idx] = -np.inf
        if extra_seen_movie_ids:
            for mid in extra_seen_movie_ids:
                m_i = self.movie_to_idx.get(int(mid))
                if m_i is not None:
                    scores[m_i] = -np.inf

        if min_movie_ratings > 0:
            scores[self.movie_popularity < min_movie_ratings] = -np.inf

        catalog = movies_df.set_index("movie_id")
        if genre_filter:
            genre_lower = genre_filter.strip().lower()
            allowed_ids = {
                int(mid)
                for mid, g in catalog["genres"].items()
                if genre_lower in str(g).lower().split("|")
            }
            mask_allowed = np.array([int(mid) in allowed_ids for mid in self.movie_ids], dtype=bool)
            scores[~mask_allowed] = -np.inf

        valid_count = int(np.sum(np.isfinite(scores)))
        k = min(top_n, valid_count)
        if k <= 0:
            return pd.DataFrame(
                columns=[
                    "rank",
                    "movie_id",
                    "title",
                    "genres",
                    "release_year",
                    "predicted_rating",
                    "train_rating_count",
                    "historical_mean_rating",
                ]
            )

        top_indices = np.argpartition(-scores, k - 1)[:k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]

        stats_map = (
            movie_stats_df.set_index("movie_id")["mean_rating"].to_dict()
            if movie_stats_df is not None and "mean_rating" in movie_stats_df.columns
            else {}
        )

        rows = []
        for rank, m_idx in enumerate(top_indices, start=1):
            mid = int(self.movie_ids[m_idx])
            meta = catalog.loc[mid] if mid in catalog.index else None
            rows.append(
                {
                    "rank": rank,
                    "movie_id": mid,
                    "title": str(meta["title"]) if meta is not None else f"Unknown Movie (ID {mid})",
                    "genres": str(meta["genres"]) if meta is not None else "(no genres listed)",
                    "release_year": (
                        int(meta["release_year"])
                        if meta is not None and pd.notna(meta["release_year"])
                        else None
                    ),
                    "predicted_rating": round(float(scores[m_idx]), 4),
                    "train_rating_count": int(self.movie_popularity[m_idx]),
                    "historical_mean_rating": (
                        round(float(stats_map[mid]), 3) if mid in stats_map else None
                    ),
                }
            )
        return pd.DataFrame(rows)

    def similar_movies(
        self,
        movie_id: int,
        movies_df: pd.DataFrame,
        top_n: int = 10,
        min_movie_ratings: int = 0,
    ) -> pd.DataFrame:
        """Find nearest neighbors to a movie in the learned SVD latent item space."""
        if self.Q is None:
            raise ValueError(f"{self.name} does not contain latent item factors Q.")
        m_idx = self.movie_to_idx.get(int(movie_id))
        if m_idx is None:
            raise KeyError(f"Movie ID {movie_id} was not present in the trained model.")

        norms = np.linalg.norm(self.Q, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        Q_norm = self.Q / norms
        sims = Q_norm @ Q_norm[m_idx]
        sims[m_idx] = -np.inf
        if min_movie_ratings > 0:
            sims[self.movie_popularity < min_movie_ratings] = -np.inf

        k = min(top_n, int(np.sum(np.isfinite(sims))))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]

        catalog = movies_df.set_index("movie_id")
        rows = []
        for rank, idx in enumerate(top_idx, start=1):
            mid = int(self.movie_ids[idx])
            meta = catalog.loc[mid] if mid in catalog.index else None
            rows.append(
                {
                    "rank": rank,
                    "movie_id": mid,
                    "title": str(meta["title"]) if meta is not None else f"Unknown Movie (ID {mid})",
                    "genres": str(meta["genres"]) if meta is not None else "(no genres listed)",
                    "cosine_similarity": round(float(sims[idx]), 4),
                    "train_rating_count": int(self.movie_popularity[idx]),
                }
            )
        return pd.DataFrame(rows)

    def save(self, path: Path) -> None:
        """Persist trained recommender artifact to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> BaseFactorRecommender:
        """Load a persisted recommender artifact."""
        with path.open("rb") as f:
            return pickle.load(f)


class BiasBaselineRecommender(BaseFactorRecommender):
    """L2-regularized Global Mean + User Bias + Movie Bias recommender."""

    def __init__(self, reg_u: float = 10.0, reg_m: float = 5.0, n_iters: int = 12) -> None:
        super().__init__(name="BiasBaseline")
        self.reg_u = reg_u
        self.reg_m = reg_m
        self.n_iters = n_iters

    def fit(self, train_df: pd.DataFrame) -> BiasBaselineRecommender:
        u_idx, m_idx, ratings = self._init_index(train_df)
        mu, bu, bm, _, _ = _fit_regularized_biases(
            u_idx,
            m_idx,
            ratings,
            len(self.user_ids),
            len(self.movie_ids),
            reg_u=self.reg_u,
            reg_m=self.reg_m,
            n_iters=self.n_iters,
        )
        self.global_mean = mu
        self.bu = bu
        self.bm = bm
        self.P = None
        self.Q = None
        return self


class TruncatedSVDRecommender(BaseFactorRecommender):
    """Classical sparse matrix SVD (`scipy.sparse.linalg.svds`) recommender."""

    def __init__(
        self,
        n_factors: int = 50,
        centering: str = "bias",
        reg_u: float = 10.0,
        reg_m: float = 5.0,
    ) -> None:
        if centering not in {"bias", "user_mean"}:
            raise ValueError("centering must be 'bias' or 'user_mean'")
        label = "Bias+TruncatedSVD" if centering == "bias" else "UserCenteredTruncatedSVD"
        super().__init__(name=f"{label}(k={n_factors})")
        self.n_factors = n_factors
        self.centering = centering
        self.reg_u = reg_u
        self.reg_m = reg_m
        self.singular_values_: np.ndarray = np.empty(0, dtype=np.float64)

    def fit(self, train_df: pd.DataFrame) -> TruncatedSVDRecommender:
        u_idx, m_idx, ratings = self._init_index(train_df)
        n_u, n_m = len(self.user_ids), len(self.movie_ids)
        k = min(self.n_factors, min(n_u, n_m) - 1)
        if k < 1:
            raise ValueError("Matrix dimensions too small for TruncatedSVD.")

        if self.centering == "bias":
            mu, bu, bm, _, _ = _fit_regularized_biases(
                u_idx, m_idx, ratings, n_u, n_m, reg_u=self.reg_u, reg_m=self.reg_m
            )
            self.global_mean = mu
            self.bu = bu
            self.bm = bm
            residuals = ratings - mu - bu[u_idx] - bm[m_idx]
        else:
            mu = float(np.mean(ratings))
            uc = np.bincount(u_idx, minlength=n_u)
            u_mean = np.bincount(u_idx, weights=ratings, minlength=n_u) / np.maximum(uc, 1)
            u_mean[uc == 0] = mu
            self.global_mean = 0.0
            self.bu = u_mean
            self.bm = np.zeros(n_m, dtype=np.float64)
            residuals = ratings - u_mean[u_idx]

        R_sparse = csr_matrix((residuals, (u_idx, m_idx)), shape=(n_u, n_m), dtype=np.float64)
        U, S, Vt = svds(R_sparse, k=k)
        # svds returns singular values in ascending order; reverse to descending
        order = np.argsort(S)[::-1]
        U = U[:, order]
        S = S[order]
        Vt = Vt[order, :]

        self.singular_values_ = S
        self.P = U * S[None, :]
        self.Q = Vt.T.copy()
        return self


class FunkSVDRecommender(BaseFactorRecommender):
    """Bias-regularized Funk SVD trained via Sparse-BLAS Vectorized Adam.

    Predicts: ``r_hat(u, i) = mu + b_u + b_i + p_u^T q_i`` minimizing
    regularized squared error over observed ratings only.
    """

    def __init__(
        self,
        n_factors: int = 50,
        n_epochs: int = 50,
        lr: float = 0.02,
        reg_factors: float = 0.05,
        reg_biases: float = 0.02,
        init_std: float = 0.05,
        random_state: int = 42,
    ) -> None:
        super().__init__(name=f"FunkSVD(k={n_factors})")
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg_factors = reg_factors
        self.reg_biases = reg_biases
        self.init_std = init_std
        self.random_state = random_state

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        eval_every: int = 5,
        early_stopping_patience: int | None = 3,
    ) -> FunkSVDRecommender:
        u_idx, m_idx, ratings = self._init_index(train_df)
        n_u, n_m = len(self.user_ids), len(self.movie_ids)
        mu, bu, bm, u_counts, m_counts = _fit_regularized_biases(
            u_idx, m_idx, ratings, n_u, n_m
        )

        # Sort once by (u, m) to reuse fixed CSR indptr & column indices every epoch
        order = np.lexsort((m_idx, u_idx))
        su = u_idx[order]
        sm = m_idx[order]
        sr = ratings[order]

        indptr = np.zeros(n_u + 1, dtype=np.int32)
        np.add.at(indptr[1:], su, 1)
        np.cumsum(indptr, out=indptr)

        rng = np.random.default_rng(self.random_state)
        P = rng.normal(0.0, self.init_std, size=(n_u, self.n_factors))
        Q = rng.normal(0.0, self.init_std, size=(n_m, self.n_factors))
        bu_cur = bu.copy()
        bm_cur = bm.copy()

        # Pre-map validation pairs for fast periodic evaluation
        has_val = val_df is not None and len(val_df) > 0
        if has_val:
            vu = np.array([self.user_to_idx.get(int(u), -1) for u in val_df["user_id"]], dtype=np.int32)
            vm = np.array([self.movie_to_idx.get(int(m), -1) for m in val_df["movie_id"]], dtype=np.int32)
            vr = val_df["rating"].to_numpy(dtype=np.float64)
            v_valid_u = vu >= 0
            v_valid_m = vm >= 0
            v_both = v_valid_u & v_valid_m

        mP, vP = np.zeros_like(P), np.zeros_like(P)
        mQ, vQ = np.zeros_like(Q), np.zeros_like(Q)
        mbu, vbu = np.zeros_like(bu_cur), np.zeros_like(bu_cur)
        mbm, vbm = np.zeros_like(bm_cur), np.zeros_like(bm_cur)
        b1, b2, eps = 0.9, 0.999, 1e-8

        self.global_mean = mu
        self.history = []
        best_val_rmse = float("inf")
        best_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.best_epoch_ = self.n_epochs
        stale_checks = 0

        for epoch in range(1, self.n_epochs + 1):
            preds = mu + bu_cur[su] + bm_cur[sm] + _chunked_dot(P, Q, su, sm)
            err = sr - preds

            E = csr_matrix((err, sm, indptr), shape=(n_u, n_m), copy=False)
            E_T = E.T.tocsr()

            gP = E @ Q - self.reg_factors * P * u_counts[:, None]
            gQ = E_T @ P - self.reg_factors * Q * m_counts[:, None]
            gbu = np.asarray(E.sum(axis=1)).ravel() - self.reg_biases * bu_cur * u_counts
            gbm = np.asarray(E.sum(axis=0)).ravel() - self.reg_biases * bm_cur * m_counts

            b1t = 1.0 - b1**epoch
            b2t = 1.0 - b2**epoch
            for param, grad, m_s, v_s in (
                (P, gP, mP, vP),
                (Q, gQ, mQ, vQ),
                (bu_cur, gbu, mbu, vbu),
                (bm_cur, gbm, mbm, vbm),
            ):
                m_s *= b1
                m_s += (1.0 - b1) * grad
                v_s *= b2
                v_s += (1.0 - b2) * (grad * grad)
                param += self.lr * (m_s / b1t) / (np.sqrt(v_s / b2t) + eps)

            if epoch == 1 or epoch % eval_every == 0 or epoch == self.n_epochs:
                train_rmse = float(np.sqrt(np.mean(np.square(sr - np.clip(preds, 1.0, 5.0)))))
                record: dict[str, float] = {"epoch": float(epoch), "train_rmse": train_rmse}

                if has_val:
                    vp = np.full(len(vr), mu, dtype=np.float64)
                    vp[v_valid_u] += bu_cur[vu[v_valid_u]]
                    vp[v_valid_m] += bm_cur[vm[v_valid_m]]
                    if np.any(v_both):
                        vp[v_both] += _chunked_dot(P, Q, vu[v_both], vm[v_both])
                    vp = np.clip(vp, 1.0, 5.0)
                    val_rmse = float(np.sqrt(np.mean(np.square(vr - vp))))
                    record["val_rmse"] = val_rmse

                    if val_rmse < best_val_rmse - 1e-4:
                        best_val_rmse = val_rmse
                        best_state = (bu_cur.copy(), bm_cur.copy(), P.copy(), Q.copy())
                        self.best_epoch_ = epoch
                        stale_checks = 0
                    else:
                        stale_checks += 1

                self.history.append(record)
                if (
                    has_val
                    and early_stopping_patience is not None
                    and stale_checks >= early_stopping_patience
                ):
                    break

        if best_state is not None:
            self.bu, self.bm, self.P, self.Q = best_state
        else:
            self.bu, self.bm, self.P, self.Q = bu_cur, bm_cur, P, Q
        return self


def explain_user_profile(
    user_id: int,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    top_n: int = 8,
) -> dict[str, Any]:
    """Summarize a user's historical ratings, top genres, and highest-rated movies."""
    user_rows = ratings_df[ratings_df["user_id"] == int(user_id)]
    if user_rows.empty:
        return {"user_id": int(user_id), "found": False, "rating_count": 0}

    merged = user_rows.merge(
        movies_df[["movie_id", "title", "genres", "release_year", "genre_list"]],
        on="movie_id",
        how="left",
    )
    merged["title"] = merged["title"].fillna("Unknown Movie (ID " + merged["movie_id"].astype(str) + ")")
    merged["genres"] = merged["genres"].fillna("(no genres listed)")
    merged["genre_list"] = merged["genres"].str.split("|")

    top_movies = merged.sort_values(["rating", "date"], ascending=[False, False]).head(top_n)
    genre_stats = (
        merged.explode("genre_list")
        .groupby("genre_list")["rating"]
        .agg(count="count", mean_rating="mean")
        .reset_index()
        .rename(columns={"genre_list": "genre"})
    )
    genre_stats = genre_stats[genre_stats["genre"] != "(no genres listed)"].sort_values(
        ["count", "mean_rating"], ascending=[False, False]
    )

    return {
        "user_id": int(user_id),
        "found": True,
        "rating_count": int(len(merged)),
        "mean_rating": round(float(merged["rating"].mean()), 3),
        "top_genres": genre_stats.head(6).to_dict("records"),
        "favorite_watched_movies": top_movies[
            ["movie_id", "title", "genres", "rating", "date"]
        ].to_dict("records"),
    }
