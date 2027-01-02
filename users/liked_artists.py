import numpy as np
from .base import BaseUser
from scipy.special import ndtr
from typing import Any

def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return vectors / safe_norms

class LikedArtistsUser(BaseUser):
    """User utility defined as max exp(gamma * (x^T l - 1)) over liked vectors L."""

    def __init__(
        self,
        embeddings: np.ndarray,
        liked_indices: np.ndarray,
        *,
        gamma: float = 4.0,
        noise_std: float = 0.1,
        chunk_size: int = 128,
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")
        liked_idx = np.unique(np.asarray(liked_indices, dtype=np.int64))
        if liked_idx.size == 0:
            raise ValueError("liked_indices must be non-empty")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be non-negative, got {noise_std}")

        self.embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float64))
        self.liked_indices = liked_idx
        self.liked_set = set(liked_idx.tolist())
        self.gamma = float(gamma)
        self.noise_std = float(noise_std)

        # Precompute utilities once for all catalog items using chunked max.
        liked_vecs = self.embeddings[self.liked_indices]
        best_cos = np.full(self.embeddings.shape[0], -np.inf, dtype=np.float64)
        for start in range(0, len(liked_vecs), chunk_size):
            sims = self.embeddings @ liked_vecs[start : start + chunk_size].T
            best_cos = np.maximum(best_cos, sims.max(axis=1))
        self._scores = np.exp(self.gamma * (best_cos - 1.0))

    def utility(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        return self._scores[idx]

    def compare(
        self,
        idx_a: int,
        idx_b: int,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        u_a = float(self._scores[idx_a])
        u_b = float(self._scores[idx_b])
        if self.noise_std == 0.0:
            return (int(idx_a), int(idx_b)) if u_a >= u_b else (int(idx_b), int(idx_a))

        # Probit likelihood: P(a > b) = Phi((u_a - u_b) / (sqrt(2) * noise_std)).
        z = (u_a - u_b) / (np.sqrt(2.0) * self.noise_std)
        p_a_wins = float(ndtr(z))
        if rng.random() < p_a_wins:
            return int(idx_a), int(idx_b)
        return int(idx_b), int(idx_a)

    def describe(self) -> dict[str, Any]:
        return {
            "user_type": "LikedArtistsUser",
            "n_liked": int(self.liked_indices.size),
            "gamma": self.gamma,
            "noise_std": self.noise_std,
            "score_min": float(self._scores.min()),
            "score_median": float(np.median(self._scores)),
            "score_max": float(self._scores.max()),
        }