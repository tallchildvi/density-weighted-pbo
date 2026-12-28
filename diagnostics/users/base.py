from abc import ABC, abstractmethod
from typing import Any

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit L2 norm; leave zero-norm rows as zeros."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return vectors / safe_norms


class BaseUser(ABC):
    """Abstract interface for preference oracles over a discrete catalog."""

    @abstractmethod
    def utility(self, indices: np.ndarray) -> np.ndarray:
        """Return latent true utility scores for the given catalog indices."""

    @abstractmethod
    def compare(
        self,
        idx_a: int,
        idx_b: int,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        """Return (winner_idx, loser_idx), matching BoTorch PairwiseGP convention."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing this user configuration."""