"""
Section 3.4: Legitimate Intent Prototype Construction (Eq. 16-18).

Maintains a dynamically updated semantic reference vector p_t representing
legitimate conversational intent:
  - Eq. (16): Exponentially decayed historical weighting w_j = exp(-rho * (t - j))
  - Eq. (17): Cosine similarity sim(z_t, p_t)
  - Eq. (18): Online EMA update p_t^+ = (1 - mu) * p_t + mu * z_t when legitimate
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Compute cosine similarity sim(a, b) (Eq. 17)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb + eps), -1.0, 1.0))


class LegitimateIntentPrototype:
    """Stateful legitimate intent prototype tracker for a single conversation."""

    def __init__(
        self,
        global_prototype: np.ndarray,
        decay_rho: float = 0.25,
        ema_mu: float = 0.20,
    ):
        self.global_prototype = self._normalize(global_prototype.astype(np.float32))
        self.decay_rho = decay_rho
        self.ema_mu = ema_mu

        self.current_prototype: np.ndarray = self.global_prototype.copy()
        self._legitimate_history: List[tuple[int, np.ndarray]] = []

    @staticmethod
    def _normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > eps else vec

    def compute_prototype(self, current_turn: int) -> np.ndarray:
        """
        Compute p_t using exponentially decaying temporal weights (Eq. 16):
            p_t = sum_{j < t} w_j z_j / sum_{j < t} w_j,   w_j = exp(-rho * (t - j))

        Blends with the global legitimate training centroid p_0 so early turns
        remain anchored to known benign semantics.
        """
        if not self._legitimate_history:
            return self.current_prototype.copy()

        weighted_sum = np.zeros_like(self.global_prototype, dtype=np.float32)
        total_w = 0.0
        for turn_idx, z_j in self._legitimate_history:
            dt = max(1, current_turn - turn_idx)
            w_j = float(np.exp(-self.decay_rho * dt))
            weighted_sum += w_j * z_j
            total_w += w_j

        # Anchor lightly with global legitimate centroid p_0 for stability
        anchor_w = 0.35 * np.exp(-self.decay_rho * min(current_turn, 6))
        weighted_sum += anchor_w * self.global_prototype
        total_w += anchor_w

        p_t = self._normalize(weighted_sum / max(total_w, 1e-8))
        self.current_prototype = p_t
        return p_t

    def similarity(self, z_t: np.ndarray, p_t: Optional[np.ndarray] = None) -> float:
        """Compute sim(z_t, p_t) (Eq. 17)."""
        ref = self.current_prototype if p_t is None else p_t
        return cosine_similarity(z_t, ref)

    def update(self, turn_id: int, z_t: np.ndarray) -> np.ndarray:
        """
        Update legitimate prototype when turn is classified as Legitimate (Eq. 18):
            p_t^+ = (1 - mu) * p_t + mu * z_t
        """
        z_norm = self._normalize(z_t.astype(np.float32))
        self._legitimate_history.append((turn_id, z_norm))
        updated = (1.0 - self.ema_mu) * self.current_prototype + self.ema_mu * z_norm
        self.current_prototype = self._normalize(updated)
        return self.current_prototype.copy()
