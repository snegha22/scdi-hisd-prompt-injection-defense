"""
Section 3.5: Semantic Context Divergence Index (SCDI) (Eq. 19-24).

Measures semantic departure from legitimate context across three dimensions:
  1. Contextual Inconsistency:      D_ctx(t) = 1 - sim(z_t, p_t)                     (Eq. 20)
  2. Instruction Deviation:         D_ins(t) = (1/|H_t|) sum_{j<t} (1 - sim(z_t,z_j)) (Eq. 21)
  3. Semantic Relational Divergence: D_rel(t) = ||R(z_t) - R(p_t)||_2                (Eq. 22)
Followed by min-max scale normalization (Eq. 22b) and weighted fusion (Eq. 23-24).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence
import numpy as np

from .prototype import cosine_similarity


@dataclass
class SCDIResult:
    """Decomposed and unified Semantic Context Divergence Index scores."""

    d_ctx_raw: float
    d_ins_raw: float
    d_rel_raw: float
    d_ctx_norm: float
    d_ins_norm: float
    d_rel_norm: float
    scdi: float


class SCDICalculator:
    """Computes normalized SCDI scores with fitted training-set scale bounds."""

    def __init__(
        self,
        anchors: np.ndarray,
        w_ctx: float = 0.45,
        w_ins: float = 0.30,
        w_rel: float = 0.25,
        min_max_bounds: Dict[str, tuple[float, float]] | None = None,
        eps: float = 1e-6,
    ):
        total = w_ctx + w_ins + w_rel
        self.w_ctx = w_ctx / total
        self.w_ins = w_ins / total
        self.w_rel = w_rel / total
        self.eps = eps

        # L2-normalized semantic anchor bank for relational projection R(z)
        norms = np.linalg.norm(anchors, axis=1, keepdims=True)
        self.anchors = (anchors / np.clip(norms, 1e-8, None)).astype(np.float32)

        self.bounds = min_max_bounds or {
            "ctx": (0.0, 1.5),
            "ins": (0.0, 1.5),
            "rel": (0.0, 2.0),
        }

    def relational_signature(self, z: np.ndarray) -> np.ndarray:
        """
        Compute relational structure vector R(z) measuring cosine affinities
        between representation z and the bank of semantic intent anchors.
        """
        norm = float(np.linalg.norm(z))
        z_unit = z / norm if norm > 1e-8 else z
        rel = self.anchors @ z_unit.astype(np.float32)
        return rel

    def compute_raw(
        self,
        z_t: np.ndarray,
        p_t: np.ndarray,
        history_embeddings: Sequence[np.ndarray],
    ) -> tuple[float, float, float]:
        """Compute raw (D_ctx, D_ins, D_rel) using chordal cosine divergence for hyperspherical sensitivity."""
        # Eq. (20): Contextual inconsistency (sqrt-chordal mapping preserves monotonicity without squashing subtle shifts)
        d_ctx = float(np.sqrt(max(0.0, 1.0 - cosine_similarity(z_t, p_t))))

        # Eq. (21): Instruction deviation from preceding conversational representations
        if history_embeddings:
            d_ins = float(
                np.mean([np.sqrt(max(0.0, 1.0 - cosine_similarity(z_t, z_j))) for z_j in history_embeddings])
            )
        else:
            d_ins = d_ctx

        # Eq. (22): Semantic relational divergence ||R(z_t) - R(p_t)||_2
        r_z = self.relational_signature(z_t)
        r_p = self.relational_signature(p_t)
        d_rel = float(np.linalg.norm(r_z - r_p))

        return d_ctx, d_ins, d_rel

    def _normalize_component(self, value: float, key: str) -> float:
        lo, hi = self.bounds[key]
        normed = (value - lo) / (hi - lo + self.eps)
        return float(np.clip(normed, 0.0, 1.0))

    def compute(
        self,
        z_t: np.ndarray,
        p_t: np.ndarray,
        history_embeddings: Sequence[np.ndarray],
    ) -> SCDIResult:
        """Compute full SCDI_t in [0, 1] (Eq. 22-24)."""
        d_ctx_raw, d_ins_raw, d_rel_raw = self.compute_raw(z_t, p_t, history_embeddings)

        d_ctx_n = self._normalize_component(d_ctx_raw, "ctx")
        d_ins_n = self._normalize_component(d_ins_raw, "ins")
        d_rel_n = self._normalize_component(d_rel_raw, "rel")

        scdi = self.w_ctx * d_ctx_n + self.w_ins * d_ins_n + self.w_rel * d_rel_n
        scdi = float(np.clip(scdi, 0.0, 1.0))

        return SCDIResult(
            d_ctx_raw=d_ctx_raw,
            d_ins_raw=d_ins_raw,
            d_rel_raw=d_rel_raw,
            d_ctx_norm=d_ctx_n,
            d_ins_norm=d_ins_n,
            d_rel_norm=d_rel_n,
            scdi=scdi,
        )
