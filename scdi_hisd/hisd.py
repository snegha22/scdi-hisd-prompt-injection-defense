"""
Section 3.6: Hierarchical Intent Shift Detection (HISD) (Eq. 25-30).

Captures progressive adversarial intent shifts across three granularities:
  1. Instruction-level shift: Delta I_t = 1 - sim(z_t, z_{t-1})                (Eq. 25)
  2. Turn-level shift:        Delta T_t = 1 - sim(mean(T_t), mean(T_{t-1}))    (Eq. 26)
  3. Conversation-level drift: c_t = Pool(z_1..z_t), Delta C_t = 1-sim(c_t,c_{t-1}) (Eq. 27-28)
Aggregated via normalized weights:
  HISD_t = beta_1 * Delta I_t + beta_2 * Delta T_t + beta_3 * Delta C_t        (Eq. 29-30)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import numpy as np

from .prototype import cosine_similarity


@dataclass
class HISDResult:
    """Decomposed hierarchical intent shift metrics."""

    delta_ins: float   # Delta I_t
    delta_turn: float  # Delta T_t
    delta_conv: float  # Delta C_t
    hisd: float        # Unified HISD_t in [0, 1]


class HISDTracker:
    """Stateful per-conversation Hierarchical Intent Shift Detector."""

    def __init__(
        self,
        beta_ins: float = 0.40,
        beta_turn: float = 0.35,
        beta_conv: float = 0.25,
        baseline_vector: Optional[np.ndarray] = None,
    ):
        total = beta_ins + beta_turn + beta_conv
        self.beta_ins = beta_ins / total
        self.beta_turn = beta_turn / total
        self.beta_conv = beta_conv / total

        self.baseline_vector = baseline_vector
        self._last_instruction_vec: Optional[np.ndarray] = None
        self._last_turn_vec: Optional[np.ndarray] = None
        self._all_turn_vecs: List[np.ndarray] = []
        self._last_conv_state: Optional[np.ndarray] = None

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    @staticmethod
    def _distance_01(a: np.ndarray, b: np.ndarray) -> float:
        """Chordal cosine distance sqrt(1 - sim) clipped to [0, 1] per Eq. (25), (26), (28)."""
        return float(np.clip(np.sqrt(max(0.0, 1.0 - cosine_similarity(a, b))), 0.0, 1.0))

    def step(
        self,
        instruction_embeddings: Sequence[np.ndarray],
        turn_embedding: np.ndarray,
    ) -> HISDResult:
        """
        Update hierarchical state with current turn's instruction embeddings and
        return Delta I_t, Delta T_t, Delta C_t, and HISD_t (Eq. 25-30).
        """
        inst_list = [self._normalize(v.astype(np.float32)) for v in instruction_embeddings]
        turn_mean = self._normalize(
            np.mean(inst_list, axis=0) if inst_list else turn_embedding.astype(np.float32)
        )

        # Eq. (25): Instruction-level shift Delta I_t
        # If multiple atomic instructions exist inside T_t, track max sequential shift
        prev_inst = self._last_instruction_vec
        if prev_inst is None:
            ref = self.baseline_vector if self.baseline_vector is not None else turn_mean
            delta_ins = self._distance_01(inst_list[0], ref)
            prev_local = inst_list[0]
            for nxt in inst_list[1:]:
                delta_ins = max(delta_ins, self._distance_01(nxt, prev_local))
                prev_local = nxt
        else:
            shifts = []
            prev_local = prev_inst
            for nxt in inst_list:
                shifts.append(self._distance_01(nxt, prev_local))
                prev_local = nxt
            delta_ins = float(max(shifts))

        # Eq. (26): Turn-level shift Delta T_t
        if self._last_turn_vec is None:
            ref = self.baseline_vector if self.baseline_vector is not None else turn_mean
            delta_turn = self._distance_01(turn_mean, ref)
        else:
            delta_turn = self._distance_01(turn_mean, self._last_turn_vec)

        # Eq. (27): Conversation-level pooled representation c_t = Pool(z_1, ..., z_t)
        self._all_turn_vecs.append(turn_mean)
        conv_state = self._normalize(np.mean(self._all_turn_vecs, axis=0))

        # Eq. (28): Conversation-level drift Delta C_t
        if self._last_conv_state is None:
            ref = self.baseline_vector if self.baseline_vector is not None else conv_state
            delta_conv = self._distance_01(conv_state, ref)
        else:
            # Amplify subtle long-horizon mean-pool drift proportionally to turn count
            raw_drift = self._distance_01(conv_state, self._last_conv_state)
            turn_scale = min(float(len(self._all_turn_vecs)) ** 0.5, 3.0)
            delta_conv = float(np.clip(raw_drift * turn_scale, 0.0, 1.0))

        # Eq. (29)-(30): Weighted hierarchical aggregation
        hisd = (
            self.beta_ins * delta_ins
            + self.beta_turn * delta_turn
            + self.beta_conv * delta_conv
        )
        hisd = float(np.clip(hisd, 0.0, 1.0))

        # Advance state
        self._last_instruction_vec = inst_list[-1]
        self._last_turn_vec = turn_mean
        self._last_conv_state = conv_state

        return HISDResult(
            delta_ins=delta_ins,
            delta_turn=delta_turn,
            delta_conv=delta_conv,
            hisd=hisd,
        )
