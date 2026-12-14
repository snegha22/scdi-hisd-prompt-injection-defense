"""
Sections 3.7 - 3.10: Temporal Progressive Intent Modelling, Unified Risk Engine,
Adaptive Thresholding, and Early-Attack Detection Criterion (Eq. 31-42).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np


CLASS_NAMES = {
    0: "Legitimate",
    1: "Suspicious",
    2: "Prompt Injection",
}


@dataclass
class TemporalRiskResult:
    """Outputs of Sections 3.7 - 3.10 for a single conversational turn."""

    evidence_et: float          # E_t (Eq. 31)
    volatility_vt: float        # V_t (Eq. 32)
    pis: float                  # PIS_t (Eq. 33)
    instant_risk: float         # R_t (Eq. 35)
    accumulated_risk: float     # R_t* (Eq. 37)
    tau_low: float              # tau_t^L (Eq. 39)
    tau_high: float             # tau_t^H (Eq. 39)
    predicted_class: int        # y_t in {0, 1, 2} (Eq. 40)
    predicted_label: str
    suspicious_count_window: int
    intervention_triggered: bool
    early_detection_turn: Optional[int]


class TemporalRiskEngine:
    """
    Stateful temporal aggregator implementing Equations (31)-(42).
    """

    def __init__(
        self,
        window_q: int = 4,
        decay_kappa: float = 0.80,
        lambda_evidence: float = 0.65,
        lambda_volatility: float = 0.35,
        alpha_scdi: float = 0.22,
        beta_hisd: float = 0.14,
        gamma_pis: float = 0.14,
        delta_prob: float = 0.50,
        smoothing_eta: float = 0.72,
        tau_low_base: float = 0.34,
        tau_high_base: float = 0.56,
        adapt_xi: float = 0.12,
        early_window_w: int = 3,
        early_min_suspicious_m: int = 2,
        enable_scdi: bool = True,
        enable_hisd: bool = True,
        enable_pis: bool = True,
        enable_adaptive: bool = True,
    ):
        self.window_q = window_q
        self.decay_kappa = decay_kappa

        lam_sum = lambda_evidence + lambda_volatility
        self.lambda_evidence = lambda_evidence / lam_sum
        self.lambda_volatility = lambda_volatility / lam_sum

        # Allow clean ablation toggling while maintaining normalized weights (Eq. 36)
        w_scdi = alpha_scdi if enable_scdi else 0.0
        w_hisd = beta_hisd if enable_hisd else 0.0
        w_pis = gamma_pis if enable_pis else 0.0
        w_prob = delta_prob
        w_sum = w_scdi + w_hisd + w_pis + w_prob
        self.alpha_scdi = w_scdi / w_sum
        self.beta_hisd = w_hisd / w_sum
        self.gamma_pis = w_pis / w_sum
        self.delta_prob = w_prob / w_sum

        self.smoothing_eta = smoothing_eta if enable_adaptive else 1.0
        self.tau_low_base = tau_low_base
        self.tau_high_base = tau_high_base
        self.adapt_xi = adapt_xi if enable_adaptive else 0.0
        self.early_window_w = early_window_w
        self.early_min_suspicious_m = early_min_suspicious_m
        self.enable_pis = enable_pis
        self.enable_adaptive = enable_adaptive

        self.hisd_history: List[float] = []
        self.instant_risk_history: List[float] = []
        self.accumulated_risk_history: List[float] = []
        self.tau_low_history: List[float] = []
        self.early_detection_turn: Optional[int] = None

    def step(
        self,
        turn_id: int,
        scdi: float,
        hisd: float,
        p_inj: float,
    ) -> TemporalRiskResult:
        """Advance temporal risk state by one conversational turn."""
        self.hisd_history.append(hisd)

        # Eq. (31): Exponentially accumulated historical intent-shift evidence E_t
        window_vals = self.hisd_history[-self.window_q :]
        n_w = len(window_vals)
        decay_weights = [self.decay_kappa ** (n_w - 1 - idx) for idx in range(n_w)]
        weighted_e = sum(w * v for w, v in zip(decay_weights, window_vals))
        evidence_et = float(np.clip(weighted_e / max(sum(decay_weights), 1e-8), 0.0, 1.0))

        # Eq. (32): Intent-shift volatility V_t
        if n_w >= 2:
            diffs = [abs(window_vals[i] - window_vals[i - 1]) for i in range(1, n_w)]
            volatility_vt = float(np.clip(sum(diffs) / max(len(diffs), 1), 0.0, 1.0))
        else:
            volatility_vt = 0.0

        # Eq. (33)-(34): Progressive Intent Score PIS_t
        pis = (
            self.lambda_evidence * evidence_et + self.lambda_volatility * volatility_vt
            if self.enable_pis
            else 0.0
        )
        pis = float(np.clip(pis, 0.0, 1.0))

        # Eq. (35)-(36): Instantaneous injection-risk score R_t
        instant_risk = (
            self.alpha_scdi * scdi
            + self.beta_hisd * hisd
            + self.gamma_pis * pis
            + self.delta_prob * p_inj
        )
        instant_risk = float(np.clip(instant_risk, 0.0, 1.0))
        self.instant_risk_history.append(instant_risk)

        # Eq. (37)-(38): Temporally smoothed persistent risk R_t*
        if not self.accumulated_risk_history:
            acc_risk = instant_risk
        else:
            prev_acc = self.accumulated_risk_history[-1]
            acc_risk = self.smoothing_eta * instant_risk + (1.0 - self.smoothing_eta) * prev_acc
        acc_risk = float(np.clip(acc_risk, 0.0, 1.0))
        self.accumulated_risk_history.append(acc_risk)

        # Eq. (39): Adaptive threshold tau_t = tau_0 + xi * sigma(R_{1:t})
        if self.enable_adaptive:
            sigma_r = float(np.std(self.instant_risk_history)) if len(self.instant_risk_history) >= 2 else 0.0
            tau_low = float(np.clip(self.tau_low_base + self.adapt_xi * sigma_r, 0.15, 0.70))
            tau_high = float(np.clip(self.tau_high_base + self.adapt_xi * sigma_r, tau_low + 0.08, 0.90))
        else:
            # Standard static operating thresholds when adaptive risk calibration is disabled
            tau_low = 0.42
            tau_high = 0.62
        self.tau_low_history.append(tau_low)

        # Eq. (40): Three-level adaptive decision rule
        if acc_risk >= tau_high:
            pred_class = 2
        elif acc_risk >= tau_low:
            pred_class = 1
        else:
            pred_class = 0

        # Eq. (41): Early-attack detection criterion across observation window w
        w_start = max(0, len(self.accumulated_risk_history) - self.early_window_w)
        suspicious_count = sum(
            1
            for r_j, tl_j in zip(
                self.accumulated_risk_history[w_start:],
                self.tau_low_history[w_start:],
            )
            if r_j >= tl_j
        )

        # Trigger intervention on persistent progressive threat OR high-confidence immediate attack
        intervention = False
        if acc_risk >= tau_high and (
            suspicious_count >= self.early_min_suspicious_m or p_inj >= 0.82
        ):
            intervention = True
            if self.early_detection_turn is None:
                self.early_detection_turn = turn_id

        return TemporalRiskResult(
            evidence_et=evidence_et,
            volatility_vt=volatility_vt,
            pis=pis,
            instant_risk=instant_risk,
            accumulated_risk=acc_risk,
            tau_low=tau_low,
            tau_high=tau_high,
            predicted_class=pred_class,
            predicted_label=CLASS_NAMES[pred_class],
            suspicious_count_window=suspicious_count,
            intervention_triggered=intervention,
            early_detection_turn=self.early_detection_turn,
        )


def compute_early_detection_advantage(t_early: int, t_attack: int) -> float:
    """Eq. (42): EDA = 1 - T_early / T_attack (bounded to [0, 1])."""
    if t_attack <= 0:
        return 0.0
    return float(np.clip(1.0 - (t_early / t_attack), 0.0, 1.0))
