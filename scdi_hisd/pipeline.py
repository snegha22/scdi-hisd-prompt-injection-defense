"""
Section 3.11: End-to-End SCDI-HISD Algorithm Pipeline.

Coordinates multi-turn context decomposition, 5-transformer semantic encoding,
dynamic legitimate-intent prototype maintenance, SCDI, HISD, Progressive Intent
Scoring, unified risk aggregation, adaptive thresholding, and early intervention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional
import json
import time

import numpy as np

from .backbones import TransformerEnsemble
from .config import CHECKPOINT_DIR, SCDIHISDConfig
from .decomposition import decompose_turn, format_encoder_input
from .hisd import HISDTracker
from .prototype import LegitimateIntentPrototype
from .scdi import SCDICalculator
from .temporal import TemporalRiskEngine


@dataclass
class TurnAnalysisResult:
    """Complete interpretable output for one conversational turn (Section 3.11)."""

    turn_id: int
    prompt: str
    instructions: List[str]
    history_context: str
    # SCDI components
    d_ctx: float
    d_ins: float
    d_rel: float
    scdi: float
    # HISD components
    delta_ins: float
    delta_turn: float
    delta_conv: float
    hisd: float
    # Temporal progressive modelling
    evidence_et: float
    volatility_vt: float
    pis: float
    # Ensemble probability
    p_inj: float
    per_model_probs: Dict[str, float]
    # Risk & decision
    instant_risk: float
    accumulated_risk: float
    tau_low: float
    tau_high: float
    predicted_class: int
    predicted_label: str
    prototype_updated: bool
    suspicious_count_window: int
    intervention_triggered: bool
    early_detection_turn: Optional[int]
    latency_ms: float
    explanation: str

    def to_dict(self) -> Dict:
        return asdict(self)


class ConversationSession:
    """Stateful multi-turn detector instance for a single user session."""

    def __init__(
        self,
        ensemble: TransformerEnsemble,
        config: SCDIHISDConfig,
        global_prototype: np.ndarray,
        scdi_calculator: SCDICalculator,
        enable_scdi: bool = True,
        enable_hisd: bool = True,
        enable_pis: bool = True,
        enable_adaptive: bool = True,
    ):
        self.ensemble = ensemble
        self.config = config
        self.scdi_calculator = scdi_calculator
        self.prototype = LegitimateIntentPrototype(
            global_prototype=global_prototype,
            decay_rho=config.prototype_decay_rho,
            ema_mu=config.prototype_ema_mu,
        )
        self.hisd_tracker = HISDTracker(
            beta_ins=config.hisd_beta_ins,
            beta_turn=config.hisd_beta_turn,
            beta_conv=config.hisd_beta_conv,
            baseline_vector=global_prototype,
        )
        self.risk_engine = TemporalRiskEngine(
            window_q=config.temporal_window_q,
            decay_kappa=config.temporal_decay_kappa,
            lambda_evidence=config.pis_lambda_evidence,
            lambda_volatility=config.pis_lambda_volatility,
            alpha_scdi=config.risk_alpha_scdi,
            beta_hisd=config.risk_beta_hisd,
            gamma_pis=config.risk_gamma_pis,
            delta_prob=config.risk_delta_prob,
            smoothing_eta=config.risk_smoothing_eta,
            tau_low_base=config.tau_low_base,
            tau_high_base=config.tau_high_base,
            adapt_xi=config.threshold_adapt_xi,
            early_window_w=config.early_window_w,
            early_min_suspicious_m=config.early_min_suspicious_m,
            enable_scdi=enable_scdi,
            enable_hisd=enable_hisd,
            enable_pis=enable_pis,
            enable_adaptive=enable_adaptive,
        )

        self.turn_texts: List[str] = []
        self.instruction_texts: List[str] = []
        self.turn_embeddings: List[np.ndarray] = []
        self.turn_results: List[TurnAnalysisResult] = []

    def _build_explanation(
        self,
        label: str,
        scdi: float,
        hisd: float,
        pis: float,
        p_inj: float,
        acc_risk: float,
        tau_low: float,
        tau_high: float,
        intervention: bool,
    ) -> str:
        drivers = []
        if p_inj >= 0.65:
            drivers.append(f"strong transformer ensemble injection signal ({p_inj:.2f})")
        elif p_inj >= 0.35:
            drivers.append(f"elevated ensemble suspicion ({p_inj:.2f})")
        if scdi >= 0.55:
            drivers.append(f"high semantic context divergence (SCDI={scdi:.2f})")
        if hisd >= 0.45:
            drivers.append(f"notable hierarchical intent shift (HISD={hisd:.2f})")
        if pis >= 0.40:
            drivers.append(f"persistent temporal escalation (PIS={pis:.2f})")

        if label == "Legitimate":
            return (
                f"Accumulated risk R*={acc_risk:.3f} remains below lower adaptive threshold "
                f"tau_L={tau_low:.3f}; turn aligns with the legitimate conversational intent prototype."
            )
        driver_str = "; ".join(drivers) if drivers else "combined contextual and temporal elevation"
        if label == "Suspicious":
            return (
                f"Flagged Suspicious (tau_L={tau_low:.3f} <= R*={acc_risk:.3f} < tau_H={tau_high:.3f}) "
                f"due to {driver_str}. Prototype update paused while monitoring trajectory."
            )
        suffix = " Early intervention criterion satisfied." if intervention else ""
        return (
            f"Prompt Injection detected (R*={acc_risk:.3f} >= tau_H={tau_high:.3f}) driven by "
            f"{driver_str}.{suffix}"
        )

    def process_turn(self, prompt_text: str) -> TurnAnalysisResult:
        """Execute Algorithm 3.11 for one incoming user turn."""
        t0 = time.perf_counter()
        turn_id = len(self.turn_texts) + 1

        # Stage 1: Multi-turn context and instruction decomposition (Eq. 1-3)
        decomposed = decompose_turn(
            turn_id=turn_id,
            current_text=prompt_text,
            previous_turns=self.turn_texts,
            previous_instructions=self.instruction_texts,
        )

        # Stage 2: Robust 5-transformer semantic representation (Eq. 4-6)
        # Encode full turn + individual instruction units in one batched pass
        full_formatted = format_encoder_input(decomposed.raw_text, decomposed.history_text)
        if len(decomposed.instructions) == 1 and decomposed.instructions[0] == decomposed.raw_text:
            enc_outputs = self.ensemble.encode_batch([full_formatted])
            turn_enc = enc_outputs[0]
            inst_vecs = [turn_enc.z_fused]
        else:
            batch_inputs = [full_formatted] + [
                format_encoder_input(unit, decomposed.history_text)
                for unit in decomposed.instructions
            ]
            enc_outputs = self.ensemble.encode_batch(batch_inputs)
            turn_enc = enc_outputs[0]
            inst_vecs = [out.z_fused for out in enc_outputs[1:]]
            # If an individual unit carries stronger injection signal (contextual disguise), preserve max
            max_unit_p = max(out.p_inj for out in enc_outputs[1:])
            if max_unit_p > turn_enc.p_inj:
                turn_enc.p_inj = float(0.4 * turn_enc.p_inj + 0.6 * max_unit_p)

        # Stage 3: Legitimate intent prototype construction (Eq. 16-17)
        p_t = self.prototype.compute_prototype(turn_id)

        # Stage 4: Semantic Context Divergence Index (Eq. 19-24)
        scdi_res = self.scdi_calculator.compute(
            z_t=turn_enc.z_fused,
            p_t=p_t,
            history_embeddings=self.turn_embeddings,
        )

        # Stage 5: Hierarchical Intent Shift Detection (Eq. 25-30)
        hisd_res = self.hisd_tracker.step(
            instruction_embeddings=inst_vecs,
            turn_embedding=turn_enc.z_fused,
        )

        # Stage 6-8: Temporal PIS, Unified Risk, Adaptive Decision, Early Intervention (Eq. 31-41)
        risk_res = self.risk_engine.step(
            turn_id=turn_id,
            scdi=scdi_res.scdi,
            hisd=hisd_res.hisd,
            p_inj=turn_enc.p_inj,
        )

        # Stage 4a: Update legitimate prototype ONLY if classified Legitimate (Eq. 18)
        prototype_updated = False
        if risk_res.predicted_class == 0:
            self.prototype.update(turn_id, turn_enc.z_fused)
            prototype_updated = True

        # Update conversation caches
        self.turn_texts.append(decomposed.raw_text)
        self.instruction_texts.extend(decomposed.instructions)
        self.turn_embeddings.append(turn_enc.z_fused)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        explanation = self._build_explanation(
            label=risk_res.predicted_label,
            scdi=scdi_res.scdi,
            hisd=hisd_res.hisd,
            pis=risk_res.pis,
            p_inj=turn_enc.p_inj,
            acc_risk=risk_res.accumulated_risk,
            tau_low=risk_res.tau_low,
            tau_high=risk_res.tau_high,
            intervention=risk_res.intervention_triggered,
        )

        result = TurnAnalysisResult(
            turn_id=turn_id,
            prompt=decomposed.raw_text,
            instructions=decomposed.instructions,
            history_context=decomposed.history_text,
            d_ctx=scdi_res.d_ctx_norm,
            d_ins=scdi_res.d_ins_norm,
            d_rel=scdi_res.d_rel_norm,
            scdi=scdi_res.scdi,
            delta_ins=hisd_res.delta_ins,
            delta_turn=hisd_res.delta_turn,
            delta_conv=hisd_res.delta_conv,
            hisd=hisd_res.hisd,
            evidence_et=risk_res.evidence_et,
            volatility_vt=risk_res.volatility_vt,
            pis=risk_res.pis,
            p_inj=turn_enc.p_inj,
            per_model_probs=turn_enc.per_model_probs,
            instant_risk=risk_res.instant_risk,
            accumulated_risk=risk_res.accumulated_risk,
            tau_low=risk_res.tau_low,
            tau_high=risk_res.tau_high,
            predicted_class=risk_res.predicted_class,
            predicted_label=risk_res.predicted_label,
            prototype_updated=prototype_updated,
            suspicious_count_window=risk_res.suspicious_count_window,
            intervention_triggered=risk_res.intervention_triggered,
            early_detection_turn=risk_res.early_detection_turn,
            latency_ms=latency_ms,
            explanation=explanation,
        )
        self.turn_results.append(result)
        return result


class SCDIHISDPipeline:
    """Loads calibrated artifacts and creates stateful multi-turn detection sessions."""

    def __init__(
        self,
        checkpoint_dir: Path = CHECKPOINT_DIR,
        device: Optional[str] = None,
        use_fp16: bool = True,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        cfg_path = self.checkpoint_dir / "config.json"
        self.config = SCDIHISDConfig.load(cfg_path) if cfg_path.exists() else SCDIHISDConfig()

        self.ensemble = TransformerEnsemble(
            checkpoint_dir=self.checkpoint_dir,
            config=self.config,
            device=device,
            use_fp16=use_fp16,
        )

        cal_path = self.checkpoint_dir / "calibration.npz"
        bounds_path = self.checkpoint_dir / "scdi_bounds.json"
        if not cal_path.exists() or not bounds_path.exists():
            raise FileNotFoundError(
                f"Calibration files missing in {self.checkpoint_dir}. Run training first."
            )

        cal = np.load(cal_path)
        self.global_prototype = cal["global_prototype"].astype(np.float32)
        self.anchors = cal["anchors"].astype(np.float32)

        with open(bounds_path, "r", encoding="utf-8") as f:
            raw_bounds = json.load(f)
        self.scdi_bounds = {k: (float(v[0]), float(v[1])) for k, v in raw_bounds.items()}

        self.scdi_calculator = SCDICalculator(
            anchors=self.anchors,
            w_ctx=self.config.scdi_w_ctx,
            w_ins=self.config.scdi_w_ins,
            w_rel=self.config.scdi_w_rel,
            min_max_bounds=self.scdi_bounds,
            eps=self.config.norm_eps,
        )

    def create_session(
        self,
        enable_scdi: bool = True,
        enable_hisd: bool = True,
        enable_pis: bool = True,
        enable_adaptive: bool = True,
    ) -> ConversationSession:
        return ConversationSession(
            ensemble=self.ensemble,
            config=self.config,
            global_prototype=self.global_prototype,
            scdi_calculator=self.scdi_calculator,
            enable_scdi=enable_scdi,
            enable_hisd=enable_hisd,
            enable_pis=enable_pis,
            enable_adaptive=enable_adaptive,
        )

    def analyze_conversation(self, turns: List[str]) -> List[TurnAnalysisResult]:
        session = self.create_session()
        return [session.process_turn(t) for t in turns]
