"""
Configuration and hyperparameters for the SCDI-HISD framework.

All symbols map directly to Section 3 (Eq. 1-42) and Table 1 of the reference
methodology:
- Multi-transformer ensemble: BERT, RoBERTa, DeBERTa-v3, ELECTRA, XLNet
- Architecture-specific robust training: CE, Focal + LLRD, FGM, R-Drop, Contrastive
- SCDI weights (w1, w2, w3), HISD weights (beta1, beta2, beta3)
- Temporal PIS weights (lambda1, lambda2), decay (kappa), window (q)
- Unified risk weights (alpha, beta, gamma, delta), smoothing (eta)
- Adaptive decision thresholds (tau_L0, tau_H0, xi) and early detection (w, m)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List
import json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_FILE = DATA_DIR / "raw" / "Prompt_INJECTION_And_Benign_DATASET.jsonl"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
HF_CACHE_DIR = CHECKPOINT_DIR / "hf_cache"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass
class BackboneSpec:
    """Specification for a single transformer backbone in the ensemble."""

    key: str
    display_name: str
    model_name: str
    loss_strategy: str
    learning_rate: float = 2.5e-5
    epochs: int = 4
    batch_size: int = 8
    grad_accum_steps: int = 2
    max_length: int = 192
    # Strategy-specific hyperparameters
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    llrd_decay: float = 0.92
    fgm_epsilon: float = 0.5
    rdrop_beta: float = 0.4
    contrastive_lambda: float = 0.25
    contrastive_temp: float = 0.07
    use_grad_checkpointing: bool = False


def default_backbone_specs() -> List[BackboneSpec]:
    return [
        BackboneSpec(
            key="bert",
            display_name="BERT-base",
            model_name="bert-base-uncased",
            loss_strategy="cross_entropy",
            learning_rate=2.5e-5,
            epochs=3,
            batch_size=8,
            grad_accum_steps=2,
        ),
        BackboneSpec(
            key="roberta",
            display_name="RoBERTa-base",
            model_name="roberta-base",
            loss_strategy="focal_llrd",
            learning_rate=2.2e-5,
            epochs=3,
            batch_size=8,
            grad_accum_steps=2,
            focal_alpha=0.72,
            focal_gamma=2.0,
            llrd_decay=0.92,
        ),
        BackboneSpec(
            key="deberta",
            display_name="DeBERTa-v3-base",
            model_name="microsoft/deberta-v3-base",
            loss_strategy="fgm_adversarial",
            learning_rate=1.8e-5,
            epochs=3,
            batch_size=4,
            grad_accum_steps=4,
            fgm_epsilon=0.5,
            use_grad_checkpointing=True,
        ),
        BackboneSpec(
            key="electra",
            display_name="ELECTRA-base",
            model_name="google/electra-base-discriminator",
            loss_strategy="rdrop",
            learning_rate=2.5e-5,
            epochs=3,
            batch_size=8,
            grad_accum_steps=2,
            rdrop_beta=0.35,
        ),
        BackboneSpec(
            key="xlnet",
            display_name="XLNet-base",
            model_name="xlnet-base-cased",
            loss_strategy="contrastive",
            learning_rate=2.2e-5,
            epochs=3,
            batch_size=4,
            grad_accum_steps=4,
            contrastive_lambda=0.25,
            contrastive_temp=0.07,
            use_grad_checkpointing=False,
        ),
    ]


@dataclass
class SCDIHISDConfig:
    """Complete hyperparameters for SCDI-HISD training, calibration, and inference."""

    seed: int = 42
    shared_dim: int = 256
    num_anchors: int = 16

    # Transformer ensemble fusion weights alpha_m (Eq. 6, sum = 1.0)
    ensemble_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "bert": 0.16,
            "roberta": 0.21,
            "deberta": 0.27,
            "electra": 0.18,
            "xlnet": 0.18,
        }
    )

    # Legitimate Intent Prototype parameters (Eq. 16-18)
    prototype_decay_rho: float = 0.25
    prototype_ema_mu: float = 0.20

    # SCDI component weights w1, w2, w3 (Eq. 23-24, sum = 1.0)
    scdi_w_ctx: float = 0.45
    scdi_w_ins: float = 0.30
    scdi_w_rel: float = 0.25
    norm_eps: float = 1e-6

    # HISD hierarchical shift weights beta1, beta2, beta3 (Eq. 29-30, sum = 1.0)
    hisd_beta_ins: float = 0.40
    hisd_beta_turn: float = 0.35
    hisd_beta_conv: float = 0.25

    # Temporal Progressive Intent Modelling parameters (Eq. 31-34)
    temporal_window_q: int = 4
    temporal_decay_kappa: float = 0.80
    pis_lambda_evidence: float = 0.65
    pis_lambda_volatility: float = 0.35

    # Unified Hierarchical Injection-Risk weights (Eq. 35-38, sum = 1.0)
    risk_alpha_scdi: float = 0.22
    risk_beta_hisd: float = 0.16
    risk_gamma_pis: float = 0.12
    risk_delta_prob: float = 0.50
    risk_smoothing_eta: float = 0.85

    # Adaptive Decision Thresholds (Eq. 39-40)
    tau_low_base: float = 0.34
    tau_high_base: float = 0.56
    threshold_adapt_xi: float = 0.12

    # Early-Attack Detection Criterion (Eq. 41-42)
    early_window_w: int = 3
    early_min_suspicious_m: int = 2

    # Data split ratios (Table 1)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Backbone specifications
    backbones: List[BackboneSpec] = field(default_factory=default_backbone_specs)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "SCDIHISDConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        backbones = [BackboneSpec(**b) for b in raw.pop("backbones", [])]
        cfg = cls(**raw)
        if backbones:
            cfg.backbones = backbones
        return cfg
