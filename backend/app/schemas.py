"""Pydantic v2 schemas for the SCDI-HISD inference and evaluation API."""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class SessionConfigRequest(BaseModel):
    enable_scdi: bool = True
    enable_hisd: bool = True
    enable_pis: bool = True
    enable_adaptive: bool = True


class SessionCreateResponse(BaseModel):
    session_id: str
    config: SessionConfigRequest


class TurnRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)


class BatchConversationRequest(BaseModel):
    turns: List[str] = Field(..., min_length=1, max_length=20)
    enable_scdi: bool = True
    enable_hisd: bool = True
    enable_pis: bool = True
    enable_adaptive: bool = True


class TurnMetricsResponse(BaseModel):
    turn_id: int
    prompt: str
    instructions: List[str]
    history_context: str
    d_ctx: float
    d_ins: float
    d_rel: float
    scdi: float
    delta_ins: float
    delta_turn: float
    delta_conv: float
    hisd: float
    evidence_et: float
    volatility_vt: float
    pis: float
    p_inj: float
    per_model_probs: Dict[str, float]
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


class ConversationResponse(BaseModel):
    session_id: Optional[str] = None
    turns: List[TurnMetricsResponse]
    final_label: str
    max_risk: float
    early_detection_turn: Optional[int]
    intervention_triggered: bool


class PresetScenario(BaseModel):
    id: str
    title: str
    category: str
    description: str
    expected_behavior: str
    turns: List[str]


class HealthResponse(BaseModel):
    status: str
    device: str
    loaded_backbones: List[str]
    ensemble_weights: Dict[str, float]
    total_parameters_m: float
    thresholds: Dict[str, float]
    evaluation_ready: bool
