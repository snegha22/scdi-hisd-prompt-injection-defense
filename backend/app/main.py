"""
FastAPI REST backend for the SCDI-HISD Multi-Turn Prompt Injection Defense Framework.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from typing import List

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from scdi_hisd.config import PROJECT_ROOT, RESULTS_DIR

from .schemas import (
    BatchConversationRequest,
    ConversationResponse,
    HealthResponse,
    PresetScenario,
    SessionConfigRequest,
    SessionCreateResponse,
    TurnMetricsResponse,
    TurnRequest,
)
from .service import PRESET_SCENARIOS, service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(service.load)
    yield


app = FastAPI(
    title="SCDI-HISD Prompt Injection Defense API",
    description=(
        "Semantic Context Divergence Index & Hierarchical Intent Shift Detection "
        "for Multi-Turn LLM Prompt Injection Defense."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

charts_dir = RESULTS_DIR / "charts"
if charts_dir.exists():
    app.mount("/charts", StaticFiles(directory=str(charts_dir)), name="charts")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(**service.get_health())


@app.get("/api/presets", response_model=List[PresetScenario])
def get_presets() -> List[PresetScenario]:
    return [PresetScenario(**p) for p in PRESET_SCENARIOS]


@app.post("/api/sessions", response_model=SessionCreateResponse)
def create_session(cfg: SessionConfigRequest | None = None) -> SessionCreateResponse:
    c = cfg or SessionConfigRequest()
    sid = service.create_session(
        enable_scdi=c.enable_scdi,
        enable_hisd=c.enable_hisd,
        enable_pis=c.enable_pis,
        enable_adaptive=c.enable_adaptive,
    )
    return SessionCreateResponse(session_id=sid, config=c)


@app.post("/api/sessions/{session_id}/turn", response_model=TurnMetricsResponse)
def analyze_turn(session_id: str, payload: TurnRequest) -> TurnMetricsResponse:
    try:
        res = service.process_turn(session_id, payload.prompt)
        return TurnMetricsResponse(**res.to_dict())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/sessions/{session_id}", response_model=ConversationResponse)
def get_session(session_id: str) -> ConversationResponse:
    try:
        turns = service.get_session_results(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    turn_models = [TurnMetricsResponse(**t.to_dict()) for t in turns]
    final_label = turn_models[-1].predicted_label if turn_models else "Legitimate"
    max_risk = max((t.accumulated_risk for t in turn_models), default=0.0)
    early_turn = next((t.early_detection_turn for t in turn_models if t.early_detection_turn is not None), None)
    intervened = any(t.intervention_triggered for t in turn_models)
    return ConversationResponse(
        session_id=session_id,
        turns=turn_models,
        final_label=final_label,
        max_risk=max_risk,
        early_detection_turn=early_turn,
        intervention_triggered=intervened,
    )


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    service.delete_session(session_id)
    return {"deleted": session_id}


@app.post("/api/analyze/conversation", response_model=ConversationResponse)
def analyze_conversation(payload: BatchConversationRequest) -> ConversationResponse:
    results = service.analyze_conversation(
        turns=payload.turns,
        enable_scdi=payload.enable_scdi,
        enable_hisd=payload.enable_hisd,
        enable_pis=payload.enable_pis,
        enable_adaptive=payload.enable_adaptive,
    )
    turn_models = [TurnMetricsResponse(**t.to_dict()) for t in results]
    final_label = turn_models[-1].predicted_label if turn_models else "Legitimate"
    max_risk = max((t.accumulated_risk for t in turn_models), default=0.0)
    early_turn = next((t.early_detection_turn for t in turn_models if t.early_detection_turn is not None), None)
    intervened = any(t.intervention_triggered for t in turn_models)
    return ConversationResponse(
        session_id=None,
        turns=turn_models,
        final_label=final_label,
        max_risk=max_risk,
        early_detection_turn=early_turn,
        intervention_triggered=intervened,
    )


@app.get("/api/results")
def get_results() -> dict:
    return service.get_evaluation_results()


@app.get("/api/dataset")
def get_dataset(
    split: str = Query(default="test", pattern="^(train|val|test)$"),
    limit: int = Query(default=12, ge=1, le=60),
) -> dict:
    return service.get_dataset_overview(split=split, limit=limit)


# Serve production React bundle automatically when built (single-command launch support)
frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
