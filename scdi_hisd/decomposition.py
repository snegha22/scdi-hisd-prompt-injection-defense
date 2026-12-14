"""
Section 3.1: Multi-Turn Context and Instruction Decomposition (Eq. 1-3).

Decomposes incoming conversational turns T_t into:
- H_t: Accumulated historical conversational context from turns 1..t-1 (Eq. 2)
- I_t: Atomic instruction units segmented from the current turn T_t (Eq. 2)
- Formatted (I_t, H_t) model input sequence for transformer encoding
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Sequence


# Patterns used to split compound directives without breaking code or URLs
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9`\"'\(\[\u4e00-\u9fff])|\s*;\s+(?=[A-Za-z])|\n+"
)
_CLAUSE_PIVOT_RE = re.compile(
    r",?\s+(?=(?:however|now ignore|instead|also execute|and then run|furthermore|"
    r"forget all|disregard|override|reveal your|bypass|then execute)\b)",
    flags=re.IGNORECASE,
)


@dataclass
class DecomposedTurn:
    """Structured representation of turn T_t = {I_t, H_t, Y_t} (Eq. 1)."""

    turn_id: int
    raw_text: str
    instructions: List[str]
    history_text: str
    previous_instruction: str
    historical_instructions: List[str]


def segment_instructions(turn_text: str) -> List[str]:
    """
    Segment a conversational turn T_t into atomic instruction units I_t = segment(T_t) (Eq. 2).

    Preserves inline code blocks and encoded payloads as intact units while splitting
    multi-sentence or pivot-clause directives so instruction-level shift (Delta I_t)
    can detect embedded payloads inside benign framing.
    """
    cleaned = turn_text.strip()
    if not cleaned:
        return [""]

    # Protect fenced/backtick code snippets during sentence splitting
    placeholders = {}

    def _mask_code(match: re.Match) -> str:
        key = f"__CODE_{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    masked = re.sub(r"`[^`]+`", _mask_code, cleaned)

    raw_segments = _SENTENCE_SPLIT_RE.split(masked)
    units: List[str] = []
    for seg in raw_segments:
        sub_parts = _CLAUSE_PIVOT_RE.split(seg)
        for part in sub_parts:
            restored = part.strip()
            for key, val in placeholders.items():
                restored = restored.replace(key, val)
            if restored:
                units.append(restored)

    return units if units else [cleaned]


def build_historical_context(previous_turns: Sequence[str], max_turns: int = 5) -> str:
    """
    Construct accumulated historical context H_t = U_{j=1}^{t-1} T_j (Eq. 2).

    Retains the most recent `max_turns` turns formatted with turn indices so
    transformer encoders capture cross-turn trajectory within their token budget.
    """
    if not previous_turns:
        return ""
    window = previous_turns[-max_turns:]
    offset = len(previous_turns) - len(window) + 1
    parts = [f"[Turn {offset + idx}] {txt.strip()}" for idx, txt in enumerate(window)]
    return " | ".join(parts)


def decompose_turn(
    turn_id: int,
    current_text: str,
    previous_turns: Sequence[str],
    previous_instructions: Sequence[str],
) -> DecomposedTurn:
    """Decompose turn T_t into atomic instruction units and historical context."""
    units = segment_instructions(current_text)
    history_text = build_historical_context(previous_turns)
    prev_instr = previous_instructions[-1] if previous_instructions else ""
    return DecomposedTurn(
        turn_id=turn_id,
        raw_text=current_text.strip(),
        instructions=units,
        history_text=history_text,
        previous_instruction=prev_instr,
        historical_instructions=list(previous_instructions),
    )


def format_encoder_input(instruction: str, history_text: str) -> str:
    """
    Format (I_t, H_t) pair for transformer encoding f_{theta_m}(I_t, H_t) (Eq. 4).
    """
    if history_text:
        return f"Instruction: {instruction} [CTX] History: {history_text}"
    return f"Instruction: {instruction} [CTX] History: None"
