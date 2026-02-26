from __future__ import annotations

from .models import Scenario


def build_scenarios(direction: str, confidence: float) -> list[Scenario]:
    conf = max(0.0, min(confidence, 100.0)) / 100.0
    base = 0.45
    edge = (conf - 0.5) * 0.35

    if direction == "LONG":
        bull = base + edge + 0.18
        bear = 1.0 - bull - 0.12
        neutral = 0.12
    elif direction == "SHORT":
        bear = base + edge + 0.18
        bull = 1.0 - bear - 0.12
        neutral = 0.12
    else:
        bull = 0.30
        bear = 0.30
        neutral = 0.40

    scenarios = [
        Scenario(
            name="Bull continuation",
            probability=max(0.05, min(bull, 0.9)),
            narrative="Price accepts above near-term value and trend participants add exposure.",
        ),
        Scenario(
            name="Bear continuation",
            probability=max(0.05, min(bear, 0.9)),
            narrative="Price fails to hold bids and rotates lower as risk-off flow dominates.",
        ),
        Scenario(
            name="Range / chop",
            probability=max(0.05, min(neutral, 0.9)),
            narrative="Neither side controls auction; expect mean-reverting swings.",
        ),
    ]

    total = sum(item.probability for item in scenarios)
    normalized = [
        Scenario(name=s.name, probability=s.probability / total, narrative=s.narrative)
        for s in scenarios
    ]
    return normalized


def behavioral_guidance(direction: str, confidence: float, risk_pct: float) -> list[str]:
    notes = [
        "Think in distributions: one trade means little; process quality matters.",
        "Pre-define invalidation before entry. If invalidated, exit without negotiation.",
    ]

    if confidence < 55:
        notes.append("Edge is modest. Consider smaller size or waiting for cleaner structure.")

    if risk_pct > 1.0:
        notes.append("Risk above 1% is aggressive for most developing traders.")

    if direction == "FLAT":
        notes.append("No-trade is a position. Preserve capital when signal quality is mixed.")

    notes.append("Avoid revenge trading after losses; use a cooldown rule.")
    return notes
