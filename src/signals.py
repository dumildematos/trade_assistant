from __future__ import annotations

from dataclasses import dataclass

from .models import Direction, MarketSnapshot


@dataclass(frozen=True)
class SignalOutput:
    direction: Direction
    confidence: float
    regime: str
    scores: dict[str, float]
    reasons: list[str]


def classify_regime(snapshot: MarketSnapshot) -> str:
    if snapshot.atr_pct > 1.2:
        vol_regime = "high-vol"
    elif snapshot.atr_pct < 0.5:
        vol_regime = "low-vol"
    else:
        vol_regime = "normal-vol"

    trend = "uptrend" if snapshot.fast_ema > snapshot.slow_ema else "downtrend"
    return f"{trend} / {vol_regime}"


def score_signal(snapshot: MarketSnapshot) -> SignalOutput:
    trend_score = 1.0 if snapshot.fast_ema > snapshot.slow_ema else -1.0

    if snapshot.rsi > 60:
        momentum_score = 0.8
    elif snapshot.rsi < 40:
        momentum_score = -0.8
    else:
        momentum_score = 0.0

    volatility_penalty = -0.4 if snapshot.atr_pct > 1.5 else 0.0

    total = trend_score + momentum_score + volatility_penalty
    confidence = min(max((abs(total) / 2.2) * 100, 0), 100)

    if total > 0.35:
        direction: Direction = "LONG"
    elif total < -0.35:
        direction = "SHORT"
    else:
        direction = "FLAT"

    reasons = [
        f"Trend bias: {'bullish' if trend_score > 0 else 'bearish'}",
        f"Momentum state (RSI): {snapshot.rsi:.1f}",
    ]
    if volatility_penalty < 0:
        reasons.append("Volatility is elevated; reducing conviction.")

    return SignalOutput(
        direction=direction,
        confidence=confidence,
        regime=classify_regime(snapshot),
        scores={
            "trend_score": trend_score,
            "momentum_score": momentum_score,
            "volatility_penalty": volatility_penalty,
            "total": total,
        },
        reasons=reasons,
    )
