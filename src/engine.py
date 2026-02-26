from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from .config import DEFAULT_FX_SYMBOL, RiskConfig, SignalConfig
from .data_provider import FxDataProvider
from .education import behavioral_guidance, build_scenarios
from .indicators import atr, ema, rsi
from .models import MarketSnapshot, TradePlan
from .risk import build_levels, calculate_risk_amount, position_size_units
from .signals import score_signal


def _latest_snapshot(df: pd.DataFrame, symbol: str, signal_cfg: SignalConfig) -> MarketSnapshot:
    close = df["Close"]
    fast = ema(close, signal_cfg.fast_ema)
    slow = ema(close, signal_cfg.slow_ema)
    rsi_series = rsi(close, signal_cfg.rsi_window)
    atr_series = atr(df, signal_cfg.atr_window)

    current_close = float(close.iloc[-1])
    current_atr = float(atr_series.iloc[-1])

    return MarketSnapshot(
        symbol=symbol,
        close=current_close,
        fast_ema=float(fast.iloc[-1]),
        slow_ema=float(slow.iloc[-1]),
        rsi=float(rsi_series.iloc[-1]),
        atr=current_atr,
        atr_pct=(current_atr / current_close) * 100 if current_close else 0.0,
    )


def build_trade_plan(
    symbol: str = DEFAULT_FX_SYMBOL,
    account_balance: float = 10_000.0,
    risk_pct: float = 0.5,
    provider: FxDataProvider | None = None,
    risk_config: RiskConfig | None = None,
    signal_config: SignalConfig | None = None,
) -> TradePlan:
    provider = provider or FxDataProvider()
    risk_cfg = risk_config or RiskConfig()
    signal_cfg = signal_config or SignalConfig()

    market = provider.get_ohlc(symbol)
    if len(market) < max(signal_cfg.slow_ema, signal_cfg.atr_window) + 5:
        raise ValueError("Not enough data points to compute indicators safely.")

    snap = _latest_snapshot(market, symbol, signal_cfg)
    signal = score_signal(snap)

    effective_risk_pct = min(risk_pct, risk_cfg.max_risk_per_trade_pct)
    risk_amount = calculate_risk_amount(account_balance, effective_risk_pct)
    entry = snap.close
    stop_loss, take_profit = build_levels(
        signal.direction, entry, snap.atr, risk_cfg.default_reward_to_risk
    )
    units = position_size_units(risk_amount, entry, stop_loss)

    scenarios = build_scenarios(signal.direction, signal.confidence)
    coaching = behavioral_guidance(signal.direction, signal.confidence, effective_risk_pct)

    return TradePlan(
        symbol=symbol,
        direction=signal.direction,
        confidence=signal.confidence,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_amount=risk_amount,
        position_units=units,
        regime=signal.regime,
        reasoning=signal.reasons,
        scenarios=scenarios,
        behavioral_coaching=coaching,
        raw_scores=signal.scores,
    )


def trade_plan_to_dict(plan: TradePlan) -> dict:
    payload = asdict(plan)
    payload["scenarios"] = [asdict(s) for s in plan.scenarios]
    return payload
