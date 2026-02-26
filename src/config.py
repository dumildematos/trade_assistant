from dataclasses import dataclass


@dataclass(frozen=True)
class RiskConfig:
    max_risk_per_trade_pct: float = 1.0
    default_reward_to_risk: float = 2.0
    max_portfolio_heat_pct: float = 5.0


@dataclass(frozen=True)
class SignalConfig:
    fast_ema: int = 20
    slow_ema: int = 50
    rsi_window: int = 14
    atr_window: int = 14


DEFAULT_FX_SYMBOL = "EURUSD=X"
HISTORY_LOOKBACK_DAYS = 365
