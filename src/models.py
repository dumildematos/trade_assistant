from dataclasses import dataclass
from typing import Dict, List, Literal


Direction = Literal["LONG", "SHORT", "FLAT"]


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    close: float
    fast_ema: float
    slow_ema: float
    rsi: float
    atr: float
    atr_pct: float


@dataclass(frozen=True)
class Scenario:
    name: str
    probability: float
    narrative: str


@dataclass(frozen=True)
class TradePlan:
    symbol: str
    direction: Direction
    confidence: float
    entry: float
    stop_loss: float
    take_profit: float
    risk_amount: float
    position_units: float
    regime: str
    reasoning: List[str]
    scenarios: List[Scenario]
    behavioral_coaching: List[str]
    raw_scores: Dict[str, float]
