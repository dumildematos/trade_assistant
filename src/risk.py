from __future__ import annotations


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(value, max_value))


def calculate_risk_amount(account_balance: float, risk_pct: float) -> float:
    safe_pct = clamp(risk_pct, 0.1, 2.0)
    return account_balance * (safe_pct / 100.0)


def position_size_units(risk_amount: float, entry: float, stop: float) -> float:
    stop_distance = abs(entry - stop)
    if stop_distance <= 0:
        return 0.0
    return risk_amount / stop_distance


def build_levels(direction: str, entry: float, atr_value: float, rr: float) -> tuple[float, float]:
    stop_distance = max(atr_value * 1.2, entry * 0.002)

    if direction == "LONG":
        stop_loss = entry - stop_distance
        take_profit = entry + (stop_distance * rr)
    elif direction == "SHORT":
        stop_loss = entry + stop_distance
        take_profit = entry - (stop_distance * rr)
    else:
        stop_loss = entry
        take_profit = entry

    return stop_loss, take_profit
