from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = pd.Series(gains, index=series.index).rolling(period).mean()
    avg_loss = pd.Series(losses, index=series.index).rolling(period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    values = 100 - (100 / (1 + rs))
    return values.fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr_1 = high - low
    tr_2 = (high - close.shift(1)).abs()
    tr_3 = (low - close.shift(1)).abs()
    true_range = pd.concat([tr_1, tr_2, tr_3], axis=1).max(axis=1)

    return true_range.rolling(period).mean().bfill()
