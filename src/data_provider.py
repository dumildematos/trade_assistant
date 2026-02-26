from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf

from .config import HISTORY_LOOKBACK_DAYS


class DataProviderError(RuntimeError):
    pass


@dataclass
class FxDataProvider:
    lookback_days: int = HISTORY_LOOKBACK_DAYS

    def get_ohlc(self, symbol: str, interval: str = "1d") -> pd.DataFrame:
        try:
            frame = yf.download(
                tickers=symbol,
                period=f"{self.lookback_days}d",
                interval=interval,
                auto_adjust=False,
                progress=False,
            )
        except Exception as exc:
            raise DataProviderError(f"Failed to fetch data for {symbol}: {exc}") from exc

        if frame is None or frame.empty:
            raise DataProviderError(
                f"No market data returned for {symbol}. Check symbol format (e.g., EURUSD=X)."
            )

        if isinstance(frame.columns, pd.MultiIndex):
            frame = frame.copy()
            frame.columns = [col[0] for col in frame.columns]

        required_columns = {"Open", "High", "Low", "Close"}
        if not required_columns.issubset(frame.columns):
            raise DataProviderError(
                f"Missing required columns. Expected {required_columns}, got {set(frame.columns)}"
            )

        return frame.dropna().copy()
