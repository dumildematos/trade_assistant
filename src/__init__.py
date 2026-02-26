"""Multi-asset trading assistant package."""

from .engine import build_trade_plan

try:
	from .multi_asset import CryptoAnalyzer, ForexAnalyzer, TradingAppGUI
except Exception:
	CryptoAnalyzer = None
	ForexAnalyzer = None
	TradingAppGUI = None

__all__ = ["build_trade_plan", "ForexAnalyzer", "CryptoAnalyzer", "TradingAppGUI"]
