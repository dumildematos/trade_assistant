from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText
except Exception:
    tk = None
    messagebox = None
    ttk = None
    ScrolledText = Any


FX_PAIRS: dict[str, tuple[str, str]] = {
    "EUR/USD": ("EUR", "USD"),
    "GBP/USD": ("GBP", "USD"),
    "USD/JPY": ("USD", "JPY"),
    "AUD/USD": ("AUD", "USD"),
}

CRYPTO_ASSETS: dict[str, str] = {
    "BTC/USD": "bitcoin",
    "ETH/USD": "ethereum",
    "SOL/USD": "solana",
}

CRYPTO_BINANCE_SYMBOLS: dict[str, str] = {
    "BTC/USD": "BTCUSDT",
    "ETH/USD": "ETHUSDT",
    "SOL/USD": "SOLUSDT",
}

HIGH_VOLATILITY_RISK = "High Volatility Risk"
SIMULATION_ERROR_TITLE = "Simulation Error"
FOREX_AUTO_REFRESH_MS = 1_000
CRYPTO_AUTO_REFRESH_MS = 1_000
CRYPTO_CACHE_SECONDS = 60

_CRYPTO_HISTORY_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}


@dataclass(frozen=True)
class SignalResult:
    symbol: str
    asset_class: str
    action: str
    trend: str
    momentum_pct: float
    volatility_pct: float
    risk_profile: str
    risk_reward: float
    confidence: float
    pros: list[str]
    cons: list[str]
    market_strength: str | None = None
    relative_volatility_vs_fx: float | None = None


def _safe_get(url: str, params: dict[str, Any], retries: int = 2) -> dict[str, Any]:
    for attempt in range(retries + 1):
        response = requests.get(url, params=params, timeout=15)

        if response.status_code == 429 and attempt < retries:
            retry_after = response.headers.get("Retry-After")
            try:
                wait_seconds = float(retry_after) if retry_after is not None else (2**attempt)
            except ValueError:
                wait_seconds = float(2**attempt)
            time.sleep(min(max(wait_seconds, 0.5), 8.0))
            continue

        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected API response format.")
        return payload

    raise RuntimeError("Request failed after retries.")


def fetch_forex_data(pair: str, lookback_days: int = 120) -> pd.DataFrame:
    if pair not in FX_PAIRS:
        raise ValueError(f"Unsupported FX pair: {pair}")

    base, quote = FX_PAIRS[pair]
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=lookback_days)
    url = f"https://api.frankfurter.dev/v1/{start_date.isoformat()}..{end_date.isoformat()}"
    payload = _safe_get(url, {"base": base, "symbols": quote})

    rates = payload.get("rates", {})
    if not rates:
        raise ValueError(f"No Forex data returned for {pair}.")

    rows: list[dict[str, Any]] = []
    for date_key, values in rates.items():
        if not isinstance(values, dict) or quote not in values:
            continue
        rows.append({"Date": pd.to_datetime(date_key), "Close": float(values[quote])})

    frame = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    if frame.empty or len(frame) < 25:
        raise ValueError(f"Insufficient Forex history for {pair}.")
    return frame


def fetch_crypto_data(asset: str, lookback_days: int = 120) -> pd.DataFrame:
    if asset not in CRYPTO_ASSETS:
        raise ValueError(f"Unsupported crypto asset: {asset}")

    now_ts = time.time()
    cached = _CRYPTO_HISTORY_CACHE.get(asset)
    if cached is not None:
        cached_at, cached_frame = cached
        if (now_ts - cached_at) < CRYPTO_CACHE_SECONDS:
            return cached_frame.copy()

    coin_id = CRYPTO_ASSETS[asset]
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    try:
        payload = _safe_get(url, {"vs_currency": "usd", "days": lookback_days, "interval": "daily"})
    except requests.HTTPError as exc:
        if cached is not None:
            return cached[1].copy()
        frame = _fetch_crypto_data_from_binance(asset, lookback_days)
        if frame is None:
            raise ValueError(f"CoinGecko rate limit or request error for {asset}: {exc}") from exc
        _CRYPTO_HISTORY_CACHE[asset] = (now_ts, frame.copy())
        return frame
    except requests.RequestException as exc:
        if cached is not None:
            return cached[1].copy()
        frame = _fetch_crypto_data_from_binance(asset, lookback_days)
        if frame is None:
            raise ValueError(f"CoinGecko network error for {asset}: {exc}") from exc
        _CRYPTO_HISTORY_CACHE[asset] = (now_ts, frame.copy())
        return frame

    prices = payload.get("prices", [])
    if not prices:
        raise ValueError(f"No crypto data returned for {asset}.")

    frame = pd.DataFrame(prices, columns=["timestamp", "Close"])
    frame["Date"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True).dt.tz_convert(None)
    frame["Date"] = frame["Date"].dt.floor("D")
    frame = (
        frame.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        [["Date", "Close"]]
        .reset_index(drop=True)
    )

    if frame.empty or len(frame) < 25:
        raise ValueError(f"Insufficient crypto history for {asset}.")

    _CRYPTO_HISTORY_CACHE[asset] = (now_ts, frame.copy())
    return frame


def _fetch_crypto_data_from_binance(asset: str, lookback_days: int) -> pd.DataFrame | None:
    binance_symbol = CRYPTO_BINANCE_SYMBOLS.get(asset)
    if not binance_symbol:
        return None

    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": binance_symbol,
        "interval": "1d",
        "limit": min(max(lookback_days, 30), 1000),
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        return None

    if not isinstance(payload, list) or not payload:
        return None

    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, list) or len(item) < 5:
            continue
        rows.append(
            {
                "Date": pd.to_datetime(int(item[0]), unit="ms", utc=True).tz_convert(None).floor("D"),
                "Close": float(item[4]),
            }
        )

    frame = pd.DataFrame(rows).sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    frame = frame.reset_index(drop=True)
    if frame.empty or len(frame) < 25:
        return None
    return frame[["Date", "Close"]]


def calculate_indicators(
    data: pd.DataFrame,
    short_window: int,
    long_window: int,
    momentum_window: int,
) -> dict[str, float | str]:
    prices = data["Close"].astype(float)
    returns = prices.pct_change()

    short_ma = float(prices.rolling(short_window).mean().iloc[-1])
    long_ma = float(prices.rolling(long_window).mean().iloc[-1])

    if len(prices) <= momentum_window:
        momentum_pct = 0.0
    else:
        momentum_pct = float(((prices.iloc[-1] / prices.iloc[-(momentum_window + 1)]) - 1) * 100)

    rolling_vol = returns.rolling(long_window).std().iloc[-1]
    vol = float(rolling_vol if pd.notna(rolling_vol) else returns.std())
    volatility_pct = max(vol * np.sqrt(252) * 100, 0.0)

    if short_ma > long_ma and momentum_pct > 0.15:
        trend = "Uptrend"
    elif short_ma < long_ma and momentum_pct < -0.15:
        trend = "Downtrend"
    else:
        trend = "Sideways"

    return {
        "short_ma": short_ma,
        "long_ma": long_ma,
        "momentum_pct": momentum_pct,
        "volatility_pct": volatility_pct,
        "trend": trend,
    }


def _confidence_from_components(
    trend_aligned: bool,
    momentum_strength: float,
    volatility_pct: float,
    base: float,
) -> float:
    score = base
    score += 18 if trend_aligned else -12
    score += min(abs(momentum_strength) * 1.6, 20)
    score += 8 if volatility_pct < 16 else -6
    return float(max(25.0, min(score, 95.0)))


def generate_forex_signal(pair: str, data: pd.DataFrame) -> SignalResult:
    ind = calculate_indicators(data, short_window=5, long_window=20, momentum_window=5)
    trend = str(ind["trend"])
    momentum_pct = float(ind["momentum_pct"])
    volatility_pct = float(ind["volatility_pct"])

    if ind["short_ma"] > ind["long_ma"] and momentum_pct > 0.2:
        action = "BUY"
    elif ind["short_ma"] < ind["long_ma"] and momentum_pct < -0.2:
        action = "SELL"
    else:
        action = "HOLD"

    if volatility_pct < 8:
        volatility_level = "Low"
    elif volatility_pct < 14:
        volatility_level = "Moderate"
    else:
        volatility_level = "Elevated"

    risk_profile = "Moderate" if volatility_pct < 14 else "Moderate-High"

    expected_move = max(abs(momentum_pct), 0.25)
    stop_proxy = max(volatility_pct / 7.5, 0.25)
    risk_reward = round(max(0.7, min(expected_move / stop_proxy, 3.2)), 2)

    confidence = _confidence_from_components(
        trend_aligned=action != "HOLD",
        momentum_strength=momentum_pct,
        volatility_pct=volatility_pct,
        base=58,
    )
    if action == "HOLD":
        confidence = max(40.0, confidence - 12)

    pros = [
        f"5/20 MA structure: {trend.lower()}.",
        f"Momentum (5-day): {momentum_pct:.2f}%.",
        f"Volatility regime: {volatility_level.lower()}.",
    ]
    cons = [
        "Macro and central-bank headlines can dominate technicals.",
        "Cross-asset USD shocks may invalidate short-term setup.",
    ]
    if action == "HOLD":
        cons.append("Signal edge is weak; preserving optionality is preferred.")

    return SignalResult(
        symbol=pair,
        asset_class="FX",
        action=action,
        trend=trend,
        momentum_pct=momentum_pct,
        volatility_pct=volatility_pct,
        risk_profile=risk_profile,
        risk_reward=risk_reward,
        confidence=confidence,
        pros=pros,
        cons=cons,
    )


def _crypto_market_strength(trend_up: bool, momentum_pct: float, volatility_pct: float) -> str:
    if volatility_pct >= 55:
        return HIGH_VOLATILITY_RISK
    if trend_up and momentum_pct > 4.0:
        return "Strong Bullish"
    if trend_up and momentum_pct > 1.0:
        return "Bullish"
    if (not trend_up) and momentum_pct < -1.5:
        return "Bearish"
    return "Neutral"


def generate_crypto_signal(asset: str, data: pd.DataFrame, avg_fx_volatility: float) -> SignalResult:
    ind = calculate_indicators(data, short_window=7, long_window=21, momentum_window=7)
    trend = str(ind["trend"])
    momentum_pct = float(ind["momentum_pct"])
    volatility_pct = float(ind["volatility_pct"])
    trend_up = bool(ind["short_ma"] > ind["long_ma"])

    market_strength = _crypto_market_strength(trend_up, momentum_pct, volatility_pct)
    relative_vol = volatility_pct / max(avg_fx_volatility, 1e-6)

    if market_strength == HIGH_VOLATILITY_RISK:
        action = "HOLD"
    elif trend_up and momentum_pct > 1.0:
        action = "BUY"
    elif (not trend_up) and momentum_pct < -1.0:
        action = "SELL"
    else:
        action = "HOLD"

    risk_profile = "Very High" if volatility_pct > 45 or relative_vol > 3.5 else "High"
    stop_proxy = max(volatility_pct / 5.5, 0.7)
    reward_proxy = max(abs(momentum_pct) * 1.2, 0.8)
    risk_reward = round(max(0.5, min(reward_proxy / stop_proxy, 3.5)), 2)

    confidence = _confidence_from_components(
        trend_aligned=action != "HOLD",
        momentum_strength=momentum_pct,
        volatility_pct=volatility_pct,
        base=52,
    )
    if market_strength == HIGH_VOLATILITY_RISK:
        confidence = max(35.0, confidence - 14)

    pros = [
        f"7/21 MA bias: {'bullish' if trend_up else 'bearish'}.",
        f"7-day momentum: {momentum_pct:.2f}%.",
        f"Relative volatility vs FX: {relative_vol:.1f}x.",
    ]
    cons = [
        "Liquidity fragmentation can amplify slippage during stress.",
        "Funding and sentiment shifts can reverse moves quickly.",
    ]
    if market_strength == HIGH_VOLATILITY_RISK:
        cons.append("Volatility is extreme; position sizing should be reduced materially.")
    if action == "HOLD":
        cons.append("Risk-adjusted edge is not strong enough for directional deployment.")

    return SignalResult(
        symbol=asset,
        asset_class="CRYPTO",
        action=action,
        trend=trend,
        momentum_pct=momentum_pct,
        volatility_pct=volatility_pct,
        risk_profile=risk_profile,
        risk_reward=risk_reward,
        confidence=confidence,
        pros=pros,
        cons=cons,
        market_strength=market_strength,
        relative_volatility_vs_fx=relative_vol,
    )


class ForexAnalyzer:
    data_source = "https://frankfurter.dev/"

    def analyze(self) -> list[SignalResult]:
        signals: list[SignalResult] = []
        for pair in FX_PAIRS:
            data = fetch_forex_data(pair)
            signals.append(generate_forex_signal(pair, data))
        return signals


class CryptoAnalyzer:
    data_source = "https://api.coingecko.com/api/v3"

    def analyze(self, avg_fx_volatility: float) -> list[SignalResult]:
        signals: list[SignalResult] = []
        for asset in CRYPTO_ASSETS:
            data = fetch_crypto_data(asset)
            signals.append(generate_crypto_signal(asset, data, avg_fx_volatility=avg_fx_volatility))
        return signals


class TradingAppGUI:
    def __init__(self, root: tk.Tk) -> None:
        if tk is None or ttk is None or messagebox is None:
            raise RuntimeError(
                "Tkinter is not available in this environment. "
                "Use the Streamlit interface instead of the desktop GUI."
            )

        self.root = root
        self.root.title("Multi-Asset Trading Assistant (FX + Crypto)")
        self.root.geometry("1220x760")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.forex_analyzer = ForexAnalyzer()
        self.crypto_analyzer = CryptoAnalyzer()

        self.forex_signals: list[SignalResult] = []
        self.crypto_signals: list[SignalResult] = []
        self._last_forex_actions: dict[str, str] = {}
        self._last_crypto_actions: dict[str, str] = {}
        self._forex_auto_job: str | None = None
        self._crypto_auto_job: str | None = None

        self.notifications_enabled_var = tk.BooleanVar(value=True)
        self.notify_buy_var = tk.BooleanVar(value=True)
        self.notify_sell_var = tk.BooleanVar(value=True)
        self.account_balance_var = tk.StringVar(value="10000")
        self.risk_per_trade_pct_var = tk.StringVar(value="1.0")

        self.fx_sim_symbol_var = tk.StringVar(value=list(FX_PAIRS.keys())[0])
        self.fx_sim_side_var = tk.StringVar(value="BUY")
        self.fx_sim_entry_var = tk.StringVar(value="1.1000")
        self.fx_sim_stop_var = tk.StringVar(value="1.0950")
        self.fx_sim_target_var = tk.StringVar(value="1.1100")
        self.fx_sim_exit_var = tk.StringVar(value="1.1030")
        self.fx_sim_quantity_var = tk.StringVar(value="10000")

        self.crypto_sim_symbol_var = tk.StringVar(value=list(CRYPTO_ASSETS.keys())[0])
        self.crypto_sim_side_var = tk.StringVar(value="BUY")
        self.crypto_sim_entry_var = tk.StringVar(value="30000")
        self.crypto_sim_stop_var = tk.StringVar(value="29000")
        self.crypto_sim_target_var = tk.StringVar(value="32000")
        self.crypto_sim_exit_var = tk.StringVar(value="30500")
        self.crypto_sim_quantity_var = tk.StringVar(value="0.5")

        self._build_settings_bar()

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self.build_forex_tab()
        self.build_crypto_tab()
        self.refresh_forex_tab()
        self.refresh_crypto_tab()
        self._start_auto_refresh()

    def _on_close(self) -> None:
        if self._forex_auto_job is not None:
            self.root.after_cancel(self._forex_auto_job)
        if self._crypto_auto_job is not None:
            self.root.after_cancel(self._crypto_auto_job)
        self.root.destroy()

    def _start_auto_refresh(self) -> None:
        self._forex_auto_job = self.root.after(FOREX_AUTO_REFRESH_MS, self._auto_refresh_forex)
        self._crypto_auto_job = self.root.after(CRYPTO_AUTO_REFRESH_MS, self._auto_refresh_crypto)

    def _auto_refresh_forex(self) -> None:
        self.refresh_forex_tab(show_errors=False)
        self._forex_auto_job = self.root.after(FOREX_AUTO_REFRESH_MS, self._auto_refresh_forex)

    def _auto_refresh_crypto(self) -> None:
        self.refresh_crypto_tab(show_errors=False)
        self._crypto_auto_job = self.root.after(CRYPTO_AUTO_REFRESH_MS, self._auto_refresh_crypto)

    def _apply_signal_tags(self, tree: ttk.Treeview) -> None:
        tree.tag_configure("BUY", foreground="#1b8e3e")
        tree.tag_configure("SELL", foreground="#b42318")
        tree.tag_configure("HOLD", foreground="#b58400")

    def _last_update_text(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _set_text(self, widget: ScrolledText, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.configure(state="disabled")

    def _build_settings_bar(self) -> None:
        settings = ttk.LabelFrame(self.root, text="Settings")
        settings.pack(fill="x", padx=8, pady=(8, 0))

        ttk.Checkbutton(settings, text="Enable notifications", variable=self.notifications_enabled_var).pack(
            side="left", padx=(8, 8), pady=6
        )
        ttk.Checkbutton(settings, text="Notify BUY", variable=self.notify_buy_var).pack(
            side="left", padx=8, pady=6
        )
        ttk.Checkbutton(settings, text="Notify SELL", variable=self.notify_sell_var).pack(
            side="left", padx=8, pady=6
        )

        ttk.Label(settings, text="Balance").pack(side="left", padx=(16, 4), pady=6)
        ttk.Entry(settings, textvariable=self.account_balance_var, width=10).pack(side="left", padx=4, pady=6)

        ttk.Label(settings, text="Risk %").pack(side="left", padx=(10, 4), pady=6)
        ttk.Entry(settings, textvariable=self.risk_per_trade_pct_var, width=6).pack(side="left", padx=4, pady=6)

        self.notification_status_label = ttk.Label(settings, text="Last notification: -")
        self.notification_status_label.pack(side="right", padx=(8, 12), pady=6)

    def _emit_signal_notifications(
        self,
        signals: list[SignalResult],
        last_actions: dict[str, str],
        asset_class: str,
    ) -> None:
        if not self.notifications_enabled_var.get():
            for signal in signals:
                last_actions[signal.symbol] = signal.action
            return

        notifications: list[str] = []
        for signal in signals:
            previous_action = last_actions.get(signal.symbol)
            current_action = signal.action

            if previous_action is not None and current_action != previous_action:
                if current_action == "BUY" and self.notify_buy_var.get():
                    notifications.append(f"{asset_class} {signal.symbol}: BUY")
                elif current_action == "SELL" and self.notify_sell_var.get():
                    notifications.append(f"{asset_class} {signal.symbol}: SELL")

            last_actions[signal.symbol] = current_action

        if notifications:
            messagebox.showinfo("Signal Notification", "\n".join(notifications))
            self.notification_status_label.config(
                text=f"Last notification: {self._last_update_text()} ({len(notifications)} alert(s))"
            )

    def _compute_simulation_result(
        self,
        symbol: str,
        side: str,
        entry_raw: str,
        stop_raw: str,
        target_raw: str,
        exit_raw: str,
        quantity_raw: str,
    ) -> str | None:
        try:
            entry = float(entry_raw)
            stop = float(stop_raw)
            target = float(target_raw)
            exit_price = float(exit_raw)
            quantity = float(quantity_raw)
        except ValueError:
            messagebox.showerror(
                SIMULATION_ERROR_TITLE,
                "Entry, Stop, Target, Exit Price, and Quantity must be numeric.",
            )
            return None

        if quantity <= 0:
            messagebox.showerror(SIMULATION_ERROR_TITLE, "Quantity must be greater than zero.")
            return None

        if side not in {"BUY", "SELL"}:
            messagebox.showerror(SIMULATION_ERROR_TITLE, "Side must be BUY or SELL.")
            return None

        if side == "BUY":
            risk_per_unit = entry - stop
            reward_per_unit = target - entry
            pnl = (exit_price - entry) * quantity
        else:
            risk_per_unit = stop - entry
            reward_per_unit = entry - target
            pnl = (entry - exit_price) * quantity

        if risk_per_unit <= 0:
            messagebox.showerror(SIMULATION_ERROR_TITLE, "Invalid stop placement for selected side.")
            return None
        if reward_per_unit <= 0:
            messagebox.showerror(SIMULATION_ERROR_TITLE, "Invalid target placement for selected side.")
            return None

        risk_amount = risk_per_unit * quantity
        reward_amount = reward_per_unit * quantity
        rr = reward_amount / risk_amount if risk_amount > 0 else 0.0

        risk_budget = self._get_risk_budget(show_errors=False)
        risk_usage = (risk_amount / risk_budget * 100) if risk_budget and risk_budget > 0 else None

        outcome = "Profit" if pnl >= 0 else "Loss"
        summary = (
            f"Simulation: {symbol} {side} | "
            f"Risk ${risk_amount:,.2f} | Reward ${reward_amount:,.2f} | "
            f"R/R {rr:.2f} | {outcome} ${pnl:,.2f}"
        )
        if risk_budget and risk_budget > 0 and risk_usage is not None:
            summary += f" | Risk budget ${risk_budget:,.2f} ({risk_usage:.1f}% used)"
        return summary

    def _get_risk_budget(self, show_errors: bool = True) -> float | None:
        try:
            balance = float(self.account_balance_var.get())
            risk_pct = float(self.risk_per_trade_pct_var.get())
        except ValueError:
            if show_errors:
                messagebox.showerror(SIMULATION_ERROR_TITLE, "Balance and Risk % must be numeric.")
            return None

        if balance <= 0:
            if show_errors:
                messagebox.showerror(SIMULATION_ERROR_TITLE, "Balance must be greater than zero.")
            return None
        if risk_pct <= 0:
            if show_errors:
                messagebox.showerror(SIMULATION_ERROR_TITLE, "Risk % must be greater than zero.")
            return None

        return balance * (risk_pct / 100.0)

    def _calculate_quantity_from_risk(self, entry_raw: str, stop_raw: str) -> float | None:
        risk_budget = self._get_risk_budget(show_errors=True)
        if risk_budget is None:
            return None

        try:
            entry = float(entry_raw)
            stop = float(stop_raw)
        except ValueError:
            messagebox.showerror(SIMULATION_ERROR_TITLE, "Entry and Stop must be numeric.")
            return None

        stop_distance = abs(entry - stop)
        if stop_distance <= 0:
            messagebox.showerror(SIMULATION_ERROR_TITLE, "Entry and Stop must be different to size by risk.")
            return None

        return risk_budget / stop_distance

    def _apply_risk_to_forex_quantity(self) -> None:
        quantity = self._calculate_quantity_from_risk(self.fx_sim_entry_var.get(), self.fx_sim_stop_var.get())
        if quantity is not None:
            self.fx_sim_quantity_var.set(f"{quantity:.2f}")

    def _apply_risk_to_crypto_quantity(self) -> None:
        quantity = self._calculate_quantity_from_risk(
            self.crypto_sim_entry_var.get(),
            self.crypto_sim_stop_var.get(),
        )
        if quantity is not None:
            self.crypto_sim_quantity_var.set(f"{quantity:.6f}")

    def _run_forex_simulator(self) -> None:
        result = self._compute_simulation_result(
            symbol=self.fx_sim_symbol_var.get(),
            side=self.fx_sim_side_var.get(),
            entry_raw=self.fx_sim_entry_var.get(),
            stop_raw=self.fx_sim_stop_var.get(),
            target_raw=self.fx_sim_target_var.get(),
            exit_raw=self.fx_sim_exit_var.get(),
            quantity_raw=self.fx_sim_quantity_var.get(),
        )
        if result is not None:
            self.fx_sim_result_label.config(text=result)

    def _run_crypto_simulator(self) -> None:
        result = self._compute_simulation_result(
            symbol=self.crypto_sim_symbol_var.get(),
            side=self.crypto_sim_side_var.get(),
            entry_raw=self.crypto_sim_entry_var.get(),
            stop_raw=self.crypto_sim_stop_var.get(),
            target_raw=self.crypto_sim_target_var.get(),
            exit_raw=self.crypto_sim_exit_var.get(),
            quantity_raw=self.crypto_sim_quantity_var.get(),
        )
        if result is not None:
            self.crypto_sim_result_label.config(text=result)

    def _sync_forex_simulator_from_signal(self, signal: SignalResult) -> None:
        self.fx_sim_symbol_var.set(signal.symbol)
        if signal.action in {"BUY", "SELL"}:
            self.fx_sim_side_var.set(signal.action)

    def _sync_crypto_simulator_from_signal(self, signal: SignalResult) -> None:
        self.crypto_sim_symbol_var.set(signal.symbol)
        if signal.action in {"BUY", "SELL"}:
            self.crypto_sim_side_var.set(signal.action)

    def _render_signal_details(self, widget: ScrolledText, signal: SignalResult) -> None:
        lines = [
            f"Asset: {signal.symbol}",
            f"Action: {signal.action}",
            f"Trend: {signal.trend}",
            f"Volatility: {signal.volatility_pct:.2f}%",
            f"Risk profile: {signal.risk_profile}",
            f"Risk/Reward: {signal.risk_reward:.2f}",
            f"Confidence: {signal.confidence:.1f}%",
            "",
            "Pros:",
        ]
        lines.extend(f"- {item}" for item in signal.pros)
        lines.append("")
        lines.append("Cons:")
        lines.extend(f"- {item}" for item in signal.cons)
        if signal.market_strength:
            lines.extend(["", f"Market strength: {signal.market_strength}"])
        self._set_text(widget, "\n".join(lines))

    def build_forex_tab(self) -> None:
        self.forex_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.forex_tab, text="Forex Assistant")

        controls = ttk.Frame(self.forex_tab)
        controls.pack(fill="x", padx=8, pady=8)

        ttk.Label(controls, text="Pair selection:").pack(side="left")
        self.forex_pair_var = tk.StringVar(value=list(FX_PAIRS.keys())[0])
        self.forex_pair_combo = ttk.Combobox(
            controls,
            textvariable=self.forex_pair_var,
            values=list(FX_PAIRS.keys()),
            state="readonly",
            width=16,
        )
        self.forex_pair_combo.pack(side="left", padx=(6, 12))
        self.forex_pair_combo.bind("<<ComboboxSelected>>", self._on_forex_pair_selected)

        self.forex_source_label = ttk.Label(controls, text=f"Data source: {self.forex_analyzer.data_source}")
        self.forex_source_label.pack(side="right")
        self.forex_update_label = ttk.Label(controls, text="Last update: -")
        self.forex_update_label.pack(side="right", padx=(0, 16))

        table_wrap = ttk.Frame(self.forex_tab)
        table_wrap.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        columns = ("Pair", "Action", "Trend", "Momentum %", "Volatility %", "R/R", "Confidence")
        self.forex_tree = ttk.Treeview(table_wrap, columns=columns, show="headings", height=12)
        for col in columns:
            self.forex_tree.heading(col, text=col)
            self.forex_tree.column(col, width=120, anchor="center")
        self.forex_tree.column("Pair", width=140, anchor="w")
        self.forex_tree.column("Trend", width=170)

        y_scroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.forex_tree.yview)
        self.forex_tree.configure(yscrollcommand=y_scroll.set)
        self.forex_tree.pack(side="left", fill="both", expand=True)
        y_scroll.pack(side="right", fill="y")

        self._apply_signal_tags(self.forex_tree)
        self.forex_tree.bind("<<TreeviewSelect>>", self._on_forex_row_selected)

        ttk.Label(self.forex_tab, text="Pros / Cons").pack(anchor="w", padx=8)
        self.forex_details = ScrolledText(self.forex_tab, height=8, wrap="word")
        self.forex_details.pack(fill="both", expand=False, padx=8, pady=(0, 8))
        self.forex_details.configure(state="disabled")

        self._build_forex_simulator(self.forex_tab)

    def _build_forex_simulator(self, parent: ttk.Frame) -> None:
        simulator = ttk.LabelFrame(parent, text="Forex Simulator")
        simulator.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(simulator, text="Pair").grid(row=0, column=0, padx=(8, 4), pady=6, sticky="w")
        ttk.Combobox(
            simulator,
            textvariable=self.fx_sim_symbol_var,
            values=list(FX_PAIRS.keys()),
            state="readonly",
            width=12,
        ).grid(row=0, column=1, padx=4, pady=6)

        ttk.Label(simulator, text="Side").grid(row=0, column=2, padx=(12, 4), pady=6, sticky="w")
        ttk.Combobox(
            simulator,
            textvariable=self.fx_sim_side_var,
            values=["BUY", "SELL"],
            state="readonly",
            width=8,
        ).grid(row=0, column=3, padx=4, pady=6)

        ttk.Label(simulator, text="Entry").grid(row=0, column=4, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.fx_sim_entry_var, width=12).grid(row=0, column=5, padx=4, pady=6)

        ttk.Label(simulator, text="Stop").grid(row=0, column=6, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.fx_sim_stop_var, width=12).grid(row=0, column=7, padx=4, pady=6)

        ttk.Label(simulator, text="Target").grid(row=1, column=0, padx=(8, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.fx_sim_target_var, width=12).grid(row=1, column=1, padx=4, pady=6)

        ttk.Label(simulator, text="Exit Price").grid(row=1, column=2, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.fx_sim_exit_var, width=12).grid(row=1, column=3, padx=4, pady=6)

        ttk.Label(simulator, text="Quantity").grid(row=1, column=4, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.fx_sim_quantity_var, width=12).grid(row=1, column=5, padx=4, pady=6)

        ttk.Button(simulator, text="Use Risk", command=self._apply_risk_to_forex_quantity).grid(
            row=1, column=6, padx=(8, 4), pady=6, sticky="w"
        )

        ttk.Button(simulator, text="Simulate", command=self._run_forex_simulator).grid(
            row=1, column=7, padx=(12, 4), pady=6, sticky="w"
        )

        self.fx_sim_result_label = ttk.Label(simulator, text="Simulation: -", anchor="w", justify="left")
        self.fx_sim_result_label.grid(row=1, column=8, padx=4, pady=6, sticky="w")

    def build_crypto_tab(self) -> None:
        self.crypto_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.crypto_tab, text="Crypto Assistant")

        controls = ttk.Frame(self.crypto_tab)
        controls.pack(fill="x", padx=8, pady=8)

        self.crypto_source_label = ttk.Label(controls, text=f"Data source: {self.crypto_analyzer.data_source}")
        self.crypto_source_label.pack(side="right")
        self.crypto_update_label = ttk.Label(controls, text="Last update: -")
        self.crypto_update_label.pack(side="right", padx=(0, 16))

        table_wrap = ttk.Frame(self.crypto_tab)
        table_wrap.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        columns = (
            "Asset",
            "Action",
            "Trend",
            "Strength",
            "Momentum %",
            "Volatility %",
            "Risk Level",
            "RelVolVsFX",
            "R/R",
            "Confidence",
        )
        self.crypto_tree = ttk.Treeview(table_wrap, columns=columns, show="headings", height=12)
        for col in columns:
            self.crypto_tree.heading(col, text=col)
            self.crypto_tree.column(col, width=108, anchor="center")
        self.crypto_tree.column("Asset", width=120, anchor="w")
        self.crypto_tree.column("Strength", width=160)
        self.crypto_tree.column("Risk Level", width=110)

        y_scroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.crypto_tree.yview)
        self.crypto_tree.configure(yscrollcommand=y_scroll.set)
        self.crypto_tree.pack(side="left", fill="both", expand=True)
        y_scroll.pack(side="right", fill="y")

        self._apply_signal_tags(self.crypto_tree)
        self.crypto_tree.bind("<<TreeviewSelect>>", self._on_crypto_row_selected)

        ttk.Label(self.crypto_tab, text="Pros / Cons").pack(anchor="w", padx=8)
        self.crypto_details = ScrolledText(self.crypto_tab, height=8, wrap="word")
        self.crypto_details.pack(fill="both", expand=False, padx=8, pady=(0, 8))
        self.crypto_details.configure(state="disabled")

        self._build_crypto_simulator(self.crypto_tab)

    def _build_crypto_simulator(self, parent: ttk.Frame) -> None:
        simulator = ttk.LabelFrame(parent, text="Crypto Simulator")
        simulator.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(simulator, text="Asset").grid(row=0, column=0, padx=(8, 4), pady=6, sticky="w")
        ttk.Combobox(
            simulator,
            textvariable=self.crypto_sim_symbol_var,
            values=list(CRYPTO_ASSETS.keys()),
            state="readonly",
            width=12,
        ).grid(row=0, column=1, padx=4, pady=6)

        ttk.Label(simulator, text="Side").grid(row=0, column=2, padx=(12, 4), pady=6, sticky="w")
        ttk.Combobox(
            simulator,
            textvariable=self.crypto_sim_side_var,
            values=["BUY", "SELL"],
            state="readonly",
            width=8,
        ).grid(row=0, column=3, padx=4, pady=6)

        ttk.Label(simulator, text="Entry").grid(row=0, column=4, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.crypto_sim_entry_var, width=12).grid(
            row=0, column=5, padx=4, pady=6
        )

        ttk.Label(simulator, text="Stop").grid(row=0, column=6, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.crypto_sim_stop_var, width=12).grid(row=0, column=7, padx=4, pady=6)

        ttk.Label(simulator, text="Target").grid(row=1, column=0, padx=(8, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.crypto_sim_target_var, width=12).grid(
            row=1, column=1, padx=4, pady=6
        )

        ttk.Label(simulator, text="Exit Price").grid(row=1, column=2, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.crypto_sim_exit_var, width=12).grid(row=1, column=3, padx=4, pady=6)

        ttk.Label(simulator, text="Quantity").grid(row=1, column=4, padx=(12, 4), pady=6, sticky="w")
        ttk.Entry(simulator, textvariable=self.crypto_sim_quantity_var, width=12).grid(
            row=1, column=5, padx=4, pady=6
        )

        ttk.Button(simulator, text="Use Risk", command=self._apply_risk_to_crypto_quantity).grid(
            row=1, column=6, padx=(8, 4), pady=6, sticky="w"
        )

        ttk.Button(simulator, text="Simulate", command=self._run_crypto_simulator).grid(
            row=1, column=7, padx=(12, 4), pady=6, sticky="w"
        )

        self.crypto_sim_result_label = ttk.Label(simulator, text="Simulation: -", anchor="w", justify="left")
        self.crypto_sim_result_label.grid(row=1, column=8, padx=4, pady=6, sticky="w")

    def _populate_forex_table(self) -> None:
        for row in self.forex_tree.get_children():
            self.forex_tree.delete(row)
        for signal in self.forex_signals:
            self.forex_tree.insert(
                "",
                tk.END,
                iid=signal.symbol,
                values=(
                    signal.symbol,
                    signal.action,
                    signal.trend,
                    f"{signal.momentum_pct:.2f}",
                    f"{signal.volatility_pct:.2f}",
                    f"{signal.risk_reward:.2f}",
                    f"{signal.confidence:.1f}%",
                ),
                tags=(signal.action,),
            )

    def _populate_crypto_table(self) -> None:
        for row in self.crypto_tree.get_children():
            self.crypto_tree.delete(row)
        for signal in self.crypto_signals:
            rel_vol = signal.relative_volatility_vs_fx or 0.0
            self.crypto_tree.insert(
                "",
                tk.END,
                iid=signal.symbol,
                values=(
                    signal.symbol,
                    signal.action,
                    signal.trend,
                    signal.market_strength or "-",
                    f"{signal.momentum_pct:.2f}",
                    f"{signal.volatility_pct:.2f}",
                    signal.risk_profile,
                    f"{rel_vol:.1f}x",
                    f"{signal.risk_reward:.2f}",
                    f"{signal.confidence:.1f}%",
                ),
                tags=(signal.action,),
            )

    def _select_default_forex(self) -> None:
        selected_pair = self.forex_pair_var.get()
        if selected_pair in self.forex_tree.get_children():
            self.forex_tree.selection_set(selected_pair)
            self.forex_tree.focus(selected_pair)
            self._on_forex_row_selected(None)
        elif self.forex_signals:
            first = self.forex_signals[0].symbol
            self.forex_pair_var.set(first)
            self.forex_tree.selection_set(first)
            self.forex_tree.focus(first)
            self._on_forex_row_selected(None)

    def _select_default_crypto(self) -> None:
        if self.crypto_signals:
            first = self.crypto_signals[0].symbol
            self.crypto_tree.selection_set(first)
            self.crypto_tree.focus(first)
            self._on_crypto_row_selected(None)

    def refresh_forex_tab(self, show_errors: bool = True) -> None:
        try:
            signals = self.forex_analyzer.analyze()
        except Exception as exc:
            if show_errors:
                messagebox.showerror("Forex Refresh Error", str(exc))
            else:
                self.forex_update_label.config(text=f"Last update: {self._last_update_text()} (auto retry)")
            return

        self._emit_signal_notifications(signals, self._last_forex_actions, asset_class="FX")
        self.forex_signals = signals
        self._populate_forex_table()
        self.forex_update_label.config(text=f"Last update: {self._last_update_text()}")
        self._select_default_forex()

    def refresh_crypto_tab(self, show_errors: bool = True) -> None:
        avg_fx_volatility = float(np.mean([s.volatility_pct for s in self.forex_signals])) if self.forex_signals else 9.0
        try:
            signals = self.crypto_analyzer.analyze(avg_fx_volatility=avg_fx_volatility)
        except Exception as exc:
            if show_errors:
                messagebox.showerror("Crypto Refresh Error", str(exc))
            else:
                self.crypto_update_label.config(text=f"Last update: {self._last_update_text()} (auto retry)")
            return

        self._emit_signal_notifications(signals, self._last_crypto_actions, asset_class="CRYPTO")
        self.crypto_signals = signals
        self._populate_crypto_table()
        self.crypto_update_label.config(text=f"Last update: {self._last_update_text()}")
        self._select_default_crypto()

    def _on_forex_pair_selected(self, _event: object | None) -> None:
        pair = self.forex_pair_var.get()
        if pair in self.forex_tree.get_children():
            self.forex_tree.selection_set(pair)
            self.forex_tree.focus(pair)
            self._on_forex_row_selected(None)

    def _on_forex_row_selected(self, _event: object | None) -> None:
        selected = self.forex_tree.selection()
        if not selected:
            return
        pair = selected[0]
        self.forex_pair_var.set(pair)
        signal = next((item for item in self.forex_signals if item.symbol == pair), None)
        if signal:
            self._render_signal_details(self.forex_details, signal)
            self._sync_forex_simulator_from_signal(signal)

    def _on_crypto_row_selected(self, _event: object | None) -> None:
        selected = self.crypto_tree.selection()
        if not selected:
            return
        asset = selected[0]
        signal = next((item for item in self.crypto_signals if item.symbol == asset), None)
        if signal:
            self._render_signal_details(self.crypto_details, signal)
            self._sync_crypto_simulator_from_signal(signal)


def build_forex_tab(app: TradingAppGUI) -> None:
    app.build_forex_tab()


def build_crypto_tab(app: TradingAppGUI) -> None:
    app.build_crypto_tab()
