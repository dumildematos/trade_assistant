from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from .multi_asset import CryptoAnalyzer, ForexAnalyzer, fetch_crypto_data, fetch_forex_data


def _compute_simulation(
    symbol: str,
    side: str,
    entry: float,
    stop: float,
    target: float,
    exit_price: float,
    quantity: float,
    risk_budget: float | None,
) -> tuple[bool, str]:
    if quantity <= 0:
        return False, "Quantity must be greater than zero."

    if side not in {"BUY", "SELL"}:
        return False, "Side must be BUY or SELL."

    if side == "BUY":
        risk_per_unit = entry - stop
        reward_per_unit = target - entry
        pnl = (exit_price - entry) * quantity
    else:
        risk_per_unit = stop - entry
        reward_per_unit = entry - target
        pnl = (entry - exit_price) * quantity

    if risk_per_unit <= 0:
        return False, "Invalid stop placement for selected side."
    if reward_per_unit <= 0:
        return False, "Invalid target placement for selected side."

    risk_amount = risk_per_unit * quantity
    reward_amount = reward_per_unit * quantity
    rr = reward_amount / risk_amount if risk_amount > 0 else 0.0
    outcome = "Profit" if pnl >= 0 else "Loss"

    message = (
        f"{symbol} {side} | Risk ${risk_amount:,.2f} | Reward ${reward_amount:,.2f} "
        f"| R/R {rr:.2f} | {outcome} ${pnl:,.2f}"
    )
    if risk_budget and risk_budget > 0:
        usage = (risk_amount / risk_budget) * 100
        message += f" | Risk budget ${risk_budget:,.2f} ({usage:.1f}% used)"

    return True, message


def _style_actions(frame: pd.DataFrame) -> pd.io.formats.style.Styler:
    def color_action(value: Any) -> str:
        if value == "BUY":
            return "color: #1b8e3e; font-weight: 600"
        if value == "SELL":
            return "color: #b42318; font-weight: 600"
        return "color: #b58400; font-weight: 600"

    return frame.style.map(color_action, subset=["Action"])


@st.cache_data(ttl=2)
def _load_forex_signals() -> list[dict[str, Any]]:
    analyzer = ForexAnalyzer()
    return [asdict(signal) for signal in analyzer.analyze()]


@st.cache_data(ttl=2)
def _load_crypto_signals(avg_fx_volatility: float) -> list[dict[str, Any]]:
    analyzer = CryptoAnalyzer()
    return [asdict(signal) for signal in analyzer.analyze(avg_fx_volatility=avg_fx_volatility)]


@st.cache_data(ttl=60)
def _load_forex_history(pair: str) -> pd.DataFrame:
    return fetch_forex_data(pair)


@st.cache_data(ttl=60)
def _load_crypto_history(asset: str) -> pd.DataFrame:
    return fetch_crypto_data(asset)


def _render_price_chart(history: pd.DataFrame, title: str) -> None:
    chart_df = history.copy()
    chart_df["Date"] = pd.to_datetime(chart_df["Date"])
    chart_df = chart_df.sort_values("Date").set_index("Date")
    st.markdown(f"#### {title}")
    st.line_chart(chart_df[["Close"]], use_container_width=True)


def _render_colored_points(points: list[str], color_hex: str) -> None:
    for line in points:
        st.markdown(f"<span style='color:{color_hex}'>- {line}</span>", unsafe_allow_html=True)


def _forex_table_frame(forex_signals: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Pair": item["symbol"],
                "Action": item["action"],
                "Trend": item["trend"],
                "Momentum %": round(item["momentum_pct"], 2),
                "Volatility %": round(item["volatility_pct"], 2),
                "Risk Level": item["risk_profile"],
                "R/R": round(item["risk_reward"], 2),
                "Confidence": round(item["confidence"], 1),
            }
            for item in forex_signals
        ]
    )


def _crypto_table_frame(crypto_signals: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Asset": item["symbol"],
                "Action": item["action"],
                "Trend": item["trend"],
                "Strength": item["market_strength"],
                "Momentum %": round(item["momentum_pct"], 2),
                "Volatility %": round(item["volatility_pct"], 2),
                "Risk Level": item["risk_profile"],
                "RelVolVsFX": round(item["relative_volatility_vs_fx"], 2),
                "R/R": round(item["risk_reward"], 2),
                "Confidence": round(item["confidence"], 1),
            }
            for item in crypto_signals
        ]
    )


def render_app() -> None:
    st.set_page_config(page_title="Multi-Asset Trading Assistant", layout="wide")
    st.title("Multi-Asset Trading Assistant (FX + Crypto)")

    with st.sidebar:
        st.subheader("Risk Settings")
        balance = st.number_input("Account Balance", min_value=100.0, value=10_000.0, step=100.0)
        risk_pct = st.number_input("Risk Per Trade (%)", min_value=0.1, value=1.0, step=0.1)
        risk_budget = balance * (risk_pct / 100.0)
        st.caption(f"Risk budget per trade: ${risk_budget:,.2f}")

        if st.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    try:
        forex_signals = _load_forex_signals()
    except Exception as exc:
        st.error(f"Forex data load failed: {exc}")
        return

    avg_fx_volatility = float(np.mean([item["volatility_pct"] for item in forex_signals])) if forex_signals else 9.0

    try:
        crypto_signals = _load_crypto_signals(avg_fx_volatility)
    except Exception as exc:
        st.error(f"Crypto data load failed: {exc}")
        return

    def render_forex_table_only() -> None:
        try:
            live_forex_signals = _load_forex_signals()
            forex_df = _forex_table_frame(live_forex_signals)
            st.caption(f"Table update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            st.dataframe(_style_actions(forex_df), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Forex table refresh failed: {exc}")

    def render_crypto_table_only() -> None:
        try:
            live_forex_signals = _load_forex_signals()
            live_avg_fx_volatility = (
                float(np.mean([item["volatility_pct"] for item in live_forex_signals]))
                if live_forex_signals
                else 9.0
            )
            live_crypto_signals = _load_crypto_signals(live_avg_fx_volatility)
            crypto_df = _crypto_table_frame(live_crypto_signals)
            st.caption(f"Table update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            st.dataframe(_style_actions(crypto_df), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Crypto table refresh failed: {exc}")

    if hasattr(st, "fragment"):
        render_forex_table = st.fragment(run_every="2s")(render_forex_table_only)
        render_crypto_table = st.fragment(run_every="2s")(render_crypto_table_only)
    else:
        render_forex_table = render_forex_table_only
        render_crypto_table = render_crypto_table_only

    forex_tab, crypto_tab = st.tabs(["Forex Assistant", "Crypto Assistant"])

    with forex_tab:
        st.caption("Data source: https://frankfurter.dev/")
        render_forex_table()

        pairs = [item["symbol"] for item in forex_signals]
        selected_pair = st.selectbox("Pair", options=pairs, index=0)
        selected_fx = next(item for item in forex_signals if item["symbol"] == selected_pair)

        try:
            forex_history = _load_forex_history(selected_pair)
            _render_price_chart(forex_history, f"{selected_pair} Price Chart")
        except Exception as exc:
            st.warning(f"Could not load forex chart for {selected_pair}: {exc}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Pros**")
            _render_colored_points(selected_fx["pros"], "#1b8e3e")
        with c2:
            st.markdown("**Cons**")
            _render_colored_points(selected_fx["cons"], "#b42318")

        st.markdown("### Forex Simulator")
        s1, s2, s3, s4, s5, s6, s7 = st.columns(7)
        fx_side = s1.selectbox("Side", ["BUY", "SELL"], key="fx_side")
        fx_entry = s2.number_input("Entry", value=1.10, format="%.6f", key="fx_entry")
        fx_stop = s3.number_input("Stop", value=1.095, format="%.6f", key="fx_stop")
        fx_target = s4.number_input("Target", value=1.11, format="%.6f", key="fx_target")
        fx_exit = s5.number_input("Exit", value=1.103, format="%.6f", key="fx_exit")
        fx_qty = s6.number_input("Quantity", min_value=0.000001, value=10000.0, key="fx_qty")
        fx_use_risk = s7.checkbox("Use Risk", value=False, key="fx_use_risk")

        if fx_use_risk:
            stop_distance = abs(fx_entry - fx_stop)
            if stop_distance > 0:
                fx_qty = risk_budget / stop_distance
                st.caption(f"Risk-sized quantity: {fx_qty:,.2f}")
            else:
                st.warning("Entry and stop must be different for risk sizing.")

        if st.button("Run Forex Simulation", use_container_width=True):
            ok, message = _compute_simulation(
                symbol=selected_pair,
                side=fx_side,
                entry=fx_entry,
                stop=fx_stop,
                target=fx_target,
                exit_price=fx_exit,
                quantity=fx_qty,
                risk_budget=risk_budget,
            )
            if ok:
                st.success(message)
            else:
                st.error(message)

    with crypto_tab:
        st.caption("Data source: https://api.coingecko.com/api/v3")
        render_crypto_table()

        assets = [item["symbol"] for item in crypto_signals]
        selected_asset = st.selectbox("Asset", options=assets, index=0)
        selected_crypto = next(item for item in crypto_signals if item["symbol"] == selected_asset)

        try:
            crypto_history = _load_crypto_history(selected_asset)
            _render_price_chart(crypto_history, f"{selected_asset} Price Chart")
        except Exception as exc:
            st.warning(f"Could not load crypto chart for {selected_asset}: {exc}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Pros**")
            _render_colored_points(selected_crypto["pros"], "#1b8e3e")
        with c2:
            st.markdown("**Cons**")
            _render_colored_points(selected_crypto["cons"], "#b42318")

        st.markdown("### Crypto Simulator")
        s1, s2, s3, s4, s5, s6, s7 = st.columns(7)
        c_side = s1.selectbox("Side", ["BUY", "SELL"], key="c_side")
        c_entry = s2.number_input("Entry", value=30000.0, key="c_entry")
        c_stop = s3.number_input("Stop", value=29000.0, key="c_stop")
        c_target = s4.number_input("Target", value=32000.0, key="c_target")
        c_exit = s5.number_input("Exit", value=30500.0, key="c_exit")
        c_qty = s6.number_input("Quantity", min_value=0.000001, value=0.5, format="%.6f", key="c_qty")
        c_use_risk = s7.checkbox("Use Risk", value=False, key="c_use_risk")

        if c_use_risk:
            stop_distance = abs(c_entry - c_stop)
            if stop_distance > 0:
                c_qty = risk_budget / stop_distance
                st.caption(f"Risk-sized quantity: {c_qty:,.6f}")
            else:
                st.warning("Entry and stop must be different for risk sizing.")

        if st.button("Run Crypto Simulation", use_container_width=True):
            ok, message = _compute_simulation(
                symbol=selected_asset,
                side=c_side,
                entry=c_entry,
                stop=c_stop,
                target=c_target,
                exit_price=c_exit,
                quantity=c_qty,
                risk_budget=risk_budget,
            )
            if ok:
                st.success(message)
            else:
                st.error(message)
