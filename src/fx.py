"""Convert price histories to pounds and measure how much currency moves add to risk.

The whole price history is converted at each day's exchange rate (not just today's price),
so the risk figures include exchange-rate swings, as a UK investor experiences them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.metric_calculations import TRADING_DAYS, portfolio_returns

PENCE = {"GBp", "GBX"}  # London prices quoted in pence


def fx_symbol(currency: str) -> str:
    """Yahoo symbol for units of `currency` per £1, e.g. GBPUSD=X."""
    return f"GBP{currency.upper()}=X"


def needs_fx(currency: str | None) -> bool:
    return bool(currency) and currency != "GBP" and currency not in PENCE


def to_gbp(prices: pd.DataFrame, currencies: dict, fx: dict) -> tuple[pd.DataFrame, list[str]]:
    """prices: columns are tickers in their own currency. currencies: {ticker: currency code}.
    fx: {currency: Series of units of that currency per £1}.
    Returns (prices in £, tickers that couldn't be converted). Unconvertible tickers are dropped
    rather than guessed, so the caller can tell the user."""
    out, failed = {}, []
    for t in prices.columns:
        cur, p = currencies.get(t), prices[t]
        if cur == "GBP":
            out[t] = p
        elif cur in PENCE:
            out[t] = p / 100
        elif needs_fx(cur) and cur in fx and not fx[cur].dropna().empty:
            rate = fx[cur].reindex(p.index.union(fx[cur].index)).ffill().reindex(p.index)
            out[t] = p / rate
        else:
            failed.append(t)
    return pd.DataFrame(out).dropna(how="all"), failed


def currency_risk(local_prices: pd.DataFrame, gbp_prices: pd.DataFrame, weights: pd.Series,
                  currencies: dict, fx: dict, portfolio_value: float, shock: float = 0.10) -> dict:
    """How exposed the portfolio is to exchange rates.
    Returns exposure by currency, each rate's yearly volatility and worst fall over the window,
    the portfolio's volatility with and without currency moves, and the £ effect of a `shock`
    move in the pound."""
    def label(c):
        return "GBP" if c in PENCE or c == "GBP" else (c or "Unknown")

    by_cur = weights.groupby(lambda t: label(currencies.get(t))).sum().sort_values(ascending=False)
    rates = {}
    for cur in by_cur.index:
        if cur in fx and not fx[cur].dropna().empty:
            r = fx[cur].dropna()
            gbp_value = 1 / r  # £ value of one unit of the currency
            rates[cur] = {
                "yearly_volatility": float(gbp_value.pct_change().std() * np.sqrt(TRADING_DAYS)),
                "worst_fall": float((gbp_value / gbp_value.cummax() - 1).min()),
            }
    local_ret = portfolio_returns(local_prices.ffill(), weights)
    gbp_ret = portfolio_returns(gbp_prices.ffill(), weights)
    local_ret, gbp_ret = local_ret.align(gbp_ret, join="inner")  # same dates, so only FX differs
    foreign_share = float(by_cur.drop("GBP", errors="ignore").sum())
    return {
        "exposure": by_cur.round(4).to_dict(),
        "rates": rates,
        "volatility_local": float(local_ret.std() * np.sqrt(TRADING_DAYS)),
        "volatility_gbp": float(gbp_ret.std() * np.sqrt(TRADING_DAYS)),
        "foreign_share": foreign_share,
        "shock": shock,
        "shock_amount": foreign_share * portfolio_value * shock,
    }
