from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
SRRI_BANDS = [0.005, 0.02, 0.05, 0.10, 0.15, 0.25]  # upper bounds for classes 1-6


def portfolio_returns(prices: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily returns of a constant-weight portfolio."""
    returns = prices[weights.index].pct_change().dropna()
    return returns @ weights


def srri(prices: pd.DataFrame, weights: pd.Series) -> tuple[int, float]:
    """1-7 risk score from annualised volatility of weekly returns (ESMA SRRI)."""
    weekly = prices[weights.index].resample("W-FRI").last()
    port_ret = weekly.pct_change().dropna() @ weights
    vol = port_ret.std() * np.sqrt(52)
    score = int(np.searchsorted(SRRI_BANDS, vol, side="right")) + 1
    return score, float(vol)


def downside_volatility(port_ret: pd.Series, threshold: float = 0.0) -> float:
    """Annualised semi-deviation: only returns below the threshold count as risk."""
    downside = np.minimum(port_ret - threshold, 0)
    return float(np.sqrt((downside**2).mean()) * np.sqrt(TRADING_DAYS))


def value_at_risk(port_ret: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    """Historical 1-day VaR and CVaR (expected shortfall), as positive loss fractions."""
    cutoff = port_ret.quantile(1 - confidence)
    var = -cutoff
    cvar = -port_ret[port_ret <= cutoff].mean()
    return float(var), float(cvar)


def max_drawdown(port_ret: pd.Series) -> dict:
    """Largest peak-to-trough fall in cumulative value."""
    wealth = (1 + port_ret).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    trough = drawdown.idxmin()
    peak = wealth.loc[:trough].idxmax()
    return {
        "max_drawdown": float(drawdown.min()),
        "peak_date": str(peak.date()),
        "trough_date": str(trough.date()),
    }


def sharpe_ratio(port_ret: pd.Series, risk_free: float = 0.04) -> float:
    """Annualised excess return per unit of annualised volatility."""
    ann_ret = port_ret.mean() * TRADING_DAYS
    ann_vol = port_ret.std() * np.sqrt(TRADING_DAYS)
    return float((ann_ret - risk_free) / ann_vol)


def beta(port_ret: pd.Series, benchmark_prices: pd.Series) -> float:
    """Sensitivity of the portfolio to benchmark moves (1.0 = moves with the market)."""
    bench_ret = benchmark_prices.pct_change()
    aligned = pd.concat([port_ret, bench_ret], axis=1, join="inner").dropna()
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1])


def risk_contribution(prices: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Each asset's share of total portfolio variance vs its share of value."""
    cov = prices[weights.index].pct_change().dropna().cov() * TRADING_DAYS
    w = weights.values
    port_var = w @ cov.values @ w
    rc = w * (cov.values @ w) / port_var
    df = pd.DataFrame({"weight": w, "risk_contribution": rc}, index=weights.index)
    df["risk_to_weight"] = df["risk_contribution"] / df["weight"]
    return df.sort_values("risk_contribution", ascending=False)


def inverse_hhi(weights: pd.Series) -> float:
    """Effective number of holdings: 1 / sum(w^2)."""
    return float(1 / (weights**2).sum())


def exposure_by_class(weights: pd.Series, asset_classes: pd.Series) -> pd.Series:
    """Total weight per asset class."""
    return weights.groupby(asset_classes.reindex(weights.index)).sum().sort_values(ascending=False)


def exposure_by_theme(weights: pd.Series, themes: pd.Series) -> pd.Series:
    """Share of the portfolio exposed to each theme. Themes overlap, so totals can exceed 100%."""
    tags = themes.reindex(weights.index).fillna("").str.split(";").explode()
    tags = tags[tags != ""]
    return weights.reindex(tags.index).groupby(tags.values).sum().sort_values(ascending=False)


def compute_metrics(
    prices: pd.DataFrame,
    weights: pd.Series,
    asset_classes: pd.Series,
    benchmark_prices: pd.Series | None = None,
    sectors: pd.Series | None = None,
    themes: pd.Series | None = None,
    portfolio_value: float | None = None,
    risk_free: float = 0.04,
    confidence: float = 0.95,
) -> dict:
    """
    prices: daily close prices, one column per ticker (DatetimeIndex).
    weights: portfolio weights indexed by ticker, summing to 1.
    asset_classes / sectors / themes: indexed by ticker (themes are ';'-separated tags).
    benchmark_prices: daily close prices of the benchmark (e.g. SPY).
    Returns a JSON-friendly dict for the UI and the AI agent.
    """
    weights = weights[weights > 0]
    weights = weights / weights.sum()
    prices = prices[weights.index].dropna()
    port_ret = portfolio_returns(prices, weights)

    score, vol = srri(prices, weights)
    var, cvar = value_at_risk(port_ret, confidence)
    rc = risk_contribution(prices, weights)

    metrics = {
        "period": {"start": str(prices.index[0].date()), "end": str(prices.index[-1].date())},
        "annual_return": float(port_ret.mean() * TRADING_DAYS),
        "srri": {"score": score, "annualised_volatility": vol},
        "downside_volatility": downside_volatility(port_ret),
        "value_at_risk": {"confidence": confidence, "var_1d": var, "cvar_1d": cvar},
        "drawdown": max_drawdown(port_ret),
        "sharpe_ratio": sharpe_ratio(port_ret, risk_free),
        "risk_free_rate": risk_free,
        "beta": beta(port_ret, benchmark_prices) if benchmark_prices is not None else None,
        "risk_contribution": rc.round(4).to_dict(orient="index"),
        "effective_holdings": inverse_hhi(weights),
        "num_holdings": int(len(weights)),
        "exposure_by_class": exposure_by_class(weights, asset_classes).round(4).to_dict(),
    }
    if sectors is not None:
        metrics["exposure_by_sector"] = exposure_by_class(weights, sectors).round(4).to_dict()
    if themes is not None:
        metrics["exposure_by_theme"] = exposure_by_theme(weights, themes).round(4).to_dict()
    if portfolio_value is not None:
        metrics["value_at_risk"]["var_1d_amount"] = var * portfolio_value
        metrics["value_at_risk"]["cvar_1d_amount"] = cvar * portfolio_value
    return metrics
