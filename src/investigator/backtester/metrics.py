import math

import polars as pl

TRADING_DAYS_PER_YEAR = 252


def sharpe_ratio(returns: pl.Series, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / TRADING_DAYS_PER_YEAR
    std = excess.std()
    if std is None or std == 0:
        mean = excess.mean()
        if mean is None:
            return 0.0
        return float("inf") if mean > 0 else float("-inf")
    return float((excess.mean() / std) * math.sqrt(TRADING_DAYS_PER_YEAR))


def sortino_ratio(returns: pl.Series, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / TRADING_DAYS_PER_YEAR
    downside = returns.filter(returns < 0)
    if downside.len() == 0:
        return float("inf")
    downside_std = downside.std()
    if downside_std is None or downside_std == 0:
        return float("inf")
    return float((excess.mean() / downside_std) * math.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(equity_curve: pl.Series) -> float:
    peak = equity_curve.cum_max()
    drawdown = (equity_curve - peak) / peak
    min_dd = drawdown.min()
    return float(min_dd) if min_dd is not None else 0.0


def win_rate(pnls: pl.Series) -> float:
    if pnls.len() == 0:
        return 0.0
    wins = pnls.filter(pnls > 0).len()
    return wins / pnls.len()


def profit_factor(pnls: pl.Series) -> float:
    gross_profit = float(pnls.filter(pnls > 0).sum())
    gross_loss = float(pnls.filter(pnls < 0).sum().abs())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def calmar_ratio(returns: pl.Series, equity_curve: pl.Series) -> float:
    annual_return = float(returns.mean()) * TRADING_DAYS_PER_YEAR
    dd = abs(max_drawdown(equity_curve))
    if dd == 0:
        return float("inf") if annual_return > 0 else 0.0
    return annual_return / dd
