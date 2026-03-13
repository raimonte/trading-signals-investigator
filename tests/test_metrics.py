import math

import polars as pl

from investigator.backtester.metrics import (
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    win_rate,
    profit_factor,
    calmar_ratio,
)


def test_sharpe_ratio_positive_returns():
    returns = pl.Series([0.01, 0.02, 0.01, 0.03, 0.01])
    result = sharpe_ratio(returns)
    assert result > 0


def test_sharpe_ratio_negative_returns():
    returns = pl.Series([-0.01, -0.02, -0.01, -0.03, -0.01])
    result = sharpe_ratio(returns)
    assert result < 0


def test_max_drawdown_no_loss():
    equity = pl.Series([100.0, 101.0, 102.0, 103.0])
    assert max_drawdown(equity) == 0.0


def test_max_drawdown_with_loss():
    equity = pl.Series([100.0, 110.0, 90.0, 95.0, 120.0])
    dd = max_drawdown(equity)
    expected = (90.0 - 110.0) / 110.0
    assert abs(dd - expected) < 1e-6


def test_win_rate_calculation():
    pnls = pl.Series([10.0, -5.0, 20.0, -3.0, 15.0])
    assert abs(win_rate(pnls) - 0.6) < 1e-6


def test_win_rate_empty():
    pnls = pl.Series([], dtype=pl.Float64)
    assert win_rate(pnls) == 0.0


def test_profit_factor_calculation():
    pnls = pl.Series([10.0, -5.0, 20.0, -3.0])
    expected = 30.0 / 8.0
    assert abs(profit_factor(pnls) - expected) < 1e-6


def test_profit_factor_no_losses():
    pnls = pl.Series([10.0, 20.0, 30.0])
    assert math.isinf(profit_factor(pnls))


def test_sortino_ratio_positive():
    returns = pl.Series([0.01, 0.02, -0.005, 0.03, 0.01])
    result = sortino_ratio(returns)
    assert result > 0


def test_calmar_ratio():
    returns = pl.Series([0.01, 0.02, -0.01, 0.03, 0.01])
    equity = pl.Series([100.0, 101.0, 103.0, 102.0, 105.0, 106.0])
    result = calmar_ratio(returns, equity)
    assert result > 0
