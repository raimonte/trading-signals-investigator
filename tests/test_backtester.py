from datetime import datetime, timezone, timedelta
from decimal import Decimal

import polars as pl

from investigator.backtester.engine import BacktestEngine, BacktestConfig
from investigator.backtester.slippage import SlippageModel


def make_prices(values: list[float]) -> pl.DataFrame:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pl.DataFrame({
        "timestamp": [base + timedelta(minutes=i) for i in range(len(values))],
        "open": values,
        "high": [v * 1.01 for v in values],
        "low": [v * 0.99 for v in values],
        "close": values,
        "volume": [100.0] * len(values),
    })


def make_signals(indices: list[int], sides: list[str], prices_df: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for i, (idx, side) in enumerate(zip(indices, sides)):
        ts = prices_df.row(idx, named=True)["timestamp"]
        rows.append({
            "signal_id": f"s{i}",
            "timestamp": ts,
            "side": side,
            "symbol": "BTCUSDT",
        })
    return pl.DataFrame(rows)


def test_backtest_no_signals():
    prices = make_prices([100.0, 101.0, 102.0, 101.0, 103.0])
    signals = pl.DataFrame(schema={
        "signal_id": pl.Utf8,
        "timestamp": pl.Datetime,
        "side": pl.Utf8,
        "symbol": pl.Utf8,
    })
    engine = BacktestEngine(BacktestConfig())
    result = engine.run(prices, signals)
    assert result.total_trades == 0
    assert result.total_pnl == Decimal("0")


def test_backtest_profitable_buy():
    prices = make_prices([100.0, 101.0, 105.0, 103.0])
    signals = make_signals([1], ["buy"], prices)
    engine = BacktestEngine(BacktestConfig())
    result = engine.run(prices, signals)
    assert result.total_trades == 1
    assert result.total_pnl > 0


def test_backtest_with_slippage_reduces_pnl():
    prices = make_prices([100.0, 101.0, 105.0, 103.0])
    signals = make_signals([1], ["buy"], prices)

    engine_no_slip = BacktestEngine(BacktestConfig())
    result_no_slip = engine_no_slip.run(prices, signals)

    engine_slip = BacktestEngine(BacktestConfig(
        slippage_model=SlippageModel.FIXED_BPS,
        slippage_bps=10.0,
    ))
    result_slip = engine_slip.run(prices, signals)

    assert result_slip.total_pnl < result_no_slip.total_pnl
