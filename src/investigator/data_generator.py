from datetime import datetime, timezone, timedelta

import numpy as np
import polars as pl


def generate_price_series(
    num_bars: int = 1000,
    start_price: float = 50000.0,
    volatility: float = 0.02,
    trend: float = 0.0001,
    seed: int = 42,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)

    log_returns = rng.normal(trend, volatility, num_bars)
    prices = start_price * np.exp(np.cumsum(log_returns))

    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    timestamps = [base_time + timedelta(minutes=i) for i in range(num_bars)]

    high = prices * (1 + rng.uniform(0, volatility, num_bars))
    low = prices * (1 - rng.uniform(0, volatility, num_bars))
    open_prices = prices * (1 + rng.normal(0, volatility * 0.3, num_bars))
    volume = rng.lognormal(10, 1, num_bars)

    return pl.DataFrame({
        "timestamp": timestamps,
        "open": open_prices,
        "high": high,
        "low": low,
        "close": prices,
        "volume": volume,
    })


def generate_sample_trades(
    prices: pl.DataFrame,
    strategy_name: str = "test_strategy",
    num_trades: int = 50,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)

    indices = sorted(rng.choice(
        range(1, prices.height - 1),
        size=min(num_trades, prices.height - 2),
        replace=False,
    ))

    backtest_rows = []
    live_rows = []

    for i, idx in enumerate(indices):
        row = prices.row(idx, named=True)
        next_row = prices.row(idx + 1, named=True)
        side = "buy" if rng.random() > 0.5 else "sell"
        entry = row["close"]
        exit_price = next_row["close"]

        if side == "buy":
            pnl = exit_price - entry
        else:
            pnl = entry - exit_price

        base_record = {
            "signal_id": f"{strategy_name}_{i}",
            "timestamp": row["timestamp"],
            "symbol": "BTCUSDT",
            "side": side,
            "entry_price": entry,
            "exit_price": exit_price,
            "pnl": round(pnl, 2),
            "fill_price": entry,
            "latency_us": 0,
        }
        backtest_rows.append(base_record)

        slippage_bps = rng.uniform(0.5, 3.0)
        slippage = entry * slippage_bps / 10000
        live_entry = entry + slippage if side == "buy" else entry - slippage
        live_latency = int(rng.lognormal(7, 1))

        if side == "buy":
            live_pnl = exit_price - live_entry
        else:
            live_pnl = live_entry - exit_price

        live_record = {
            "signal_id": f"{strategy_name}_{i}",
            "timestamp": row["timestamp"],
            "symbol": "BTCUSDT",
            "side": side,
            "entry_price": round(live_entry, 2),
            "exit_price": exit_price,
            "pnl": round(live_pnl, 2),
            "fill_price": round(live_entry, 2),
            "latency_us": live_latency,
        }
        live_rows.append(live_record)

    return pl.DataFrame(backtest_rows), pl.DataFrame(live_rows)
