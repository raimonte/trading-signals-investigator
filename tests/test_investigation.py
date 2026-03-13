from datetime import datetime, timezone, timedelta

import polars as pl

from investigator.investigation.latency import analyze_latency_impact
from investigator.investigation.data_gaps import find_data_gaps
from investigator.investigation.regime import detect_regime


def test_analyze_latency_impact():
    trades = pl.DataFrame({
        "signal_id": [f"s{i}" for i in range(20)],
        "pnl": [10.0, -5.0, 8.0, -3.0, 15.0] * 4,
        "latency_us": [50, 200, 800, 3000, 20000] * 4,
        "timestamp": [
            datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i)
            for i in range(20)
        ],
    })
    result = analyze_latency_impact(trades)
    assert result.height > 0
    assert "avg_pnl" in result.columns
    assert "trade_count" in result.columns


def test_find_data_gaps():
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    timestamps = [base + timedelta(seconds=i) for i in range(10)]
    timestamps.append(base + timedelta(seconds=60))
    timestamps.append(base + timedelta(seconds=61))

    df = pl.DataFrame({
        "timestamp": timestamps,
        "price": [100.0] * len(timestamps),
    })
    gaps = find_data_gaps(df, max_gap_ms=5000)
    assert gaps.height == 1
    assert gaps["gap_ms"][0] > 5000


def test_detect_regime():
    prices = pl.DataFrame({
        "timestamp": [
            datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i)
            for i in range(200)
        ],
        "close": [100.0 + i * 0.5 for i in range(200)],
    })
    result = detect_regime(prices, window=20)
    assert "regime" in result.columns
    assert result.height == 200
