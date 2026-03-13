import polars as pl

from investigator.features.price import returns, sma, log_returns, compute_price_features
from investigator.features.volume import vwap, relative_volume


def test_returns_calculation():
    prices = pl.Series([100.0, 102.0, 101.0, 105.0])
    result = returns(prices)
    assert result.len() == 4
    assert abs(result[1] - 0.02) < 1e-6


def test_sma_calculation():
    prices = pl.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    result = sma(prices, window=3)
    assert abs(result[2] - 20.0) < 1e-6
    assert abs(result[4] - 40.0) < 1e-6


def test_log_returns():
    prices = pl.Series([100.0, 110.0, 105.0])
    result = log_returns(prices)
    assert result.len() == 3
    assert result[1] is not None


def test_vwap_calculation():
    df = pl.DataFrame({
        "close": [100.0, 102.0, 101.0],
        "volume": [10.0, 20.0, 15.0],
    })
    result = vwap(df)
    expected_first = 100.0 * 10.0 / 10.0
    assert abs(result[0] - expected_first) < 1e-6


def test_relative_volume():
    volume = pl.Series([10.0] * 20 + [50.0])
    result = relative_volume(volume, window=20)
    assert result[-1] > 1.0


def test_compute_price_features():
    df = pl.DataFrame({
        "timestamp": pl.datetime_range(
            pl.lit("2026-01-01").str.to_datetime(),
            pl.lit("2026-01-01").str.to_datetime() + pl.duration(minutes=99),
            interval="1m",
            eager=True,
        ),
        "close": [100.0 + i * 0.1 for i in range(100)],
    })
    result = compute_price_features(df)
    assert "return_1" in result.columns
    assert "sma_20" in result.columns
    assert "volatility_20" in result.columns
